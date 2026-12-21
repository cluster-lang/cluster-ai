// [CLUSTER WEIGHTS] Streaming SafeTensors Loader (Single & Sharded), Weight Merger & Adapter Exporter
import cl_arch
import cl_gpu
import std.fs
import std.json
import std.binpack
import std.ai.gpu
import std.ai.safetensors

fn _clw_find_entry(&ents: vector[SafeTensorEntry], name: string) -> int:
    i := 0
    while i < ents.len():
        if ents[i].name == name:
            return i
        i = i + 1
    return -1

fn _clw_decode_elem(&bb: BinBuf, byte_off: int, is_bf16: int, is_f16: int) -> float:
    if is_bf16 == 1:
        return bin_bits_to_f32((bin_read_u16_le(bb.buf, byte_off) & 65535) << 16)
    if is_f16 == 1:
        return bin_f16_bits_to_f32(bin_read_u16_le(bb.buf, byte_off))
    return bin_bits_to_f32(bin_read_u32_le(bb.buf, byte_off))

fn _clw_load_q4_transposed(&bb: BinBuf, &ents: vector[SafeTensorEntry], name: string, rows: int, cols: int, quantize: int, use_gpu: int) -> ClusterQ4:
    idx := _clw_find_entry(&ents, name)
    if idx < 0:
        return _empty_cq4()
    ent := ents[idx]
    if quantize == 0:
        raw := safetensors_decode_entry_binbuf(&bb, &ent)
        if raw.len() != rows * cols:
            return _empty_cq4()
        bt := _clw_transpose(&raw, rows, cols)
        return cq4_from_f32(cols, rows, &bt, 0)

    is_bf16 := 0
    is_f16 := 0
    elem_sz := 4
    if ent.dtype == "BF16" or ent.dtype == "bfloat16":
        is_bf16 = 1; elem_sz = 2
    elif ent.dtype == "F16" or ent.dtype == "float16":
        is_f16 = 1; elem_sz = 2
    n := rows * cols
    if ent.data_start + n * elem_sz > bb.len:
        return _empty_cq4()

    // Fast GPU BF16 -> transposed Q4 path (quantizes directly in VRAM on T4)
    if use_gpu == 1 and is_bf16 == 1 and (n % 32) == 0:
        n_blks := n / 32
        b_bf := gpu_vram_allocate_bytes(n * 2)
        b_q := gpu_vram_allocate_bytes(n_blks * 16)
        b_s := gpu_vram_allocate(n_blks)
        if b_bf.buf_id > 0 and b_q.buf_id > 0 and b_s.buf_id > 0:
            up_ok := gpu_vram_upload_bytes(b_bf, ptr_add(bb.buf, ent.data_start), n * 2)
            k_ok := 0
            if up_ok == 1:
                k_ok = gpu_vram_bf16_to_q4_t(b_bf, b_q, b_s, rows, cols)
            gpu_vram_release(b_bf)
            if k_ok == 1:
                return ClusterQ4(cols, rows, 1, vector[float](), vector[int](), vector[float](), b_q.buf_id, b_s.buf_id)
            gpu_vram_release(b_q); gpu_vram_release(b_s)
        else:
            if b_bf.buf_id > 0: gpu_vram_release(b_bf)
            if b_q.buf_id > 0: gpu_vram_release(b_q)
            if b_s.buf_id > 0: gpu_vram_release(b_s)

    // Direct transposed BF16/F16/F32 -> Q4 block-32 quantization (zero intermediate f64 arrays)
    qbytes := vector[int]()
    qscales := vector[float]()
    blk_vals := vector[float]()
    bi := 0
    while bi < 32:
        blk_vals.push(0.0)
        bi = bi + 1

    base := ent.data_start
    total_i := 0
    cur_c := 0
    cur_r := 0
    while total_i < n:
        amax := 0.0
        k := 0
        while k < 32 and total_i + k < n:
            val := _clw_decode_elem(&bb, base + (cur_r * cols + cur_c) * elem_sz, is_bf16, is_f16)
            blk_vals[k] = val
            av := val
            if av < 0.0: av = -av
            if av > amax: amax = av
            cur_r = cur_r + 1
            if cur_r == rows:
                cur_r = 0
                cur_c = cur_c + 1
            k = k + 1
        while k < 32:
            blk_vals[k] = 0.0
            k = k + 1
        sc := amax / 7.0
        if sc < 0.0000001: sc = 0.0000001
        qscales.push(sc)
        inv_sc := 1.0 / sc
        j := 0
        while j < 32:
            v0 := blk_vals[j] * inv_sc
            q0 := 0
            if v0 >= 0.0: q0 = to_int(v0 + 0.5)
            else: q0 = to_int(v0 - 0.5)
            if q0 > 7: q0 = 7
            if q0 < -8: q0 = -8

            v1 := blk_vals[j + 1] * inv_sc
            q1 := 0
            if v1 >= 0.0: q1 = to_int(v1 + 0.5)
            else: q1 = to_int(v1 - 0.5)
            if q1 > 7: q1 = 7
            if q1 < -8: q1 = -8

            qbytes.push(((q0 + 8) & 15) | (((q1 + 8) & 15) << 4))
            j = j + 2
        total_i = total_i + 32
    return ClusterQ4(cols, rows, 1, vector[float](), qbytes, qscales, 0, 0)

fn _clw_transpose(&src: vector[float], rows: int, cols: int) -> vector[float]:
    // HuggingFace Linear weights are [out_features, in_features]; transpose to [in, out]
    out := lm_zero_fvec(rows * cols)
    r := 0
    while r < rows:
        c := 0
        while c < cols:
            out[c * rows + r] = src[r * cols + c]
            c = c + 1
        r = r + 1
    return out

fn clw_load_config(config_path: string, adapter_rank: int, adapter_alpha: float, use_q4: int) -> ClusterConfig:
    doc := json_parse(read_text(config_path))
    if doc.ok == 0 or doc.root < 0:
        return ClusterConfig(320, 32, 64, 1, 4, 2, 8, 16, 64, 0.00001, 10000.0, adapter_rank, adapter_alpha, use_q4)
    r := doc.root
    vsz := doc.get_int(r, "vocab_size", 32000)
    dim := doc.get_int(r, "hidden_size", 512)
    hdim := doc.get_int(r, "intermediate_size", dim * 2)
    nl := doc.get_int(r, "num_hidden_layers", 1)
    nh := doc.get_int(r, "num_attention_heads", 4)
    nkvh := doc.get_int(r, "num_key_value_heads", nh)
    if nkvh <= 0: nkvh = nh
    hd := dim / nh
    kvd := hd * nkvh
    mseq := doc.get_int(r, "max_position_embeddings", 512)
    if mseq > 128: mseq = 128
    return ClusterConfig(vsz, dim, hdim, nl, nh, nkvh, hd, kvd, mseq, 0.00001, 10000.0, adapter_rank, adapter_alpha, use_q4)

fn _clw_load_shard_into(&m: ClusterLM, dir: string, shard_path: string, use_gpu: int):
    if path_exists(shard_path) == 0:
        return
    bb := binbuf_from_file(shard_path)
    ents := safetensors_index_binbuf(&bb)
    D := m.cfg.dim
    H := m.cfg.hidden_dim
    KD := m.cfg.kv_dim
    V := m.cfg.vocab_size
    Q := m.cfg.use_q4

    idx := _clw_find_entry(&ents, "model.embed_tokens.weight")
    if idx >= 0:
        e0 := ents[idx]
        d0 := safetensors_decode_entry_binbuf(&bb, &e0)
        if d0.len() == V * D: m.tok_emb = d0

    idx = _clw_find_entry(&ents, "model.norm.weight")
    if idx >= 0:
        e1 := ents[idx]
        d1 := safetensors_decode_entry_binbuf(&bb, &e1)
        if d1.len() == D: m.norm_out = d1

    idx = _clw_find_entry(&ents, "lm_head.weight")
    lmh_ent_idx := idx
    if lmh_ent_idx < 0:
        lmh_ent_idx = _clw_find_entry(&ents, "model.embed_tokens.weight")
    did_gpu_lmh := 0
    if use_gpu == 1 and lmh_ent_idx >= 0 and m.lmh_gpu_id == 0:
        el := ents[lmh_ent_idx]
        if (el.dtype == "BF16" or el.dtype == "bfloat16") and el.data_start + V * D * 2 <= bb.len:
            b_bf := gpu_vram_allocate_bytes(V * D * 2)
            b_f := gpu_vram_allocate(V * D)
            b_ft := gpu_vram_allocate(V * D)
            if b_bf.buf_id > 0 and b_f.buf_id > 0 and b_ft.buf_id > 0:
                if gpu_vram_upload_bytes(b_bf, ptr_add(bb.buf, el.data_start), V * D * 2) == 1:
                    if gpu_vram_bf16_to_f32_pair(b_bf, b_f, b_ft, V, D) == 1:
                        m.lmh_gpu_id = b_ft.buf_id
                        m.lmh_t_gpu_id = b_f.buf_id
                        did_gpu_lmh = 1
                gpu_vram_release(b_bf)
                if did_gpu_lmh == 0:
                    gpu_vram_release(b_f); gpu_vram_release(b_ft)
            else:
                if b_bf.buf_id > 0: gpu_vram_release(b_bf)
                if b_f.buf_id > 0: gpu_vram_release(b_f)
                if b_ft.buf_id > 0: gpu_vram_release(b_ft)
    if did_gpu_lmh == 0 and m.lmh_gpu_id == 0:
        if idx >= 0:
            e2 := ents[idx]
            bh := safetensors_decode_entry_binbuf(&bb, &e2)
            if bh.len() == V * D: m.lm_head = _clw_transpose(&bh, V, D)
        elif m.tok_emb.len() == V * D and m.lm_head.len() == 0:
            te := m.tok_emb
            m.lm_head = _clw_transpose(&te, V, D)

    li := 0
    while li < m.cfg.n_layers:
        p := "model.layers." + str(li) + "."
        ly := m.layers[li]
        i_na := _clw_find_entry(&ents, p + "input_layernorm.weight")
        if i_na >= 0:
            ea := ents[i_na]; da := safetensors_decode_entry_binbuf(&bb, &ea)
            if da.len() == D: ly.rms_att = da
        i_nf := _clw_find_entry(&ents, p + "post_attention_layernorm.weight")
        if i_nf >= 0:
            ef := ents[i_nf]; df := safetensors_decode_entry_binbuf(&bb, &ef)
            if df.len() == D: ly.rms_ffn = df

        q_w := _clw_load_q4_transposed(&bb, &ents, p + "self_attn.q_proj.weight", D, D, Q, use_gpu)
        if q_w.rows == D: ly.wq = q_w
        k_w := _clw_load_q4_transposed(&bb, &ents, p + "self_attn.k_proj.weight", KD, D, Q, use_gpu)
        if k_w.rows == D: ly.wk = k_w
        v_w := _clw_load_q4_transposed(&bb, &ents, p + "self_attn.v_proj.weight", KD, D, Q, use_gpu)
        if v_w.rows == D: ly.wv = v_w
        o_w := _clw_load_q4_transposed(&bb, &ents, p + "self_attn.o_proj.weight", D, D, Q, use_gpu)
        if o_w.rows == D: ly.wo = o_w
        g_w := _clw_load_q4_transposed(&bb, &ents, p + "mlp.gate_proj.weight", H, D, Q, use_gpu)
        if g_w.rows == D: ly.w_gate = g_w
        u_w := _clw_load_q4_transposed(&bb, &ents, p + "mlp.up_proj.weight", H, D, Q, use_gpu)
        if u_w.rows == D: ly.w_up = u_w
        d_w := _clw_load_q4_transposed(&bb, &ents, p + "mlp.down_proj.weight", D, H, Q, use_gpu)
        if d_w.rows == H: ly.w_down = d_w

        ibq := _clw_find_entry(&ents, p + "self_attn.q_proj.bias")
        if ibq >= 0:
            ebq := ents[ibq]; dbq := safetensors_decode_entry_binbuf(&bb, &ebq)
            if dbq.len() == D: ly.bq = dbq
        ibk := _clw_find_entry(&ents, p + "self_attn.k_proj.bias")
        if ibk >= 0:
            ebk := ents[ibk]; dbk := safetensors_decode_entry_binbuf(&bb, &ebk)
            if dbk.len() == KD: ly.bk = dbk
        ibv := _clw_find_entry(&ents, p + "self_attn.v_proj.bias")
        if ibv >= 0:
            ebv := ents[ibv]; dbv := safetensors_decode_entry_binbuf(&bb, &ebv)
            if dbv.len() == KD: ly.bv = dbv

        m.layers[li] = ly
        li = li + 1
    binbuf_free(bb)

fn clw_load_model_from_dir_dev(dir: string, adapter_rank: int, adapter_alpha: float, use_q4: int, use_gpu: int) -> ClusterLM:
    cfg := clw_load_config(dir + "/config.json", adapter_rank, adapter_alpha, use_q4)
    st_path := dir + "/model.safetensors"
    idx_path := dir + "/model.safetensors.index.json"
    if path_exists(st_path) == 1:
        m := clm_new_empty(cfg)
        _clw_load_shard_into(&m, dir, st_path, use_gpu)
        return m
    if path_exists(idx_path) == 1:
        m2 := clm_new_empty(cfg)
        doc := json_parse(read_text(idx_path))
        shards := vector[string]()
        if doc.ok == 1 and doc.root >= 0:
            wm := doc.jget(doc.root, "weight_map")
            if wm >= 0:
                ei := 0
                while ei < doc.edge_parent.len():
                    if doc.edge_parent[ei] == wm:
                        sn := doc.as_str(doc.edge_child[ei])
                        seen := 0
                        si := 0
                        while si < shards.len():
                            if shards[si] == sn: seen = 1; break
                            si = si + 1
                        if seen == 0 and len(sn) > 0: shards.push(sn)
                    ei = ei + 1
        si2 := 0
        while si2 < shards.len():
            _clw_load_shard_into(&m2, dir, dir + "/" + shards[si2], use_gpu)
            si2 = si2 + 1
        return m2
    return clm_new(cfg)

fn clw_load_model_from_dir(dir: string, adapter_rank: int, adapter_alpha: float, use_q4: int) -> ClusterLM:
    return clw_load_model_from_dir_dev(dir, adapter_rank, adapter_alpha, use_q4, 0)

fn _clw_merge_one(&w: ClusterQ4, &la: ClusterAdapter) -> vector[float]:
    wf := cq4_to_f32(&w)
    if la.rank <= 0:
        return _clw_transpose(&wf, w.rows, w.cols)
    sc := la.alpha / to_float(la.rank)
    r_in := w.rows
    c_out := w.cols
    merged := lm_zero_fvec(r_in * c_out)
    i := 0
    while i < r_in:
        j := 0
        while j < c_out:
            delta := 0.0
            k := 0
            while k < la.rank:
                delta = delta + la.a[i * la.rank + k] * la.b[k * c_out + j]
                k = k + 1
            merged[i * c_out + j] = wf[i * c_out + j] + delta * sc
            j = j + 1
        i = i + 1
    return _clw_transpose(&merged, r_in, c_out)

fn clw_export_merged_safetensors(&m: ClusterLM, out_path: string) -> int:
    blobs := vector[SafeTensorBlob]()
    D := m.cfg.dim
    H := m.cfg.hidden_dim
    KD := m.cfg.kv_dim
    V := m.cfg.vocab_size

    blobs.push(SafeTensorBlob("model.embed_tokens.weight", V, D, m.tok_emb))
    m.tok_emb = vector[float]()
    blobs.push(SafeTensorBlob("model.norm.weight", 1, D, m.norm_out))
    m.norm_out = vector[float]()
    blobs.push(SafeTensorBlob("lm_head.weight", V, D, _clw_transpose(&m.lm_head, D, V)))
    m.lm_head = vector[float]()

    li := 0
    while li < m.cfg.n_layers:
        p := "model.layers." + str(li) + "."
        ly := m.layers[li]
        blobs.push(SafeTensorBlob(p + "input_layernorm.weight", 1, D, ly.rms_att))
        blobs.push(SafeTensorBlob(p + "post_attention_layernorm.weight", 1, D, ly.rms_ffn))
        blobs.push(SafeTensorBlob(p + "self_attn.q_proj.weight", D, D, _clw_merge_one(&ly.wq, &ly.lq)))
        ly.wq = _empty_cq4()
        blobs.push(SafeTensorBlob(p + "self_attn.k_proj.weight", KD, D, _clw_merge_one(&ly.wk, &ly.lk)))
        ly.wk = _empty_cq4()
        blobs.push(SafeTensorBlob(p + "self_attn.v_proj.weight", KD, D, _clw_merge_one(&ly.wv, &ly.lv)))
        ly.wv = _empty_cq4()
        blobs.push(SafeTensorBlob(p + "self_attn.o_proj.weight", D, D, _clw_merge_one(&ly.wo, &ly.lo)))
        ly.wo = _empty_cq4()
        blobs.push(SafeTensorBlob(p + "mlp.gate_proj.weight", H, D, _clw_merge_one(&ly.w_gate, &ly.lgate)))
        ly.w_gate = _empty_cq4()
        blobs.push(SafeTensorBlob(p + "mlp.up_proj.weight", H, D, _clw_merge_one(&ly.w_up, &ly.lup)))
        ly.w_up = _empty_cq4()
        blobs.push(SafeTensorBlob(p + "mlp.down_proj.weight", D, H, _clw_merge_one(&ly.w_down, &ly.ldown)))
        ly.w_down = _empty_cq4()
        m.layers[li] = ly
        li = li + 1

    return safetensors_save_binary(out_path, &blobs)

fn clw_export_merged_bf16(&m: ClusterLM, out_path: string) -> int:
    blobs := vector[SafeTensorBlob]()
    D := m.cfg.dim; H := m.cfg.hidden_dim; KD := m.cfg.kv_dim; V := m.cfg.vocab_size
    blobs.push(SafeTensorBlob("model.embed_tokens.weight", V, D, m.tok_emb))
    m.tok_emb = vector[float]()
    blobs.push(SafeTensorBlob("model.norm.weight", 1, D, m.norm_out))
    m.norm_out = vector[float]()
    blobs.push(SafeTensorBlob("lm_head.weight", V, D, _clw_transpose(&m.lm_head, D, V)))
    m.lm_head = vector[float]()
    li := 0
    while li < m.cfg.n_layers:
        p := "model.layers." + str(li) + "."
        ly := m.layers[li]
        blobs.push(SafeTensorBlob(p + "input_layernorm.weight", 1, D, ly.rms_att))
        blobs.push(SafeTensorBlob(p + "post_attention_layernorm.weight", 1, D, ly.rms_ffn))
        blobs.push(SafeTensorBlob(p + "self_attn.q_proj.weight", D, D, _clw_merge_one(&ly.wq, &ly.lq))); ly.wq = _empty_cq4()
        blobs.push(SafeTensorBlob(p + "self_attn.k_proj.weight", KD, D, _clw_merge_one(&ly.wk, &ly.lk))); ly.wk = _empty_cq4()
        blobs.push(SafeTensorBlob(p + "self_attn.v_proj.weight", KD, D, _clw_merge_one(&ly.wv, &ly.lv))); ly.wv = _empty_cq4()
        blobs.push(SafeTensorBlob(p + "self_attn.o_proj.weight", D, D, _clw_merge_one(&ly.wo, &ly.lo))); ly.wo = _empty_cq4()
        blobs.push(SafeTensorBlob(p + "mlp.gate_proj.weight", H, D, _clw_merge_one(&ly.w_gate, &ly.lgate))); ly.w_gate = _empty_cq4()
        blobs.push(SafeTensorBlob(p + "mlp.up_proj.weight", H, D, _clw_merge_one(&ly.w_up, &ly.lup))); ly.w_up = _empty_cq4()
        blobs.push(SafeTensorBlob(p + "mlp.down_proj.weight", D, H, _clw_merge_one(&ly.w_down, &ly.ldown))); ly.w_down = _empty_cq4()
        m.layers[li] = ly
        li = li + 1
    return safetensors_save_bf16(out_path, &blobs)

fn _clw_push_adapter_pair(&blobs: vector[SafeTensorBlob], prefix: string, &la: ClusterAdapter):
    if la.rank <= 0:
        return
    blobs.push(SafeTensorBlob(prefix + ".lora_A.weight", la.in_dim, la.rank, la.a))
    blobs.push(SafeTensorBlob(prefix + ".lora_B.weight", la.rank, la.out_dim, la.b))

fn clw_export_adapter_safetensors(&m: ClusterLM, out_path: string) -> int:
    blobs := vector[SafeTensorBlob]()
    li := 0
    while li < m.cfg.n_layers:
        p := "base_model.model.model.layers." + str(li) + "."
        ly := m.layers[li]
        lq := ly.lq; _clw_push_adapter_pair(&blobs, p + "self_attn.q_proj", &lq)
        lk := ly.lk; _clw_push_adapter_pair(&blobs, p + "self_attn.k_proj", &lk)
        lv := ly.lv; _clw_push_adapter_pair(&blobs, p + "self_attn.v_proj", &lv)
        lo := ly.lo; _clw_push_adapter_pair(&blobs, p + "self_attn.o_proj", &lo)
        lg := ly.lgate; _clw_push_adapter_pair(&blobs, p + "mlp.gate_proj", &lg)
        lu := ly.lup; _clw_push_adapter_pair(&blobs, p + "mlp.up_proj", &lu)
        ld := ly.ldown; _clw_push_adapter_pair(&blobs, p + "mlp.down_proj", &ld)
        li = li + 1
    return safetensors_save_binary(out_path, &blobs)

fn _clw_load_adapter_pair(&bb: BinBuf, &ents: vector[SafeTensorEntry], prefix: string, &la: ClusterAdapter):
    ia := _clw_find_entry(&ents, prefix + ".lora_A.weight")
    ib := _clw_find_entry(&ents, prefix + ".lora_B.weight")
    if ia >= 0 and ib >= 0:
        ea := ents[ia]; eb := ents[ib]
        da := safetensors_decode_entry_binbuf(&bb, &ea)
        db := safetensors_decode_entry_binbuf(&bb, &eb)
        if da.len() > 0 and db.len() > 0:
            la.in_dim = ea.shape_dim0
            la.rank = ea.shape_dim1
            la.out_dim = eb.shape_dim1
            la.a = da
            la.b = db

fn clw_load_adapter_safetensors(&m: ClusterLM, adapter_path: string) -> int:
    if path_exists(adapter_path) == 0:
        return 0
    bb := binbuf_from_file(adapter_path)
    ents := safetensors_index_binbuf(&bb)
    li := 0
    while li < m.cfg.n_layers:
        p := "base_model.model.model.layers." + str(li) + "."
        ly := m.layers[li]
        lq := ly.lq; _clw_load_adapter_pair(&bb, &ents, p + "self_attn.q_proj", &lq); ly.lq = lq
        lk := ly.lk; _clw_load_adapter_pair(&bb, &ents, p + "self_attn.k_proj", &lk); ly.lk = lk
        lv := ly.lv; _clw_load_adapter_pair(&bb, &ents, p + "self_attn.v_proj", &lv); ly.lv = lv
        lo := ly.lo; _clw_load_adapter_pair(&bb, &ents, p + "self_attn.o_proj", &lo); ly.lo = lo
        lg := ly.lgate; _clw_load_adapter_pair(&bb, &ents, p + "mlp.gate_proj", &lg); ly.lgate = lg
        lu := ly.lup; _clw_load_adapter_pair(&bb, &ents, p + "mlp.up_proj", &lu); ly.lup = lu
        ld := ly.ldown; _clw_load_adapter_pair(&bb, &ents, p + "mlp.down_proj", &ld); ly.ldown = ld
        m.layers[li] = ly
        li = li + 1
    binbuf_free(bb)
    return 1
