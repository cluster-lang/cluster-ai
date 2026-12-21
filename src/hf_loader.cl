import llama_model
import std.fs
import std.json
import std.ai.safetensors

fn _hf_find_blob(&blobs: vector[SafeTensorBlob], name: string) -> int:
    i := 0
    while i < blobs.len():
        if blobs[i].name == name:
            return i
        i = i + 1
    return -1

fn _hf_transpose(&src: vector[float], rows: int, cols: int) -> vector[float]:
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

fn hf_load_config(config_path: string, lora_rank: int, lora_alpha: float, use_qlora: int) -> LlamaConfig:
    doc := json_parse(read_text(config_path))
    if doc.ok == 0 or doc.root < 0:
        return LlamaConfig(320, 32, 64, 1, 4, 2, 8, 16, 64, 0.00001, 10000.0, lora_rank, lora_alpha, use_qlora)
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
    if mseq > 2048: mseq = 2048
    return LlamaConfig(vsz, dim, hdim, nl, nh, nkvh, hd, kvd, mseq, 0.00001, 10000.0, lora_rank, lora_alpha, use_qlora)

fn hf_load_llama_from_dir(dir: string, lora_rank: int, lora_alpha: float, use_qlora: int) -> LlamaModel:
    cfg := hf_load_config(dir + "/config.json", lora_rank, lora_alpha, use_qlora)
    m := llama_new(cfg)
    st_path := dir + "/model.safetensors"
    if path_exists(st_path) == 0:
        return m
    blobs := safetensors_load_file(st_path)
    D := cfg.dim
    H := cfg.hidden_dim
    KD := cfg.kv_dim
    V := cfg.vocab_size
    Q := cfg.use_qlora

    idx := _hf_find_blob(&blobs, "model.embed_tokens.weight")
    if idx >= 0 and blobs[idx].data.len() == V * D:
        m.tok_emb = blobs[idx].data

    idx = _hf_find_blob(&blobs, "model.norm.weight")
    if idx >= 0 and blobs[idx].data.len() == D:
        m.norm_out = blobs[idx].data

    idx = _hf_find_blob(&blobs, "lm_head.weight")
    if idx >= 0 and blobs[idx].data.len() == V * D:
        bh := blobs[idx].data
        m.lm_head = _hf_transpose(&bh, V, D)
    else:
        te := m.tok_emb
        m.lm_head = _hf_transpose(&te, V, D)

    li := 0
    while li < cfg.n_layers:
        p := "model.layers." + str(li) + "."
        ly := m.layers[li]
        i_na := _hf_find_blob(&blobs, p + "input_layernorm.weight")
        if i_na >= 0 and blobs[i_na].data.len() == D: ly.rms_att = blobs[i_na].data
        i_nf := _hf_find_blob(&blobs, p + "post_attention_layernorm.weight")
        if i_nf >= 0 and blobs[i_nf].data.len() == D: ly.rms_ffn = blobs[i_nf].data

        iq := _hf_find_blob(&blobs, p + "self_attn.q_proj.weight")
        if iq >= 0 and blobs[iq].data.len() == D * D:
            bd := blobs[iq].data; bt := _hf_transpose(&bd, D, D); ly.wq = q4_from_f32(D, D, &bt, Q)
        ik := _hf_find_blob(&blobs, p + "self_attn.k_proj.weight")
        if ik >= 0 and blobs[ik].data.len() == KD * D:
            bd2 := blobs[ik].data; bt2 := _hf_transpose(&bd2, KD, D); ly.wk = q4_from_f32(D, KD, &bt2, Q)
        iv := _hf_find_blob(&blobs, p + "self_attn.v_proj.weight")
        if iv >= 0 and blobs[iv].data.len() == KD * D:
            bd3 := blobs[iv].data; bt3 := _hf_transpose(&bd3, KD, D); ly.wv = q4_from_f32(D, KD, &bt3, Q)
        io := _hf_find_blob(&blobs, p + "self_attn.o_proj.weight")
        if io >= 0 and blobs[io].data.len() == D * D:
            bd4 := blobs[io].data; bt4 := _hf_transpose(&bd4, D, D); ly.wo = q4_from_f32(D, D, &bt4, Q)

        ig := _hf_find_blob(&blobs, p + "mlp.gate_proj.weight")
        if ig >= 0 and blobs[ig].data.len() == H * D:
            bd5 := blobs[ig].data; bt5 := _hf_transpose(&bd5, H, D); ly.w_gate = q4_from_f32(D, H, &bt5, Q)
        iu := _hf_find_blob(&blobs, p + "mlp.up_proj.weight")
        if iu >= 0 and blobs[iu].data.len() == H * D:
            bd6 := blobs[iu].data; bt6 := _hf_transpose(&bd6, H, D); ly.w_up = q4_from_f32(D, H, &bt6, Q)
        idw := _hf_find_blob(&blobs, p + "mlp.down_proj.weight")
        if idw >= 0 and blobs[idw].data.len() == D * H:
            bd7 := blobs[idw].data; bt7 := _hf_transpose(&bd7, D, H); ly.w_down = q4_from_f32(H, D, &bt7, Q)
        m.layers[li] = ly
        li = li + 1

    return m

fn _hf_merge_one(&w: Q4Matrix, &la: LoraAdapter) -> vector[float]:
    wf := q4_to_f32(&w)
    if la.rank <= 0:
        return _hf_transpose(&wf, w.rows, w.cols)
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
    return _hf_transpose(&merged, r_in, c_out)

fn hf_export_merged_safetensors(&m: LlamaModel, out_path: string) -> int:
    blobs := vector[SafeTensorBlob]()
    D := m.cfg.dim
    H := m.cfg.hidden_dim
    KD := m.cfg.kv_dim
    V := m.cfg.vocab_size

    blobs.push(SafeTensorBlob("model.embed_tokens.weight", V, D, m.tok_emb))
    blobs.push(SafeTensorBlob("model.norm.weight", 1, D, m.norm_out))
    blobs.push(SafeTensorBlob("lm_head.weight", V, D, _hf_transpose(&m.lm_head, D, V)))

    li := 0
    while li < m.cfg.n_layers:
        p := "model.layers." + str(li) + "."
        ly := m.layers[li]
        blobs.push(SafeTensorBlob(p + "input_layernorm.weight", 1, D, ly.rms_att))
        blobs.push(SafeTensorBlob(p + "post_attention_layernorm.weight", 1, D, ly.rms_ffn))
        blobs.push(SafeTensorBlob(p + "self_attn.q_proj.weight", D, D, _hf_merge_one(&ly.wq, &ly.lq)))
        blobs.push(SafeTensorBlob(p + "self_attn.k_proj.weight", KD, D, _hf_merge_one(&ly.wk, &ly.lk)))
        blobs.push(SafeTensorBlob(p + "self_attn.v_proj.weight", KD, D, _hf_merge_one(&ly.wv, &ly.lv)))
        blobs.push(SafeTensorBlob(p + "self_attn.o_proj.weight", D, D, _hf_merge_one(&ly.wo, &ly.lo)))
        blobs.push(SafeTensorBlob(p + "mlp.gate_proj.weight", H, D, _hf_merge_one(&ly.w_gate, &ly.lgate)))
        blobs.push(SafeTensorBlob(p + "mlp.up_proj.weight", H, D, _hf_merge_one(&ly.w_up, &ly.lup)))
        blobs.push(SafeTensorBlob(p + "mlp.down_proj.weight", D, H, _hf_merge_one(&ly.w_down, &ly.ldown)))
        li = li + 1

    return safetensors_save_binary(out_path, &blobs)
