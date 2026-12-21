// [CLUSTER FUSED TUNING] Pure-Cluster 4-Bit Adapter Fine-Tuning, Eval & Generation Engine (Replaces Unsloth/QLoRA)
import cl_arch
import cl_gpu
import ai_tok
import std.fmath

fn _rmsnorm_fwd(&x: vector[float], tlen: int, dim: int, &w: vector[float], eps: float, &out: vector[float], &inv_rms_out: vector[float]):
    t := 0
    while t < tlen:
        base := t * dim
        ss := 0.0
        d := 0
        while d < dim:
            v := x[base + d]
            ss = ss + v * v
            d = d + 1
        inv := 1.0 / sqrt(ss / to_float(dim) + eps)
        inv_rms_out[t] = inv
        d = 0
        while d < dim:
            out[base + d] = x[base + d] * inv * w[d]
            d = d + 1
        t = t + 1

fn _rmsnorm_bwd(&x: vector[float], &d_out: vector[float], tlen: int, dim: int, &w: vector[float], &inv_rms: vector[float], &d_x: vector[float]):
    t := 0
    while t < tlen:
        base := t * dim
        inv := inv_rms[t]
        dot_gw := 0.0
        d := 0
        while d < dim:
            dot_gw = dot_gw + d_out[base + d] * w[d] * x[base + d]
            d = d + 1
        coeff := (inv * inv * inv) * dot_gw / to_float(dim)
        d = 0
        while d < dim:
            d_x[base + d] = d_x[base + d] + d_out[base + d] * w[d] * inv - x[base + d] * coeff
            d = d + 1
        t = t + 1

fn _rope_apply(&vec: vector[float], tlen: int, n_heads: int, head_dim: int, theta: float, dir: float):
    t := 0
    while t < tlen:
        h := 0
        while h < n_heads:
            base := (t * n_heads + h) * head_dim
            p := 0
            while p + 1 < head_dim:
                freq := 1.0 / pow(theta, to_float(p) / to_float(head_dim))
                ang := to_float(t) * freq
                c := cos(ang)
                s := sin(ang) * dir
                x0 := vec[base + p]
                x1 := vec[base + p + 1]
                vec[base + p] = x0 * c - x1 * s
                vec[base + p + 1] = x0 * s + x1 * c
                p = p + 2
            h = h + 1
        t = t + 1

fn _adapter_bwd_flat(&x: vector[float], &d_out: vector[float], tlen: int, &la: ClusterAdapter, &ga: vector[float], &gb: vector[float], ga_off: int, gb_off: int, &d_x: vector[float]):
    if la.rank <= 0:
        return
    in_d := la.in_dim
    out_d := la.out_dim
    R := la.rank
    sc := la.alpha / to_float(R)
    t := 0
    while t < tlen:
        xb := t * in_d
        ob := t * out_d
        xa := vector[float]()
        r := 0
        while r < R:
            acc := 0.0
            k := 0
            while k < in_d:
                acc = acc + x[xb + k] * la.a[k * R + r]
                k = k + 1
            xa.push(acc)
            r = r + 1
        d_xa := lm_zero_fvec(R)
        r = 0
        while r < R:
            d_r := 0.0
            c := 0
            while c < out_d:
                dv := d_out[ob + c]
                gb[gb_off + r * out_d + c] = gb[gb_off + r * out_d + c] + xa[r] * sc * dv
                d_r = d_r + dv * la.b[r * out_d + c]
                c = c + 1
            d_xa[r] = d_r * sc
            r = r + 1
        k := 0
        while k < in_d:
            xv := x[xb + k]
            dx := 0.0
            r = 0
            while r < R:
                ga[ga_off + k * R + r] = ga[ga_off + k * R + r] + xv * d_xa[r]
                dx = dx + d_xa[r] * la.a[k * R + r]
                r = r + 1
            d_x[xb + k] = d_x[xb + k] + dx
            k = k + 1
        t = t + 1

fn _vram_upload_q4_entry(use_gpu: int, &w: ClusterQ4, &f_ids: vector[int], &q_ids: vector[int], &s_ids: vector[int]):
    if use_gpu == 0:
        f_ids.push(0); q_ids.push(0); s_ids.push(0)
        return
    if w.quantized != 0 and w.gpu_q_id > 0 and w.gpu_s_id > 0:
        f_ids.push(0); q_ids.push(w.gpu_q_id); s_ids.push(w.gpu_s_id)
        return
    if w.quantized != 0:
        qb := w.q4_bytes
        qs := w.q4_scales
        qid := gpu_upload_q4_bytes_vram(1, &qb)
        sid := gpu_upload_matrix_vram(1, &qs, 1, qs.len())
        if qid > 0 and sid > 0:
            f_ids.push(0); q_ids.push(qid); s_ids.push(sid)
            return
        gpu_free_vram_id(qid); gpu_free_vram_id(sid)
    wf2 := cq4_to_f32(&w)
    f_ids.push(gpu_upload_matrix_vram(1, &wf2, w.rows, w.cols))
    q_ids.push(0); s_ids.push(0)

fn _vram_upload_q4_bt(use_gpu: int, &w: ClusterQ4) -> int:
    if use_gpu == 0:
        return 0
    if w.quantized == 0:
        wf := w.f32
        return gpu_upload_matrix_bt_vram(1, &wf, w.rows, w.cols)
    wf2 := cq4_to_f32(&w)
    return gpu_upload_matrix_bt_vram(1, &wf2, w.rows, w.cols)

fn _mat_bwd_dx(&d_out: vector[float], tlen: int, &w: ClusterQ4, &d_x: vector[float], use_gpu: int, wt_buf_id: int, q_buf_id: int, s_buf_id: int):
    in_d := w.rows
    out_d := w.cols
    if use_gpu == 1 and w.quantized != 0 and q_buf_id > 0 and s_buf_id > 0:
        res_q := gpu_gemm_with_cached_q4_bt(q_buf_id, s_buf_id, &d_out, tlen, out_d, in_d)
        if res_q.len() == tlen * in_d:
            idx_q := 0
            while idx_q < tlen * in_d:
                d_x[idx_q] = d_x[idx_q] + res_q[idx_q]
                idx_q = idx_q + 1
            return
    if use_gpu == 1 and wt_buf_id > 0:
        res_c := gpu_gemm_with_cached_b(wt_buf_id, &d_out, tlen, out_d, in_d)
        if res_c.len() == tlen * in_d:
            idx_c := 0
            while idx_c < tlen * in_d:
                d_x[idx_c] = d_x[idx_c] + res_c[idx_c]
                idx_c = idx_c + 1
            return
    wf := cq4_to_f32(&w)
    if use_gpu == 1:
        res := gpu_gemm_flat_bt(1, &d_out, &wf, tlen, out_d, in_d)
        idx := 0
        while idx < tlen * in_d:
            d_x[idx] = d_x[idx] + res[idx]
            idx = idx + 1
        return
    t := 0
    while t < tlen:
        ob := t * out_d
        xb := t * in_d
        k := 0
        while k < in_d:
            acc := 0.0
            c := 0
            while c < out_d:
                acc = acc + d_out[ob + c] * wf[k * out_d + c]
                c = c + 1
            d_x[xb + k] = d_x[xb + k] + acc
            k = k + 1
        t = t + 1

fn _adamw_slice(&w: vector[float], &g: vector[float], &m: vector[float], &v: vector[float], off: int, lr: float, step: int):
    b1 := 0.9
    b2 := 0.999
    eps := 0.00000001
    b1_t := 1.0 - pow(b1, to_float(step))
    b2_t := 1.0 - pow(b2, to_float(step))
    if b1_t < 0.0001: b1_t = 0.0001
    if b2_t < 0.0001: b2_t = 0.0001
    i := 0
    n := w.len()
    while i < n:
        gi := g[off + i]
        if gi > 5.0: gi = 5.0
        elif gi < -5.0: gi = -5.0
        mi := b1 * m[off + i] + (1.0 - b1) * gi
        vi := b2 * v[off + i] + (1.0 - b2) * gi * gi
        m[off + i] = mi
        v[off + i] = vi
        w[i] = w[i] - lr * ((mi / b1_t) / (sqrt(vi / b2_t) + eps))
        g[off + i] = 0.0
        i = i + 1

fn _adamw_adapter(&la: ClusterAdapter, &ga: vector[float], &ma: vector[float], &va: vector[float], off_a: int, &gb: vector[float], &mb: vector[float], &vb: vector[float], off_b: int, lr: float, step: int):
    wa := la.a
    wb := la.b
    _adamw_slice(&wa, &ga, &ma, &va, off_a, lr, step)
    _adamw_slice(&wb, &gb, &mb, &vb, off_b, lr, step)
    la.a = wa
    la.b = wb

fn cltune_forward_logits(&m: ClusterLM, &tokens: vector[int], start_pos: int, tlen: int, &layer_in_flat: vector[float], &final_h: vector[float], &final_inv: vector[float], use_gpu: int, &w_vram_ids: vector[int], &q_vram_ids: vector[int], &s_vram_ids: vector[int], lmh_vram_id: int) -> vector[float]:
    D := m.cfg.dim
    H := m.cfg.hidden_dim
    KD := m.cfg.kv_dim
    NH := m.cfg.n_heads
    NKVH := m.cfg.n_kv_heads
    HD := m.cfg.head_dim
    V := m.cfg.vocab_size
    kv_mul := NH / NKVH
    if kv_mul < 1: kv_mul = 1
    inv_hd := 1.0 / sqrt(to_float(HD))

    x := lm_zero_fvec(tlen * D)
    t := 0
    while t < tlen:
        tok := tokens[start_pos + t]
        if tok < 0 or tok >= V: tok = 0
        d := 0
        while d < D:
            x[t * D + d] = m.tok_emb[tok * D + d]
            d = d + 1
        t = t + 1

    li := 0
    while li < m.cfg.n_layers:
        // Checkpoint layer input into flat layer_in_flat
        lin_off := li * tlen * D
        ci := 0
        while ci < tlen * D:
            layer_in_flat[lin_off + ci] = x[ci]
            ci = ci + 1
        ly := m.layers[li]
        ra := ly.rms_att
        x_norm := lm_zero_fvec(tlen * D)
        inv_r := lm_zero_fvec(tlen)
        _rmsnorm_fwd(&x, tlen, D, &ra, m.cfg.rms_eps, &x_norm, &inv_r)

        q := lm_zero_fvec(tlen * D)
        k := lm_zero_fvec(tlen * KD)
        v := lm_zero_fvec(tlen * KD)
        wb := li * 7
        iq := 0; ik := 0; iv := 0; io := 0; ig := 0; iu := 0; idw := 0
        qq := 0; qk := 0; qv := 0; qo := 0; qg := 0; qu := 0; qdw := 0
        sq := 0; sk := 0; sv := 0; so := 0; sg := 0; su := 0; sdw := 0
        if w_vram_ids.len() >= wb + 7:
            iq = w_vram_ids[wb]; ik = w_vram_ids[wb + 1]; iv = w_vram_ids[wb + 2]
            io = w_vram_ids[wb + 3]; ig = w_vram_ids[wb + 4]; iu = w_vram_ids[wb + 5]; idw = w_vram_ids[wb + 6]
        if q_vram_ids.len() >= wb + 7 and s_vram_ids.len() >= wb + 7:
            qq = q_vram_ids[wb]; qk = q_vram_ids[wb + 1]; qv = q_vram_ids[wb + 2]
            qo = q_vram_ids[wb + 3]; qg = q_vram_ids[wb + 4]; qu = q_vram_ids[wb + 5]; qdw = q_vram_ids[wb + 6]
            sq = s_vram_ids[wb]; sk = s_vram_ids[wb + 1]; sv = s_vram_ids[wb + 2]
            so = s_vram_ids[wb + 3]; sg = s_vram_ids[wb + 4]; su = s_vram_ids[wb + 5]; sdw = s_vram_ids[wb + 6]
        wq := ly.wq; lq := ly.lq; clm_q4_matmul_add_adapter_vram(&x_norm, tlen, &wq, &lq, &q, use_gpu, iq, qq, sq)
        wk := ly.wk; lk := ly.lk; clm_q4_matmul_add_adapter_vram(&x_norm, tlen, &wk, &lk, &k, use_gpu, ik, qk, sk)
        wv := ly.wv; lv := ly.lv; clm_q4_matmul_add_adapter_vram(&x_norm, tlen, &wv, &lv, &v, use_gpu, iv, qv, sv)
        if ly.bq.len() == D:
            tb := 0
            while tb < tlen:
                db := 0
                while db < D:
                    q[tb * D + db] = q[tb * D + db] + ly.bq[db]
                    db = db + 1
                tb = tb + 1
        if ly.bk.len() == KD:
            tb2 := 0
            while tb2 < tlen:
                db2 := 0
                while db2 < KD:
                    k[tb2 * KD + db2] = k[tb2 * KD + db2] + ly.bk[db2]
                    db2 = db2 + 1
                tb2 = tb2 + 1
        if ly.bv.len() == KD:
            tb3 := 0
            while tb3 < tlen:
                db3 := 0
                while db3 < KD:
                    v[tb3 * KD + db3] = v[tb3 * KD + db3] + ly.bv[db3]
                    db3 = db3 + 1
                tb3 = tb3 + 1

        _rope_apply(&q, tlen, NH, HD, m.cfg.rope_theta, 1.0)
        _rope_apply(&k, tlen, NKVH, HD, m.cfg.rope_theta, 1.0)

        att_out := lm_zero_fvec(tlen * D)
        did_fa := 0
        if use_gpu == 1 and tlen >= 8:
            fa := gpu_flash_attn(1, &q, &k, &v, tlen, NH, NKVH, HD, inv_hd)
            if fa.len() == tlen * D:
                att_out = fa
                did_fa = 1
        h := 0
        while did_fa == 0 and h < NH:
            kvh := h / kv_mul
            t = 0
            while t < tlen:
                scores := vector[float]()
                max_s := -1000000000.0
                s := 0
                while s <= t:
                    dot := 0.0
                    qb := (t * NH + h) * HD
                    kb := (s * NKVH + kvh) * HD
                    d := 0
                    while d < HD:
                        dot = dot + q[qb + d] * k[kb + d]
                        d = d + 1
                    sc := dot * inv_hd
                    scores.push(sc)
                    if sc > max_s: max_s = sc
                    s = s + 1
                se := 0.0
                s = 0
                while s <= t:
                    ex := exp(scores[s] - max_s)
                    scores[s] = ex; se = se + ex
                    s = s + 1
                ob := (t * NH + h) * HD
                d := 0
                while d < HD:
                    acc := 0.0
                    s = 0
                    while s <= t:
                        vb := (s * NKVH + kvh) * HD
                        acc = acc + (scores[s] / se) * v[vb + d]
                        s = s + 1
                    att_out[ob + d] = acc
                    d = d + 1
                t = t + 1
            h = h + 1

        o_proj := lm_zero_fvec(tlen * D)
        wo := ly.wo; lo := ly.lo
        clm_q4_matmul_add_adapter_vram(&att_out, tlen, &wo, &lo, &o_proj, use_gpu, io, qo, so)
        x_mid := lm_zero_fvec(tlen * D)
        i := 0
        while i < tlen * D:
            x_mid[i] = x[i] + o_proj[i]
            i = i + 1

        x_ffn_n := lm_zero_fvec(tlen * D)
        inv_f := lm_zero_fvec(tlen)
        rf := ly.rms_ffn
        _rmsnorm_fwd(&x_mid, tlen, D, &rf, m.cfg.rms_eps, &x_ffn_n, &inv_f)

        gate := lm_zero_fvec(tlen * H)
        up := lm_zero_fvec(tlen * H)
        wg := ly.w_gate; lg := ly.lgate
        wu := ly.w_up; lu := ly.lup
        clm_q4_matmul_add_adapter_vram(&x_ffn_n, tlen, &wg, &lg, &gate, use_gpu, ig, qg, sg)
        clm_q4_matmul_add_adapter_vram(&x_ffn_n, tlen, &wu, &lu, &up, use_gpu, iu, qu, su)

        sw := lm_zero_fvec(tlen * H)
        i = 0
        while i < tlen * H:
            g := gate[i]
            sig := 1.0 / (1.0 + exp(-g))
            sw[i] = (g * sig) * up[i]
            i = i + 1

        down := lm_zero_fvec(tlen * D)
        wd := ly.w_down; ld := ly.ldown
        clm_q4_matmul_add_adapter_vram(&sw, tlen, &wd, &ld, &down, use_gpu, idw, qdw, sdw)
        x_next := lm_zero_fvec(tlen * D)
        i = 0
        while i < tlen * D:
            x_next[i] = x_mid[i] + down[i]
            i = i + 1
        x = x_next
        li = li + 1

    no := m.norm_out
    _rmsnorm_fwd(&x, tlen, D, &no, m.cfg.rms_eps, &final_h, &final_inv)
    if lmh_vram_id == -99:
        return vector[float]()
    logits := lm_zero_fvec(tlen * V)
    lmh := m.lm_head
    if use_gpu == 1:
        if lmh_vram_id > 0:
            logits = gpu_gemm_with_cached_b(lmh_vram_id, &final_h, tlen, D, V)
        if logits.len() != tlen * V:
            logits = gpu_gemm_flat(1, &final_h, &lmh, tlen, D, V)
    else:
        t = 0
        while t < tlen:
            hb := t * D
            lb := t * V
            vi := 0
            while vi < V:
                acc := 0.0
                d := 0
                while d < D:
                    acc = acc + final_h[hb + d] * lmh[d * V + vi]
                    d = d + 1
                logits[lb + vi] = acc
                vi = vi + 1
            t = t + 1
    return logits

fn _clip_and_scale_grads(&ga: vector[float], &gb: vector[float], scale: float, max_norm: float):
    sq := 0.0
    i := 0
    while i < ga.len():
        gv := ga[i] * scale
        ga[i] = gv
        sq = sq + gv * gv
        i = i + 1
    j := 0
    while j < gb.len():
        gv2 := gb[j] * scale
        gb[j] = gv2
        sq = sq + gv2 * gv2
        j = j + 1
    if max_norm > 0.0 and sq > max_norm * max_norm:
        gn := sqrt(sq)
        cs := max_norm / gn
        i = 0
        while i < ga.len():
            ga[i] = ga[i] * cs
            i = i + 1
        j = 0
        while j < gb.len():
            gb[j] = gb[j] * cs
            j = j + 1

fn cltune_run_ex(&m: ClusterLM, &tokens: vector[int], &loss_mask: vector[int], steps: int, lr: float, log_every: int, use_gpu: int, grad_clip: float, grad_accum: int):
    D := m.cfg.dim
    H := m.cfg.hidden_dim
    KD := m.cfg.kv_dim
    V := m.cfg.vocab_size
    R := m.cfg.adapter_rank
    NL := m.cfg.n_layers
    tlen := m.cfg.max_seq
    if tokens.len() - 1 < tlen: tlen = tokens.len() - 1
    if tlen < 2 or R <= 0:
        println("Error: invalid sequence length or adapter_rank=0")
        return

    // Flat LoRA grad & AdamW buffers per layer
    per_layer_a := (D * 4 + H * 3) * R
    per_layer_b := R * (D * 2 + KD * 2 + H * 2 + D)
    ga := lm_zero_fvec(NL * per_layer_a); ma := lm_zero_fvec(NL * per_layer_a); va := lm_zero_fvec(NL * per_layer_a)
    gb := lm_zero_fvec(NL * per_layer_b); mb := lm_zero_fvec(NL * per_layer_b); vb := lm_zero_fvec(NL * per_layer_b)

    // Upload frozen base weights once to VRAM (packed 4-bit Q4 when quantized -> 7x less VRAM)
    w_vram_ids := vector[int]()
    q_vram_ids := vector[int]()
    s_vram_ids := vector[int]()
    wt_vram_ids := vector[int]()
    lmh_vram_id := 0
    lmh_t_vram_id := 0
    if use_gpu == 1:
        li_up := 0
        while li_up < NL:
            ly_up := m.layers[li_up]
            wq_u := ly_up.wq; _vram_upload_q4_entry(1, &wq_u, &w_vram_ids, &q_vram_ids, &s_vram_ids)
            wk_u := ly_up.wk; _vram_upload_q4_entry(1, &wk_u, &w_vram_ids, &q_vram_ids, &s_vram_ids)
            wv_u := ly_up.wv; _vram_upload_q4_entry(1, &wv_u, &w_vram_ids, &q_vram_ids, &s_vram_ids)
            wo_u := ly_up.wo; _vram_upload_q4_entry(1, &wo_u, &w_vram_ids, &q_vram_ids, &s_vram_ids)
            wg_u := ly_up.w_gate; _vram_upload_q4_entry(1, &wg_u, &w_vram_ids, &q_vram_ids, &s_vram_ids)
            wu_u := ly_up.w_up; _vram_upload_q4_entry(1, &wu_u, &w_vram_ids, &q_vram_ids, &s_vram_ids)
            wd_u := ly_up.w_down; _vram_upload_q4_entry(1, &wd_u, &w_vram_ids, &q_vram_ids, &s_vram_ids)
            wb_up := li_up * 7
            if q_vram_ids[wb_up + 6] > 0: wt_vram_ids.push(0)
            else: wt_vram_ids.push(_vram_upload_q4_bt(1, &wd_u))
            if q_vram_ids[wb_up + 4] > 0: wt_vram_ids.push(0)
            else: wt_vram_ids.push(_vram_upload_q4_bt(1, &wg_u))
            if q_vram_ids[wb_up + 5] > 0: wt_vram_ids.push(0)
            else: wt_vram_ids.push(_vram_upload_q4_bt(1, &wu_u))
            li_up = li_up + 1
        if m.lmh_gpu_id > 0 and m.lmh_t_gpu_id > 0:
            lmh_vram_id = m.lmh_gpu_id
            lmh_t_vram_id = m.lmh_t_gpu_id
        else:
            lmh_u := m.lm_head
            lmh_vram_id = gpu_upload_matrix_vram(1, &lmh_u, D, V)
            lmh_t_vram_id = gpu_upload_matrix_bt_vram(1, &lmh_u, D, V)

    layer_in_flat := lm_zero_fvec(NL * tlen * D)
    cursor := 0
    st := 1
    while st <= steps:
        if cursor + tlen + 1 >= tokens.len():
            cursor = 0
        final_h := lm_zero_fvec(tlen * D)
        final_inv := lm_zero_fvec(tlen)
        active_toks := 0
        t := 0
        while t < tlen:
            if loss_mask[cursor + t + 1] == 1:
                active_toks = active_toks + 1
            t = t + 1
        if active_toks < 1: active_toks = 1
        inv_act := 1.0 / to_float(active_toks)

        loss_sum := 0.0
        d_fh := lm_zero_fvec(tlen * D)
        did_gpu_ce := 0
        if use_gpu == 1 and lmh_vram_id > 0 and lmh_t_vram_id > 0:
            _skip := cltune_forward_logits(&m, &tokens, cursor, tlen, &layer_in_flat, &final_h, &final_inv, use_gpu, &w_vram_ids, &q_vram_ids, &s_vram_ids, -99)
            g_loss := gpu_lm_head_loss_and_dfinal(lmh_vram_id, lmh_t_vram_id, &final_h, &tokens, &loss_mask, cursor, tlen, D, V, inv_act, &d_fh)
            if g_loss >= 0.0:
                loss_sum = g_loss
                did_gpu_ce = 1

        if did_gpu_ce == 0:
            logits := cltune_forward_logits(&m, &tokens, cursor, tlen, &layer_in_flat, &final_h, &final_inv, use_gpu, &w_vram_ids, &q_vram_ids, &s_vram_ids, lmh_vram_id)
            t = 0
            while t < tlen:
                if loss_mask[cursor + t + 1] == 1:
                    tgt := tokens[cursor + t + 1]
                    if tgt < 0 or tgt >= V: tgt = 0
                    lb := t * V
                    max_l := -1000000000.0
                    v := 0
                    while v < V:
                        if logits[lb + v] > max_l: max_l = logits[lb + v]
                        v = v + 1
                    se := 0.0
                    probs := vector[float]()
                    v = 0
                    while v < V:
                        ex := exp(logits[lb + v] - max_l)
                        probs.push(ex); se = se + ex
                        v = v + 1
                    pt := probs[tgt] / se
                    if pt < 0.0000001: pt = 0.0000001
                    loss_sum = loss_sum - log(pt)
                    v = 0
                    while v < V:
                        dl := probs[v] / se
                        if v == tgt: dl = dl - 1.0
                        dl = dl * inv_act
                        d := 0
                        while d < D:
                            d_fh[t * D + d] = d_fh[t * D + d] + dl * m.lm_head[d * V + v]
                            d = d + 1
                        v = v + 1
                t = t + 1

        d_x := d_fh
        li := NL - 1
        while li >= 0:
            ly := m.layers[li]
            x_in := lm_zero_fvec(tlen * D)
            lin_off := li * tlen * D
            ci := 0
            while ci < tlen * D:
                x_in[ci] = layer_in_flat[lin_off + ci]
                ci = ci + 1
            x_norm := lm_zero_fvec(tlen * D)
            inv_r := lm_zero_fvec(tlen)
            ra_b := ly.rms_att
            _rmsnorm_fwd(&x_in, tlen, D, &ra_b, m.cfg.rms_eps, &x_norm, &inv_r)

            o_proj := lm_zero_fvec(tlen * D)
            wo_b := ly.wo; lo_b := ly.lo
            wb_b := li * 7
            wt_b := li * 3
            io_b := 0; ig_b := 0; iu_b := 0; itd_b := 0; itg_b := 0; itu_b := 0
            qo_b := 0; qg_b := 0; qu_b := 0; so_b := 0; sg_b := 0; su_b := 0
            if w_vram_ids.len() >= wb_b + 7:
                io_b = w_vram_ids[wb_b + 3]; ig_b = w_vram_ids[wb_b + 4]; iu_b = w_vram_ids[wb_b + 5]
            qd_b := 0; qg_b2 := 0; qu_b2 := 0; sd_b := 0; sg_b2 := 0; su_b2 := 0
            if q_vram_ids.len() >= wb_b + 7 and s_vram_ids.len() >= wb_b + 7:
                qo_b = q_vram_ids[wb_b + 3]; qg_b = q_vram_ids[wb_b + 4]; qu_b = q_vram_ids[wb_b + 5]; qd_b = q_vram_ids[wb_b + 6]
                so_b = s_vram_ids[wb_b + 3]; sg_b = s_vram_ids[wb_b + 4]; su_b = s_vram_ids[wb_b + 5]; sd_b = s_vram_ids[wb_b + 6]
                qg_b2 = qg_b; qu_b2 = qu_b; sg_b2 = sg_b; su_b2 = su_b
            if wt_vram_ids.len() >= wt_b + 3:
                itd_b = wt_vram_ids[wt_b]; itg_b = wt_vram_ids[wt_b + 1]; itu_b = wt_vram_ids[wt_b + 2]
            clm_q4_matmul_add_adapter_vram(&x_norm, tlen, &wo_b, &lo_b, &o_proj, use_gpu, io_b, qo_b, so_b)
            x_mid := lm_zero_fvec(tlen * D)
            i := 0
            while i < tlen * D:
                x_mid[i] = x_in[i] + o_proj[i]
                i = i + 1
            x_ffn_n := lm_zero_fvec(tlen * D)
            inv_f := lm_zero_fvec(tlen)
            rf_b := ly.rms_ffn
            _rmsnorm_fwd(&x_mid, tlen, D, &rf_b, m.cfg.rms_eps, &x_ffn_n, &inv_f)
            gate := lm_zero_fvec(tlen * H); up := lm_zero_fvec(tlen * H)
            wg_b := ly.w_gate; lg_b := ly.lgate
            wu_b := ly.w_up; lu_b := ly.lup
            clm_q4_matmul_add_adapter_vram(&x_ffn_n, tlen, &wg_b, &lg_b, &gate, use_gpu, ig_b, qg_b, sg_b)
            clm_q4_matmul_add_adapter_vram(&x_ffn_n, tlen, &wu_b, &lu_b, &up, use_gpu, iu_b, qu_b, su_b)
            sw := lm_zero_fvec(tlen * H)
            i = 0
            while i < tlen * H:
                g := gate[i]
                sig := 1.0 / (1.0 + exp(-g))
                sw[i] = (g * sig) * up[i]
                i = i + 1

            oa := li * per_layer_a
            ob := li * per_layer_b
            // Offsets within layer: q, k, v, o, gate, up, down
            oa_q := oa; ob_q := ob
            oa_k := oa_q + D * R; ob_k := ob_q + R * D
            oa_v := oa_k + D * R; ob_v := ob_k + R * KD
            oa_o := oa_v + D * R; ob_o := ob_v + R * KD
            oa_g := oa_o + D * R; ob_g := ob_o + R * D
            oa_u := oa_g + D * R; ob_u := ob_g + R * H
            oa_d := oa_u + D * R; ob_d := ob_u + R * H

            d_sw := lm_zero_fvec(tlen * H)
            wd_b := ly.w_down; ld_b := ly.ldown
            _adapter_bwd_flat(&sw, &d_x, tlen, &ld_b, &ga, &gb, oa_d, ob_d, &d_sw)
            _mat_bwd_dx(&d_x, tlen, &wd_b, &d_sw, use_gpu, itd_b, qd_b, sd_b)

            d_gate := lm_zero_fvec(tlen * H)
            d_up := lm_zero_fvec(tlen * H)
            i = 0
            while i < tlen * H:
                g := gate[i]
                sig := 1.0 / (1.0 + exp(-g))
                silu := g * sig
                d_silu := sig + silu * (1.0 - sig)
                d_up[i] = d_sw[i] * silu
                d_gate[i] = d_sw[i] * up[i] * d_silu
                i = i + 1

            d_ffn_n := lm_zero_fvec(tlen * D)
            _adapter_bwd_flat(&x_ffn_n, &d_gate, tlen, &lg_b, &ga, &gb, oa_g, ob_g, &d_ffn_n)
            _adapter_bwd_flat(&x_ffn_n, &d_up, tlen, &lu_b, &ga, &gb, oa_u, ob_u, &d_ffn_n)
            _mat_bwd_dx(&d_gate, tlen, &wg_b, &d_ffn_n, use_gpu, itg_b, qg_b2, sg_b2)
            _mat_bwd_dx(&d_up, tlen, &wu_b, &d_ffn_n, use_gpu, itu_b, qu_b2, su_b2)

            d_mid := lm_zero_fvec(tlen * D)
            i = 0
            while i < tlen * D:
                d_mid[i] = d_x[i]
                i = i + 1
            _rmsnorm_bwd(&x_mid, &d_ffn_n, tlen, D, &rf_b, &inv_f, &d_mid)

            d_att := lm_zero_fvec(tlen * D)
            _adapter_bwd_flat(&x_norm, &d_mid, tlen, &lo_b, &ga, &gb, oa_o, ob_o, &d_att)
            d_xn := lm_zero_fvec(tlen * D)
            lq_b := ly.lq; lk_b := ly.lk; lv_b := ly.lv
            _adapter_bwd_flat(&x_norm, &d_mid, tlen, &lq_b, &ga, &gb, oa_q, ob_q, &d_xn)
            d_k := lm_zero_fvec(tlen * KD)
            t = 0
            while t < tlen:
                kd_i := 0
                while kd_i < KD:
                    d_k[t * KD + kd_i] = d_mid[t * D + (kd_i % D)]
                    kd_i = kd_i + 1
                t = t + 1
            _adapter_bwd_flat(&x_norm, &d_k, tlen, &lk_b, &ga, &gb, oa_k, ob_k, &d_xn)
            _adapter_bwd_flat(&x_norm, &d_k, tlen, &lv_b, &ga, &gb, oa_v, ob_v, &d_xn)

            d_prev := lm_zero_fvec(tlen * D)
            i = 0
            while i < tlen * D:
                d_prev[i] = d_mid[i]
                i = i + 1
            _rmsnorm_bwd(&x_in, &d_xn, tlen, D, &ra_b, &inv_r, &d_prev)
            d_x = d_prev
            li = li - 1

        if grad_accum < 1: grad_accum = 1
        do_step := 0
        if (st % grad_accum) == 0 or st == steps:
            do_step = 1
        if do_step == 1:
            _clip_and_scale_grads(&ga, &gb, 1.0 / to_float(grad_accum), grad_clip)
            m.step = m.step + 1
            warmup := steps / 10
            if warmup < 1: warmup = 1
            cur_lr := lr
            if st <= warmup:
                cur_lr = lr * to_float(st) / to_float(warmup)
            else:
                prog := to_float(st - warmup) / to_float(steps - warmup + 1)
                cur_lr = lr * 0.5 * (1.0 + cos(3.14159265 * prog))
                if cur_lr < lr * 0.1: cur_lr = lr * 0.1

            li = 0
            while li < NL:
                oa2 := li * per_layer_a
                ob2 := li * per_layer_b
                oa2_q := oa2; ob2_q := ob2
                oa2_k := oa2_q + D * R; ob2_k := ob2_q + R * D
                oa2_v := oa2_k + D * R; ob2_v := ob2_k + R * KD
                oa2_o := oa2_v + D * R; ob2_o := ob2_v + R * KD
                oa2_g := oa2_o + D * R; ob2_g := ob2_o + R * D
                oa2_u := oa2_g + D * R; ob2_u := ob2_g + R * H
                oa2_d := oa2_u + D * R; ob2_d := ob2_u + R * H

                ly_u := m.layers[li]
                lq := ly_u.lq; _adamw_adapter(&lq, &ga, &ma, &va, oa2_q, &gb, &mb, &vb, ob2_q, cur_lr, m.step); ly_u.lq = lq
                lk := ly_u.lk; _adamw_adapter(&lk, &ga, &ma, &va, oa2_k, &gb, &mb, &vb, ob2_k, cur_lr, m.step); ly_u.lk = lk
                lv := ly_u.lv; _adamw_adapter(&lv, &ga, &ma, &va, oa2_v, &gb, &mb, &vb, ob2_v, cur_lr, m.step); ly_u.lv = lv
                lo := ly_u.lo; _adamw_adapter(&lo, &ga, &ma, &va, oa2_o, &gb, &mb, &vb, ob2_o, cur_lr, m.step); ly_u.lo = lo
                lg := ly_u.lgate; _adamw_adapter(&lg, &ga, &ma, &va, oa2_g, &gb, &mb, &vb, ob2_g, cur_lr, m.step); ly_u.lgate = lg
                lu := ly_u.lup; _adamw_adapter(&lu, &ga, &ma, &va, oa2_u, &gb, &mb, &vb, ob2_u, cur_lr, m.step); ly_u.lup = lu
                ld := ly_u.ldown; _adamw_adapter(&ld, &ga, &ma, &va, oa2_d, &gb, &mb, &vb, ob2_d, cur_lr, m.step); ly_u.ldown = ld
                m.layers[li] = ly_u
                li = li + 1

        avg_loss := loss_sum * inv_act
        if st == 1 or st == steps or (log_every > 0 and st % log_every == 0):
            ppl := exp(avg_loss)
            lx := to_int(avg_loss * 100.0)
            px := to_int(ppl * 100.0)
            println("  step " + str(st) + "/" + str(steps) + " | loss=" + str(lx / 100) + "." + str(lx % 100) + " | ppl=" + str(px / 100) + "." + str(px % 100))
        cursor = cursor + tlen
        st = st + 1

    fi := 0
    while fi < w_vram_ids.len():
        gpu_free_vram_id(w_vram_ids[fi])
        fi = fi + 1
    fi_q := 0
    while fi_q < q_vram_ids.len():
        gpu_free_vram_id(q_vram_ids[fi_q])
        gpu_free_vram_id(s_vram_ids[fi_q])
        fi_q = fi_q + 1
    fi2 := 0
    while fi2 < wt_vram_ids.len():
        gpu_free_vram_id(wt_vram_ids[fi2])
        fi2 = fi2 + 1
    gpu_free_vram_id(lmh_vram_id)
    gpu_free_vram_id(lmh_t_vram_id)

fn cltune_run(&m: ClusterLM, &tokens: vector[int], &loss_mask: vector[int], steps: int, lr: float, log_every: int, use_gpu: int):
    cltune_run_ex(&m, &tokens, &loss_mask, steps, lr, log_every, use_gpu, 1.0, 1)

fn cltune_eval_loss(&m: ClusterLM, &tokens: vector[int], use_gpu: int) -> float:
    D := m.cfg.dim; V := m.cfg.vocab_size; NL := m.cfg.n_layers
    tlen := m.cfg.max_seq
    if tokens.len() - 1 < tlen: tlen = tokens.len() - 1
    if tlen < 1: return 0.0
    f_ids := vector[int](); q_ids := vector[int](); s_ids := vector[int]()
    if use_gpu == 1:
        li_u := 0
        while li_u < NL:
            ly_u := m.layers[li_u]
            w1 := ly_u.wq; _vram_upload_q4_entry(1, &w1, &f_ids, &q_ids, &s_ids)
            w2 := ly_u.wk; _vram_upload_q4_entry(1, &w2, &f_ids, &q_ids, &s_ids)
            w3 := ly_u.wv; _vram_upload_q4_entry(1, &w3, &f_ids, &q_ids, &s_ids)
            w4 := ly_u.wo; _vram_upload_q4_entry(1, &w4, &f_ids, &q_ids, &s_ids)
            w5 := ly_u.w_gate; _vram_upload_q4_entry(1, &w5, &f_ids, &q_ids, &s_ids)
            w6 := ly_u.w_up; _vram_upload_q4_entry(1, &w6, &f_ids, &q_ids, &s_ids)
            w7 := ly_u.w_down; _vram_upload_q4_entry(1, &w7, &f_ids, &q_ids, &s_ids)
            li_u = li_u + 1
    lmh_id := m.lmh_gpu_id
    if use_gpu == 1 and lmh_id == 0:
        lmh_u := m.lm_head
        lmh_id = gpu_upload_matrix_vram(1, &lmh_u, D, V)
    lin := lm_zero_fvec(NL * tlen * D)
    fh := lm_zero_fvec(tlen * D)
    fi := lm_zero_fvec(tlen)
    logits := cltune_forward_logits(&m, &tokens, 0, tlen, &lin, &fh, &fi, use_gpu, &f_ids, &q_ids, &s_ids, lmh_id)
    loss_sum := 0.0
    t := 0
    while t < tlen:
        tgt := tokens[t + 1]
        if tgt < 0 or tgt >= V: tgt = 0
        lb := t * V
        mx := -1000000000.0
        v := 0
        while v < V:
            if logits[lb + v] > mx: mx = logits[lb + v]
            v = v + 1
        se := 0.0
        v = 0
        while v < V:
            se = se + exp(logits[lb + v] - mx)
            v = v + 1
        pt := exp(logits[lb + tgt] - mx) / se
        if pt < 0.0000001: pt = 0.0000001
        loss_sum = loss_sum - log(pt)
        t = t + 1
    return loss_sum / to_float(tlen)

fn cltune_generate_text(&m: ClusterLM, &tok: AiTok, prompt: string, max_tokens: int, temp: float, use_gpu: int) -> string:
    ids := aitok_encode(&tok, prompt)
    if ids.len() == 0: ids.push(0)
    D := m.cfg.dim; V := m.cfg.vocab_size; NL := m.cfg.n_layers
    f_ids := vector[int](); q_ids := vector[int](); s_ids := vector[int]()
    if use_gpu == 1:
        li_u := 0
        while li_u < NL:
            ly_u := m.layers[li_u]
            w1 := ly_u.wq; _vram_upload_q4_entry(1, &w1, &f_ids, &q_ids, &s_ids)
            w2 := ly_u.wk; _vram_upload_q4_entry(1, &w2, &f_ids, &q_ids, &s_ids)
            w3 := ly_u.wv; _vram_upload_q4_entry(1, &w3, &f_ids, &q_ids, &s_ids)
            w4 := ly_u.wo; _vram_upload_q4_entry(1, &w4, &f_ids, &q_ids, &s_ids)
            w5 := ly_u.w_gate; _vram_upload_q4_entry(1, &w5, &f_ids, &q_ids, &s_ids)
            w6 := ly_u.w_up; _vram_upload_q4_entry(1, &w6, &f_ids, &q_ids, &s_ids)
            w7 := ly_u.w_down; _vram_upload_q4_entry(1, &w7, &f_ids, &q_ids, &s_ids)
            li_u = li_u + 1
    lmh_id := m.lmh_gpu_id
    if use_gpu == 1 and lmh_id == 0:
        lmh_u := m.lm_head
        lmh_id = gpu_upload_matrix_vram(1, &lmh_u, D, V)

    gen_ids := vector[int]()
    s := 0
    while s < max_tokens:
        tlen := ids.len()
        if tlen > m.cfg.max_seq: tlen = m.cfg.max_seq
        start := ids.len() - tlen
        lin := lm_zero_fvec(NL * tlen * D)
        fh := lm_zero_fvec(tlen * D)
        fi := lm_zero_fvec(tlen)
        _skip := cltune_forward_logits(&m, &ids, start, tlen, &lin, &fh, &fi, use_gpu, &f_ids, &q_ids, &s_ids, -99)
        // Project only the last token [1, D] @ [D, V] -> [1, V]
        last_h := vector[float]()
        off_l := (tlen - 1) * D
        di := 0
        while di < D:
            last_h.push(fh[off_l + di])
            di = di + 1
        last_logits := vector[float]()
        if use_gpu == 1 and lmh_id > 0:
            last_logits = gpu_gemm_with_cached_b(lmh_id, &last_h, 1, D, V)
        if last_logits.len() != V:
            last_logits = vector[float]()
            v0 := 0
            while v0 < V:
                acc := 0.0
                d0 := 0
                while d0 < D:
                    acc = acc + last_h[d0] * m.lm_head[d0 * V + v0]
                    d0 = d0 + 1
                last_logits.push(acc)
                v0 = v0 + 1
        best_v := 0
        best_l := last_logits[0]
        v := 1
        while v < V:
            if last_logits[v] > best_l:
                best_l = last_logits[v]
                best_v = v
            v = v + 1
        ids.push(best_v)
        gen_ids.push(best_v)
        s = s + 1
    return aitok_decode(&tok, &gen_ids)
