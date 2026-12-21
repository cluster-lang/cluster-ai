import llama_model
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

fn _lora_bwd_flat(&x: vector[float], &d_out: vector[float], tlen: int, &la: LoraAdapter, &ga: vector[float], &gb: vector[float], ga_off: int, gb_off: int, &d_x: vector[float]):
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

fn _mat_bwd_dx(&d_out: vector[float], tlen: int, &w: Q4Matrix, &d_x: vector[float]):
    in_d := w.rows
    out_d := w.cols
    wf := q4_to_f32(&w)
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

fn _adamw_lora(&la: LoraAdapter, &ga: vector[float], &ma: vector[float], &va: vector[float], off_a: int, &gb: vector[float], &mb: vector[float], &vb: vector[float], off_b: int, lr: float, step: int):
    wa := la.a
    wb := la.b
    _adamw_slice(&wa, &ga, &ma, &va, off_a, lr, step)
    _adamw_slice(&wb, &gb, &mb, &vb, off_b, lr, step)
    la.a = wa
    la.b = wb

fn llama_forward_logits(&m: LlamaModel, &tokens: vector[int], start_pos: int, tlen: int, &layer_in_flat: vector[float], &final_h: vector[float], &final_inv: vector[float]) -> vector[float]:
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
        wq := ly.wq; lq := ly.lq; llama_q4_matmul_add_lora(&x_norm, tlen, &wq, &lq, &q)
        wk := ly.wk; lk := ly.lk; llama_q4_matmul_add_lora(&x_norm, tlen, &wk, &lk, &k)
        wv := ly.wv; lv := ly.lv; llama_q4_matmul_add_lora(&x_norm, tlen, &wv, &lv, &v)

        _rope_apply(&q, tlen, NH, HD, m.cfg.rope_theta, 1.0)
        _rope_apply(&k, tlen, NKVH, HD, m.cfg.rope_theta, 1.0)

        att_out := lm_zero_fvec(tlen * D)
        h := 0
        while h < NH:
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
        llama_q4_matmul_add_lora(&att_out, tlen, &wo, &lo, &o_proj)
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
        llama_q4_matmul_add_lora(&x_ffn_n, tlen, &wg, &lg, &gate)
        llama_q4_matmul_add_lora(&x_ffn_n, tlen, &wu, &lu, &up)

        sw := lm_zero_fvec(tlen * H)
        i = 0
        while i < tlen * H:
            g := gate[i]
            sig := 1.0 / (1.0 + exp(-g))
            sw[i] = (g * sig) * up[i]
            i = i + 1

        down := lm_zero_fvec(tlen * D)
        wd := ly.w_down; ld := ly.ldown
        llama_q4_matmul_add_lora(&sw, tlen, &wd, &ld, &down)
        x_next := lm_zero_fvec(tlen * D)
        i = 0
        while i < tlen * D:
            x_next[i] = x_mid[i] + down[i]
            i = i + 1
        x = x_next
        li = li + 1

    no := m.norm_out
    _rmsnorm_fwd(&x, tlen, D, &no, m.cfg.rms_eps, &final_h, &final_inv)
    logits := lm_zero_fvec(tlen * V)
    lmh := m.lm_head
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

fn llama_qlora_finetune(&m: LlamaModel, &tokens: vector[int], &loss_mask: vector[int], steps: int, lr: float, log_every: int):
    D := m.cfg.dim
    H := m.cfg.hidden_dim
    KD := m.cfg.kv_dim
    V := m.cfg.vocab_size
    R := m.cfg.lora_rank
    NL := m.cfg.n_layers
    tlen := m.cfg.max_seq
    if tokens.len() - 1 < tlen: tlen = tokens.len() - 1
    if tlen < 2 or R <= 0:
        println("Error: invalid sequence length or lora_rank=0")
        return

    // Flat LoRA grad & AdamW buffers per layer
    per_layer_a := (D * 4 + H * 3) * R
    per_layer_b := R * (D * 2 + KD * 2 + H * 2 + D)
    ga := lm_zero_fvec(NL * per_layer_a); ma := lm_zero_fvec(NL * per_layer_a); va := lm_zero_fvec(NL * per_layer_a)
    gb := lm_zero_fvec(NL * per_layer_b); mb := lm_zero_fvec(NL * per_layer_b); vb := lm_zero_fvec(NL * per_layer_b)

    layer_in_flat := lm_zero_fvec(NL * tlen * D)
    cursor := 0
    st := 1
    while st <= steps:
        if cursor + tlen + 1 >= tokens.len():
            cursor = 0
        final_h := lm_zero_fvec(tlen * D)
        final_inv := lm_zero_fvec(tlen)
        logits := llama_forward_logits(&m, &tokens, cursor, tlen, &layer_in_flat, &final_h, &final_inv)

        loss_sum := 0.0
        active_toks := 0
        t := 0
        while t < tlen:
            if loss_mask[cursor + t + 1] == 1:
                active_toks = active_toks + 1
            t = t + 1
        if active_toks < 1: active_toks = 1
        inv_act := 1.0 / to_float(active_toks)

        d_fh := lm_zero_fvec(tlen * D)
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
            llama_q4_matmul_add_lora(&x_norm, tlen, &wo_b, &lo_b, &o_proj)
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
            llama_q4_matmul_add_lora(&x_ffn_n, tlen, &wg_b, &lg_b, &gate)
            llama_q4_matmul_add_lora(&x_ffn_n, tlen, &wu_b, &lu_b, &up)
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
            _lora_bwd_flat(&sw, &d_x, tlen, &ld_b, &ga, &gb, oa_d, ob_d, &d_sw)
            _mat_bwd_dx(&d_x, tlen, &wd_b, &d_sw)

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
            _lora_bwd_flat(&x_ffn_n, &d_gate, tlen, &lg_b, &ga, &gb, oa_g, ob_g, &d_ffn_n)
            _lora_bwd_flat(&x_ffn_n, &d_up, tlen, &lu_b, &ga, &gb, oa_u, ob_u, &d_ffn_n)
            _mat_bwd_dx(&d_gate, tlen, &wg_b, &d_ffn_n)
            _mat_bwd_dx(&d_up, tlen, &wu_b, &d_ffn_n)

            d_mid := lm_zero_fvec(tlen * D)
            i = 0
            while i < tlen * D:
                d_mid[i] = d_x[i]
                i = i + 1
            _rmsnorm_bwd(&x_mid, &d_ffn_n, tlen, D, &rf_b, &inv_f, &d_mid)

            d_att := lm_zero_fvec(tlen * D)
            _lora_bwd_flat(&x_norm, &d_mid, tlen, &lo_b, &ga, &gb, oa_o, ob_o, &d_att)
            d_xn := lm_zero_fvec(tlen * D)
            lq_b := ly.lq; lk_b := ly.lk; lv_b := ly.lv
            _lora_bwd_flat(&x_norm, &d_mid, tlen, &lq_b, &ga, &gb, oa_q, ob_q, &d_xn)
            d_k := lm_zero_fvec(tlen * KD)
            t = 0
            while t < tlen:
                kd_i := 0
                while kd_i < KD:
                    d_k[t * KD + kd_i] = d_mid[t * D + (kd_i % D)]
                    kd_i = kd_i + 1
                t = t + 1
            _lora_bwd_flat(&x_norm, &d_k, tlen, &lk_b, &ga, &gb, oa_k, ob_k, &d_xn)
            _lora_bwd_flat(&x_norm, &d_k, tlen, &lv_b, &ga, &gb, oa_v, ob_v, &d_xn)

            d_prev := lm_zero_fvec(tlen * D)
            i = 0
            while i < tlen * D:
                d_prev[i] = d_mid[i]
                i = i + 1
            _rmsnorm_bwd(&x_in, &d_xn, tlen, D, &ra_b, &inv_r, &d_prev)
            d_x = d_prev
            li = li - 1

        m.step = m.step + 1
        cur_lr := lr * 0.5 * (1.0 + cos(3.14159265 * to_float(st) / to_float(steps)))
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
            lq := ly_u.lq; _adamw_lora(&lq, &ga, &ma, &va, oa2_q, &gb, &mb, &vb, ob2_q, cur_lr, m.step); ly_u.lq = lq
            lk := ly_u.lk; _adamw_lora(&lk, &ga, &ma, &va, oa2_k, &gb, &mb, &vb, ob2_k, cur_lr, m.step); ly_u.lk = lk
            lv := ly_u.lv; _adamw_lora(&lv, &ga, &ma, &va, oa2_v, &gb, &mb, &vb, ob2_v, cur_lr, m.step); ly_u.lv = lv
            lo := ly_u.lo; _adamw_lora(&lo, &ga, &ma, &va, oa2_o, &gb, &mb, &vb, ob2_o, cur_lr, m.step); ly_u.lo = lo
            lg := ly_u.lgate; _adamw_lora(&lg, &ga, &ma, &va, oa2_g, &gb, &mb, &vb, ob2_g, cur_lr, m.step); ly_u.lgate = lg
            lu := ly_u.lup; _adamw_lora(&lu, &ga, &ma, &va, oa2_u, &gb, &mb, &vb, ob2_u, cur_lr, m.step); ly_u.lup = lu
            ld := ly_u.ldown; _adamw_lora(&ld, &ga, &ma, &va, oa2_d, &gb, &mb, &vb, ob2_d, cur_lr, m.step); ly_u.ldown = ld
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
