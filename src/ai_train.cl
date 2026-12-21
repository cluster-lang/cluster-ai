// [CLUSTER PRE-TRAINING] From-Scratch Transformer Training Loop & Adapter Fine-Tuning
import ai_model
import cl_gpu
import std.fmath
import std.sysutil

fn _adamw_update(&w: vector[float], &g: vector[float], &m: vector[float], &v: vector[float], lr: float, wd: float, step: int):
    b1 := 0.9
    b2 := 0.999
    eps := 0.00000001
    // Bias correction
    b1_t := 1.0 - pow(b1, to_float(step))
    b2_t := 1.0 - pow(b2, to_float(step))
    if b1_t < 0.0001: b1_t = 0.0001
    if b2_t < 0.0001: b2_t = 0.0001
    i := 0
    n := w.len()
    while i < n:
        gi := g[i]
        // Clip individual grad to [-5, 5]
        if gi > 5.0: gi = 5.0
        elif gi < -5.0: gi = -5.0
        mi := b1 * m[i] + (1.0 - b1) * gi
        vi := b2 * v[i] + (1.0 - b2) * gi * gi
        m[i] = mi
        v[i] = vi
        m_hat := mi / b1_t
        v_hat := vi / b2_t
        w[i] = w[i] * (1.0 - lr * wd) - lr * (m_hat / (sqrt(v_hat) + eps))
        g[i] = 0.0
        i = i + 1

fn forward_sequence(&m: AiModel, &tokens: vector[int], start_pos: int, tlen: int, &logits_out: vector[float], &cache_x: vector[float], &cache_q: vector[float], &cache_k: vector[float], &cache_v: vector[float], &cache_att: vector[float], &cache_ao: vector[float], &cache_h1: vector[float], &cache_h_pre: vector[float], &cache_la: vector[float], use_gpu: int):
    D := m.dim
    H := m.hidden
    V := m.vocab
    R := m.adapter_rank
    inv_sqrt_d := 1.0 / sqrt(to_float(D))

    // 1. Embeddings: x[t, d] = wte[tok] + wpe[t]
    t := 0
    while t < tlen:
        tok := tokens[start_pos + t]
        if tok < 0 or tok >= V: tok = 0
        pos_idx := t % m.seq_len
        d := 0
        while d < D:
            cache_x[t * D + d] = m.wte[tok * D + d] + m.wpe[pos_idx * D + d]
            d = d + 1
        t = t + 1

    // 2. Q, K, V projections
    if use_gpu == 1:
        wq_v := m.wq; wk_v := m.wk; wv_v := m.wv
        gq := gpu_gemm_flat(1, &cache_x, &wq_v, tlen, D, D)
        gk := gpu_gemm_flat(1, &cache_x, &wk_v, tlen, D, D)
        gv := gpu_gemm_flat(1, &cache_x, &wv_v, tlen, D, D)
        gi := 0
        while gi < tlen * D:
            cache_q[gi] = gq[gi]
            cache_k[gi] = gk[gi]
            cache_v[gi] = gv[gi]
            gi = gi + 1
    else:
        t = 0
        while t < tlen:
            d_out := 0
            while d_out < D:
                sq := 0.0; sk := 0.0; sv := 0.0
                d_in := 0
                while d_in < D:
                    xv := cache_x[t * D + d_in]
                    sq = sq + xv * m.wq[d_in * D + d_out]
                    sk = sk + xv * m.wk[d_in * D + d_out]
                    sv = sv + xv * m.wv[d_in * D + d_out]
                    d_in = d_in + 1
                cache_q[t * D + d_out] = sq
                cache_k[t * D + d_out] = sk
                cache_v[t * D + d_out] = sv
                d_out = d_out + 1
            t = t + 1

    // 3. Causal Self-Attention
    t = 0
    while t < tlen:
        // Scores[0..t]
        max_sc := -1000000000.0
        s := 0
        while s <= t:
            dot := 0.0
            d := 0
            while d < D:
                dot = dot + cache_q[t * D + d] * cache_k[s * D + d]
                d = d + 1
            sc := dot * inv_sqrt_d
            cache_att[t * tlen + s] = sc
            if sc > max_sc: max_sc = sc
            s = s + 1
        // Softmax
        sum_exp := 0.0
        s = 0
        while s <= t:
            ex := exp(cache_att[t * tlen + s] - max_sc)
            cache_att[t * tlen + s] = ex
            sum_exp = sum_exp + ex
            s = s + 1
        s = 0
        while s <= t:
            cache_att[t * tlen + s] = cache_att[t * tlen + s] / sum_exp
            s = s + 1
        // Weighted sum of V -> ao_pre -> Wo + residual x -> cache_ao
        av := vector[float]()
        d := 0
        while d < D:
            acc := 0.0
            s = 0
            while s <= t:
                acc = acc + cache_att[t * tlen + s] * cache_v[s * D + d]
                s = s + 1
            av.push(acc)
            d = d + 1
        d_out := 0
        while d_out < D:
            acc2 := 0.0
            d_in := 0
            while d_in < D:
                acc2 = acc2 + av[d_in] * m.wo[d_in * D + d_out]
                d_in = d_in + 1
            cache_ao[t * D + d_out] = cache_x[t * D + d_out] + acc2
            d_out = d_out + 1
        t = t + 1

    // 4. MLP (ReLU) + Residual -> cache_h1
    t = 0
    while t < tlen:
        h_act := vector[float]()
        hi := 0
        while hi < H:
            acc := 0.0
            d := 0
            while d < D:
                acc = acc + cache_ao[t * D + d] * m.w1[d * H + hi]
                d = d + 1
            cache_h_pre[t * H + hi] = acc
            if acc > 0.0: h_act.push(acc)
            else: h_act.push(0.0)
            hi = hi + 1
        d := 0
        while d < D:
            acc2 := 0.0
            hi = 0
            while hi < H:
                acc2 = acc2 + h_act[hi] * m.w2[hi * D + d]
                hi = hi + 1
            cache_h1[t * D + d] = cache_ao[t * D + d] + acc2
            d = d + 1
        t = t + 1

    // 5. LM Head (+ optional LoRA) -> logits_out[t * V + v]
    if use_gpu == 1:
        wh_v := m.whead
        glg := gpu_gemm_flat(1, &cache_h1, &wh_v, tlen, D, V)
        gi2 := 0
        while gi2 < tlen * V:
            logits_out[gi2] = glg[gi2]
            gi2 = gi2 + 1
    t = 0
    while t < tlen:
        if R > 0:
            r := 0
            while r < R:
                ra := 0.0
                d := 0
                while d < D:
                    ra = ra + cache_h1[t * D + d] * m.lora_a[d * R + r]
                    d = d + 1
                cache_la[t * R + r] = ra
                r = r + 1
        v := 0
        while v < V:
            lg := 0.0
            if use_gpu == 1:
                lg = logits_out[t * V + v]
            else:
                d := 0
                while d < D:
                    lg = lg + cache_h1[t * D + d] * m.whead[d * V + v]
                    d = d + 1
            if R > 0:
                r := 0
                while r < R:
                    lg = lg + cache_la[t * R + r] * m.lora_b[r * V + v]
                    r = r + 1
            logits_out[t * V + v] = lg
            v = v + 1
        t = t + 1

fn train_or_finetune(&m: AiModel, &tokens: vector[int], steps: int, lr: float, lora_only: int, log_every: int, use_gpu: int):
    D := m.dim
    H := m.hidden
    V := m.vocab
    R := m.adapter_rank
    S := m.seq_len
    if tokens.len() < 3:
        println("Error: corpus too small for training")
        return

    // Allocate grads & AdamW moments
    gwte := _aim_zero_vec(m.wte.len()); mwte := _aim_zero_vec(m.wte.len()); vwte := _aim_zero_vec(m.wte.len())
    gwpe := _aim_zero_vec(m.wpe.len()); mwpe := _aim_zero_vec(m.wpe.len()); vwpe := _aim_zero_vec(m.wpe.len())
    gw1 := _aim_zero_vec(m.w1.len()); mw1 := _aim_zero_vec(m.w1.len()); vw1 := _aim_zero_vec(m.w1.len())
    gw2 := _aim_zero_vec(m.w2.len()); mw2 := _aim_zero_vec(m.w2.len()); vw2 := _aim_zero_vec(m.w2.len())
    gwhead := _aim_zero_vec(m.whead.len()); mwhead := _aim_zero_vec(m.whead.len()); vwhead := _aim_zero_vec(m.whead.len())
    gla := _aim_zero_vec(m.lora_a.len()); mla := _aim_zero_vec(m.lora_a.len()); vla := _aim_zero_vec(m.lora_a.len())
    glb := _aim_zero_vec(m.lora_b.len()); mlb := _aim_zero_vec(m.lora_b.len()); vlb := _aim_zero_vec(m.lora_b.len())

    // Reusable activation caches
    tlen := S
    if tokens.len() - 1 < tlen: tlen = tokens.len() - 1
    logits := _aim_zero_vec(tlen * V)
    cx := _aim_zero_vec(tlen * D)
    cq := _aim_zero_vec(tlen * D)
    ck := _aim_zero_vec(tlen * D)
    cv := _aim_zero_vec(tlen * D)
    catt := _aim_zero_vec(tlen * tlen)
    cao := _aim_zero_vec(tlen * D)
    ch1 := _aim_zero_vec(tlen * D)
    chpre := _aim_zero_vec(tlen * H)
    cla := _aim_zero_vec(tlen * (R + 1))

    cursor := 0
    st := 1
    while st <= steps:
        if cursor + tlen + 1 >= tokens.len():
            cursor = 0
        forward_sequence(&m, &tokens, cursor, tlen, &logits, &cx, &cq, &ck, &cv, &catt, &cao, &ch1, &chpre, &cla, use_gpu)

        // Cross-entropy loss + dLogits
        loss_sum := 0.0
        inv_t := 1.0 / to_float(tlen)
        d_h1 := _aim_zero_vec(tlen * D)
        t := 0
        while t < tlen:
            tgt := tokens[cursor + t + 1]
            if tgt < 0 or tgt >= V: tgt = 0
            max_l := -1000000000.0
            v := 0
            while v < V:
                lv := logits[t * V + v]
                if lv > max_l: max_l = lv
                v = v + 1
            se := 0.0
            probs := vector[float]()
            v = 0
            while v < V:
                ex := exp(logits[t * V + v] - max_l)
                probs.push(ex)
                se = se + ex
                v = v + 1
            p_tgt := probs[tgt] / se
            if p_tgt < 0.0000001: p_tgt = 0.0000001
            loss_sum = loss_sum - log(p_tgt)

            v = 0
            while v < V:
                dl := (probs[v] / se)
                if v == tgt: dl = dl - 1.0
                dl = dl * inv_t
                if R > 0:
                    r := 0
                    while r < R:
                        glb[r * V + v] = glb[r * V + v] + cla[t * R + r] * dl
                        r = r + 1
                if lora_only == 0:
                    d := 0
                    while d < D:
                        gwhead[d * V + v] = gwhead[d * V + v] + ch1[t * D + d] * dl
                        d_h1[t * D + d] = d_h1[t * D + d] + dl * m.whead[d * V + v]
                        d = d + 1
                v = v + 1

            if R > 0:
                // Backprop through LoRA A
                r := 0
                while r < R:
                    d_ra := 0.0
                    v = 0
                    while v < V:
                        dl2 := (probs[v] / se)
                        if v == tgt: dl2 = dl2 - 1.0
                        dl2 = dl2 * inv_t
                        d_ra = d_ra + dl2 * m.lora_b[r * V + v]
                        v = v + 1
                    d := 0
                    while d < D:
                        gla[d * R + r] = gla[d * R + r] + ch1[t * D + d] * d_ra
                        d = d + 1
                    r = r + 1
            t = t + 1

        if lora_only == 0:
            // Backprop MLP + Embedding residual
            t = 0
            while t < tlen:
                d_ao := vector[float]()
                d := 0
                while d < D:
                    d_ao.push(d_h1[t * D + d])
                    d = d + 1
                hi := 0
                while hi < H:
                    act := chpre[t * H + hi]
                    if act > 0.0:
                        d_act := 0.0
                        d = 0
                        while d < D:
                            gw2[hi * D + d] = gw2[hi * D + d] + act * d_h1[t * D + d]
                            d_act = d_act + d_h1[t * D + d] * m.w2[hi * D + d]
                            d = d + 1
                        d = 0
                        while d < D:
                            gw1[d * H + hi] = gw1[d * H + hi] + cao[t * D + d] * d_act
                            d_ao[d] = d_ao[d] + d_act * m.w1[d * H + hi]
                            d = d + 1
                    hi = hi + 1
                tok := tokens[cursor + t]
                if tok < 0 or tok >= V: tok = 0
                pos_idx := t % S
                d = 0
                while d < D:
                    gwte[tok * D + d] = gwte[tok * D + d] + d_ao[d]
                    gwpe[pos_idx * D + d] = gwpe[pos_idx * D + d] + d_ao[d]
                    d = d + 1
                t = t + 1

        m.step = m.step + 1
        cur_lr := lr * 0.5 * (1.0 + cos(3.14159265 * to_float(st) / to_float(steps)))
        if cur_lr < lr * 0.1: cur_lr = lr * 0.1

        if lora_only == 0:
            _adamw_update(&m.wte, &gwte, &mwte, &vwte, cur_lr, 0.01, m.step)
            _adamw_update(&m.wpe, &gwpe, &mwpe, &vwpe, cur_lr, 0.01, m.step)
            _adamw_update(&m.w1, &gw1, &mw1, &vw1, cur_lr, 0.01, m.step)
            _adamw_update(&m.w2, &gw2, &mw2, &vw2, cur_lr, 0.01, m.step)
            _adamw_update(&m.whead, &gwhead, &mwhead, &vwhead, cur_lr, 0.01, m.step)
        if R > 0:
            _adamw_update(&m.lora_a, &gla, &mla, &vla, cur_lr, 0.0, m.step)
            _adamw_update(&m.lora_b, &glb, &mlb, &vlb, cur_lr, 0.0, m.step)

        avg_loss := loss_sum * inv_t
        if st == 1 or st == steps or (log_every > 0 and st % log_every == 0):
            ppl := exp(avg_loss)
            l_x100 := to_int(avg_loss * 100.0)
            p_x100 := to_int(ppl * 100.0)
            println("  step " + str(st) + "/" + str(steps) + " | loss=" + str(l_x100 / 100) + "." + str(l_x100 % 100) + " | ppl=" + str(p_x100 / 100) + "." + str(p_x100 % 100))
        cursor = cursor + tlen
        st = st + 1
