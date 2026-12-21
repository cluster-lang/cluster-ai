// [CLUSTER INFERENCE] Text Generation & Perplexity Evaluation for .caim Models
import std.fmath
import std.sysutil
import ai_tok
import ai_model
import ai_train

fn evaluate_loss(&m: AiModel, &tokens: vector[int]) -> float:
    D := m.dim
    H := m.hidden
    V := m.vocab
    R := m.adapter_rank
    tlen := m.seq_len
    if tokens.len() - 1 < tlen: tlen = tokens.len() - 1
    if tlen <= 0: return 0.0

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

    forward_sequence(&m, &tokens, 0, tlen, &logits, &cx, &cq, &ck, &cv, &catt, &cao, &ch1, &chpre, &cla, 0)
    loss_sum := 0.0
    t := 0
    while t < tlen:
        tgt := tokens[t + 1]
        if tgt < 0 or tgt >= V: tgt = 0
        max_l := -1000000000.0
        v := 0
        while v < V:
            if logits[t * V + v] > max_l: max_l = logits[t * V + v]
            v = v + 1
        se := 0.0
        probs := vector[float]()
        v = 0
        while v < V:
            ex := exp(logits[t * V + v] - max_l)
            probs.push(ex); se = se + ex
            v = v + 1
        pt := probs[tgt] / se
        if pt < 0.0000001: pt = 0.0000001
        loss_sum = loss_sum - log(pt)
        t = t + 1
    return loss_sum / to_float(tlen)

fn _sample_next_token(&logits: vector[float], offset: int, vocab: int, temp: float, &rng_state: vector[int]) -> int:
    if temp <= 0.05:
        best_v := 0
        best_l := logits[offset]
        v := 1
        while v < vocab:
            if logits[offset + v] > best_l:
                best_l = logits[offset + v]
                best_v = v
            v = v + 1
        return best_v

    max_l := logits[offset]
    v := 1
    while v < vocab:
        if logits[offset + v] > max_l: max_l = logits[offset + v]
        v = v + 1

    probs := vector[float]()
    se := 0.0
    v = 0
    while v < vocab:
        ex := exp((logits[offset + v] - max_l) / temp)
        probs.push(ex); se = se + ex
        v = v + 1

    rng_state[0] = (rng_state[0] * 1103515245 + 12345) & 2147483647
    u := (to_float(rng_state[0] % 100000) / 100000.0) * se
    cdf := 0.0
    v = 0
    while v < vocab:
        cdf = cdf + probs[v]
        if cdf >= u: return v
        v = v + 1
    return vocab - 1

fn generate_text(&m: AiModel, &tok: AiTok, prompt: string, max_tokens: int, temp: float) -> string:
    ids := aitok_encode(&tok, prompt)
    if ids.len() == 0:
        ids.push(32)
    D := m.dim
    H := m.hidden
    V := m.vocab
    R := m.adapter_rank
    rng := [sys_time_ns() & 2147483647]
    if rng[0] == 0: rng[0] = 42

    gen_ids := vector[int]()
    step_i := 0
    while step_i < max_tokens:
        start := 0
        if ids.len() > m.seq_len:
            start = ids.len() - m.seq_len
        tlen := ids.len() - start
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

        forward_sequence(&m, &ids, start, tlen, &logits, &cx, &cq, &ck, &cv, &catt, &cao, &ch1, &chpre, &cla, 0)
        nxt := _sample_next_token(&logits, (tlen - 1) * V, V, temp, &rng)
        ids.push(nxt)
        gen_ids.push(nxt)
        step_i = step_i + 1

    return aitok_decode(&tok, &gen_ids)
