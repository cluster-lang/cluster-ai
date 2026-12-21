import std.binpack
import std.fmath

model LlamaConfig:
    vocab_size: int
    dim: int
    hidden_dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    kv_dim: int
    max_seq: int
    rms_eps: float
    rope_theta: float
    lora_rank: int
    lora_alpha: float
    use_qlora: int

model Q4Matrix:
    rows: int
    cols: int
    quantized: int
    f32: vector[float]
    q4_bytes: vector[int]
    q4_scales: vector[float]

model LoraAdapter:
    in_dim: int
    out_dim: int
    rank: int
    alpha: float
    a: vector[float]
    b: vector[float]

model LlamaLayer:
    rms_att: vector[float]
    rms_ffn: vector[float]
    wq: Q4Matrix
    wk: Q4Matrix
    wv: Q4Matrix
    wo: Q4Matrix
    w_gate: Q4Matrix
    w_up: Q4Matrix
    w_down: Q4Matrix
    // All-7-projection LoRA adapters
    lq: LoraAdapter
    lk: LoraAdapter
    lv: LoraAdapter
    lo: LoraAdapter
    lgate: LoraAdapter
    lup: LoraAdapter
    ldown: LoraAdapter

model LlamaModel:
    cfg: LlamaConfig
    tok_emb: vector[float]
    norm_out: vector[float]
    lm_head: vector[float]
    layers: vector[LlamaLayer]
    step: int

fn lm_zero_fvec(n: int) -> vector[float]:
    v := vector[float]()
    i := 0
    while i < n:
        v.push(0.0); i = i + 1
    return v

fn lm_init_fvec(n: int, scale: float, seed_in: int) -> vector[float]:
    v := vector[float]()
    s := seed_in
    if s == 0: s = 1337
    i := 0
    while i < n:
        s = (s * 1103515245 + 12345) & 2147483647
        r := (to_float(s % 20001) / 10000.0) - 1.0
        v.push(r * scale)
        i = i + 1
    return v

fn lm_ones_fvec(n: int) -> vector[float]:
    v := vector[float]()
    i := 0
    while i < n:
        v.push(1.0); i = i + 1
    return v

fn q4_from_f32(rows: int, cols: int, &src: vector[float], quantize: int) -> Q4Matrix:
    if quantize == 0:
        return Q4Matrix(rows, cols, 0, src, vector[int](), vector[float]())
    n := src.len()
    qbytes := vector[int]()
    qscales := vector[float]()
    i := 0
    while i < n:
        // 32-element block
        bend := i + 32
        if bend > n: bend = n
        amax := 0.0
        j := i
        while j < bend:
            av := src[j]
            if av < 0.0: av = -av
            if av > amax: amax = av
            j = j + 1
        sc := amax / 7.0
        if sc < 0.0000001: sc = 0.0000001
        qscales.push(sc)
        inv_sc := 1.0 / sc
        j = i
        while j < i + 32:
            q0 := 0
            q1 := 0
            if j < bend:
                v0 := src[j] * inv_sc
                if v0 >= 0.0: q0 = to_int(v0 + 0.5)
                else: q0 = to_int(v0 - 0.5)
                if q0 > 7: q0 = 7
                if q0 < -8: q0 = -8
            if j + 1 < bend:
                v1 := src[j + 1] * inv_sc
                if v1 >= 0.0: q1 = to_int(v1 + 0.5)
                else: q1 = to_int(v1 - 0.5)
                if q1 > 7: q1 = 7
                if q1 < -8: q1 = -8
            packed := ((q0 + 8) & 15) | (((q1 + 8) & 15) << 4)
            qbytes.push(packed)
            j = j + 2
        i = i + 32
    return Q4Matrix(rows, cols, 1, vector[float](), qbytes, qscales)

fn q4_to_f32(&m: Q4Matrix) -> vector[float]:
    if m.quantized == 0:
        return m.f32
    n := m.rows * m.cols
    out := vector[float]()
    blk := 0
    i := 0
    while i < n:
        sc := m.q4_scales[blk]
        bbase := blk * 16
        k := 0
        while k < 32 and i < n:
            pb := m.q4_bytes[bbase + (k / 2)]
            nib := 0
            if (k & 1) == 0: nib = pb & 15
            else: nib = (pb >> 4) & 15
            out.push(to_float(nib - 8) * sc)
            k = k + 1
            i = i + 1
        blk = blk + 1
    return out

fn lora_new(in_d: int, out_d: int, rank: int, alpha: float, seed: int) -> LoraAdapter:
    if rank <= 0:
        return LoraAdapter(in_d, out_d, 0, alpha, vector[float](), vector[float]())
    return LoraAdapter(in_d, out_d, rank, alpha, lm_init_fvec(in_d * rank, 0.04, seed), lm_zero_fvec(rank * out_d))

fn llama_new(cfg: LlamaConfig) -> LlamaModel:
    D := cfg.dim
    H := cfg.hidden_dim
    KD := cfg.kv_dim
    V := cfg.vocab_size
    R := cfg.lora_rank
    AL := cfg.lora_alpha
    Q := cfg.use_qlora
    s_p := 1.0 / sqrt(to_float(D))
    s_h := 1.0 / sqrt(to_float(H))

    layers := vector[LlamaLayer]()
    li := 0
    while li < cfg.n_layers:
        base_sd := (li + 1) * 1000
        t_q := lm_init_fvec(D * D, s_p, base_sd + 1); wq := q4_from_f32(D, D, &t_q, Q)
        t_k := lm_init_fvec(D * KD, s_p, base_sd + 2); wk := q4_from_f32(D, KD, &t_k, Q)
        t_v := lm_init_fvec(D * KD, s_p, base_sd + 3); wv := q4_from_f32(D, KD, &t_v, Q)
        t_o := lm_init_fvec(D * D, s_p, base_sd + 4); wo := q4_from_f32(D, D, &t_o, Q)
        t_g := lm_init_fvec(D * H, s_p, base_sd + 5); wg := q4_from_f32(D, H, &t_g, Q)
        t_u := lm_init_fvec(D * H, s_p, base_sd + 6); wu := q4_from_f32(D, H, &t_u, Q)
        t_d := lm_init_fvec(H * D, s_h, base_sd + 7); wd := q4_from_f32(H, D, &t_d, Q)

        layers.push(LlamaLayer(
            lm_ones_fvec(D), lm_ones_fvec(D),
            wq, wk, wv, wo, wg, wu, wd,
            lora_new(D, D, R, AL, base_sd + 11),
            lora_new(D, KD, R, AL, base_sd + 12),
            lora_new(D, KD, R, AL, base_sd + 13),
            lora_new(D, D, R, AL, base_sd + 14),
            lora_new(D, H, R, AL, base_sd + 15),
            lora_new(D, H, R, AL, base_sd + 16),
            lora_new(H, D, R, AL, base_sd + 17)
        ))
        li = li + 1

    return LlamaModel(cfg, lm_init_fvec(V * D, 0.05, 77), lm_ones_fvec(D), lm_init_fvec(D * V, s_p, 88), layers, 0)

fn llama_q4_matmul_add_lora(&x: vector[float], tlen: int, &w: Q4Matrix, &la: LoraAdapter, &out: vector[float]):
    // Computes out[t, c] = sum_k x[t, k] * W[k, c] + (alpha/r) * (x @ A) @ B
    in_d := w.rows
    out_d := w.cols
    wf := vector[float]()
    if w.quantized != 0:
        wf = q4_to_f32(&w)
    t := 0
    while t < tlen:
        xb := t * in_d
        ob := t * out_d
        c := 0
        while c < out_d:
            acc := 0.0
            k := 0
            if w.quantized == 0:
                while k < in_d:
                    acc = acc + x[xb + k] * w.f32[k * out_d + c]
                    k = k + 1
            else:
                while k < in_d:
                    acc = acc + x[xb + k] * wf[k * out_d + c]
                    k = k + 1
            out[ob + c] = acc
            c = c + 1
        if la.rank > 0:
            sc := la.alpha / to_float(la.rank)
            xa := vector[float]()
            r := 0
            while r < la.rank:
                acc_a := 0.0
                k2 := 0
                while k2 < in_d:
                    acc_a = acc_a + x[xb + k2] * la.a[k2 * la.rank + r]
                    k2 = k2 + 1
                xa.push(acc_a * sc)
                r = r + 1
            c = 0
            while c < out_d:
                acc_b := 0.0
                r = 0
                while r < la.rank:
                    acc_b = acc_b + xa[r] * la.b[r * out_d + c]
                    r = r + 1
                out[ob + c] = out[ob + c] + acc_b
                c = c + 1
        t = t + 1
