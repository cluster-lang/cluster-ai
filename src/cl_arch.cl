// [CLUSTER ARCHITECTURE & 4-BIT] RoPE/GQA/SwiGLU Layers, ClusterQ4 Block Quantization & ClusterAdapter
import cl_gpu
import std.binpack
import std.fmath

model ClusterConfig:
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
    adapter_rank: int
    adapter_alpha: float
    use_q4: int

model ClusterQ4:
    rows: int
    cols: int
    quantized: int
    f32: vector[float]
    q4_bytes: vector[int]
    q4_scales: vector[float]
    gpu_q_id: int
    gpu_s_id: int

model ClusterAdapter:
    in_dim: int
    out_dim: int
    rank: int
    alpha: float
    a: vector[float]
    b: vector[float]

model ClusterLayer:
    rms_att: vector[float]
    rms_ffn: vector[float]
    wq: ClusterQ4
    wk: ClusterQ4
    wv: ClusterQ4
    wo: ClusterQ4
    w_gate: ClusterQ4
    w_up: ClusterQ4
    w_down: ClusterQ4
    // Optional Qwen2.5 QKV biases
    bq: vector[float]
    bk: vector[float]
    bv: vector[float]
    // All-7-projection ClusterAdapter adapters
    lq: ClusterAdapter
    lk: ClusterAdapter
    lv: ClusterAdapter
    lo: ClusterAdapter
    lgate: ClusterAdapter
    lup: ClusterAdapter
    ldown: ClusterAdapter

model ClusterLM:
    cfg: ClusterConfig
    tok_emb: vector[float]
    norm_out: vector[float]
    lm_head: vector[float]
    layers: vector[ClusterLayer]
    step: int
    lmh_gpu_id: int
    lmh_t_gpu_id: int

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

fn cq4_from_f32(rows: int, cols: int, &src: vector[float], quantize: int) -> ClusterQ4:
    if quantize == 0:
        return ClusterQ4(rows, cols, 0, src, vector[int](), vector[float](), 0, 0)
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
    return ClusterQ4(rows, cols, 1, vector[float](), qbytes, qscales, 0, 0)

fn cq4_to_f32(&m: ClusterQ4) -> vector[float]:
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

fn cl_adapter_new(in_d: int, out_d: int, rank: int, alpha: float, seed: int) -> ClusterAdapter:
    if rank <= 0:
        return ClusterAdapter(in_d, out_d, 0, alpha, vector[float](), vector[float]())
    return ClusterAdapter(in_d, out_d, rank, alpha, lm_init_fvec(in_d * rank, 0.04, seed), lm_zero_fvec(rank * out_d))

fn clm_new(cfg: ClusterConfig) -> ClusterLM:
    D := cfg.dim
    H := cfg.hidden_dim
    KD := cfg.kv_dim
    V := cfg.vocab_size
    R := cfg.adapter_rank
    AL := cfg.adapter_alpha
    Q := cfg.use_q4
    s_p := 1.0 / sqrt(to_float(D))
    s_h := 1.0 / sqrt(to_float(H))

    layers := vector[ClusterLayer]()
    li := 0
    while li < cfg.n_layers:
        base_sd := (li + 1) * 1000
        t_q := lm_init_fvec(D * D, s_p, base_sd + 1); wq := cq4_from_f32(D, D, &t_q, Q)
        t_k := lm_init_fvec(D * KD, s_p, base_sd + 2); wk := cq4_from_f32(D, KD, &t_k, Q)
        t_v := lm_init_fvec(D * KD, s_p, base_sd + 3); wv := cq4_from_f32(D, KD, &t_v, Q)
        t_o := lm_init_fvec(D * D, s_p, base_sd + 4); wo := cq4_from_f32(D, D, &t_o, Q)
        t_g := lm_init_fvec(D * H, s_p, base_sd + 5); wg := cq4_from_f32(D, H, &t_g, Q)
        t_u := lm_init_fvec(D * H, s_p, base_sd + 6); wu := cq4_from_f32(D, H, &t_u, Q)
        t_d := lm_init_fvec(H * D, s_h, base_sd + 7); wd := cq4_from_f32(H, D, &t_d, Q)

        layers.push(ClusterLayer(
            lm_ones_fvec(D), lm_ones_fvec(D),
            wq, wk, wv, wo, wg, wu, wd,
            vector[float](), vector[float](), vector[float](),
            cl_adapter_new(D, D, R, AL, base_sd + 11),
            cl_adapter_new(D, KD, R, AL, base_sd + 12),
            cl_adapter_new(D, KD, R, AL, base_sd + 13),
            cl_adapter_new(D, D, R, AL, base_sd + 14),
            cl_adapter_new(D, H, R, AL, base_sd + 15),
            cl_adapter_new(D, H, R, AL, base_sd + 16),
            cl_adapter_new(H, D, R, AL, base_sd + 17)
        ))
        li = li + 1

    return ClusterLM(cfg, lm_init_fvec(V * D, 0.05, 77), lm_ones_fvec(D), lm_init_fvec(D * V, s_p, 88), layers, 0, 0, 0)

fn _empty_cq4() -> ClusterQ4:
    return ClusterQ4(0, 0, 0, vector[float](), vector[int](), vector[float](), 0, 0)

fn clm_new_empty(cfg: ClusterConfig) -> ClusterLM:
    D := cfg.dim
    H := cfg.hidden_dim
    KD := cfg.kv_dim
    R := cfg.adapter_rank
    AL := cfg.adapter_alpha
    layers := vector[ClusterLayer]()
    li := 0
    while li < cfg.n_layers:
        base_sd := (li + 1) * 1000
        layers.push(ClusterLayer(
            lm_ones_fvec(D), lm_ones_fvec(D),
            _empty_cq4(), _empty_cq4(), _empty_cq4(), _empty_cq4(), _empty_cq4(), _empty_cq4(), _empty_cq4(),
            vector[float](), vector[float](), vector[float](),
            cl_adapter_new(D, D, R, AL, base_sd + 11),
            cl_adapter_new(D, KD, R, AL, base_sd + 12),
            cl_adapter_new(D, KD, R, AL, base_sd + 13),
            cl_adapter_new(D, D, R, AL, base_sd + 14),
            cl_adapter_new(D, H, R, AL, base_sd + 15),
            cl_adapter_new(D, H, R, AL, base_sd + 16),
            cl_adapter_new(H, D, R, AL, base_sd + 17)
        ))
        li = li + 1
    return ClusterLM(cfg, vector[float](), lm_ones_fvec(D), vector[float](), layers, 0, 0, 0)

fn clm_q4_matmul_add_adapter_vram(&x: vector[float], tlen: int, &w: ClusterQ4, &la: ClusterAdapter, &out: vector[float], use_gpu: int, w_buf_id: int, q_buf_id: int, s_buf_id: int):
    // Computes out[t, c] = sum_k x[t, k] * W[k, c] + (alpha/r) * (x @ A) @ B
    in_d := w.rows
    out_d := w.cols
    wf := vector[float]()
    did_gpu := 0
    if use_gpu == 1 and w.quantized != 0 and q_buf_id > 0 and s_buf_id > 0:
        base_q4 := gpu_gemm_with_cached_q4(q_buf_id, s_buf_id, &x, tlen, in_d, out_d)
        if base_q4.len() == tlen * out_d:
            idx_q := 0
            while idx_q < tlen * out_d:
                out[idx_q] = base_q4[idx_q]
                idx_q = idx_q + 1
            did_gpu = 1
    if did_gpu == 0 and use_gpu == 1 and w_buf_id > 0:
        base_cached := gpu_gemm_with_cached_b(w_buf_id, &x, tlen, in_d, out_d)
        if base_cached.len() == tlen * out_d:
            idx_c := 0
            while idx_c < tlen * out_d:
                out[idx_c] = base_cached[idx_c]
                idx_c = idx_c + 1
            did_gpu = 1
    if did_gpu == 0:
        if w.quantized != 0:
            wf = cq4_to_f32(&w)
        if use_gpu == 1:
            w_fb := cq4_to_f32(&w)
            base_fb := gpu_gemm_flat(1, &x, &w_fb, tlen, in_d, out_d)
            idx_fb := 0
            while idx_fb < tlen * out_d:
                out[idx_fb] = base_fb[idx_fb]
                idx_fb = idx_fb + 1
            did_gpu = 1
    t := 0
    while t < tlen:
        xb := t * in_d
        ob := t * out_d
        if use_gpu == 0:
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
            c2 := 0
            while c2 < out_d:
                acc_b := 0.0
                r = 0
                while r < la.rank:
                    acc_b = acc_b + xa[r] * la.b[r * out_d + c2]
                    r = r + 1
                out[ob + c2] = out[ob + c2] + acc_b
                c2 = c2 + 1
        t = t + 1

fn clm_q4_matmul_add_adapter_dev(&x: vector[float], tlen: int, &w: ClusterQ4, &la: ClusterAdapter, &out: vector[float], use_gpu: int):
    clm_q4_matmul_add_adapter_vram(&x, tlen, &w, &la, &out, use_gpu, 0, 0, 0)

fn clm_q4_matmul_add_adapter(&x: vector[float], tlen: int, &w: ClusterQ4, &la: ClusterAdapter, &out: vector[float]):
    clm_q4_matmul_add_adapter_dev(&x, tlen, &w, &la, &out, 0)
