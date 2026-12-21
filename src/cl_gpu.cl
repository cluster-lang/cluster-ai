// [CLUSTER GPU ENGINE] Universal Headless OpenCL + OpenGL 4.3 SSBO Acceleration Backend
import std.tensor
import std.ai.gpu
import std.binpack

// Universal OpenGL 4.3 SSBO GPU backend for cluster-ai.
// Works across NVIDIA (including legacy Fermi GT 610 via Nouveau), AMD, and Intel GPUs.

fn gpu_backend_init(enable: int) -> int:
    if enable == 0:
        return 0
    ok := gpu_vram_init()
    if ok != 1:
        println("[cluster-ai] Warning: --gpu requested but OpenGL 4.3 compute context unavailable; using CPU.")
        return 0
    total_mb := gpu_vram_total_memory_mb()
    avail_mb := gpu_vram_available_memory_mb()
    vendor := gpu_vram_query_vendor()
    renderer := gpu_vram_query_renderer()
    cb := gpu_vram_cublas_init()
    ndev := gpu_vram_device_count()
    println("[cluster-ai] GPU enabled: " + vendor + " | " + renderer + " | VRAM: " + str(avail_mb) + "/" + str(total_mb) + " MB | GPUs: " + str(ndev) + " | TensorCore cuBLAS: " + str(cb))
    return 1

fn _gpu_dispatch_gemm_tensors(t_a: tensor, t_b: tensor, m: int, k: int, n: int) -> vector[float]:
    buf_a := gpu_vram_allocate(m * k)
    buf_b := gpu_vram_allocate(k * n)
    buf_c := gpu_vram_allocate(m * n)
    if buf_a.buf_id <= 0 or buf_b.buf_id <= 0 or buf_c.buf_id <= 0:
        if buf_a.buf_id > 0: gpu_vram_release(buf_a)
        if buf_b.buf_id > 0: gpu_vram_release(buf_b)
        if buf_c.buf_id > 0: gpu_vram_release(buf_c)
        return vector[float]()

    t_c := tensor_zeros(m, n)
    gpu_vram_upload_tensor(buf_a, t_a)
    gpu_vram_upload_tensor(buf_b, t_b)
    ok := gpu_vram_compute_gemm(buf_a, buf_b, buf_c, m, n, k)
    if ok == 1:
        gpu_vram_download_tensor(buf_c, t_c)

    gpu_vram_release(buf_a)
    gpu_vram_release(buf_b)
    gpu_vram_release(buf_c)
    if ok != 1:
        return vector[float]()
    return to_vector(t_c)

fn gpu_upload_matrix_vram(use_gpu: int, &w: vector[float], rows: int, cols: int) -> int:
    if use_gpu == 0 or rows <= 0 or cols <= 0:
        return 0
    buf := gpu_vram_allocate(rows * cols)
    if buf.buf_id <= 0:
        return 0
    t_w := from_vector(rows, cols, &w)
    if gpu_vram_upload_tensor(buf, t_w) != 1:
        gpu_vram_release(buf)
        return 0
    return buf.buf_id

fn gpu_upload_matrix_bt_vram(use_gpu: int, &w: vector[float], rows: int, cols: int) -> int:
    if use_gpu == 0 or rows <= 0 or cols <= 0:
        return 0
    buf := gpu_vram_allocate(rows * cols)
    if buf.buf_id <= 0:
        return 0
    t_wt := tensor_zeros(cols, rows)
    r := 0
    while r < cols:
        c := 0
        while c < rows:
            t_wt.set(r, c, w[c * cols + r])
            c = c + 1
        r = r + 1
    if gpu_vram_upload_tensor(buf, t_wt) != 1:
        gpu_vram_release(buf)
        return 0
    return buf.buf_id

fn gpu_free_vram_id(buf_id: int):
    if buf_id > 0:
        gpu_vram_release(GPUBinding(buf_id, 0))

fn gpu_gemm_with_cached_b(buf_b_id: int, &a: vector[float], m: int, k: int, n: int) -> vector[float]:
    if buf_b_id <= 0:
        return vector[float]()
    t_a := from_vector(m, k, &a)
    t_c := tensor_zeros(m, n)
    ok := gpu_vram_scratch_gemm(t_a, GPUBinding(buf_b_id, 0), t_c, m, n, k)
    if ok != 1:
        return vector[float]()
    return to_vector(t_c)

fn gpu_upload_q4_bytes_vram(use_gpu: int, &qbytes: vector[int]) -> int:
    if use_gpu == 0 or qbytes.len() <= 0:
        return 0
    n := qbytes.len()
    buf := gpu_vram_allocate_bytes(n)
    if buf.buf_id <= 0:
        return 0
    bb := binbuf_new(n)
    i := 0
    while i < n:
        binbuf_push_u8(&bb, qbytes[i] & 255)
        i = i + 1
    ok := gpu_vram_upload_bytes(buf, bb.buf, n)
    binbuf_free(bb)
    if ok != 1:
        gpu_vram_release(buf)
        return 0
    return buf.buf_id

fn _gpu_run_q4_gemm(buf_q_id: int, buf_s_id: int, &a: vector[float], m: int, k: int, n: int, transposed: int) -> vector[float]:
    if buf_q_id <= 0 or buf_s_id <= 0:
        return vector[float]()
    t_a := from_vector(m, k, &a)
    t_c := tensor_zeros(m, n)
    ok := gpu_vram_scratch_gemm_q4(t_a, GPUBinding(buf_q_id, 0), GPUBinding(buf_s_id, 0), t_c, m, n, k, transposed)
    if ok != 1:
        return vector[float]()
    return to_vector(t_c)

fn gpu_gemm_with_cached_q4(buf_q_id: int, buf_s_id: int, &a: vector[float], m: int, k: int, n: int) -> vector[float]:
    return _gpu_run_q4_gemm(buf_q_id, buf_s_id, &a, m, k, n, 0)

fn gpu_gemm_with_cached_q4_bt(buf_q_id: int, buf_s_id: int, &a: vector[float], m: int, k: int, n: int) -> vector[float]:
    return _gpu_run_q4_gemm(buf_q_id, buf_s_id, &a, m, k, n, 1)

fn _gpu_upload_i32_vec(&vals: vector[int], off: int, count: int) -> int:
    buf := gpu_vram_allocate_bytes(count * 4)
    if buf.buf_id <= 0:
        return 0
    bb := binbuf_new(count * 4)
    i := 0
    while i < count:
        binbuf_push_u32_le(&bb, vals[off + i])
        i = i + 1
    ok := gpu_vram_upload_bytes(buf, bb.buf, count * 4)
    binbuf_free(bb)
    if ok != 1:
        gpu_vram_release(buf)
        return 0
    return buf.buf_id

fn gpu_lm_head_loss_and_dfinal(lmh_id: int, lmh_t_id: int, &final_h: vector[float], &tokens: vector[int], &loss_mask: vector[int], cursor: int, tlen: int, D: int, V: int, inv_act: float, &d_final_h_out: vector[float]) -> float:
    if lmh_id <= 0 or lmh_t_id <= 0:
        return -1.0
    tgts := vector[int]()
    msks := vector[int]()
    t := 0
    while t < tlen:
        tgts.push(tokens[cursor + t + 1])
        msks.push(loss_mask[cursor + t + 1])
        t = t + 1
    buf_fh := gpu_upload_matrix_vram(1, &final_h, tlen, D)
    buf_tgt := _gpu_upload_i32_vec(&tgts, 0, tlen)
    buf_msk := _gpu_upload_i32_vec(&msks, 0, tlen)
    b_l := gpu_vram_allocate(tlen * V)
    b_dl := gpu_vram_allocate(tlen * V)
    b_lo := gpu_vram_allocate(tlen)
    b_dfh := gpu_vram_allocate(tlen * D)
    if buf_fh <= 0 or buf_tgt <= 0 or buf_msk <= 0 or b_l.buf_id <= 0 or b_dl.buf_id <= 0 or b_lo.buf_id <= 0 or b_dfh.buf_id <= 0:
        gpu_free_vram_id(buf_fh); gpu_free_vram_id(buf_tgt); gpu_free_vram_id(buf_msk)
        if b_l.buf_id > 0: gpu_vram_release(b_l)
        if b_dl.buf_id > 0: gpu_vram_release(b_dl)
        if b_lo.buf_id > 0: gpu_vram_release(b_lo)
        if b_dfh.buf_id > 0: gpu_vram_release(b_dfh)
        return -1.0

    ok1 := gpu_vram_compute_gemm(GPUBinding(buf_fh, 0), GPUBinding(lmh_id, 0), b_l, tlen, V, D)
    ok2 := 0
    ok3 := 0
    if ok1 == 1:
        ok2 = gpu_vram_compute_softmax_ce(b_l, GPUBinding(buf_tgt, 0), GPUBinding(buf_msk, 0), b_dl, b_lo, tlen, V, inv_act)
    if ok2 == 1:
        ok3 = gpu_vram_compute_gemm(b_dl, GPUBinding(lmh_t_id, 0), b_dfh, tlen, D, V)

    loss_sum := -1.0
    if ok3 == 1:
        t_lo := tensor_zeros(1, tlen)
        t_dfh := tensor_zeros(tlen, D)
        if gpu_vram_download_tensor(b_lo, t_lo) == 1 and gpu_vram_download_tensor(b_dfh, t_dfh) == 1:
            loss_sum = 0.0
            i := 0
            while i < tlen:
                loss_sum = loss_sum + t_lo.get(0, i)
                i = i + 1
            r := 0
            while r < tlen:
                c := 0
                while c < D:
                    d_final_h_out[r * D + c] = t_dfh.get(r, c)
                    c = c + 1
                r = r + 1

    gpu_free_vram_id(buf_fh); gpu_free_vram_id(buf_tgt); gpu_free_vram_id(buf_msk)
    gpu_vram_release(b_l); gpu_vram_release(b_dl); gpu_vram_release(b_lo); gpu_vram_release(b_dfh)
    return loss_sum

fn _cpu_gemm_flat(&a: vector[float], &b: vector[float], m: int, k: int, n: int) -> vector[float]:
    out := vector[float]()
    r := 0
    while r < m:
        c := 0
        while c < n:
            acc := 0.0
            i := 0
            while i < k:
                acc = acc + a[r * k + i] * b[i * n + c]
                i = i + 1
            out.push(acc)
            c = c + 1
        r = r + 1
    return out

fn gpu_gemm_flat(use_gpu: int, &a: vector[float], &b: vector[float], m: int, k: int, n: int) -> vector[float]:
    if use_gpu == 1:
        t_a := from_vector(m, k, &a)
        t_b := from_vector(k, n, &b)
        if m * n * k >= 4096:
            t_c := tensor_zeros(m, n)
            if gpu_vram_cublas_gemm(t_a, t_b, t_c, m, n, k) == 1:
                return to_vector(t_c)
        res := _gpu_dispatch_gemm_tensors(t_a, t_b, m, k, n)
        if res.len() == m * n:
            return res
    return _cpu_gemm_flat(&a, &b, m, k, n)

fn gpu_flash_attn(use_gpu: int, &q: vector[float], &k: vector[float], &v: vector[float], tlen: int, nh: int, nkvh: int, hd: int, inv_hd: float) -> vector[float]:
    if use_gpu == 0 or tlen <= 0:
        return vector[float]()
    bq := gpu_upload_matrix_vram(1, &q, tlen, nh * hd)
    bk := gpu_upload_matrix_vram(1, &k, tlen, nkvh * hd)
    bv := gpu_upload_matrix_vram(1, &v, tlen, nkvh * hd)
    bo := gpu_vram_allocate(tlen * nh * hd)
    if bq <= 0 or bk <= 0 or bv <= 0 or bo.buf_id <= 0:
        gpu_free_vram_id(bq); gpu_free_vram_id(bk); gpu_free_vram_id(bv)
        if bo.buf_id > 0: gpu_vram_release(bo)
        return vector[float]()
    ok := gpu_vram_compute_flash_attn(GPUBinding(bq, 0), GPUBinding(bk, 0), GPUBinding(bv, 0), bo, tlen, nh, nkvh, hd, inv_hd)
    out := vector[float]()
    if ok == 1:
        to_t := tensor_zeros(tlen, nh * hd)
        if gpu_vram_download_tensor(bo, to_t) == 1:
            out = to_vector(to_t)
    gpu_free_vram_id(bq); gpu_free_vram_id(bk); gpu_free_vram_id(bv)
    gpu_vram_release(bo)
    return out

fn gpu_gemm_flat_bt(use_gpu: int, &a: vector[float], &b_orig: vector[float], m: int, k: int, n: int) -> vector[float]:
    // Computes A[m, k] @ B_orig^T[k, n] where B_orig has shape [n, k].
    if use_gpu == 1:
        t_a := from_vector(m, k, &a)
        t_bt := tensor_zeros(k, n)
        r := 0
        while r < k:
            c := 0
            while c < n:
                t_bt.set(r, c, b_orig[c * k + r])
                c = c + 1
            r = r + 1
        res := _gpu_dispatch_gemm_tensors(t_a, t_bt, m, k, n)
        if res.len() == m * n:
            return res
    out := vector[float]()
    r2 := 0
    while r2 < m:
        c2 := 0
        while c2 < n:
            acc := 0.0
            i := 0
            while i < k:
                acc = acc + a[r2 * k + i] * b_orig[c2 * k + i]
                i = i + 1
            out.push(acc)
            c2 = c2 + 1
        r2 = r2 + 1
    return out
