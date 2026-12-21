// [CLUSTER SCRATCH MODEL] Pure-Cluster .caim Transformer Model Format & Persistence
import std.binpack
import std.fmath
import std.sysutil

model AiModel:
    vocab: int
    dim: int
    seq_len: int
    hidden: int
    adapter_rank: int
    step: int
    // Base Transformer weights
    wte: vector[float]
    wpe: vector[float]
    wq: vector[float]
    wk: vector[float]
    wv: vector[float]
    wo: vector[float]
    w1: vector[float]
    w2: vector[float]
    whead: vector[float]
    // LoRA adapter on LM head (dim x rank) and (rank x vocab)
    lora_a: vector[float]
    lora_b: vector[float]

fn _aim_init_vec(n: int, scale: float, seed_in: int) -> vector[float]:
    v := vector[float]()
    s := seed_in
    if s == 0: s = 1337
    i := 0
    while i < n:
        s = (s * 1103515245 + 12345) & 2147483647
        // Map [0, 2^31) -> [-scale, +scale]
        r := (to_float(s % 20001) / 10000.0) - 1.0
        v.push(r * scale)
        i = i + 1
    return v

fn _aim_zero_vec(n: int) -> vector[float]:
    v := vector[float]()
    i := 0
    while i < n:
        v.push(0.0)
        i = i + 1
    return v

fn aimodel_new(vocab: int, dim: int, seq_len: int, hidden: int, adapter_rank: int) -> AiModel:
    s_emb := 0.08
    s_proj := 1.0 / sqrt(to_float(dim))
    s_hid := 1.0 / sqrt(to_float(hidden))
    la := vector[float]()
    lb := vector[float]()
    if adapter_rank > 0:
        la = _aim_init_vec(dim * adapter_rank, 0.05, 9001)
        lb = _aim_zero_vec(adapter_rank * vocab)
    return AiModel(
        vocab, dim, seq_len, hidden, adapter_rank, 0,
        _aim_init_vec(vocab * dim, s_emb, 101),
        _aim_init_vec(seq_len * dim, s_emb, 202),
        _aim_init_vec(dim * dim, s_proj, 303),
        _aim_init_vec(dim * dim, s_proj, 404),
        _aim_init_vec(dim * dim, s_proj, 505),
        _aim_init_vec(dim * dim, s_proj, 606),
        _aim_init_vec(dim * hidden, s_proj, 707),
        _aim_init_vec(hidden * dim, s_hid, 808),
        _aim_init_vec(dim * vocab, s_proj, 909),
        la, lb
    )

fn aimodel_attach_lora(&m: AiModel, rank: int):
    m.adapter_rank = rank
    m.lora_a = _aim_init_vec(m.dim * rank, 0.05, 9001)
    m.lora_b = _aim_zero_vec(rank * m.vocab)

fn aimodel_param_count(m: AiModel) -> int:
    base := m.wte.len() + m.wpe.len() + m.wq.len() + m.wk.len() + m.wv.len() + m.wo.len() + m.w1.len() + m.w2.len() + m.whead.len()
    return base + m.lora_a.len() + m.lora_b.len()

fn _push_fvec(&bb: BinBuf, &v: vector[float]):
    i := 0
    while i < v.len():
        binbuf_push_f32_le(&bb, v[i])
        i = i + 1

fn _read_fvec(p: ptr, &pos: vector[int], count: int) -> vector[float]:
    v := vector[float]()
    i := 0
    while i < count:
        v.push(bin_read_f32_le(p, pos[0]))
        pos[0] = pos[0] + 4
        i = i + 1
    return v

fn aimodel_save(&m: AiModel, path: string) -> int:
    tot := aimodel_param_count(m)
    bb := binbuf_new(tot * 4 + 64)
    binbuf_push_str(&bb, "CAIM")
    binbuf_push_u32_le(&bb, 1)
    binbuf_push_u32_le(&bb, m.vocab)
    binbuf_push_u32_le(&bb, m.dim)
    binbuf_push_u32_le(&bb, m.seq_len)
    binbuf_push_u32_le(&bb, m.hidden)
    binbuf_push_u32_le(&bb, m.adapter_rank)
    binbuf_push_u32_le(&bb, m.step)
    _push_fvec(&bb, &m.wte)
    _push_fvec(&bb, &m.wpe)
    _push_fvec(&bb, &m.wq)
    _push_fvec(&bb, &m.wk)
    _push_fvec(&bb, &m.wv)
    _push_fvec(&bb, &m.wo)
    _push_fvec(&bb, &m.w1)
    _push_fvec(&bb, &m.w2)
    _push_fvec(&bb, &m.whead)
    if m.adapter_rank > 0:
        _push_fvec(&bb, &m.lora_a)
        _push_fvec(&bb, &m.lora_b)
    rc := binbuf_write_file(&bb, path)
    binbuf_free(bb)
    return rc

fn aimodel_load(path: string) -> AiModel:
    bb := binbuf_from_file(path)
    if bb.buf == null or bb.len < 32:
        binbuf_free(bb)
        return aimodel_new(256, 32, 32, 64, 0)
    p := bb.buf
    vocab := bin_read_u32_le(p, 8)
    dim := bin_read_u32_le(p, 12)
    seq_len := bin_read_u32_le(p, 16)
    hidden := bin_read_u32_le(p, 20)
    adapter_rank := bin_read_u32_le(p, 24)
    step := bin_read_u32_le(p, 28)
    pos := [32]
    wte := _read_fvec(p, &pos, vocab * dim)
    wpe := _read_fvec(p, &pos, seq_len * dim)
    wq := _read_fvec(p, &pos, dim * dim)
    wk := _read_fvec(p, &pos, dim * dim)
    wv := _read_fvec(p, &pos, dim * dim)
    wo := _read_fvec(p, &pos, dim * dim)
    w1 := _read_fvec(p, &pos, dim * hidden)
    w2 := _read_fvec(p, &pos, hidden * dim)
    whead := _read_fvec(p, &pos, dim * vocab)
    la := vector[float]()
    lb := vector[float]()
    if adapter_rank > 0 and pos[0] + (dim * adapter_rank + adapter_rank * vocab) * 4 <= bb.len:
        la = _read_fvec(p, &pos, dim * adapter_rank)
        lb = _read_fvec(p, &pos, adapter_rank * vocab)
    binbuf_free(bb)
    return AiModel(vocab, dim, seq_len, hidden, adapter_rank, step, wte, wpe, wq, wk, wv, wo, w1, w2, whead, la, lb)
