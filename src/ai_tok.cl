import std.strbuf
import std.fs
import std.binpack
import std.sysutil

model AiTok:
    vocab_size: int
    tok_bytes: vector[int]
    tok_off: vector[int]
    tok_len: vector[int]
    byte_id: vector[int]
    pair_keys: vector[int]
    pair_rank: vector[int]
    pair_out: vector[int]
    pair_mask: int
    m_left: vector[int]
    m_right: vector[int]
    m_out: vector[int]

fn ai_trim(s: string) -> string:
    n := len(s)
    a := 0
    while a < n:
        c := byte_at(s, a) & 255
        if c != 32 and c != 9 and c != 13 and c != 10: break
        a = a + 1
    b := n
    while b > a:
        c2 := byte_at(s, b - 1) & 255
        if c2 != 32 and c2 != 9 and c2 != 13 and c2 != 10: break
        b = b - 1
    if a == 0 and b == n: return s
    sb := strbuf_new(b - a + 2)
    i := a
    while i < b:
        strbuf_push_char(&sb, byte_at(s, i) & 255)
        i = i + 1
    return strbuf_take(&sb)

fn _ai_hash_u64(k: int) -> int:
    x := (k ^ (k >> 30)) * 11400714819323198485
    if x < 0: x = -x
    return x

fn aitok_new(pow2: int) -> AiTok:
    cap := 1 << pow2
    pk := vector[int]()
    pr := vector[int]()
    po := vector[int]()
    i := 0
    while i < cap:
        pk.push(-1); pr.push(-1); po.push(-1)
        i = i + 1
    bid := vector[int]()
    i = 0
    while i < 256:
        bid.push(-1)
        i = i + 1
    return AiTok(0, vector[int](), vector[int](), vector[int](), bid, pk, pr, po, cap - 1, vector[int](), vector[int](), vector[int]())

fn aitok_add_token(&v: AiTok, &bytes: vector[int]) -> int:
    id := v.vocab_size
    off := v.tok_bytes.len()
    ln := bytes.len()
    i := 0
    while i < ln:
        v.tok_bytes.push(bytes[i] & 255)
        i = i + 1
    v.tok_off.push(off)
    v.tok_len.push(ln)
    v.vocab_size = id + 1
    if ln == 1:
        b := bytes[0] & 255
        if v.byte_id[b] < 0: v.byte_id[b] = id
    return id

fn aitok_add_merge(&v: AiTok, l: int, r: int, o: int, rk: int):
    key := (l << 32) | (r & 4294967295)
    slot := _ai_hash_u64(key) & v.pair_mask
    pr := 0
    while pr <= v.pair_mask:
        cur := v.pair_keys[slot]
        if cur == -1 or cur == key:
            v.pair_keys[slot] = key
            v.pair_rank[slot] = rk
            v.pair_out[slot] = o
            v.m_left.push(l); v.m_right.push(r); v.m_out.push(o)
            return
        slot = (slot + 1) & v.pair_mask
        pr = pr + 1

fn aitok_lookup(&v: AiTok, l: int, r: int, &out_id: vector[int]) -> int:
    key := (l << 32) | (r & 4294967295)
    slot := _ai_hash_u64(key) & v.pair_mask
    pr := 0
    while pr < 64:
        cur := v.pair_keys[slot]
        if cur == key:
            out_id[0] = v.pair_out[slot]
            return v.pair_rank[slot]
        if cur == -1: return -1
        slot = (slot + 1) & v.pair_mask
        pr = pr + 1
    return -1

fn aitok_train(corpus: string, target_vocab: int) -> AiTok:
    v := aitok_new(14)
    b := 0
    while b < 256:
        bs := [b]
        aitok_add_token(&v, &bs)
        b = b + 1
    ids := vector[int]()
    i := 0
    while i < len(corpus):
        ids.push(v.byte_id[byte_at(corpus, i) & 255])
        i = i + 1
    merges := target_vocab - 256
    if merges < 0: merges = 0
    rk := 0
    while rk < merges and ids.len() >= 2:
        pmask := 4095
        pkeys := vector[int]()
        pcnts := vector[int]()
        zi := 0
        while zi <= pmask:
            pkeys.push(-1); pcnts.push(0); zi = zi + 1
        best_k := -1
        best_c := 1
        j := 0
        while j < ids.len() - 1:
            k := (ids[j] << 32) | (ids[j + 1] & 4294967295)
            sl := _ai_hash_u64(k) & pmask
            pr := 0
            while pr < 64:
                cur := pkeys[sl]
                if cur == -1 or cur == k:
                    pkeys[sl] = k
                    pcnts[sl] = pcnts[sl] + 1
                    if pcnts[sl] > best_c:
                        best_c = pcnts[sl]; best_k = k
                    break
                sl = (sl + 1) & pmask
                pr = pr + 1
            j = j + 1
        if best_k < 0 or best_c < 2: break
        l_id := best_k >> 32
        r_id := best_k & 4294967295
        merged := vector[int]()
        m := 0
        while m < v.tok_len[l_id]:
            merged.push(v.tok_bytes[v.tok_off[l_id] + m]); m = m + 1
        m = 0
        while m < v.tok_len[r_id]:
            merged.push(v.tok_bytes[v.tok_off[r_id] + m]); m = m + 1
        nid := aitok_add_token(&v, &merged)
        aitok_add_merge(&v, l_id, r_id, nid, rk)
        next_ids := vector[int]()
        r := 0
        while r < ids.len():
            if r + 1 < ids.len() and ids[r] == l_id and ids[r + 1] == r_id:
                next_ids.push(nid); r = r + 2
            else:
                next_ids.push(ids[r]); r = r + 1
        ids = next_ids
        rk = rk + 1
    return v

fn aitok_save_ctok(&v: AiTok, path: string) -> int:
    bb := binbuf_new(v.vocab_size * 12 + 64)
    binbuf_push_str(&bb, "CTOK")
    binbuf_push_u32_le(&bb, 1)
    binbuf_push_u32_le(&bb, v.vocab_size)
    binbuf_push_u32_le(&bb, v.m_left.len())
    i := 0
    while i < v.vocab_size:
        ln := v.tok_len[i]
        off := v.tok_off[i]
        binbuf_push_u16_le(&bb, ln)
        j := 0
        while j < ln:
            binbuf_push_u8(&bb, v.tok_bytes[off + j]); j = j + 1
        i = i + 1
    i = 0
    while i < v.m_left.len():
        binbuf_push_u32_le(&bb, v.m_left[i])
        binbuf_push_u32_le(&bb, v.m_right[i])
        binbuf_push_u32_le(&bb, v.m_out[i])
        i = i + 1
    rc := binbuf_write_file(&bb, path)
    binbuf_free(bb)
    return rc

fn aitok_load_ctok(path: string) -> AiTok:
    bb := binbuf_from_file(path)
    if bb.buf == null or bb.len < 16:
        binbuf_free(bb)
        return aitok_new(12)
    p := bb.buf
    vsz := bin_read_u32_le(p, 8)
    nm := bin_read_u32_le(p, 12)
    v := aitok_new(14)
    pos := 16
    i := 0
    while i < vsz and pos + 2 <= bb.len:
        ln := bin_read_u16_le(p, pos); pos = pos + 2
        bs := vector[int]()
        j := 0
        while j < ln and pos < bb.len:
            bs.push(bin_read_u8(p, pos)); pos = pos + 1; j = j + 1
        aitok_add_token(&v, &bs)
        i = i + 1
    i = 0
    while i < nm and pos + 12 <= bb.len:
        l := bin_read_u32_le(p, pos)
        r := bin_read_u32_le(p, pos + 4)
        o := bin_read_u32_le(p, pos + 8)
        pos = pos + 12
        aitok_add_merge(&v, l, r, o, i)
        i = i + 1
    binbuf_free(bb)
    return v

fn aitok_encode(&v: AiTok, text: string) -> vector[int]:
    ids := vector[int]()
    i := 0
    while i < len(text):
        ids.push(v.byte_id[byte_at(text, i) & 255])
        i = i + 1
    out_tmp := [0]
    n := ids.len()
    while n > 1:
        best_r := 2147483647
        best_i := -1
        best_n := -1
        j := 0
        while j < n - 1:
            rk := aitok_lookup(&v, ids[j], ids[j + 1], &out_tmp)
            if rk >= 0 and rk < best_r:
                best_r = rk; best_i = j; best_n = out_tmp[0]
            j = j + 1
        if best_i < 0: break
        ids[best_i] = best_n
        w := best_i + 1
        r := best_i + 2
        while r < n:
            ids[w] = ids[r]; w = w + 1; r = r + 1
        n = w
    res := vector[int]()
    k := 0
    while k < n:
        res.push(ids[k]); k = k + 1
    return res

fn aitok_decode(&v: AiTok, &ids: vector[int]) -> string:
    sb := strbuf_new(ids.len() * 4 + 16)
    i := 0
    while i < ids.len():
        tid := ids[i]
        if tid >= 0 and tid < v.vocab_size:
            off := v.tok_off[tid]
            ln := v.tok_len[tid]
            j := 0
            while j < ln:
                strbuf_push_char(&sb, v.tok_bytes[off + j]); j = j + 1
        i = i + 1
    return strbuf_take(&sb)
