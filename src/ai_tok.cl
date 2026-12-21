// [CLUSTER TOKENIZATION] Pure-Cluster .ctok BPE Trainer + HuggingFace tokenizer.json Loader
import std.strbuf
import std.fs
import std.binpack
import std.sysutil
import std.json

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
    is_byte_level: int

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
    return AiTok(0, vector[int](), vector[int](), vector[int](), bid, pk, pr, po, cap - 1, vector[int](), vector[int](), vector[int](), 0)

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

fn _aitok_add_str(&v: AiTok, s: string) -> int:
    bs := vector[int]()
    i := 0
    n := len(s)
    while i < n:
        bs.push(byte_at(s, i) & 255)
        i = i + 1
    return aitok_add_token(&v, &bs)

fn _aitok_str_hash(s: string) -> int:
    h := 2166136261
    i := 0
    n := len(s)
    while i < n:
        h = (h ^ (byte_at(s, i) & 255)) * 16777619
        i = i + 1
    if h < 0: h = -h
    return h

fn _aitok_tok_eq(&v: AiTok, tid: int, s: string) -> int:
    n := len(s)
    if v.tok_len[tid] != n:
        return 0
    off := v.tok_off[tid]
    j := 0
    while j < n:
        if v.tok_bytes[off + j] != (byte_at(s, j) & 255):
            return 0
        j = j + 1
    return 1

fn _aitok_ht_put(&v: AiTok, &ht: vector[int], hmask: int, s: string, tid: int):
    slot := _aitok_str_hash(s) & hmask
    while ht[slot] != -1:
        if _aitok_tok_eq(&v, ht[slot], s) == 1:
            return
        slot = (slot + 1) & hmask
    ht[slot] = tid

fn _aitok_ht_get(&v: AiTok, &ht: vector[int], hmask: int, s: string) -> int:
    slot := _aitok_str_hash(s) & hmask
    pr := 0
    while pr <= hmask:
        tid := ht[slot]
        if tid == -1:
            return -1
        if _aitok_tok_eq(&v, tid, s) == 1:
            return tid
        slot = (slot + 1) & hmask
        pr = pr + 1
    return -1

fn _js_skip_ws(&bb: BinBuf, pos: int) -> int:
    p := pos
    while p < bb.len:
        b := bin_read_u8(bb.buf, p)
        if b != 32 and b != 9 and b != 10 and b != 13:
            return p
        p = p + 1
    return p

fn _js_hex_val(c: int) -> int:
    if c >= 48 and c <= 57: return c - 48
    if c >= 97 and c <= 102: return c - 87
    if c >= 65 and c <= 70: return c - 55
    return 0

fn _js_read_str(&bb: BinBuf, &pos_box: vector[int]) -> string:
    p := _js_skip_ws(&bb, pos_box[0])
    if p >= bb.len or bin_read_u8(bb.buf, p) != 34:
        pos_box[0] = p
        return ""
    p = p + 1
    sb := strbuf_new(32)
    while p < bb.len:
        b := bin_read_u8(bb.buf, p)
        if b == 34:
            p = p + 1
            break
        if b == 92 and p + 1 < bb.len:
            p = p + 1
            esc := bin_read_u8(bb.buf, p)
            if esc == 110:
                strbuf_push_char(&sb, 10)
            elif esc == 114:
                strbuf_push_char(&sb, 13)
            elif esc == 116:
                strbuf_push_char(&sb, 9)
            elif esc == 117 and p + 4 < bb.len:
                cp := (_js_hex_val(bin_read_u8(bb.buf, p + 1)) << 12) | (_js_hex_val(bin_read_u8(bb.buf, p + 2)) << 8) | (_js_hex_val(bin_read_u8(bb.buf, p + 3)) << 4) | _js_hex_val(bin_read_u8(bb.buf, p + 4))
                p = p + 4
                if cp < 128:
                    strbuf_push_char(&sb, cp)
                elif cp < 2048:
                    strbuf_push_char(&sb, 192 | (cp >> 6))
                    strbuf_push_char(&sb, 128 | (cp & 63))
                else:
                    strbuf_push_char(&sb, 224 | (cp >> 12))
                    strbuf_push_char(&sb, 128 | ((cp >> 6) & 63))
                    strbuf_push_char(&sb, 128 | (cp & 63))
            else:
                strbuf_push_char(&sb, esc)
        else:
            strbuf_push_char(&sb, b)
        p = p + 1
    pos_box[0] = p
    return strbuf_take(&sb)

fn _js_find_key(&bb: BinBuf, start: int, key: string) -> int:
    klen := len(key)
    p := start
    while p < bb.len:
        b := bin_read_u8(bb.buf, p)
        if b == 34:
            if p + 1 + klen < bb.len and bin_read_u8(bb.buf, p + 1 + klen) == 34:
                ok := 1
                j := 0
                while j < klen:
                    if bin_read_u8(bb.buf, p + 1 + j) != (byte_at(key, j) & 255):
                        ok = 0
                        break
                    j = j + 1
                if ok == 1:
                    q := _js_skip_ws(&bb, p + 2 + klen)
                    if q < bb.len and bin_read_u8(bb.buf, q) == 58:
                        return _js_skip_ws(&bb, q + 1)
            pb := [p]
            _d := _js_read_str(&bb, &pb)
            p = pb[0]
        else:
            p = p + 1
    return -1

fn aitok_load_json(path: string) -> AiTok:
    v := aitok_new(19)
    hcap := 524288
    hmask := hcap - 1
    ht := vector[int]()
    hi := 0
    while hi < hcap:
        ht.push(-1)
        hi = hi + 1

    bb := binbuf_from_file(path)
    if bb.buf == null or bb.len < 4:
        b0 := 0
        while b0 < 256:
            bs0 := vector[int](); bs0.push(b0)
            aitok_add_token(&v, &bs0)
            b0 = b0 + 1
        binbuf_free(bb)
        return v

    raw_strs := vector[string]()
    raw_ids := vector[int]()
    max_id := 255

    pb := [0]
    vp := _js_find_key(&bb, 0, "vocab")
    if vp >= 0 and vp < bb.len and bin_read_u8(bb.buf, vp) == 123:
        p := vp + 1
        while p < bb.len:
            p = _js_skip_ws(&bb, p)
            if p >= bb.len or bin_read_u8(bb.buf, p) == 125:
                break
            if bin_read_u8(bb.buf, p) == 44:
                p = p + 1
                continue
            if bin_read_u8(bb.buf, p) == 34:
                pb[0] = p
                tstr := _js_read_str(&bb, &pb)
                p = _js_skip_ws(&bb, pb[0])
                tid_v := -1
                if p < bb.len and bin_read_u8(bb.buf, p) == 58:
                    p = _js_skip_ws(&bb, p + 1)
                    tid_v = 0
                    while p < bb.len:
                        nb := bin_read_u8(bb.buf, p)
                        if nb < 48 or nb > 57:
                            break
                        tid_v = tid_v * 10 + (nb - 48)
                        p = p + 1
                if tid_v >= 0:
                    raw_strs.push(tstr)
                    raw_ids.push(tid_v)
                    if tid_v > max_id: max_id = tid_v
            else:
                p = p + 1

    ap := _js_find_key(&bb, 0, "added_tokens")
    if ap >= 0 and ap < bb.len and bin_read_u8(bb.buf, ap) == 91:
        p := ap + 1
        depth := 1
        cur_id := -1
        cur_c := ""
        while p < bb.len and depth > 0:
            ch := bin_read_u8(bb.buf, p)
            if ch == 91:
                depth = depth + 1; p = p + 1
            elif ch == 93:
                depth = depth - 1; p = p + 1
            elif ch == 125:
                if cur_id >= 0 and len(cur_c) > 0:
                    raw_strs.push(cur_c)
                    raw_ids.push(cur_id)
                    if cur_id > max_id: max_id = cur_id
                cur_id = -1; cur_c = ""; p = p + 1
            elif ch == 34:
                pb[0] = p
                ks := _js_read_str(&bb, &pb)
                p = _js_skip_ws(&bb, pb[0])
                if ks == "content" and p < bb.len and bin_read_u8(bb.buf, p) == 58:
                    pb[0] = p + 1
                    cur_c = _js_read_str(&bb, &pb)
                    p = pb[0]
                elif ks == "id" and p < bb.len and bin_read_u8(bb.buf, p) == 58:
                    p = _js_skip_ws(&bb, p + 1)
                    cur_id = 0
                    while p < bb.len:
                        nb2 := bin_read_u8(bb.buf, p)
                        if nb2 < 48 or nb2 > 57: break
                        cur_id = cur_id * 10 + (nb2 - 48)
                        p = p + 1
            else:
                p = p + 1

    ordered := vector[string]()
    oi := 0
    while oi <= max_id:
        ordered.push("")
        oi = oi + 1
    ri := 0
    while ri < raw_ids.len():
        tid_r := raw_ids[ri]
        if tid_r >= 0 and tid_r <= max_id:
            ordered[tid_r] = raw_strs[ri]
        ri = ri + 1

    id_i := 0
    while id_i <= max_id:
        ts := ordered[id_i]
        ntid := _aitok_add_str(&v, ts)
        if len(ts) > 0:
            _aitok_ht_put(&v, &ht, hmask, ts, ntid)
            if len(ts) == 1:
                v.byte_id[byte_at(ts, 0) & 255] = ntid
            elif len(ts) == 2 and (byte_at(ts, 0) & 255) == 196 and (byte_at(ts, 1) & 255) == 160:
                v.is_byte_level = 1; v.byte_id[32] = ntid
            elif len(ts) == 2 and (byte_at(ts, 0) & 255) == 196 and (byte_at(ts, 1) & 255) == 138:
                v.byte_id[10] = ntid
            elif len(ts) == 2 and (byte_at(ts, 0) & 255) == 196 and (byte_at(ts, 1) & 255) == 141:
                v.byte_id[13] = ntid
            elif len(ts) == 2 and (byte_at(ts, 0) & 255) == 196 and (byte_at(ts, 1) & 255) == 137:
                v.byte_id[9] = ntid
        id_i = id_i + 1

    fb := 0
    while fb < 256:
        if v.byte_id[fb] < 0: v.byte_id[fb] = 0
        fb = fb + 1

    mp := _js_find_key(&bb, 0, "merges")
    if mp >= 0 and mp < bb.len and bin_read_u8(bb.buf, mp) == 91:
        p := mp + 1
        mi := 0
        while p < bb.len:
            p = _js_skip_ws(&bb, p)
            if p >= bb.len: break
            ch := bin_read_u8(bb.buf, p)
            if ch == 93: break
            if ch == 44:
                p = p + 1
                continue
            ls := ""; rs := ""
            if ch == 91:
                pb[0] = p + 1
                ls = _js_read_str(&bb, &pb)
                p2 := _js_skip_ws(&bb, pb[0])
                if p2 < bb.len and bin_read_u8(bb.buf, p2) == 44: p2 = p2 + 1
                pb[0] = p2
                rs = _js_read_str(&bb, &pb)
                p = pb[0]
                while p < bb.len and bin_read_u8(bb.buf, p) != 93:
                    p = p + 1
                if p < bb.len: p = p + 1
            elif ch == 34:
                pb[0] = p
                mstr := _js_read_str(&bb, &pb)
                p = pb[0]
                sp := -1; si := 0
                while si < len(mstr):
                    if (byte_at(mstr, si) & 255) == 32:
                        sp = si; break
                    si = si + 1
                if sp > 0:
                    ls = substring(mstr, 0, sp)
                    rs = substring(mstr, sp + 1, len(mstr) - sp - 1)
            else:
                p = p + 1
                continue
            if len(ls) > 0 and len(rs) > 0:
                lid := _aitok_ht_get(&v, &ht, hmask, ls)
                rid := _aitok_ht_get(&v, &ht, hmask, rs)
                if lid >= 0 and rid >= 0:
                    comb := ls + rs
                    oid := _aitok_ht_get(&v, &ht, hmask, comb)
                    if oid >= 0:
                        aitok_add_merge(&v, lid, rid, oid, mi)
            mi = mi + 1

    binbuf_free(bb)
    return v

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
                b0 := v.tok_bytes[off + j]
                if v.is_byte_level == 1 and b0 == 196 and j + 1 < ln:
                    b1 := v.tok_bytes[off + j + 1]
                    if b1 == 160:
                        strbuf_push_char(&sb, 32); j = j + 2; continue
                    elif b1 == 138:
                        strbuf_push_char(&sb, 10); j = j + 2; continue
                    elif b1 == 141:
                        strbuf_push_char(&sb, 13); j = j + 2; continue
                    elif b1 == 137:
                        strbuf_push_char(&sb, 9); j = j + 2; continue
                strbuf_push_char(&sb, b0)
                j = j + 1
        i = i + 1
    return strbuf_take(&sb)
