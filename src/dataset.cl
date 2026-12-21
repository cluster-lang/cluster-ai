// [CLUSTER DATASET] Instruction, Multi-Turn Chat & ShareGPT JSONL Loader with Prompt Masking
import std.fs
import std.json
import std.strbuf
import ai_tok

model PackedBatch:
    tokens: vector[int]
    loss_mask: vector[int]
    num_examples: int

fn _ds_split_lines(s: string) -> vector[string]:
    lines := vector[string]()
    sb := strbuf_new(256)
    i := 0
    while i < len(s):
        c := byte_at(s, i) & 255
        if c == 10:
            lines.push(strbuf_finish(&sb)); strbuf_clear(&sb)
        elif c != 13:
            strbuf_push_char(&sb, c)
        i = i + 1
    if sb.len > 0:
        lines.push(strbuf_finish(&sb))
    strbuf_free(&sb)
    return lines

fn dataset_load_instruct_jsonl(path: string, &tok: AiTok, mask_prompt: int) -> PackedBatch:
    src := read_text(path)
    lines := _ds_split_lines(src)
    all_toks := vector[int]()
    all_mask := vector[int]()
    cnt := 0

    i := 0
    while i < lines.len():
        ln := ai_trim(lines[i])
        if len(ln) > 0:
            if (byte_at(ln, 0) & 255) == 123:
                doc := json_parse(ln)
                if doc.ok == 1 and doc.root >= 0:
                    r := doc.root
                    msgs := doc.jget(r, "messages")
                    if msgs < 0: msgs = doc.jget(r, "conversations")
                    if msgs >= 0 and doc.arr_len(msgs) > 0:
                        mi := 0
                        mlen := doc.arr_len(msgs)
                        while mi < mlen:
                            mo := doc.at(msgs, mi)
                            role := doc.get_str(mo, "role", "")
                            if len(role) == 0: role = doc.get_str(mo, "from", "user")
                            if role == "human": role = "user"
                            elif role == "gpt" or role == "model": role = "assistant"
                            content := doc.get_str(mo, "content", "")
                            if len(content) == 0: content = doc.get_str(mo, "value", "")
                            turn_hdr := "<|im_start|>" + role + "\n"
                            turn_body := content + "<|im_end|>\n"
                            h_ids := aitok_encode(&tok, turn_hdr)
                            b_ids := aitok_encode(&tok, turn_body)
                            hm := 1; bm := 1
                            if mask_prompt == 1 and role != "assistant":
                                hm = 0; bm = 0
                            elif mask_prompt == 1 and role == "assistant":
                                hm = 0; bm = 1
                            k := 0
                            while k < h_ids.len():
                                all_toks.push(h_ids[k]); all_mask.push(hm); k = k + 1
                            k = 0
                            while k < b_ids.len():
                                all_toks.push(b_ids[k]); all_mask.push(bm); k = k + 1
                            mi = mi + 1
                        cnt = cnt + 1
                    else:
                        instr := doc.get_str(r, "instruction", "")
                        if len(instr) == 0: instr = doc.get_str(r, "prompt", "")
                        inp := doc.get_str(r, "input", "")
                        outp := doc.get_str(r, "output", "")
                        if len(outp) == 0: outp = doc.get_str(r, "response", "")
                        if len(outp) == 0: outp = doc.get_str(r, "completion", "")

                        p_str := "<|im_start|>user\n" + instr
                        if len(inp) > 0: p_str = p_str + "\n" + inp
                        p_str = p_str + "<|im_end|>\n<|im_start|>assistant\n"
                        r_str := outp + "<|im_end|>\n"

                        p_ids := aitok_encode(&tok, p_str)
                        r_ids := aitok_encode(&tok, r_str)
                        m_val := 1
                        if mask_prompt == 1: m_val = 0
                        k := 0
                        while k < p_ids.len():
                            all_toks.push(p_ids[k])
                            all_mask.push(m_val)
                            k = k + 1
                        k = 0
                        while k < r_ids.len():
                            all_toks.push(r_ids[k])
                            all_mask.push(1)
                            k = k + 1
                        cnt = cnt + 1
            else:
                // Plain text line fallback
                t_ids := aitok_encode(&tok, ln + "\n")
                k := 0
                while k < t_ids.len():
                    all_toks.push(t_ids[k])
                    all_mask.push(1)
                    k = k + 1
                cnt = cnt + 1
        i = i + 1

    return PackedBatch(all_toks, all_mask, cnt)
