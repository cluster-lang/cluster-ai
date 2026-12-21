#!/usr/bin/env bash
set -u

BIN="./bin/cluster-ai"
TMP="tests/tmp_out"
rm -rf "$TMP"
mkdir -p "$TMP"

pass=0
fail=0

assert_eq() {
    local desc="$1" got="$2" exp="$3"
    if [ "$got" = "$exp" ]; then
        echo "  [PASS] $desc"
        pass=$((pass + 1))
    else
        echo "  [FAIL] $desc: expected '$exp', got '$got'"
        fail=$((fail + 1))
    fi
}

assert_contains() {
    local desc="$1" hay="$2" needle="$3"
    if echo "$hay" | grep -qF -- "$needle"; then
        echo "  [PASS] $desc"
        pass=$((pass + 1))
    else
        echo "  [FAIL] $desc: missing '$needle'"
        fail=$((fail + 1))
    fi
}

echo "=== 1. CLI Version & Help ==="
v_out=$($BIN --version)
assert_contains "version output" "$v_out" "cluster-ai v2.0.0"
$BIN --help >/dev/null
assert_eq "help exit 0" "$?" "0"

echo "=== 2. End-to-End BPE + Transformer Pre-Training ==="
python3 -c 'print("Cluster builds fast AI tools. AI models learn from tokens. " * 20)' > "$TMP/train.txt"
tr_out=$($BIN train "$TMP/train.txt" --vocab-size 280 --dim 24 --seq 16 --steps 30 --lr 0.03 -o "$TMP/base.caim" --vocab-out "$TMP/base.ctok")
assert_eq "train exit 0" "$?" "0"
echo "$tr_out"
assert_contains "trained params" "$tr_out" "Training cluster-ai Transformer"
assert_eq "base.caim saved" "$(test -s "$TMP/base.caim" && echo yes || echo no)" "yes"
assert_eq "base.ctok saved" "$(test -s "$TMP/base.ctok" && echo yes || echo no)" "yes"

echo "=== 3. Eval Perplexity ==="
ev_out=$($BIN eval "$TMP/train.txt" --model "$TMP/base.caim" --vocab "$TMP/base.ctok")
assert_eq "eval exit 0" "$?" "0"
assert_contains "eval perplexity" "$ev_out" "perplexity="

echo "=== 4. LoRA Fine-Tuning (Base Frozen) ==="
python3 -c 'print("User: What is Cluster? Assistant: Cluster is a fast native AI language. " * 15)' > "$TMP/ft.txt"
ft_out=$($BIN finetune "$TMP/ft.txt" --model "$TMP/base.caim" --vocab "$TMP/base.ctok" --rank 4 --steps 25 --lr 0.05 -o "$TMP/ft.caim")
assert_eq "finetune exit 0" "$?" "0"
echo "$ft_out"
assert_contains "lora frozen base" "$ft_out" "base frozen"
assert_eq "ft.caim saved" "$(test -s "$TMP/ft.caim" && echo yes || echo no)" "yes"

echo "=== 5. Text Generation ==="
gen_out=$($BIN generate --model "$TMP/ft.caim" --vocab "$TMP/base.ctok" -p "User: What is Cluster?" --max-tokens 20 --temp 0.0)
assert_eq "generate exit 0" "$?" "0"
echo "  Generated: $gen_out"
assert_contains "prompt echoed" "$gen_out" "User: What is Cluster?"

echo "=== 6. Full 4-Bit Tune + HuggingFace SafeTensors (BF16) + 7-Projection LoRA + Merge ==="
mkdir -p "$TMP/hf_tiny"
python3 - <<'PY'
import json, struct, random

cfg = {
    "vocab_size": 270,
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 32
}
with open("tests/tmp_out/hf_tiny/config.json", "w") as f:
    json.dump(cfg, f)

rng = random.Random(42)
def bf16_bytes(count):
    out = bytearray()
    for _ in range(count):
        f32 = struct.pack("<f", rng.uniform(-0.1, 0.1))
        out.extend(f32[2:4])
    return bytes(out)

tensors = [
    ("model.embed_tokens.weight", [270, 16]),
    ("model.norm.weight", [16]),
    ("lm_head.weight", [270, 16]),
]
for l in range(2):
    p = f"model.layers.{l}."
    tensors.extend([
        (p + "input_layernorm.weight", [16]),
        (p + "post_attention_layernorm.weight", [16]),
        (p + "self_attn.q_proj.weight", [16, 16]),
        (p + "self_attn.k_proj.weight", [8, 16]),
        (p + "self_attn.v_proj.weight", [8, 16]),
        (p + "self_attn.o_proj.weight", [16, 16]),
        (p + "mlp.gate_proj.weight", [32, 16]),
        (p + "mlp.up_proj.weight", [32, 16]),
        (p + "mlp.down_proj.weight", [16, 32]),
    ])

hdr = {}
payload = bytearray()
for name, shape in tensors:
    cnt = 1
    for d in shape: cnt *= d
    raw = bf16_bytes(cnt)
    hdr[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [len(payload), len(payload) + len(raw)]}
    payload.extend(raw)

hb = json.dumps(hdr).encode()
while len(hb) % 8 != 0: hb += b" "
with open("tests/tmp_out/hf_tiny/model.safetensors", "wb") as f:
    f.write(struct.pack("<Q", len(hb)) + hb + payload)

with open("tests/tmp_out/instruct.jsonl", "w") as f:
    for _ in range(12):
        f.write(json.dumps({"instruction": "What is Cluster?", "output": "Fast native AI language."}) + "\n")
PY

q_out=$($BIN tune "$TMP/instruct.jsonl" --weights-dir "$TMP/hf_tiny" --4bit --rank 4 --alpha 8.0 --seq 24 --steps 15 --lr 0.04 -o "$TMP/merged.safetensors")
assert_eq "tune exit 0" "$?" "0"
echo "$q_out"
assert_contains "tune 4bit active" "$q_out" "4bit=1"
assert_contains "tune exported merged" "$q_out" "Merged 7-projection ClusterAdapter & exported SafeTensors"
assert_eq "merged.safetensors non-empty" "$(test -s "$TMP/merged.safetensors" && echo yes || echo no)" "yes"

echo "========================================"
echo "PASSED: $pass  FAILED: $fail"
if [ "$fail" -ne 0 ]; then
    exit 1
fi
echo "ALL CLUSTER-AI TESTS PASSED!"
