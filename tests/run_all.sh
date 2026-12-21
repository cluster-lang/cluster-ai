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
assert_contains "version output" "$v_out" "cluster-ai v1.0.0"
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

echo "========================================"
echo "PASSED: $pass  FAILED: $fail"
if [ "$fail" -ne 0 ]; then
    exit 1
fi
echo "ALL CLUSTER-AI TESTS PASSED!"
