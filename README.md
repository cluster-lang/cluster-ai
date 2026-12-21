# `cluster-ai` — Complete Pure-Cluster AI Training, LoRA Fine-Tuning & Inference Kit

`cluster-ai` v2.0.0 is a **221 KB** zero-dependency, end-to-end AI toolkit written in pure **Cluster** (`cl`) — replacing **PEFT LoRA + Unsloth** workflows with native execution:

- **HuggingFace `safetensors` (`BF16`/`F16`/`F32`) + `config.json` (`src/hf_loader.cl`)**: Loads real Llama/Qwen-style models directly and exports LoRA-merged weights back to `.safetensors`.
- **Full Llama/Qwen Architecture + 4-Bit QLoRA (`src/llama_model.cl`, `src/qlora_train.cl`)**: N-layer **RMSNorm**, **RoPE**, **Grouped-Query Attention (GQA)**, **SwiGLU MLP**, 4-bit block quantization (`--4bit`), gradient checkpointing, and LoRA adapters on **all 7 projections** (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`).
- **Instruction JSONL + Assistant-Only Loss Masking (`src/dataset.cl`)**: Formats Alpaca/ChatML JSONL datasets and masks prompt tokens so loss only optimizes assistant responses.
- **Built-in 64-bit BPE Tokenizer + Scratch Pre-Training (`src/ai_tok.cl`, `src/ai_train.cl`, `src/ai_gen.cl`)**: Train from scratch (`train`), fine-tune (`finetune` / `qlora`), evaluate perplexity (`eval`), and `generate` / `chat`.

---

## Quick Usage

```bash
# Full 4-bit QLoRA on a HuggingFace BF16 model + export merged SafeTensors
cluster-ai qlora instruct.jsonl --hf-dir ./hf_model --4bit --rank 8 --alpha 16 --steps 50 -o merged.safetensors

# 1. Train BPE tokenizer + Transformer LM from scratch (11 ms for 30 steps!)
cluster-ai train corpus.txt --vocab-size 320 --dim 32 --steps 60 -o base.caim --vocab-out base.ctok

# 2. Fine-tune only LoRA adapters on instruction/chat data (base frozen)
cluster-ai finetune instructions.txt --model base.caim --vocab base.ctok --rank 4 --steps 40 -o ft.caim

# 3. Evaluate perplexity
cluster-ai eval val.txt --model ft.caim --vocab base.ctok

# 4. Generate text or launch interactive chat
cluster-ai generate --model ft.caim --vocab base.ctok -p "User: What is Cluster?" --max-tokens 30
cluster-ai chat --model ft.caim --vocab base.ctok
```

---

## Building & Testing

```bash
# Build native Linux binary
cl build --llvm -O2 src/main.cl -o bin/cluster-ai

# Run full end-to-end training, LoRA finetuning & inference test suite
bash tests/run_all.sh
```

Cross-platform artifacts:
- Linux (`x86_64`): `bin/cluster-ai` (`95 KB`)
- Windows (`x86_64`): `bin/cluster-ai.exe` (`147 KB`)
- macOS (`arm64`): `dist/darwin-arm64/cluster-ai.o` (`110 KB`)

---

## License

Non-Commercial License — Copyright (c) 2026 `zk-mohammad` (`zk-mohammad@proton.me`). See [LICENSE](LICENSE).
