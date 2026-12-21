# `cluster-ai` — Complete Pure-Cluster AI Training, LoRA Fine-Tuning & Inference Kit

`cluster-ai` is a **95 KB** zero-dependency, end-to-end AI toolkit written in pure **Cluster** (`cl`) — from raw text tokenization all the way to Transformer pre-training, LoRA fine-tuning, evaluation, and text generation:

- **Built-in 64-bit BPE Tokenizer (`src/ai_tok.cl`)**: Trains a custom BPE vocabulary from your corpus and saves compact `.ctok` files.
- **Causal Transformer + LoRA Architecture (`src/ai_model.cl`)**: Token & positional embeddings, Causal Self-Attention (`Wq, Wk, Wv, Wo`), MLP residual block, LM head, and attachable rank-`r` **LoRA adapters**, persisted in binary `.caim` checkpoints.
- **Backprop + AdamW Trainer (`src/ai_train.cl`)**: Full analytical backpropagation, gradient clipping, cosine LR schedule, and AdamW optimizer for both pre-training (`train`) and frozen-base LoRA fine-tuning (`finetune`).
- **Evaluation & Inference (`src/ai_gen.cl`)**: Validation loss/perplexity (`eval`), greedy/temperature sampling (`generate`), and interactive `chat`.

---

## Quick Usage

```bash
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
