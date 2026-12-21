# `cluster-ai` — Pure-Cluster AI Training, 4-Bit Adapter Tuning & Inference Kit

> **Status:** This project is under active development — new features will be continuously added over time, and it is **ready for testing and real-world use**.

`cluster-ai` v2.0.0 is a zero-dependency, end-to-end AI toolkit written in pure **Cluster** (`cl`) with universal GPU acceleration (**Headless OpenCL** for Tesla T4/P100/AMD/Intel + **OpenGL 4.3 SSBO** for legacy GPUs like NVIDIA GeForce GT 610):

- **Pretrained SafeTensors & Sharded Weights (`src/cl_weights.cl`)**: Streaming `BinBuf` loader for single `model.safetensors` and sharded `model.safetensors.index.json` (`BF16`/`F16`/`F32`), QKV bias support, and merged or `--adapter-only` SafeTensors export.
- **Cluster Transformer Architecture & 4-Bit Tuning (`src/cl_arch.cl`, `src/cl_tune.cl`)**: N-layer **RMSNorm**, **RoPE**, **Grouped-Query Attention (GQA)**, **SwiGLU MLP**, 4-bit `ClusterQ4` quantization (`--4bit`), gradient checkpointing, warmup + cosine LR, `--grad-clip`, `--grad-accum`, and **7-projection `ClusterAdapter`** (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`).
- **Universal GPU Engine (`src/cl_gpu.cl`)**: Persistent VRAM caching, on-GPU `cl_bf16_to_q4_t` quantization, `cl_bf16_to_f32_pair` projection upload, fused `cl_gemm_q4` / `cl_gemm_q4_bt`, and in-VRAM `151k`-vocab `cl_softmax_ce`.
- **Dual Tokenizer (`src/ai_tok.cl`)**: Native `.ctok` BPE trainer + streaming `O(N)` `tokenizer.json` loader with exact HuggingFace IDs and GPT-2 byte-level BPE (`Ġ`/`Ċ`).
- **Instruction, Multi-Turn Chat & ShareGPT Datasets (`src/dataset.cl`)**: Prompt-masked JSONL loader supporting `instruction`/`output`, OpenAI `messages`, and ShareGPT `conversations`.
- **Scratch Pre-Training & Inference (`src/ai_train.cl`, `src/ai_gen.cl`)**: `train`, `finetune`, `tune`, `eval`, `generate`, and `chat` (supporting both `.caim` and `--weights-dir` + `--adapter`).

---

## Quick Usage

```bash
# 4-bit ClusterAdapter tuning on pretrained weights (with --gpu and --adapter-only)
cluster-ai tune instruct.jsonl --weights-dir ./qwen05b --4bit --adapter-only --seq 32 --rank 4 --steps 4 --lr 0.0005 --grad-clip 1.0 --grad-accum 2 --gpu -o adapter.safetensors

# Evaluate or generate directly from pretrained weights + trained ClusterAdapter
cluster-ai eval val.txt --weights-dir ./qwen05b --adapter adapter.safetensors --4bit --gpu
cluster-ai generate --weights-dir ./qwen05b --adapter adapter.safetensors --4bit --max-tokens 16 -p "What is Cluster?" --gpu

# 1. Train .ctok BPE tokenizer + .caim Transformer LM from scratch
cluster-ai train corpus.txt --vocab-size 320 --dim 32 --steps 60 -o base.caim --vocab-out base.ctok

# 2. Fine-tune ClusterAdapter on a .caim model (base frozen)
cluster-ai finetune instructions.txt --model base.caim --vocab base.ctok --rank 4 --steps 40 -o ft.caim

# 3. Evaluate, generate, or chat with .caim models
cluster-ai eval val.txt --model ft.caim --vocab base.ctok
cluster-ai generate --model ft.caim --vocab base.ctok -p "User: What is Cluster?" --max-tokens 30
cluster-ai chat --model ft.caim --vocab base.ctok
```

---

## Building & Testing

```bash
# Build native binary
cl build src/main.cl -o bin/cluster-ai

# Run full test suite
bash tests/run_all.sh
```

---

## License

Non-Commercial License — Copyright (c) 2026 `zk-mohammad` (`zk-mohammad@proton.me`). See [LICENSE](LICENSE).
