# `cluster-ai` Benchmark & Feature Comparison

Measured on Linux (`x86_64`) comparing `cluster-ai v2.0.0` (`bin/cluster-ai`, **221 KB** native binary, zero dependencies) against Python + PyTorch + Unsloth/PEFT (`~2+ GB` runtime).

---

## 1. Real Measured Training & Cold-Start Performance

| Workload | Tool | Time | Binary / Runtime Size |
| :--- | :--- | :---: | :---: |
| **Cold Start (`--version`)** | **`cluster-ai` (Cluster)** | **~0.35 ms** | **221 KB (0 deps)** |
| Cold Start (`import torch`) | Python + PyTorch | ~800–1500 ms | ~2+ GB |
| **BPE Train + 30-Step Transformer Pre-Train (18,432 params)** | **`cluster-ai train`** | **33 ms total** (`loss 5.62 -> 0.48`) | **221 KB (0 deps)** |
| **4-Bit QLoRA (2-Layer Llama BF16, All-7-Proj LoRA, 15 Steps + SafeTensors Merge)** | **`cluster-ai qlora --4bit`** | **26 ms total** | **221 KB (0 deps)** |

---

## 2. Direct Feature Comparison

| Feature | `cluster-ai` | PyTorch + `transformers` + `peft` | `llm.c` (C) | `llama.cpp` (C++) |
| :--- | :---: | :---: | :---: | :---: |
| **HuggingFace `safetensors` (`BF16`/`F16`/`F32`) + Merge Export** | ✅ | ✅ | ⚠️ | ⚠️ |
| **N-Layer Llama/Qwen (RMSNorm, RoPE, GQA, SwiGLU)** | ✅ | ✅ | ✅ | ✅ |
| **4-Bit QLoRA + All-7-Projection LoRA (`q,k,v,o,gate,up,down`)** | ✅ | ✅ (`peft`/`bitsandbytes`) | ❌ | ❌ |
| **Gradient Checkpointing + Assistant-Only Loss Masking** | ✅ | ✅ | ❌ | ❌ |
| **Built-in BPE Tokenizer Trainer (`.ctok`)** | ✅ | ❌ (needs `tokenizers`) | ❌ (external Python) | ⚠️ (GGUF vocab) |
| **Single Zero-Dependency Tiny Binary** | ✅ (**221 KB**) | ❌ (**2+ GB**) | ⚠️ (needs CUDA/C build) | ❌ (~5–15 MB) |
