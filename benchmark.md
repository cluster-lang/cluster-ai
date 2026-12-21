# `cluster-ai` Benchmark & Feature Comparison

Measured on Linux (`x86_64`) comparing `cluster-ai v1.0.0` (`bin/cluster-ai`, **95 KB** native LLVM `-O2` binary, zero dependencies) against Python + PyTorch (`~2+ GB` runtime).

---

## 1. Real Measured Training & Cold-Start Performance

| Workload | Tool | Time | Binary / Runtime Size |
| :--- | :--- | :---: | :---: |
| **Cold Start (`--version`)** | **`cluster-ai` (Cluster)** | **~0.35 ms** | **95 KB (0 deps)** |
| Cold Start (`import torch`) | Python + PyTorch | ~800–1500 ms | ~2+ GB |
| **BPE Train + 30-Step Transformer Pre-Train (18,432 params)** | **`cluster-ai train`** | **11 ms total** (`loss 5.62 -> 0.48`) | **95 KB (0 deps)** |
| **25-Step LoRA Fine-Tuning (rank 4, 1,216 trainable params)** | **`cluster-ai finetune`** | **< 5 ms** (`loss 9.42 -> 2.69`) | **95 KB (0 deps)** |

---

## 2. Direct Feature Comparison

| Feature | `cluster-ai` | PyTorch + `transformers` + `peft` | `llm.c` (C) | `llama.cpp` (C++) |
| :--- | :---: | :---: | :---: | :---: |
| **Built-in BPE Tokenizer Trainer (`.ctok`)** | ✅ | ❌ (needs `tokenizers`) | ❌ (external Python) | ⚠️ (GGUF vocab) |
| **Causal Self-Attention Transformer + MLP** | ✅ | ✅ | ✅ | ✅ (inference focus) |
| **Analytical Backprop + AdamW + Cosine LR** | ✅ | ✅ | ✅ | ❌ |
| **LoRA Fine-Tuning (Frozen Base + Rank-R Adapters)** | ✅ | ✅ (needs `peft`) | ❌ | ⚠️ (limited) |
| **Eval Perplexity + Temperature/Greedy Generation + Chat** | ✅ | ✅ | ⚠️ | ✅ |
| **Single Zero-Dependency Tiny Binary** | ✅ (**95 KB**) | ❌ (**2+ GB**) | ⚠️ (needs CUDA/C build) | ❌ (~5–15 MB) |
