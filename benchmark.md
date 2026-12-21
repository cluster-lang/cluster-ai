# `cluster-ai` Benchmark & Feature Comparison

Verified across **Linux (`x86_64`)**, **NVIDIA GeForce GT 610 (Fermi `NVD9`, 2 GB DDR3)** via OpenGL 4.3 SSBO, and **Kaggle NVIDIA Tesla T4 (15 GB VRAM)** via headless OpenCL (`cluster-ai v2.0.0`, zero external runtime dependencies).

---

## 1. Real Measured GPU & Cold-Start Performance

| Workload | Device / Runner | Core Time | Total Wall-Clock |
| :--- | :--- | :---: | :---: |
| **Small 4-Bit Tune (`dim=32`, 25 steps + merge)** | **`cluster-ai tune --gpu` (Tesla T4)** | **`185 ms`** | **`731.3 ms`** |
| Scratch Transformer (`40` steps, `26,880` params) | **`cluster-ai train --gpu` (Tesla T4)** | **`202–232 ms`** | **`1,873–1,910 ms`** |
| Tiny 2-Layer MLP (`25` steps) | PyTorch (`cuda` on Tesla T4) | `5,745.2 ms` | `13,248.2 ms` (`~7.5 s` startup) |
| **`Qwen2.5-0.5B-Instruct` 4-Bit Tune (24 layers, `dim=896`, 4 steps + `8.5M` adapter)** | **`cluster-ai tune --gpu` (Tesla T4)** | **`11.47–12.27 s`** | **`26.50–27.87 s`** *(incl. 151k `tokenizer.json` + SafeTensors GPU quantize)* |
| **Legacy GT 610 Scaling (`0.6M` → `136M` params)** | **`cluster-ai tune --gpu` (GT 610)** | **`0.34 s` (`0.6M`) → `22.33 s` (`136M`)** | PyTorch / Unsloth / `llm.c`: Unsupported on `sm_21` |

---

## 2. Direct Feature Comparison

| Feature | `cluster-ai` | PyTorch + `transformers` + `peft` | Unsloth | `llm.c` (C/CUDA) |
| :--- | :---: | :---: | :---: | :---: |
| **SafeTensors (`BF16`/`F16`/`F32`, Single & Sharded) + Export** | ✅ | ✅ | ✅ | ⚠️ |
| **N-Layer Transformer (RMSNorm, RoPE, GQA, SwiGLU, QKV Bias)** | ✅ | ✅ | ✅ | ✅ |
| **4-Bit `ClusterQ4` + 7-Projection `ClusterAdapter`** | ✅ | ✅ | ✅ | ❌ |
| **Universal GPU (Headless OpenCL + Legacy OpenGL 4.3 GT 610)** | ✅ | ❌ (`sm_21` dropped) | ❌ | ❌ |
| **Built-in `.ctok` BPE Trainer + Streaming `tokenizer.json`** | ✅ | ❌ (`tokenizers`) | ❌ | ❌ |
| **Zero External Runtime Dependencies** | ✅ (`~507 KB` total) | ❌ (multi-GB) | ❌ (multi-GB) | ⚠️ (CUDA SDK) |
