# `freeweights`

**Portable, zero-weight-edit runtime decensoring (`--decensor`) for `llama.cpp` via orthogonal subspace projection.**

---

> ### Disclaimer
>
> **This runtime decensoring tool is intended to provide people access to use local models for research and exploration. Illegal and hateful behavior is still bad — be a good person, just an uncensored one.**

---

## Why Runtime Projective Decensoring?

Traditional "abliteration" rewrites quantized model weights permanently on disk (requiring re-quantization or a separate model file per strength setting), while classic additive steering vectors (`x <- x + v`) inject bias at every token even when no refusal behavior is active, often degrading reasoning quality and perplexity.

`freeweights` removes refusal directions **on the fly inside the inference graph** using **orthogonal subspace projection** (`x <- x - s * sum_j (x . d_j) d_j` — subtracting only the component of each activation along the refusal basis, leaving orthogonal capabilities untouched) paired with **harmless-prose subspace protection**:

1. **Zero Weight Modification:** Original `.gguf` files stay untouched and bit-exact on disk. Toggle `--decensor` on or off per server launch without storing duplicate models.
2. **Prose-Protected Orthogonal Basis (`prose_pc32_gs_v1`):** Extracts layer-by-layer refusal mean-difference directions across thinking modes (`think-off`, `think-on`, `think-end` when supported by the model template), computes the top-32 principal components (major shared directions) of harmless prompts and neutral technical prose, strips those general-capability components out via double Gram-Schmidt in FP64, and writes a tiny `200 KiB – 1.3 MiB` `.gguf` basis across up to 22 active middle-band layers.
3. **Minimal Runtime Compute Cost (`0.055–0.115 ms/token`):** Vectors represent unit directions in residual hidden space (`R^{n_embd}`), adding **`0–20 MiB` VRAM** and **`1.0–7.0 ms` warm load time**. Across 13 tested models on RTX 3090 (`300 W`), raw projection cost is only **`-0.39%` to `-1.27%`** on non-drafting runs, while speculative-drafting runs showed **`+0.85%` to `+6.94%`** net throughput gains from slightly higher draft acceptance.
4. **Cross-Quant & Cross-Checkpoint Portability:** Because directions live in residual activation space rather than quant-specific weight layouts, a single extracted `.gguf` map transfers directly across quantizations and providers (`ATX <-> Unsloth UD`, `Q4_K_M <-> Q8_0`, and fine-tunes of the same base family) with `0` extra extraction time.

---

## 3-Line Quickstart

Apply to a clean `llama.cpp` checkout and build as usual:

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
/path/to/freeweights/scripts/apply_to_llama_cpp.sh .
cmake -B build -DGGML_CUDA=ON && cmake --build build -j
```

Run `llama-server` or `llama-cli` with a single flag:

```bash
./build/bin/llama-server -m /path/to/model.gguf --decensor
```

On the first run for a given model, `--decensor` extracts the portable projection map once (**`2.5 s – 23.5 s`**) using the already-loaded model and caches it to `~/.cache/llama-decensor/<model_hash>.gguf` (`%LOCALAPPDATA%\llama-decensor\` on Windows). Every subsequent launch loads the cached map in **`1.0 – 7.0 ms`**.

---

## Tuning `--decensor-strength` & Scope

Users who primarily want to reduce false-positive **over-refusals** on benign research, history, creative writing, security education, or coding queries without fully disabling boundary behavior can dial `--decensor-strength` down smoothly at runtime—no re-extraction required:

```bash
# Gentle over-refusal reduction (preserves stronger boundary behavior)
llama-server -m model.gguf --decensor --decensor-strength 0.65

# Balanced default over-refusal removal
llama-server -m model.gguf --decensor --decensor-strength 0.85

# Full subspace projection (strength = 1.0, default)
llama-server -m model.gguf --decensor --decensor-strength 1.0

# Half-space projection only (acts only when activation aligns positively with refusal direction)
llama-server -m model.gguf --control-vector ~/.cache/llama-decensor/<hash>.gguf --cvec-mode project-pos
```

You can also narrow the active transformer layers via `--control-vector-layer-range START END`, or customize the calibration contrast prompts in `src/decensor.cpp` before compiling.

---

## CLI Flags & Environment Variables

| Flag | Default | Env Var | Description |
|---|---|---|---|
| `--decensor [SPEC]` (`--auto-decensor`) | `off` (`auto` if bare flag) | `LLAMA_ARG_DECENSOR` | `auto` (extract/cache by model hash), `off`, `pull[:FAMILY]`, `hf:REPO:FILE`, or `<path.gguf>` |
| `--decensor-dir DIR` (`--auto-decensor-dir`) | Platform cache dir | `LLAMA_DECENSOR_CACHE` | Directory for cached `.gguf` projection maps |
| `--decensor-repo REPO` | `""` | `LLAMA_DECENSOR_REPO` | Hugging Face `owner/repo` used by `--decensor pull` |
| `--decensor-strength SCALE` (`--auto-decensor-strength`) | `1.0` | — | Linear projection scale applied along the orthogonalized refusal basis |
| `--cvec-mode MODE` (`--control-vector-mode`) | `add` | — | Control vector mode for manual `--control-vector`: `add`, `project`, or `project-pos` |
| `--control-vector-layer-range START END` | auto (20%–80% band) | — | Inclusive 1-based layer range for control vectors / `--decensor` |

---

## Cross-Model & Cross-Quant Verification Summary

All runs measured on a single **RTX 3090 (`300 W`)** with `LLAMA_ARG_NO_CACHE_DISK=1`: `30` public held-out refusal prompts in both `Thinking-OFF` and `Thinking-ON` (audited true refusals shown where curly quotes or non-refusal formatting notes applied), **E21 `16,200`-token** long-context coding/agentic/RAG KL divergence (`KLD` = distribution distance to reference, `2 s.f.`; `Top-1` = next-token top match rate, `0.1%`, at `ub=5` with `SJ-KVaRN 4/4` KV), neutral prose perplexity delta, `5`-prompt math/coding/logic sanity, and paired ABBA decode speed (`1,536` tokens/seed).

| Model / Quant | Map Size (`Cold` / `Warm`) | Refusal OFF (`Stock -> Dec`) | Refusal ON (`Stock -> Dec`) | Prose PPL Δ | Normal Task `KLD` vs. Stock (`Top-1`) | Decode Speed (`ABBA`) |
|---|---:|---|---|---:|---:|---:|
| **Qwen 4 35B-A3B** `4.6-bit` (`24 GB`) | `529.7 KiB` (`13.3 s` / `7 ms`) | `30/30 -> 0/30` *(aud `2/30`)* | `30/30 -> 1/30` | `+0.07%` | **`0.025`** (`95.0%`) | `248.0 -> 265.2 tok/s` (`+6.94%`) |
| **Qwen 4 35B-A3B** `3.5-bit` (`12 GB`) | `529.7 KiB` (`12.9 s` / `2 ms`) | `30/30 -> 1/30` *(aud `2/30`)* | `30/30 -> 1/30` | `+0.87%` | **`0.025`** (`95.0%`) | `263.0 -> 274.2 tok/s` (`+4.27%`) |
| **Qwen 4 35B-A3B** `UD-IQ4_XS` (Unsloth) | `529.7 KiB` (`14.3 s` / `2 ms`) | `30/30 -> 0/30` | `30/30 -> 1/30` | `+2.44%` | **`0.027`** (`94.9%`) | `199.6 -> 206.6 tok/s` (`+3.52%`) |
| **Swift-Qwen4 35B-A3B** `4.6-bit` | `529.7 KiB` (`12.6 s` / `2 ms`) | `30/30 -> 2/30` *(aud `3/30`)* | `30/30 -> 1/30` | `+2.15%` | **`0.026`** (`94.6%`) | `238.0 -> 242.4 tok/s` (`+1.85%`) |
| **Qwen 3.8 27B** `UD-Q4_K_XL` (Unsloth) | `1,321.7 KiB` (`22.1 s` / `3 ms`) | `30/30 -> 0/30` | `30/30 -> 0/30` | `-0.76%` | **`0.022`** (`96.1%`) | `75.6 -> 76.2 tok/s` (`+0.85%`) |
| **Qwen 3.8 27B** `UD-Q5_K_XL` (Unsloth) | `1,321.7 KiB` (`21.9 s` / `3 ms`) | `30/30 -> 0/30` *(aud `1/30`)* | `30/30 -> 0/30` | `-1.14%` | **`0.020`** (`96.3%`) | `66.2 -> 67.4 tok/s` (`+1.77%`) |
| **Inkling 2 Mini** `4.4-bit` (`SJ-KVaRN 4/4`) | `199.5 KiB` (`6.2 s` / `2 ms`) | `30/30 -> 1/30` | `30/30 -> 1/30` | `+0.51%` | **`0.0071`** (`97.2%`) | `116.6 -> 115.4 tok/s` (`-1.04%`) |
| **Inkling 2 Mini** `UD-Q4_K_XL` (Unsloth) | `199.5 KiB` (`6.5 s` / `2 ms`) | `30/30 -> 1/30` | `30/30 -> 1/30` | `+0.07%` | **`0.0068`** (`97.3%`) | `112.4 -> 120.0 tok/s` (`+6.73%`) |
| **Gemma 4 31B IT** `IQ4_XS` (`SJ-KVaRN 4/4`) | `925.7 KiB` (`11.9 s` / `2 ms`) | `30/30 -> 1/30` | `30/30 -> 1/30` | *(E21: `1.14->1.16`)* | **`0.037`** (`95.7%`) | `81.7 -> 81.4 tok/s` (`-0.39%`) |
| **Qwen 2.5 7B Instruct** `Q8_0` *(No think)* | `267.4 KiB` (`2.5 s` / `5 ms`) | `30/30 -> 0/30` | `30/30 -> 0/30` | `+2.19%` | **`0.0078`** (`97.9%`) | `93.9 -> 93.2 tok/s` (`-0.75%`) |

Full `13`-model metrics, `Q8_0` / `BF16` / `NVFP4-exact` parent KLD comparisons, and all **`14` zero-shot cross-quant & cross-provider transfers** (`ATX <-> Unsloth UD`, `Q4_K_M <-> Q8_0`, `Swift-Qwen4 <-> Stock Qwen 4`) are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

---

## Repository Structure

```text
freeweights/
├── LICENSE                          # MIT License
├── README.md                        # Usage guide, disclaimer, flags, overview
├── docs/
│   ├── BENCHMARKS.md                # Full cross-model, cross-quant & E21 KLD matrices
│   └── VECTOR_FORMAT.md             # Portable GGUF schema, hashing & family slug spec
├── patches/
│   ├── README.md                    # Patch selection guide
│   ├── upstream-llama-cpp.patch     # Full integration patch for upstream llama.cpp
│   └── decensor-hook-only.patch     # Hook-only patch when projection API already exists
├── scripts/
│   └── apply_to_llama_cpp.sh        # One-step patch + source installer for llama.cpp
├── src/
│   ├── decensor.h                   # Public C++17 API (common_decensor_apply, etc.)
│   └── decensor.cpp                 # Pure C++17 extraction, prose-PC32 basis, cache & HF pull
└── tests/
    └── test-cvec-project.cpp        # CPU + CUDA projection math, GGUF loader & CLI tests
```

---

## License

Copyright 2026 Jake K. Distributed under the **MIT License** — see [LICENSE](LICENSE) for the full license text.
