# Basalt-Ampere (`sm_86` / `sm_80`) Benchmarks

Community-measured throughput runs on NVIDIA Ampere GPUs (`sm_86` and `sm_80`). All numbers below are real measured runs with GPU, driver, and flags recorded so results stay comparable across releases.

## Qwen4-35B-A3B — Single RTX 3090 (24 GB, `sm_86`)

65K context; Basalt-Ampere ran with DFlash 2 and `--vision dynamic`, while `llama.cpp` ran with MTP n2 and no mmproj loaded.

| Quant | Engine | Decode Avg | Think Decode | Peak Coding | Prefill (1K / 23K) | 4-Stream Conc. | Vision | VRAM / RAM |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **UD-IQ3_XXS** | `llama.cpp` (MTP n2) | 151.5 t/s | 171.3 t/s | — | 4,609 / 4,666 t/s | — | 40/50 | 20.4 GB VRAM |
| **UD-IQ3_XXS** | **Basalt-Ampere (DFlash 2)** | **220.0 t/s (+45%)** | **369.1 t/s (2.15×)** | **301 t/s** | **5,726 / 6,112 t/s (+31%)** | **291.9 t/s** | **42/50** | **21.9 GB VRAM (100% VRAM)** |
| **UD-Q3_K_XL** | `llama.cpp` (MTP n2) | 153.8 t/s | 189.0 t/s | — | 4,709 / 3,838 t/s | — | 39/50 | 22.4 GB VRAM |
| **UD-Q3_K_XL** | **Basalt-Ampere (DFlash 2)** | **162.3 t/s (+6%)** | **253.8 t/s (+34%)** | — | **5,547 / 6,042 t/s (+57%)** | **235.5 t/s** | **42/50** | **23.6 GB VRAM + 0.9 GB RAM** |

## Mistral 5 Nano — Single RTX 3090 (24 GB, `sm_86`)

Community A/B measurements on `ampere-sm86` (`dense_f16` + int8 MXFP4 expert path, prior to `#85`'s single-card `sparse_down` improvement):

| GPU / Power Cap | Driver / CUDA | Setup | Prefill | Warm Decode | Contributor |
|---|---|---|---:|---:|---|
| RTX 3090 (390 W) | 580.196.07 / nvcc 13.5 | `-p 16384 --max-context 32768 --kv fp8 --spec 4 --vision --expert-cache 4900` | **4,483 t/s** (16K) | — | `@anttttti` |
| RTX 3090 (300 W) | 620.85 | `--kv int8`, auto cache, ctx 262K | ~3,500–3,600 t/s | **127.3 t/s** (100K) / **123.5 t/s** (200K) | `@s1arsky` |

## Submitting Your Ampere Run

Have an RTX 3080, RTX 3090 (single or dual), RTX A4000 / A5000 / A6000, or A100 / A30 (`sm_80`)? Open a PR updating this page (or post in [Issues](https://github.com/dunkman/Basalt-Ampere/issues)) with:
- Exact GPU(s), power limit, driver version, CUDA toolkit, and OS
- Commit hash or release tag (e.g., `v0.11.0-ampere.1`)
- Model pack + exact CLI flags (`--kv`, `--max-context`, `--spec`, `--gpu-mode`, `--vision`)
- Prefill and decode throughput (`tok/s`) plus VRAM / RAM usage
