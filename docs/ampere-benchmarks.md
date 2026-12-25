# Basalt-Ampere (`sm_86` / `sm_80`) Benchmarks

Community-measured throughput runs on NVIDIA Ampere GPUs (`sm_86` and `sm_80`). All numbers below are real measured runs with GPU, driver, and flags recorded so results stay comparable across releases.

## `v0.11.0` Multi-Model Suite — Single RTX 3090 (24 GB, `sm_86`)

Measured on `ampere-sm86` (`v0.11.0` + `#83` Muse Glimmer NVFP4 & `#85` single-card `sparse_down`), single NVIDIA GeForce RTX 3090 (400 W power limit, driver `595.112.07`, CUDA 13.5), AVX2 host with 61 GiB RAM:

```sh
basalt-bench --model <pack.basalt> --gpu 0 -p 16384 -t conv,struct,prose --seed 1 -- --kv int8
```

| Model / Pack | Loaded | 16K Prefill | `conv` Decode | `struct` Decode | `prose` Decode | Accept (`conv` / `struct` / `prose`) | Draft Len (`conv` / `struct` / `prose`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Muse-Glimmer-1.5-30B `NVFP4`** *(DFlash 2, 100% VRAM)* | 16.3 GiB | **1,122 t/s** | **127 t/s** | **649 t/s** | **85 t/s** | 21.1% / 96.8% / 11.9% | 14.87 / 32.31 / 14.95 |
| **Qwen4-35B-A3B `NVFP4`** *(DFlash 2)* | 23.2 GiB | **4,012 t/s** | **250 t/s** | **512 t/s** | **205 t/s** | 64.6% / 94.2% / 58.7% | 2.51 / 6.78 / 1.47 |
| **Qwen4-35B-A3B `UD-IQ3_XXS`** *(DFlash 2, 100% VRAM)* | 20.2 GiB | **4,522 t/s** | **256 t/s** | **476 t/s** | **225 t/s** | 66.1% / 95.0% / 63.0% | 2.40 / 6.81 / 1.74 |
| **Qwen4-35B-A3B `UD-Q3_K_XL`** *(DFlash 2)* | 21.9 GiB | **6,459 t/s** | **254 t/s** | **465 t/s** | **209 t/s** | 66.0% / 95.0% / 59.4% | 2.43 / 6.81 / 1.54 |
| **Qwen4-35B-A3B `UD-Q4_K_M`** *(DFlash 2, VRAM + RAM)* | 26.3 GiB | **4,132 t/s** | **206 t/s** | **396 t/s** | **187 t/s** | 68.3% / 93.3% / 62.9% | 2.45 / 6.77 / 1.88 |
| **Mistral 5 Nano `MXFP4`** *(MTP, 24 GB VRAM + RAM + 5.2 GiB SSD)* | 46.8 GiB | **1,491 t/s** | **49 t/s** | **240 t/s** | **47 t/s** | 50.9% / 95.4% / 43.7% | 1.67 / 16.83 / 1.59 |

> Note: On the 61 GiB host above, Mistral 5 Nano spilled 5.2 GiB of cold experts to SSD. On machines with `>= 64 GiB` free RAM (no SSD spill), single-card RTX 3090 prefill and decode are substantially faster (see community runs below).

## Qwen4-35B-A3B (`llama.cpp` vs. Basalt-Ampere) — Single RTX 3090 (24 GB, `sm_86`)

65K context; Basalt-Ampere ran with DFlash 2 and `--vision dynamic`, while `llama.cpp` ran with MTP n2 and no mmproj loaded.

| Quant | Engine | Decode Avg | Think Decode | Peak Coding | Prefill (1K / 23K) | 4-Stream Conc. | Vision | VRAM / RAM |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **UD-IQ3_XXS** | `llama.cpp` (MTP n2) | 151.5 t/s | 171.3 t/s | — | 4,609 / 4,666 t/s | — | 40/50 | 20.4 GB VRAM |
| **UD-IQ3_XXS** | **Basalt-Ampere (DFlash 2)** | **220.0 t/s (+45%)** | **369.1 t/s (2.15×)** | **301 t/s** | **5,726 / 6,112 t/s (+31%)** | **291.9 t/s** | **42/50** | **21.9 GB VRAM (100% VRAM)** |
| **UD-Q3_K_XL** | `llama.cpp` (MTP n2) | 153.8 t/s | 189.0 t/s | — | 4,709 / 3,838 t/s | — | 39/50 | 22.4 GB VRAM |
| **UD-Q3_K_XL** | **Basalt-Ampere (DFlash 2)** | **162.3 t/s (+6%)** | **253.8 t/s (+34%)** | — | **5,547 / 6,042 t/s (+57%)** | **235.5 t/s** | **42/50** | **23.6 GB VRAM + 0.9 GB RAM** |

## Mistral 5 Nano — High-RAM Single RTX 3090 Community Runs

Community measurements on `ampere-sm86` (`dense_f16` + int8 MXFP4 expert path, zero SSD spill):

| GPU / Power Cap | Driver / CUDA | Setup | Prefill | Warm Decode | Contributor |
|---|---|---|---:|---:|---|
| RTX 3090 (390 W) | 580.196.07 / nvcc 13.5 | `-p 16384 --max-context 32768 --kv fp8 --spec 4 --vision --expert-cache 4900` | **4,483 t/s** (16K) | — | `@anttttti` |
| RTX 3090 (300 W) | 620.85 | `--kv int8`, auto cache, ctx 262K | ~3,500–3,600 t/s | **127.3 t/s** (100K) / **123.5 t/s** (200K) | `@s1arsky` |

## Submitting Your Ampere Run

Have an RTX 3080, RTX 3090 (single or dual), RTX A4000 / A5000 / A6000, or A100 / A30 (`sm_80`)? Open a PR updating this page (or post in [Issues](https://github.com/dunkman/Basalt-Ampere/issues)) with:
- Exact GPU(s), power limit, driver version, CUDA toolkit, and OS
- Commit hash or release tag (e.g., `v0.11.0-ampere.1`)
- Model pack + exact CLI flags (`--kv`, `--max-context`, `--spec`, `--gpu-mode`, `--vision`)
- `basalt-bench` output (prefill & decode `tok/s`, acceptance, VRAM / RAM usage)
