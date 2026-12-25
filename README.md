<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-ampere-lockup-dark.png"><img src="assets/basalt-ampere-lockup-light.png" alt="Basalt-Ampere (sm_86 / sm_80)" width="520"></picture></p>

**Basalt-Ampere** is the community NVIDIA Ampere (`sm_86` — RTX 3090, RTX 3080, RTX A4000/A6000, etc., and `sm_80` — A100 / A30) fork of [KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) (`main`, synced through `v0.11.0-ada.1`), built on upstream [Basalt](https://github.com/jesdga95/basalt). It is a local inference engine for large language models: **Qwen3.8-Flash-Next**, **DeepSeek-V4.1-Flash**, **Qwen3.8-27B**, **Qwen4-35B-A3B**, **Qwen3.6-35B-A3B**, **Hy4-flash**, **Inkling 2 Mini**, **ERNIE-5.5-Flash**, **Gemma 4**, **GLM-5.3-Flash**, **Mistral 5 Nano** and **Muse Glimmer 1.5** — every model family builds cleanly under `-DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=all` (and `-DCMAKE_CUDA_ARCHITECTURES=80` for A100/A30). It runs on an NVIDIA Ampere (`sm_86`/`sm_80`) or Ada Lovelace GPU (`sm_89`, RTX 40-series) on Linux and Windows x64, with what does not fit in VRAM (the experts of a mixture-of-experts model) in system RAM, and optionally on more GPUs. The server speaks the OpenAI and Anthropic APIs.

Thanks to **Sudoeste** for suggesting publishing standalone `sm_86` as its own fork!

<p align="center"><img src="docs/img/frontend-ampere.gif" alt="Basalt-Ampere v0.11.0 web UI streaming live on RTX 3090" width="760"></p>

Ampere (`sm_86`) issues and benchmarks: [dunkman/Basalt-Ampere Issues](https://github.com/dunkman/Basalt-Ampere/issues) · [Ampere Benchmarks](docs/ampere-benchmarks.md). Ada (`sm_89`) fork: [KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada). Upstream project: [basaltllm.com](https://basaltllm.com) and [Discord](https://discord.gg/HMakYWw9G6).

## RTX 3090 (24 GB, `sm_86`) Benchmarks: `llama.cpp` vs. Basalt-Ampere

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/ampere-bench-dark.png"><img src="assets/ampere-bench-light.png" alt="RTX 3090 Qwen4-35B-A3B Benchmarks: llama.cpp vs Basalt-Ampere" width="760"></picture></p>

Measured standalone on a single NVIDIA RTX 3090 (24 GB) running **Qwen4-35B-A3B** (65K context, `--vision dynamic` enabled on Basalt-Ampere; `llama.cpp` ran without mmproj loaded):

| Model Quant | Engine | Decode Avg | Think Decode | Prefill (1K / 23K) | 4-Stream Conc. | Vision | VRAM / RAM |
|---|---|---:|---:|---:|---:|---:|---|
| **UD-IQ3_XXS** | `llama.cpp` (MTP n2) | 151.5 t/s | 171.3 t/s | 4,609 / 4,666 t/s | — | 40/50 | 20.4 GB VRAM |
| **UD-IQ3_XXS** | **Basalt-Ampere (DFlash 2)** | **220.0 t/s (+45%)** | **369.1 t/s (2.15×)** | **5,726 / 6,112 t/s (+31%)** | **291.9 t/s** | **42/50** | **21.9 GB VRAM (100% VRAM)** |
| **UD-Q3_K_XL** | `llama.cpp` (MTP n2) | 153.8 t/s | 189.0 t/s | 4,709 / 3,838 t/s | — | 39/50 | 22.4 GB VRAM |
| **UD-Q3_K_XL** | **Basalt-Ampere (DFlash 2)** | **162.3 t/s (+6%)** | **253.8 t/s (+34%)** | **5,547 / 6,042 t/s (+57%)** | **235.5 t/s** | **42/50** | **23.6 GB VRAM + 0.9 GB RAM** |

- **Peak coding throughput:** `UD-IQ3_XXS` reaches **301 t/s** on coding prompts with DFlash 2 while staying 100% resident in 24 GB VRAM alongside 65K context and dynamic vision.

### `v0.11.0` Multi-Model Benchmarks on Single RTX 3090 (24 GB, `sm_86`)

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/ampere-models-dark.png"><img src="assets/ampere-models-light.png" alt="RTX 3090 v0.11.0 Multi-Model Benchmarks" width="760"></picture></p>

Standardized cold runs with `basalt-bench -p 16384 -t conv,struct,prose --seed 1 -- --kv int8` on a single RTX 3090 (400 W, driver `595.112.07`, AVX2 host with 61 GiB RAM):

| Model / Pack | Loaded | 16K Prefill | `conv` Decode | `struct` Decode | `prose` Decode | Accept (`conv` / `struct`) |
|---|---:|---:|---:|---:|---:|---:|
| **Muse-Glimmer-1.5-30B `NVFP4`** *(DFlash 2, 100% VRAM)* | 16.3 GiB | **1,122 t/s** | **127 t/s** | **649 t/s** | **85 t/s** | 21.1% / 96.8% |
| **Qwen4-35B-A3B `NVFP4`** *(DFlash 2)* | 23.2 GiB | **4,012 t/s** | **250 t/s** | **512 t/s** | **205 t/s** | 64.6% / 94.2% |
| **Qwen4-35B-A3B `UD-IQ3_XXS`** *(DFlash 2, 100% VRAM)* | 20.2 GiB | **4,522 t/s** | **256 t/s** | **476 t/s** | **225 t/s** | 66.1% / 95.0% |
| **Qwen4-35B-A3B `UD-Q3_K_XL`** *(DFlash 2)* | 21.9 GiB | **6,459 t/s** | **254 t/s** | **465 t/s** | **209 t/s** | 66.0% / 95.0% |
| **Qwen4-35B-A3B `UD-Q4_K_M`** *(DFlash 2, VRAM + RAM)* | 26.3 GiB | **4,132 t/s** | **206 t/s** | **396 t/s** | **187 t/s** | 68.3% / 93.3% |
| **Mistral 5 Nano `MXFP4`** *(MTP, VRAM + RAM + 5.2 GiB SSD)* | 46.8 GiB | **1,491 t/s** | **49 t/s** | **240 t/s** | **47 t/s** | 50.9% / 95.4% |

- **More Ampere (`sm_86` / `sm_80`) benchmarks:** See [docs/ampere-benchmarks.md](docs/ampere-benchmarks.md) for full run details, Mistral 5 Nano warm-decode/high-RAM numbers, and how to submit runs from 3080 / 3090 / A4000 / A6000 / A100 cards.
- **Ampere (`sm_86` / `sm_80`) notes & highlights:**
  - Standard GGUF-converted packs (`UD-IQ3_XXS`, `UD-Q3_K_XL`, `UD-Q4_K_M`, `Q8_0`, etc.), NVFP4 (`fp4_dense` / `moe_fp4` via FP16 MMA), official NVFP4 `hc_fp8` packs (BF16 materialisation + `e4m3::mma_scaled`), STQ-Trellis (`v8`) packs, FP8 prefill, and `mxfp8` MoE experts are all supported on Ampere.
  - **`v0.11.0-ampere.1` & latest `ampere-sm86` highlights:** synced to upstream `v0.11.0` / `Basalt-Ada v0.11.0-ada.1` with restored Looped-Qwen4 (`--loop` / `--loop-depth`), Muse Glimmer 1.5 NVFP4 & STQ-Trellis support (with `sm_86` shared-memory block sizing), Mistral 5 Nano single-card `sm_86` sparse column-major MXFP4 `W_down` prefill and TP=2 prefill scan fixes, loop-free FP8 E4M3 -> FP16/FP32 conversion below `sm_89` (**+17–19%** Qwen4-35B-A3B NVFP4 decode and **+20–31%** Mistral 5 Nano decode on RTX 3090), standalone **`sm_80` (A100/A30)** source builds, and single-request `--profile` GPU stage reporting for Qwen4 + DFlash 2.
  - Hardware-only FP8/FP4/TMA/cluster fast paths remain gated to Ada/Blackwell (`sm_89+`/`sm_120+`), with fast software/FP16/BF16/int8 tensor-core paths on Ampere.
  - For mixed Ada/Blackwell main GPU + Ampere peer tiers, build with `-DCMAKE_CUDA_ARCHITECTURES=89 -DPEER_AMPERE=ON` (also upstream in `KurrynDev13/Basalt-Ada`).
  - The **`ampere-sm86`** branch is the default branch of this repo; **`main`** stays synced to upstream `KurrynDev13/Basalt-Ada`.

## What Basalt-Ada & Basalt-Ampere Add Over Upstream

- **Standalone `sm_86` (Ampere) & native `sm_89` (Ada) CUDA kernels:** `hc_fused` `cp.async` fast paths, NVFP4 FP16-MMA / MMQ prefill, wide `Q8_0`/`Q6_K`/`Q5_K`/`Q4_K` decode, `Q6_K` AVX2 CPU offload, and `Q4_1`/`Q4_0` PLE table decode.
- **Hybrid `k8v4` paged KV streaming:** `--kv k8v4 --kv-resident` to fit long context on 8 GB to 16 GB cards.
- **MTP expert LRU cache:** RAM-backed MTP experts with a hot VRAM LRU cache on `<= 16 GiB` GPUs.
- **Memory trim (`POST /v1/trim` & `TRIM`):** Working-set and conversation trim command plus trim-before-stop grace window at RAM critical on Windows.
- **Legacy pack backfill (`--legacy-pack`) & converter guards:** `tools/convert/convert.py --legacy-pack`, `--compat-bf16` Q8_0 projections, `--ignore-meta`, and `dflash2/data` compatibility.

## Requirements

- Linux x86-64 with AVX2, or Windows 10 1903+ x64, with an NVIDIA Ampere GPU (`sm_86` RTX 30-series / RTX A-series, or `sm_80` A100 / A30) or Ada Lovelace GPU (`sm_89`, RTX 40-series) ([platforms](docs/platforms.md)).
- An NVIDIA driver of the R580 branch or newer, and the CUDA 13 toolkit (or its cuBLAS package): Basalt loads cuBLAS at run time.
- To build: CMake 3.30+ with Ninja and GCC 13+ on Linux, or Visual Studio 2022+ with its C++ workload on Windows.
- Enough system RAM for the experts that do not fit in VRAM.
- The prebuilt Linux archives need glibc 2.38 and a libstdc++ with `GLIBCXX_3.4.32` (GCC 13's), so they do not run on Ubuntu 22.04 (glibc 2.35). Build from source or use the container image there ([platforms](docs/platforms.md#release-archives)).
- For the v0.9.0 Windows archives, install the
  [Visual C++ v14 Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)
  matching the archive (x64 or Arm64). Without it, even `basalt.exe doctor` can exit silently with `0xC0000135`.
  Current source builds link the MSVC runtime statically by default.

## Quick start (Ampere `sm_86` / `sm_80`)

Either unpack a prebuilt `sm_86` archive (Linux and Windows x64) from a
[Basalt-Ampere release](https://github.com/dunkman/Basalt-Ampere/releases) and make the server's Python environment in its folder with
[uv](https://docs.astral.sh/uv/getting-started/installation/):

```sh
cd basalt-v0.11.0-ampere.1-linux-x64
uv sync                                 # .venv with the packages uv.lock pins, and a Python 3.12+ if the machine has none
```

Or build from source (use `-DCMAKE_CUDA_ARCHITECTURES=80` for A100/A30), which also makes `.venv` (and fetches uv when it is not installed):

```sh
git clone https://github.com/dunkman/Basalt-Ampere && cd Basalt-Ampere
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=all
cmake --build build                     # bin/basalt, bin/basalt-bench, bin/basalt-vision
                                        # Windows: from an x64 VS 2022+ Developer prompt ([platforms](docs/platforms.md#building-on-windows))
                                        # -DBASALT_MODELS is required: all, or specific models such as -DBASALT_MODELS=qwen4exp
```

Optional, to build only specific models (or use `80` for `sm_80` A100/A30, or `89 -DPEER_AMPERE=ON` for an Ada main card + Ampere peer tiers):

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=qwen4exp,mistral5
cmake --build build
```

Then check the machine. `basalt doctor` names each missing piece (driver, GPU, cuBLAS, Python packages) in one line with
its fix, and `basalt serve` runs the same checks before it starts. The Windows archive needs the CUDA 13 cuBLAS DLLs at
run time: download a CUDA 13 `libcublas` zip from NVIDIA's redist folder
(`https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/`, or `windows-arm64/` on Arm64)
and copy `bin\x64\cublas64_13.dll` and `bin\x64\cublasLt64_13.dll` (`bin\arm64\` on Arm64) beside `basalt.exe` (or put
that folder on `PATH`), or install the CUDA 13 toolkit; `doctor` names the cuBLAS DLL it could not load:

```sh
bin/basalt doctor
```

On Windows, run `.\bin\basalt.exe doctor` from PowerShell.

If you serve from a config file, run `bin/basalt doctor --config basalt_config.json` with the same file.
This checks the configured host, port and model paths. A bare `doctor` checks the default port 8080.

This example uses one Ampere card. From the Basalt-Ampere folder, download the [Qwen4 NVFP4 pack](docs/models/qwen4-35b-a3b.md):

```sh
uv tool run --from huggingface-hub hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

`uv tool run` runs the Hugging Face CLI in a separate Python environment. If CMake fetched `uv` during a source build,
replace `uv` in the command with the executable path printed after `made by` in the configure output. Quote the path if it
contains spaces. In PowerShell, use `& "<path-to-uv.exe>" tool run ...`.

Put the settings in `basalt_config.json`:

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen4-35B-A3B-NVFP4.basalt", "alias": "qwen4", "gpu": 0, "kv": "int8", "max-context": 8192 }],
  "server": { "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

On Windows, start it with `.\bin\basalt.exe serve --config basalt_config.json`. The console logs `loaded` when the weights are ready. A client can check the `loaded` field at `http://127.0.0.1:8080/health`.

Send the first message with the OpenAI-compatible API:

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
```

In PowerShell:

```powershell
$body = '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
(Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

See [configuration](docs/configuration/index.md) and [example configurations](docs/configuration/examples.md) for other context sizes and multi-GPU setups.
The server's own API reference is at `/openapi.json`, rendered as Swagger UI at `/docs` and ReDoc at `/redoc` ([api](docs/api.md)).

## Models

| Model | Context | Drafter | Images | Pack | Precision |
|---|---|---|---|---|---|
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [precision](docs/precision/qwen38-flash-next.md) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) ([STQ](docs/models/deepseek41.md#community-stq-packs)) | [precision](docs/precision/deepseek41.md) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | [precision](docs/precision/qwen38-27b.md) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) ([STQ](docs/models/qwen4-35b-a3b.md#community-stq-packs)) | [precision](docs/precision/qwen4-35b-a3b.md) |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | [precision](docs/precision/qwen36-35b-a3b.md) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) ([hybrids](docs/models/hy4-flash.md#community-hybrid-packs)) | [precision](docs/precision/hy4-flash.md) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [precision](docs/precision/inkling2.md) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) | [precision](docs/precision/ernie55.md) |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant drafter | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) | [precision](docs/precision/gemma4.md) |
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) | [precision](docs/precision/mistral5.md) |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) | [precision](docs/precision/museglimmer.md) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack) | [precision](docs/models/glm-5-3-flash.md#against-the-bf16-reference) |

Every model reads documents (PDF, text), and its drafter is on by default unless the table says otherwise.

STQ-Trellis (`v8`) packs use mixed-bitrate per-expert trellis quantization (1.50 to 4.00 bpw) for smaller VRAM/RAM footprints; supported for DeepSeek-V4.1-Flash (single GPU, two-GPU `--gpu-mode split`, and multi-GPU `--gpu-mode peer`, with lower KLD at matched size) and Qwen4-35B-A3B (single GPU), with further models to follow.

All models compared, with each one's context limit, flags and cards: [models](docs/models/index.md).

## Video

Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.8-27B and Muse Glimmer 1.5 read video; DeepSeek, Hy4-flash, Inkling 2 Mini, ERNIE-5.5-Flash, Gemma 4, GLM-5.3-Flash and Mistral 5 Nano do not. A video is named like an image in a chat message, and needs
`--vision` and FFmpeg on the machine. Flash-Next decodes frames on the GPU with NVDEC; the 27B decodes them on the CPU.
How a request names a video, and the limits: [video](docs/running.md#video).

## Documentation

- **About:** [what Basalt is and who makes it](docs/about.md).
- **Run:** [running](docs/running.md), [metrics for sizing](docs/metrics.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md),
  [documents](docs/configuration/documents.md),
  [diagnostics](docs/configuration/diagnostics.md), [platforms](docs/platforms.md).
- **Models:** [models](docs/models/index.md), [Flash-Next](docs/models/qwen38-flash-next.md), [DeepSeek](docs/models/deepseek41.md),
  [Qwen3.8-27B](docs/models/qwen38-27b.md), [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md), [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md), [Hy4-flash](docs/models/hy4-flash.md), [Inkling 2 Mini](docs/models/inkling2.md),
  [ERNIE-5.5-Flash](docs/models/ernie55.md), [Gemma 4](docs/models/gemma4.md), [Mistral 5 Nano](docs/models/mistral5.md), [Muse Glimmer 1.5](docs/models/museglimmer.md),
  [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality-suite.md).
- **Build and develop:** [building](docs/building.md), [adding a model](docs/architecture/adding-a-model.md), [community runs](docs/community.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).
- **Coding agents:** In a Basalt checkout, ask your agent to read [AGENTS.md](AGENTS.md) and follow [CONTRIBUTING.md](CONTRIBUTING.md) before changing or benchmarking Basalt.

## Credits

- **Upstream:** [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo (`jesdga95`) and [contributors](https://github.com/jesdga95/basalt/graphs/contributors).
- **Basalt-Ada contributors:** [KurrynDev13](https://github.com/KurrynDev13), [BenjaminBilbro](https://github.com/BenjaminBilbro), [briancappello](https://github.com/briancappello), [dunkman](https://github.com/dunkman), [akodoreign](https://github.com/akodoreign), [damien1141](https://github.com/damien1141), [chenwenqing550-source](https://github.com/chenwenqing550-source), [yusrmuttaqien](https://github.com/yusrmuttaqien), [raph559](https://github.com/raph559), and [BrilZliaN](https://github.com/BrilZliaN).
- **Basalt-Ampere contributors:** [dunkman/Basalt-Ampere contributors](https://github.com/dunkman/Basalt-Ampere/graphs/contributors).
- **Code:** [Strata](https://github.com/Niko1221/Strata) (MIT), where Basalt started; [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0), whose FP8, int8 and expert
  kernels are adapted. Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash), [Google](https://huggingface.co/google) (Gemma 4), [Mistral AI](https://huggingface.co/mistralai) (Mistral 5 Nano) and [Meta](https://huggingface.co/meta-models) (Muse Glimmer 1.5), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints;
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.

Thank you to everyone who has [contributed](https://github.com/jesdga95/basalt/graphs/contributors) or
[sponsored](https://github.com/sponsors/jesdga95) the project.

## License

MIT, see [LICENSE](LICENSE).
