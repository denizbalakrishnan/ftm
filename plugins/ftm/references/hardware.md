# Hardware reference

What `ftm doctor` checks, what its blockers mean, and what each machine can do. Read this when
doctor reports a blocker or warning, or when the user asks whether their machine is enough.

## Contents
- Support tiers
- Doctor blockers and warnings
- Windows notes (long paths, drivers)
- Apple Silicon and CPU notes
- Disk budget

## Support tiers

Training is QLoRA (4-bit base + LoRA adapter) on NVIDIA GPUs, plain LoRA on Apple Silicon.
"Usable VRAM" = total minus what other programs (including Ollama) currently hold.

| Usable VRAM / device | Example GPUs | seq_len | batch × accum | LoRA r / alpha | Precision |
|---|---|---|---|---|---|
| < 3 GB (CUDA) | GT 1030, MX 450; a 4 GB card that also draws a large desktop | first run refused; later rounds train on the lowest tier when earlier runs on that GPU measured a need that fits | | | |
| 3-5 GB | GTX 1650 4 GB, RTX 3050 4 GB laptop | 1024 | 1 × 16 | 16 / 32 | fp16 on < sm_80 |
| 5-9 GB | RTX 2060/3060/4060, RTX 3070 laptop | 2048 | 1 × 16 | 16 / 32 | fp16 (Turing) / bf16 (Ampere+) |
| 9-17 GB | RTX 3080/4070 Ti/4080 | 2048 | 2 × 8 | 32 / 64 | bf16 |
| ≥ 17 GB | RTX 3090/4090/5090, A-series | 4096 | 2 × 8 | 64 / 128 | bf16 |
| Apple Silicon (MPS) | M1-M4, ≥ 16 GB unified memory | 1024 | 1 × 8 | 16 / 32 | fp32 |
| Apple Silicon < 16 GB | 8 GB M1/M2 | refused (`LOW_UNIFIED_MEMORY`) | | | |
| CPU only (Linux/Windows) | any | `--smoke` test runs only | | | fp32 |
| Intel Mac | any | not supported (no PyTorch wheels) | | | |

The effective batch is 16 on every NVIDIA tier; batches stay small because the fp32 logits of
Qwen3's 152k-token vocabulary alone take batch × seq_len × 0.6 MB, kept under 30% of the tier's
VRAM.

**Several NVIDIA GPUs**: doctor picks the best visible card and reports its nvidia-smi index as
`gpu_index`; the train job pins exactly that card (`CUDA_DEVICE_ORDER=PCI_BUS_ID`,
`CUDA_VISIBLE_DEVICES=<gpu_index>`), so sizing and training use the same GPU. To choose a card,
the user can set `CUDA_VISIBLE_DEVICES` to nvidia-smi indices before starting Claude Code; if it
hides every GPU, doctor's `nvidia_note` says so. Training uses one GPU only.

Supported NVIDIA GPUs: Turing (GTX 16xx, RTX 20xx) or newer, with a driver new enough for the
CUDA 13.2 PyTorch wheels (580+). Older Pascal cards (GTX 10xx) are not supported by these wheels.
GPUs below compute capability 8.0 have no bf16 and no FlashAttention; ftm uses fp16 there, which
works but is slower.

Rough time per round on the smallest tier (GTX 1650, 300-400 rows, 2 epochs): training about an
hour, export ~10 minutes, eval ~5 minutes (each golden item is answered three times when sampling;
`ftm eval --samples 1` makes it a third of that, at the cost of a noisier check rate). Bigger GPUs
are proportionally faster.

## Doctor blockers and warnings

Blockers stop `ftm setup` or training until fixed; warnings do not. Each comes with a `hint`.

| Code | Meaning | What to tell the user |
|---|---|---|
| `NO_GPU` | No CUDA GPU or Apple Silicon found | If an NVIDIA GPU exists, install its driver so `nvidia-smi` works (or fix a `CUDA_VISIBLE_DEVICES` that hides it, see `nvidia_note`). Otherwise this machine can only run the CPU smoke test. On an Intel Mac it is a setup blocker: there are no PyTorch wheels for Intel macOS, so `ftm setup` is refused; use an Apple Silicon Mac, or Linux/Windows with an NVIDIA GPU. |
| `LOW_UNIFIED_MEMORY` | Apple Silicon with < 16 GB unified memory | Training is refused (fp32 weights alone ~8.1 GB, plus activations and macOS). Needs a 16 GB+ Mac or an NVIDIA machine. |
| `DRIVER` | NVIDIA driver older than 580 | Update the driver from nvidia.com/drivers, reboot, re-run doctor. |
| `GPU_TOO_OLD` | Compute capability too low for the pinned PyTorch | Needs a GTX 16xx / RTX 20xx or newer, or an Apple Silicon Mac. |
| `LOW_VRAM` | Less than 3 GB free VRAM (doctor), or less than the need measured by earlier runs (train) | Doctor names the largest VRAM users. Close games, browsers with hardware acceleration, video apps, or wait for Ollama to unload (`ollama stop <model>`). If the Windows desktop compositor (dwm.exe) leads, that GPU also draws the screen: quit apps that draw a lot (wallpaper engines, overlays) fully, then sign out and in; later rounds may still train, `ftm train` decides. A running ftm job is named as such: let it finish. |
| `NO_OLLAMA` | Ollama not installed | Install from https://ollama.com/download and start it. |
| `OLLAMA_DOWN` | Ollama installed but not answering | Start the Ollama app or `ollama serve`; check the plugin's `ollama_url` setting. |
| `NO_OLLAMA_CLI` | An Ollama server answers (Docker, another machine) but there is no local `ollama` command | Export creates models with the local ollama CLI from GGUF files on this disk, so it needs Ollama installed and serving on this machine. Using existing models (ask / MCP) still works. |
| `NO_GIT` | git missing (needed to fetch the GGUF converter) | Install git from https://git-scm.com/downloads. |
| `DISK` | Not enough free space for setup + first export + reserve | Free space, or move the home to a bigger drive (which setting: see the next row). |
| `HOME_PATH` | Windows home path too long (> 60 chars) | Where to change the home depends on `data.hardware.home_source` (the hint already says it): `env` = the plugin's `home` option (passed as `FTM_HOME`, it overrides `ftm config set home`), so the user changes it in `/plugin`; otherwise `ftm config set home C:/ftm` with the user's OK. |
| warning `NO_QUANTIZER` | Ollama's bundled `llama-quantize` missing | Exports fall back to Q8_0 (bigger, slower). Update Ollama. |
| warning `OLLAMA_VRAM` | Ollama is holding VRAM right now | Counted as used; it frees after ~5 minutes or `ollama stop <model>`. |
| warning `LOW_RAM` | Less RAM than the CPU merge needs | Close other programs during export. |
| warning `NO_UV` | uv missing for setup | Setup falls back to venv + pip (slower). |

Never work around a blocker (e.g. `ftm setup --force`) without telling the user what will fail.

## Windows notes

- **Long paths**: Windows limits paths to 260 characters unless long paths are enabled. The
  Hugging Face cache and PyTorch install nest deeply, so ftm requires a home path of at most 60
  characters (e.g. `C:\ftm`). Enabling long paths in Windows (registry `LongPathsEnabled`) helps
  but is a system setting; only the user should change it.
- **Driver**: install the regular NVIDIA Game Ready or Studio driver; no separate CUDA toolkit is
  needed (PyTorch wheels ship their own CUDA runtime).
- **Antivirus** can slow the first setup (many small files); this is normal.
- **Sleep**: training stops if the PC sleeps. Suggest disabling sleep while a round runs.

## Apple Silicon and CPU notes

- Apple Silicon trains with LoRA in fp32 on MPS (no bitsandbytes 4-bit). 16 GB unified memory is
  the minimum (below it doctor blocks training with `LOW_UNIFIED_MEMORY`); close other apps.
  Out-of-memory on MPS steps the config down like on CUDA and ends with `OOM` if retries run out.
  Expect slower rounds than a mid-range NVIDIA GPU.
- Linux/Windows machines without a supported GPU can only run `ftm train --smoke` (a tiny CPU
  check that the pipeline works). Real training there would take days.
- Intel Macs are not supported at all: PyTorch publishes no Intel macOS wheels, so `ftm setup`
  is refused (`NO_GPU`, scope setup).
- Ollama serving works on all of them; once a model is trained elsewhere, any machine running
  Ollama can use the exported model.

## Disk budget

| Item | Size | When |
|---|---|---|
| Training venv (PyTorch CUDA + libraries) | ~4.5 GB | once (`ftm setup`) |
| Base model download (Qwen3-1.7B, bf16) | ~4.1 GB | once |
| llama.cpp converter (sparse checkout) | < 50 MB | once |
| Engine light env (plugin data dir) | ~50 MB | once |
| Per round: LoRA adapter | 20-150 MB | kept for the champion and current round |
| Per round: temporary merged model + bf16 GGUF | ~7 GB | during export only, deleted after |
| Per round: quantized GGUF in Ollama | 1.1-2.2 GB | kept for the champion (+ previous champion) |
| Reserve ftm keeps free | 3 GB | always (`DISK_RESERVE_GB`) |

Plan for ~20 GB free before the first round. If free space drops below the reserve plus a 2 GB
margin (5 GB) at `ftm decide`, the loop pauses (`paused: disk`); `ftm prune` and removing old
Ollama models free space.
