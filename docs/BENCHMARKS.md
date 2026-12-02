# Verified Benchmarks (`granite-stt-l4`)

Measured on `nyx` NVIDIA L4 (`23,034 MiB` VRAM) with `/workspace/.gpu.lock`, zero Python/PyTorch/C++ runtime dependencies, and **0 B local memory spills across all 24 `sm_89` kernels**.

## System & Kernel Profile
- **Weights + Workspace**: `453.4 MiB` + `245.6 MiB` (`699.0 MiB` buffers)
- **Total Process VRAM (`nvidia-smi`)**: **`986 MiB`** (including CUDA context & 20 captured CUDA Graphs)
- **Cold Load Time**: **`0.47–0.56 s`** (safetensors load + multi-threaded E4M3 quantization + 0 B spill verification + 20 CUDA Graph captures)
- **Short Clip Microbenchmark (`batch=1, frames=250`)**: **`4.877 ms` p50** (`4.834 ms` min)
- **Batched GPU Microbenchmark (`batch=8, frames=1500` = 4 min audio)**: **`56.988 ms` p50** (`54.919 ms` min -> **`~4,210x` RT** raw GPU throughput)
- **End-to-End Short Latency (216 clips incl. decode + Silero VAD + mel + GPU + CTC)**: **`12.54 ms` p50**, `53.22 ms` p95, `63.97 ms` max
- **End-to-End 1-Hour Audiobook (3,600.00 s `115 MiB` WAV)**: **`1.480 s` (`2,432.1x` real-time)** — beats `l4-parakeet-rs`'s `1.68 s` (`2,143x` RT)
- **Determinism**: **`1.0000`** (`0/5` mismatches across `clean_en`, `noisy_en`, `es`, `fr`, `ja` before vs. after `1h` 3600s run)

## Accuracy & Multilingual WER/CER Parity vs PyTorch BF16

| Regime / Language | PyTorch BF16 (+ Silero) | PyTorch FP8 W8A8 | Rust `granite-stt-l4` (`sm_89`) | Delta (Rust − BF16) |
|---|---:|---:|---:|---:|
| `clean_en` (40 clips, WER) | 1.43% | 1.43% | **1.30%** | **-0.13%** |
| `noisy_en` (40 clips, WER) | 2.00% | 1.89% | **1.89%** | **-0.11%** |
| `ami_overlap` (40 clips, WER) | 29.30% | 29.30% | **26.41%** | **-2.89%** |
| `youtube_messy` (21 clips, WER) | 5.70% | 5.62% | **5.70%** | +0.00% |
| `jargon_en` (35 clips, WER) | 2.11% | 2.38% | **1.59%** | **-0.52%** |
| `jargon_recall` | 96.0% | 96.0% | **96.0%** | +0.0% |
| `longform_1h` (3600s, WER) | 2.04% | 2.05% | **1.95%** | **-0.09%** |
| `nonspeech_trap` (12 traps) | **0/12** | **0/12** | **0/12** | 0 |
| `fr` (WER) | 10.77% | 10.77% | **10.00%** | **-0.77%** |
| `de` (WER) | 3.23% | 3.23% | **3.23%** | +0.00% |
| `es` (WER) | 2.61% | 2.61% | **2.61%** | +0.00% |
| `pt` (WER) | 15.22% | 18.48% | 18.48% | +3.26% |
| `it` (WER) | 19.35% | 19.35% | 20.43% | +1.08% |
| `ja` (CER) | 5.50% | 5.50% | 5.96% | +0.46% |

*(Note: `zh` is not among Granite 5.0 470M TurboCTC's 7 supported languages and scores ~98–99% CER on both PyTorch BF16 and Rust as expected.)*

## 32-Worker Concurrent Server & Codec Verification (`harness/stress_test.py`)

- **OpenAI Contract & Errors**: `json`, `text`, `verbose_json` (real non-linear 80ms CTC frame `words[]` & `segments[]` timestamps), `srt`, `vtt`; 0-byte / 44-byte empty WAV / invalid bytes / unsupported format or language return HTTP **`400`** (`0` HTTP `500`s).
- **Audio Codecs (`POST /v1/audio/transcriptions`)**:
  - 48 kHz Stereo WAV (`rubato` FFT resampled): `12.0 ms` -> exact match
  - FLAC: `9.9 ms` -> exact match
  - MP3: `10.2 ms` -> exact match
  - Ogg/Opus 48 kHz Stereo: `15.7 ms` -> exact match
  - Ogg/Vorbis: `9.9 ms` -> exact match
- **32-Worker Concurrent Mixed Load (`2` x 1h 115 MiB WAVs + `28` short-clip workers + `/health` probes + client disconnects)**:
  - `granite_requests_ok`: `351`, `granite_requests_err`: `0`, `granite_in_flight`: `0`
  - `short_reqs` (336 concurrent requests): **`p50 = 99.9 ms`**, **`p95 = 163.6 ms`**, `max = 239.9 ms` (no HoL blocking from 1h uploads!)
  - `long_1h_reqs` (2 concurrent 3600s uploads): `3.11 s` and `4.23 s` wall time
  - `/health` probes (`79` concurrent requests): **`p95 = 13.04 ms`**
  - `SIGTERM` graceful drain: `code=0` clean exit.
