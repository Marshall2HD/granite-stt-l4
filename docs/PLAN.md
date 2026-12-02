# Architecture & Optimization Plan: `granite-stt-l4`

Pure-Rust, Apache-2.0 inference and serving engine for **`ibm-granite/granite-speech-5.0-470m-turboctc`** (`GraniteSpeech5ForCTC`) on NVIDIA L4 (`sm_89`), built with `cuda-oxide` (`rev 999094fe5`) and `axum 0.8` / `tokio`, with zero Python, PyTorch, or C++ runtime dependencies.

---

## 1. Model Contract (`GraniteSpeech5ForCTC`, 470.7M Params)

- **Audio Frontend (`GraniteSpeech5FeatureExtractor`):**
  - `16 kHz` mono PCM float32 waveform.
  - STFT: `n_fft=512`, `win_length=400`, `hop_length=160` (`10 ms`), Hann window, `center=True`, `pad_mode="reflect"`, power `2.0`.
  - Mel: `80` HTK mel bins (`0..8000 Hz`, unnormalized), `log10(clamp_min(mel, 1e-10))`.
  - Per-clip normalization: `mx = max(logmel)`, `logmel = max(logmel, mx - 8.0) / 4.0 + 1.0`.
  - Deltas: `compute_deltas(logmel, win_length=3)` (replicate-1 border pad, `(x[t+1] - x[t-1]) / 2`).
  - Stack `[logmel, deltas]` -> `160` channels, right-pad mel frames to even count (`num_frames = 2 * ceil((samples // 160) / 2)`), stack consecutive pairs -> `[T_in, 320]` (`20 ms/frame`).
- **Backbone (`GraniteSpeech5Encoder`):**
  - `input_linear`: `320 -> 1024` + bias; mask padded frames to `0.0`.
  - `16` Conformer blocks (`hidden=1024`, `intermediate=4096`, `SiLU`, `8` heads x `128`, `context_size=128` block self-attention with Shaw relative positional embeddings `rel_pos_emb: [1025, 128]`, `conv_expansion_factor=2` -> `2048`, `conv_kernel_size=7`, `BatchNorm1d` folded into static `(scale, bias)`, `subsample_layers=[0, 1]`):
    - `x = x + 0.5 * FF1(LayerNorm(x))`
    - `x = x + BlockSelfAttn128(LayerNorm(x), mask)`
    - `conv_out = ConvModule(LayerNorm(x), mask)` (mask padded frames to `0.0` before depthwise conv!)
    - If subsampling (`layer 0, 1`): `x = pair_mean_pool(x) + conv_out[:, :T/2]`, `mask = downsample_mask(mask)`; else `x = x + conv_out`
    - `x = x + 0.5 * FF2(LayerNorm(x))`
    - `x = LayerNorm_out(x)`
  - Output rate after 2x subsampling in layers 0 and 1: `80 ms/frame` (`12.5 Hz`).
  - Self-conditioned CTC after layer `7` (`8`th block): `x = x + out_mid(softmax(out(x)))` (`1024 -> 16384 -> 1024`).
- **CTC Head & Tokenizer:**
  - `ctc_head` (weight-tied to `encoder.out`): `1024 -> 16384` + bias -> greedy `argmax`, CTC collapse (merge consecutive identical IDs, drop blank `0` `<unk>`), skip special tokens `0..=254`, decode `▁`-prefixed BPE + `<0xHH>` byte fallback directly from `tokenizer.json` in pure Rust (no C `onig`).
  - Weight loading supports standard HuggingFace `GraniteSpeech5ForCTC` `safetensors` (quantizing cleanly at startup) plus an optional cached pre-packed format (`*.g5pack`) so Phase-2 QAT / Nemotron-distilled checkpoints drop straight in.

---

## 2. Parakeet Pitfalls Designed Out From Day 1

| `l4-parakeet-rs` Pitfall | `granite-stt-l4` Design |
|---|---|
| Single-threaded `tiny_http` blocking `/health` & short clips behind 1h jobs | Multi-threaded `axum 0.8` + `tokio`, `spawn_blocking` for audio/VAD/mel/JSON, non-blocking `/health` (checks GPU liveness atomic), `/metrics`, `/version`, `/v1/models`, `QUEUE_CAP=256` (`503`), `InFlightGuard`, `reply.is_closed()` cancellation, graceful `SIGTERM` drain. |
| HoL blocking between 1h uploads and short Polaris clips | Dual-priority GPU worker (`hi_rx` for `<= 30 s` clips, `lo_rx` for chunked `> 30 s` jobs) with chunk-interleaved preemption (anti-starvation cap of 4 `hi` jobs per `lo` micro-batch). |
| WAV PCM16-only lockout | Pure-Rust `symphonia` + `symphonia-opus` + `rubato` supporting WAV (all bit depths/rates/channels), M4A/AAC, MP3, FLAC, Ogg/Vorbis/Opus, WebM -> `16 kHz` mono `f32`, keeping PCM16 fast path. |
| Empty 44-byte WAV -> HTTP `500` | Pre-queue `400` validation for empty/0-sample/corrupt/non-finite audio before touching GPU channels. |
| Fabricated linear word timestamps | Real frame-exact `(token, start_frame, end_frame)` at `80 ms/frame` offset by VAD chunk start time -> real `words` & `segments` in `verbose_json`, `srt`, and `vtt`. |
| `16.7%` nonspeech hallucinations | Mandatory pure-Rust CPU **Silero VAD** (`silero_vad_16k.safetensors`, zero C++/ONNX) pre-gate short-circuiting silence/laughter traps at `0/12` with `0` GPU passes and splitting long audio on natural pauses. |
| `2,702 MiB` VRAM & non-aliased 1h buffers | `< 1 GiB` target (`~450 MiB` FP8 / `~320 MiB` W4A8 weights + aliased bounded chunk workspace `<= 250 MiB`), CUDA Graphs for bucketed shapes, `0 B local` spill gate at startup. |
| Duration-gated precision cliffs (`<512`, `512..1039`, `>=1040`) & conv tail leak | Identical quantization recipe across ALL durations (`<= 30 s` uniform chunks AND arbitrary lengths); strict `valid_rows` masking before depthwise conv halos & attention keys. |

---

## 3. System Architecture

```text
HTTP Server (axum 0.8 + tokio multi-thread, non-blocking)
  ├─ GET  /health, /version, /metrics, /v1/models
  └─ POST /v1/audio/transcriptions  (Multipart: file, model, language, prompt, response_format, timestamp_granularities)
        │
        ▼ (tokio::task::spawn_blocking)
Pure-Rust Audio + VAD + Feature Pipeline
  ├─ Decode: PCM16 fast-path | symphonia + symphonia-opus + rubato -> 16 kHz mono f32
  ├─ Validate: empty/corrupt/non-finite -> HTTP 400 (pre-queue)
  ├─ Silero VAD (pure Rust, embedded weights, 0 C++):
  │    ├─ 0 speech segments -> immediate "" response (0 GPU calls, 0/12 hallucinations)
  │    └─ Speech chunks (<= 30 s each, split on pauses) -> (chunk_start_s, mel_deltas_stacked)
  └─ Route: 1 chunk -> hi_tx (priority) | >1 chunks -> lo_tx (chunk-interleaved)
        │
        ▼ (mpsc + oneshot, reply.is_closed() checked per batch)
GPU Scheduler Thread (Single GPU owner, zero Python/C++)
  ├─ Dynamic chunk batcher (padded to CUDA Graph buckets, max T_batch = 16384 frames)
  ├─ Drain hi_rx before lo_rx (anti-starvation cap = 4)
  └─ Sm89OxideEngine (cuda-oxide sm_89, 0 B local spill verified at startup):
       ├─ input_linear (FP8) + zero-mask
       ├─ 16 Conformer layers:
       │    ├─ FF1 / FF2: FP8 E4M3 baseline -> hill-climb W4A8 / 2:4 sparse
       │    ├─ BlockSelfAttn (128x128 + Shaw rel bias): FP8/INT8/FP16 ablated
       │    └─ ConvModule (GLU + masked depthwise k=7 + folded BN + SiLU + PW2)
       ├─ Layer 7 Self-Conditioning: out (1024->16384) -> softmax -> out_mid (16384->1024)
       └─ CTC Head (1024->16384) -> argmax -> host CTC collapse & 80 ms frame timestamps
```

---

## 4. Verification & Hill-Climbing Gates

1. **BF16 Reference & Quantization Ablation (`harness/`):**
   - Full 205-clip `asr_shootout_20261129` suite + `de/pt/it` clips (all 7 languages).
   - Golden tensor fixtures (`mel`, `layer0`, `layer7_selfcond`, `final_hidden`, `logits`, `tokens`).
   - Ablate `FP8 E4M3`, `W4A8 FFN`, `W4A8 + pointwise/out_mid`, `Quantized Attn`, `2:4 sparse` across ALL regimes and durations.
2. **Rust Engine Parity & Speed Gates (`nyx` L4 under `/workspace/.gpu.lock`):**
   - `0 B local` spills across all `cuda-oxide` kernels.
   - Determinism: `1.0` token/text agreement fresh vs dirtied across non-aligned lengths.
   - Accuracy: match BF16 WER across all 7 languages, `clean_en`, `noisy_en`, `ami_overlap`, `youtube_messy`, `jargon_en`, `longform_1h`, and `0/12` on `nonspeech_trap`.
   - Performance & VRAM: `< 1 GiB` VRAM, `< 20 ms` short latency, `< 1.68 s` (`> 2,143x` RT) 1h wall time.
3. **32-Worker Concurrent Stress Test:**
   - Mixed short clips + 1h audio + `/health` probes + empty/corrupt `400`s + client aborts + `SIGTERM` drain.
