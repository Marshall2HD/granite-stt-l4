# `granite-stt-l4`

Pure-Rust, zero-C++, zero-Python [`cuda-oxide`](https://github.com/NVIDIA/cuda-rust) (`sm_89`) inference engine and OpenAI-compatible HTTP server for **`ibm-granite/granite-speech-5.0-470m-turboctc`** (`GraniteSpeech5ForCTC`), engineered for NVIDIA Ada Lovelace (`L4`).

## Highlights

- **Pure-Rust GPU & CPU Stack**: Custom PTX FP8 E4M3 W8A8 (`m16n8k32`) Tensor Core GEMMs, block-wise `context_size = 128` Shaw relative-position attention, folded-BatchNorm depthwise Conformer convolution, tiled Layer-7 CTC self-conditioning (`TILE_LOGIT=1536`), and `16384`-vocab greedy CTC argmax (`0 B local` memory spill verified at startup across all 24 `sm_89` kernels).
- **Sub-1 GiB VRAM & Record Speed**:
  - **`986 MiB` total process VRAM** (`453.4 MiB` weights + `245.6 MiB` aliased workspace, `nvidia-smi`)
  - **`1.480 s` (`2,432.1x` RT)** end-to-end 1-hour audiobook transcription (`1.95%` WER vs. PyTorch BF16 `2.04%`)
  - **`12.54 ms` p50** short-clip end-to-end latency (`4.88 ms` GPU microbenchmark, `0.47 s` cold load, `1.0000` determinism)
- **Built-In Multi-Codec Audio & Pure-Rust Silero VAD**:
  - Decodes WAV, FLAC, MP3, M4A/AAC/ALAC, Ogg/Vorbis, Opus, WebM at any sample rate/channel count via `symphonia 0.6` + `symphonia-opus` + `rubato 5.1` FFT resampling to 16 kHz mono (plus a zero-copy 16 kHz PCM16 WAV fast path).
  - Embedded Silero VAD v6.2.3 (`assets/silero_vad_16k.safetensors`) with AVX2+FMA 4-window STFT & `rayon` segment parallelism (`0/12` nonspeech trap hallucinations, `0` wasted GPU passes).
- **Real OpenAI Audio API + Non-Blocking Concurrent Server**:
  - `POST /v1/audio/transcriptions` (`json`, `text`, `verbose_json` with real 80ms CTC frame `words[]`/`segments[]` timestamps, `srt`, `vtt`; 7 supported languages: `en`, `fr`, `de`, `es`, `pt`, `it`, `ja`).
  - Dual-priority chunk-interleaved GPU scheduler (`hi` <= 2 chunks vs `lo` > 2 chunks) ensures 1-hour uploads never head-of-line-block short dictation clips or `/health`, with `400` pre-queue input validation, `503` backpressure (`QUEUE_CAP=256`), `reply.is_closed()` cancellation, per-caller batch isolation, `/metrics`, and graceful `SIGTERM` drain.

## Architecture & Docs

- [Architecture Plan](docs/PLAN.md)
- [EGM Design Notes](docs/EGM_DESIGN_NOTES.md)
- [Verified Benchmarks](docs/BENCHMARKS.md)
- [Optimization & Quantization Ledger](docs/OPTIMIZATION_LEDGER.md)
- [Third-Party Notices](THIRD_PARTY_NOTICES.md)

## Quick Start

### Build (`cuda-oxide`, `sm_89`)

Requires a CUDA `sm_89` toolchain + `cargo-oxide`:

```bash
cd crates/granite-stt-l4
cargo oxide test --arch sm_89 -- --release
cargo oxide build --arch sm_89 -- --release
```

### Run HTTP Server

```bash
./target/release/granite-stt-l4 serve \
  --model-dir /models/ibm-granite--granite-speech-5.0-470m-turboctc \
  --host 0.0.0.0 \
  --port 8000
```

Environment variables `MODEL_DIR`, `HOST`, `PORT`, and `MODEL_NAME` are also supported.

```bash
curl -s -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -F "file=@sample.wav" \
  -F "language=en" \
  -F "response_format=verbose_json" \
  -F "timestamp_granularities[]=word" \
  -F "timestamp_granularities[]=segment"
```

### CLI Utilities

```bash
granite-stt-l4 transcribe <model_dir> <audio_path> [--verbose] [--no-vad]
granite-stt-l4 eval-manifest <model_dir> <manifest.jsonl> <out_preds.json> [--verbose]
granite-stt-l4 check-determinism <model_dir> <dirty_long_wav> <clip_wav>...
granite-stt-l4 bench <model_dir> [n_frames=250] [batch=1] [iters=20]
```

## Container & Kubernetes Deployment

See [`deploy/Dockerfile`](deploy/Dockerfile) and [`deploy/helmrelease.example.yaml`](deploy/helmrelease.example.yaml) for stock `ubuntu:24.04` PVC-mounted `sm_89` deployment.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
