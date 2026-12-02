# Third-Party Notices

This repository (`granite-stt-l4`, Apache-2.0) builds on and bundles or targets the following third-party components:

- **ibm-granite/granite-speech-5.0-470m-turboctc** (IBM Granite, Apache License 2.0): Weights loaded at runtime from HuggingFace safetensors; architecture modeled in pure Rust (`crates/granite-stt-l4/src/`).
- **Silero VAD v6.2.3 (`assets/silero_vad_16k.safetensors`)** (MIT License, Silero Team / snakers4): Embedded 16 kHz mono STFT + Conv1d + LSTM voice activity detection weights executed in pure Rust (`src/vad.rs`).
- **NVIDIA/cuda-rust (`cuda-oxide`)** (`cuda-device`, `cuda-host`, `cuda-core`, rev `999094fe5`, Apache-2.0 / MIT): Pure-Rust CUDA PTX compilation and Driver API bindings.
- **Symphonia (`0.6`, MPL-2.0)** and **symphonia-opus (`0.1`)**, **Rubato (`5.1`, MIT)**, **RealFFT (`3.5`, MIT)**, **Axum (`0.8`, MIT)**, **Tokio (`1.x`, MIT)**, **Rayon (`1.10`, Apache-2.0/MIT)**, **Half (`2.4`, Apache-2.0/MIT)**, **SafeTensors (`0.6`, Apache-2.0)**: Pure-Rust ecosystem crates managed via `Cargo.toml`.
