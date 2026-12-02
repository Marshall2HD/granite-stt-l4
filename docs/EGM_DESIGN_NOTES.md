# EGM Design Review & Mitigations (`granite-stt-l4`)

Summary of parallel `egm-design` (Hostile Design Critic) and `egm-zoom-out` (Skeptical Minimalist) findings and how they are resolved in `granite-stt-l4`:

1. **`[T_batch, 16384]` Logit Memory Bomb -> Tiled Softmax/Argmax:**
   - Materializing `[16384, 16384]` FP32 logits costs `1.00 GiB` VRAM alone, breaking `< 1 GiB` total RSS.
   - **Resolution:** Both Layer-7 self-conditioning (`out -> softmax -> out_mid`) and the final CTC head (`out -> argmax`) are **tiled along `T`** (`T_tile = 256` or `512` frames, `< 16 MiB` scratch), fusing row-wise `argmax` directly for the final head so `[T_batch, 16384]` never exists in global VRAM.
2. **Aliased Workspace Tail Poisoning & Zero Duration-Gated Precision Cliffs:**
   - Reusing static scratch across variable-length CUDA Graph buckets risks stale tail data leaking into dynamic `amax` reductions, depthwise conv halos, or `128x128` attention keys.
   - **Resolution:** Keep I/O staging buffers disjoint from the monolithic internal scratch slab; zero-pad `[T_valid..T_bucket)` at graph entry AND guard reductions/halos/attention keys with `valid_rows` masks. Use dynamic per-token (row-wise) activation scaling only, with identical quantization across all durations (`<2s` through `1h`).
3. **W4A8 / Quantized Attention / 2:4 Sparsity Gated by PyTorch Ablation First:**
   - Ada `sm_89` has native `FP8 x FP8` and `INT8 x INT8` Tensor Cores, while W4A8 requires in-register `INT4 -> FP8/INT8` unpack and `2:4` sparsity halves bandwidth only by `37.5%` (with metadata).
   - **Resolution:** Run full-corpus PyTorch ablations (`Q0` BF16 -> `Q1` FP8 W8A8 -> `Q2` W4A8 FFN -> `Q3` W4A8+PW/out_mid -> `Q4` Quantized Attention -> `Q5` 2:4 Sparse FFN) across all 7 regimes, 7 languages, and 1h audio before writing W4A8/2:4 kernels; adopt only the variants that preserve WER parity and improve L4 speed/VRAM under the 72W power cap.
4. **Silero VAD Safety & 1h CPU/RAM Discipline:**
   - Sequential Silero VAD over 1h (`112,500` frames) can take >1s single-threaded and risk dropping quiet speech.
   - **Resolution:** Run pure-Rust Silero VAD (`silero_vad_16k.safetensors`, zero C++) across 30s slices in parallel on a bounded worker pool (`num_cpus`), apply `>= 250 ms` speech padding + RMS energy fallback (`RMS > -45 dBFS` -> permissive VAD/bypass), and bound streaming decode RAM to `< 50 MB` per request.
5. **Cancellation & HoL Prevention:**
   - Bound `lo_rx` chunk micro-batches (`T_enc <= 2048–4096`, `< 30 ms` per step), check `reply.is_closed()` before every chunk/graph launch, and drain `hi_rx` between `lo_rx` steps with an anti-starvation cap.
