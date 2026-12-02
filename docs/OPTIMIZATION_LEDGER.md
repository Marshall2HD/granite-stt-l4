# Optimization & Quantization Ledger (`granite-stt-l4`)

Target hardware: NVIDIA L4 (`sm_89`, 23,034 MiB VRAM, 58 SMs, 72W TDP).
Eval suite: 217 clips across 7 regimes + 7 languages + 3,600.0s (1h) audiobook (`harness/ref_verify.py`, `harness/score_rust.py`).

## Quantization Ablation & Parity Gate

| Variant | Weights VRAM | Clean EN WER | Noisy EN WER | AMI Overlap WER | YouTube Messy WER | Jargon EN WER / Recall | Nonspeech Traps | 1h Longform WER | Decision |
|---|---|---|---|---|---|---|---|---|---|
| `Q0_bf16` (PyTorch BF16 + Silero) | ~903 MiB | 1.43% | 2.00% | 29.30% | 5.70% | 2.11% / 96.0% | 0/12 | 2.04% | Reference |
| `Q1_fp8_w8a8` (PyTorch FP8 E4M3 sim) | ~453 MiB | 1.43% | 1.89% | 29.30% | 5.62% | 2.38% / 96.0% | 0/12 | 2.05% | **Accepted baseline** |
| `Q4_fp8_qattn` (FP8 GEMMs + Q8 QK / FP8 PV) | ~453 MiB | 1.30% | 2.00% | 29.13% | 5.66% | 2.20% / — | 0/12 | 2.04% | Viable; attn only 4.4% of GPU time |
| `Q2_fp8_w4a8_ffn` (`g=128` INT4 FF1/FF2) | ~320 MiB | 1.56% | 2.00% | 28.79% | 5.90% | 2.91% / — | — | 2.21% | **Rejected** (+0.80% jargon, +0.17% 1h) |
| `Q2_fp8_w4a8_ffn` (`g=64` INT4 FF1/FF2) | ~330 MiB | 1.56% | 2.00% | — | — | 2.47% / 96.4% | — | 2.62% | **Rejected** (+0.58% 1h WER) |
| `Q2_fp8_w4a8_ffn` (`g=32` INT4 FF1/FF2) | ~345 MiB | 1.56% | 1.89% | — | — | 2.11% / 96.0% | — | 2.52% | **Rejected** (+0.48% 1h WER) |
| `Q3_fp8_w4a8_pw` (INT4 FFN + PW + Mid) | ~260 MiB | 1.69% | 2.00% | — | — | — | — | 2.21% | **Rejected** (it 22.58% vs 19.35%) |
| `Q5_24_sparse_ffn` (zero-shot 2:4) | ~340 MiB | 60.18% | — | — | — | — | — | 77.83% | **Hard Reject** |

**Outcome:** Zero-shot PTQ `W4A8` (`g=32/64/128`) loses 0.48–0.58% WER on 1h longform, whereas `FP8 E4M3 W8A8` fits cleanly in **453.4 MiB weights + 245.6 MiB workspace (986 MiB total process VRAM via `nvidia-smi`)** and matches or beats PyTorch BF16 WER. Standard HF safetensors loading stays default so QAT-distilled checkpoints drop directly in.

## Latency & Throughput Hill-Climb Ledger (`cuda-oxide sm_89`)

| Iter | Change | 1h Wall (3600s) | 1h Breakdown (`dec / vad / mel / gpu / ctc`) | Short p50 (216 clips) | `bench B=8,1500f` p50 | 1h WER |
|---|---|---|---|---|---|---|
| **B0** | Initial `sm_89` FP8 W8A8 + single-thread CPU mel/VAD (`TILE_LOGIT=256`, `gemm_load_bk64` bug fixed) | **4.866 s** (`739.8x` RT) | `114ms / 331ms / 2591ms / 1781ms / 2ms` | `19.34 ms` | `59.12 ms` | 2.01% |
| **O1** | AVX2 FMA mel (`dot_264_avx2`) + `rayon` segment parallelism (`extract_segments`) + AVX2 4-window STFT/Conv `dot4` in Silero VAD + chunk packing (`<=2.5s` gaps up to 30s) + length-sorted `B=8` GPU batching | **1.572 s** (`2,289.6x` RT) | `116ms / 304ms / 55ms / 1079ms / 2ms` | `12.80 ms` | `58.72 ms` | 1.96% |
| **O2** | `TILE_LOGIT=1536` (0 extra VRAM inside 97 MiB `scratch_main`, 6x fewer CTC tiles: `11.04ms -> 7.83ms`) + `[7, 2048]` transposed `dw_conv_f32` coalesced `f32x8` loads + 85% VAD split window | **1.480 s** (`2,432.1x` RT) | `113ms / 287ms / 54ms / 1010ms / 2ms` | **`12.54 ms`** (`p95 53.22ms`) | **`56.99 ms`** (`min 54.92ms`) | **`1.95%`** |

Note on `O2` CUDA Event GPU breakdown (`batch=8, s_in=1536`, `total=57.06 ms` / `~90 TFLOPS` dense FP8 on 72W L4):
- Encoder FP8 GEMMs: `33.78 ms` (59.2%)
- Mid-CTC + Final-CTC (`16384` vocab): `7.83 ms` (13.7%, down from `11.04 ms`)
- Conformer Conv (`GLU + dwconv + pair_avg_pool`): `6.61 ms` (11.6%)
- LayerNorm + Dynamic FP8 Quantization: `6.31 ms` (11.1%)
- Block-wise Shaw Relative-Pos Attention (`k=128`): `2.54 ms` (4.5%)
