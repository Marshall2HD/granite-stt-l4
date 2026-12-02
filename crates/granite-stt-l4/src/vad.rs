//! Pure-Rust CPU Silero VAD (v6.2.3 `silero_vad_16k.safetensors`) with zero C++/ONNX dependencies.
//!
//! - Embedded 1.24 MB safetensors weights (MIT-licensed Silero VAD).
//! - Contiguous `[t, c]` layout + AVX2/FMA acceleration (with portable scalar fallback).
//! - Parallelizes long audio (> 45 s) across 30 s windows with 1 s LSTM warmup overlap via `rayon`.

use anyhow::{Result, bail};
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors};

const SILERO_WEIGHTS: &[u8] = include_bytes!("../assets/silero_vad_16k.safetensors");

const SR: usize = 16_000;
const WIN: usize = 512;
const CTX: usize = 64;
const REFLECT_PAD: usize = 64;

#[derive(Clone, Copy)]
pub struct VadSegment {
    pub start_sample: usize,
    pub end_sample: usize,
}

pub struct SileroVad {
    stft_w: Vec<f32>,  // [258, 256]
    conv1_w: Vec<f32>, // [128, 3 * 129] packed as [oc, k, ic]
    conv1_b: Vec<f32>, // [128]
    conv2_w: Vec<f32>, // [64, 3 * 128]
    conv2_b: Vec<f32>, // [64]
    conv3_w: Vec<f32>, // [64, 3 * 64]
    conv3_b: Vec<f32>, // [64]
    conv4_w: Vec<f32>, // [128, 3 * 64]
    conv4_b: Vec<f32>, // [128]
    lstm_w: Vec<f32>,  // [512, 256] concatenated [w_ih, w_hh]
    lstm_b: Vec<f32>,  // [512] = bias_ih + bias_hh
    final_w: Vec<f32>, // [128]
    final_b: f32,
    use_avx2: bool,
}

fn read_f32_tensor(st: &SafeTensors, name: &str, expected: &[usize]) -> Result<Vec<f32>> {
    let t = st.tensor(name)?;
    if t.shape() != expected || t.dtype() != Dtype::F32 {
        bail!("silero tensor {name}: expected {expected:?} F32, got {:?} {:?}", t.shape(), t.dtype());
    }
    Ok(t.data()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

/// Repack `[c_out, c_in, 3]` -> `[c_out, 3, c_in]` for contiguous `[t, c]` dot products.
fn repack_conv_w(w: &[f32], c_out: usize, c_in: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; c_out * 3 * c_in];
    for oc in 0..c_out {
        for k in 0..3 {
            for ic in 0..c_in {
                out[oc * 3 * c_in + k * c_in + ic] = w[(oc * c_in + ic) * 3 + k];
            }
        }
    }
    out
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let mut i = 0usize;
    while i + 4 <= a.len() {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut s = (s0 + s1) + (s2 + s3);
    while i < a.len() {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let len = a.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    while i + 16 <= len {
        unsafe {
            let va0 = _mm256_loadu_ps(pa.add(i));
            let vb0 = _mm256_loadu_ps(pb.add(i));
            acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
            let va1 = _mm256_loadu_ps(pa.add(i + 8));
            let vb1 = _mm256_loadu_ps(pb.add(i + 8));
            acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        }
        i += 16;
    }
    while i + 8 <= len {
        unsafe {
            let va0 = _mm256_loadu_ps(pa.add(i));
            let vb0 = _mm256_loadu_ps(pb.add(i));
            acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        }
        i += 8;
    }
    let sum8 = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps(sum8, 1);
    let lo = _mm256_castps256_ps128(sum8);
    let sum4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum4);
    let sums = _mm_add_ps(sum4, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let mut res = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
    while i < len {
        unsafe { res += *pa.add(i) * *pb.add(i) };
        i += 1;
    }
    res
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn stft_4win_avx2(
    w_row: *const f32,
    x0: *const f32,
    x1: *const f32,
    x2: *const f32,
    x3: *const f32,
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i < 256 {
        unsafe {
            let wv = _mm256_loadu_ps(w_row.add(i));
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.add(i)), wv, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1.add(i)), wv, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2.add(i)), wv, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3.add(i)), wv, a3);
        }
        i += 8;
    }
    let hsum = |v: __m256| -> f32 {
        {
            let hi = _mm256_extractf128_ps(v, 1);
            let lo = _mm256_castps256_ps128(v);
            let s4 = _mm_add_ps(lo, hi);
            let s2 = _mm_add_ps(s4, _mm_movehdup_ps(s4));
            _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2)))
        }
    };
    [hsum(a0), hsum(a1), hsum(a2), hsum(a3)]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot4_rows_avx2(x: &[f32], w_block: &[f32], stride: usize) -> [f32; 4] {
    use std::arch::x86_64::*;
    let len = x.len();
    let px = x.as_ptr();
    let pw = w_block.as_ptr();
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= len {
        unsafe {
            let xv = _mm256_loadu_ps(px.add(i));
            a0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(pw.add(i)), a0);
            a1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(pw.add(stride + i)), a1);
            a2 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(pw.add(2 * stride + i)), a2);
            a3 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(pw.add(3 * stride + i)), a3);
        }
        i += 8;
    }
    let hsum = |v: __m256| -> f32 {
        {
            let hi = _mm256_extractf128_ps(v, 1);
            let lo = _mm256_castps256_ps128(v);
            let s4 = _mm_add_ps(lo, hi);
            let s2 = _mm_add_ps(s4, _mm_movehdup_ps(s4));
            _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2)))
        }
    };
    let mut r = [hsum(a0), hsum(a1), hsum(a2), hsum(a3)];
    while i < len {
        unsafe {
            let xv = *px.add(i);
            r[0] += xv * *pw.add(i);
            r[1] += xv * *pw.add(stride + i);
            r[2] += xv * *pw.add(2 * stride + i);
            r[3] += xv * *pw.add(3 * stride + i);
        }
        i += 1;
    }
    r
}

#[inline]
fn dot(a: &[f32], b: &[f32], use_avx2: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        return unsafe { dot_avx2(a, b) };
    }
    dot_scalar(a, b)
}

/// `[t_in, c_in]` -> `[t_out, c_out]` with `pad=1`, `k=3`, `stride`, `relu`.
fn conv1d_tc(
    input: &[f32], // [t_in + 2, c_in] already zero-padded by 1 frame on both ends!
    c_in: usize,
    t_in: usize,
    w_repacked: &[f32], // [c_out, 3 * c_in]
    bias: &[f32],
    c_out: usize,
    stride: usize,
    out: &mut [f32], // [t_out + 2, c_out] leaving 1-frame zero pad on both ends
    pad_out: bool,
    use_avx2: bool,
) {
    let t_out = (t_in + 2 - 3) / stride + 1;
    let k_stride = 3 * c_in;
    let out_base = if pad_out { c_out } else { 0 };
    if pad_out {
        out[..c_out].fill(0.0);
        out[(t_out + 1) * c_out..(t_out + 2) * c_out].fill(0.0);
    }
    for ot in 0..t_out {
        let it = ot * stride; // in zero-padded input, window [it .. it+3] has length 3*c_in!
        let x_win = &input[it * c_in..it * c_in + k_stride];
        let o_row = &mut out[out_base + ot * c_out..out_base + (ot + 1) * c_out];
        #[cfg(target_arch = "x86_64")]
        if use_avx2 && c_out >= 4 {
            let mut oc = 0usize;
            while oc + 4 <= c_out {
                let d4 = unsafe { dot4_rows_avx2(x_win, &w_repacked[oc * k_stride..(oc + 4) * k_stride], k_stride) };
                o_row[oc] = (bias[oc] + d4[0]).max(0.0);
                o_row[oc + 1] = (bias[oc + 1] + d4[1]).max(0.0);
                o_row[oc + 2] = (bias[oc + 2] + d4[2]).max(0.0);
                o_row[oc + 3] = (bias[oc + 3] + d4[3]).max(0.0);
                oc += 4;
            }
            while oc < c_out {
                let w_row = &w_repacked[oc * k_stride..(oc + 1) * k_stride];
                o_row[oc] = (bias[oc] + dot(x_win, w_row, use_avx2)).max(0.0);
                oc += 1;
            }
        } else {
            for oc in 0..c_out {
                let w_row = &w_repacked[oc * k_stride..(oc + 1) * k_stride];
                o_row[oc] = (bias[oc] + dot(x_win, w_row, use_avx2)).max(0.0);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        for oc in 0..c_out {
            let w_row = &w_repacked[oc * k_stride..(oc + 1) * k_stride];
            o_row[oc] = (bias[oc] + dot(x_win, w_row, use_avx2)).max(0.0);
        }
    }
}

struct VadWorkspace {
    buf: [f32; CTX + WIN + REFLECT_PAD], // 640
    stft_out: [f32; 4 * 258],
    mag_pad: [f32; 6 * 129],  // [t_in=4 + 2 zero pad, 129]
    c1_pad: [f32; 6 * 128],   // [4 + 2, 128]
    c2_pad: [f32; 4 * 64],    // [2 + 2, 64]
    c3_pad: [f32; 3 * 64],    // [1 + 2, 64]
    c4: [f32; 128],
    zh: [f32; 256],           // [c4(128), h(128)]
    gates: [f32; 512],
    c: [f32; 128],
}

impl VadWorkspace {
    fn new() -> Self {
        Self {
            buf: [0.0; CTX + WIN + REFLECT_PAD],
            stft_out: [0.0; 4 * 258],
            mag_pad: [0.0; 6 * 129],
            c1_pad: [0.0; 6 * 128],
            c2_pad: [0.0; 4 * 64],
            c3_pad: [0.0; 3 * 64],
            c4: [0.0; 128],
            zh: [0.0; 256],
            gates: [0.0; 512],
            c: [0.0; 128],
        }
    }
}

impl SileroVad {
    pub fn load_embedded() -> Result<Self> {
        let st = SafeTensors::deserialize(SILERO_WEIGHTS)?;
        let stft_w = read_f32_tensor(&st, "stft_conv.weight", &[258, 1, 256])?;
        let conv1_w = repack_conv_w(&read_f32_tensor(&st, "conv1.weight", &[128, 129, 3])?, 128, 129);
        let conv1_b = read_f32_tensor(&st, "conv1.bias", &[128])?;
        let conv2_w = repack_conv_w(&read_f32_tensor(&st, "conv2.weight", &[64, 128, 3])?, 64, 128);
        let conv2_b = read_f32_tensor(&st, "conv2.bias", &[64])?;
        let conv3_w = repack_conv_w(&read_f32_tensor(&st, "conv3.weight", &[64, 64, 3])?, 64, 64);
        let conv3_b = read_f32_tensor(&st, "conv3.bias", &[64])?;
        let conv4_w = repack_conv_w(&read_f32_tensor(&st, "conv4.weight", &[128, 64, 3])?, 128, 64);
        let conv4_b = read_f32_tensor(&st, "conv4.bias", &[128])?;

        let w_ih = read_f32_tensor(&st, "lstm_cell.weight_ih", &[512, 128])?;
        let w_hh = read_f32_tensor(&st, "lstm_cell.weight_hh", &[512, 128])?;
        let mut lstm_w = vec![0.0_f32; 512 * 256];
        for g in 0..512 {
            lstm_w[g * 256..g * 256 + 128].copy_from_slice(&w_ih[g * 128..(g + 1) * 128]);
            lstm_w[g * 256 + 128..g * 256 + 256].copy_from_slice(&w_hh[g * 128..(g + 1) * 128]);
        }
        let b_ih = read_f32_tensor(&st, "lstm_cell.bias_ih", &[512])?;
        let b_hh = read_f32_tensor(&st, "lstm_cell.bias_hh", &[512])?;
        let lstm_b: Vec<f32> = b_ih.iter().zip(&b_hh).map(|(a, b)| a + b).collect();
        let final_w = read_f32_tensor(&st, "final_conv.weight", &[1, 128, 1])?;
        let final_b = read_f32_tensor(&st, "final_conv.bias", &[1])?[0];

        #[cfg(target_arch = "x86_64")]
        let use_avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        Ok(Self {
            stft_w,
            conv1_w,
            conv1_b,
            conv2_w,
            conv2_b,
            conv3_w,
            conv3_b,
            conv4_w,
            conv4_b,
            lstm_w,
            lstm_b,
            final_w,
            final_b,
            use_avx2,
        })
    }

    fn step(&self, ctx: &[f32], frame: &[f32], ws: &mut VadWorkspace) -> f32 {
        ws.buf[..CTX].copy_from_slice(ctx);
        ws.buf[CTX..CTX + WIN].copy_from_slice(frame);
        for i in 0..REFLECT_PAD {
            ws.buf[CTX + WIN + i] = ws.buf[CTX + WIN - 2 - i];
        }

        // STFT conv: 258 filters computed across all 4 windows at once (4x less weight bandwidth)
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            let p0 = ws.buf[0..].as_ptr();
            let p1 = ws.buf[128..].as_ptr();
            let p2 = ws.buf[256..].as_ptr();
            let p3 = ws.buf[384..].as_ptr();
            for oc in 0..258 {
                let w_row = &self.stft_w[oc * 256..(oc + 1) * 256];
                let d = unsafe { stft_4win_avx2(w_row.as_ptr(), p0, p1, p2, p3) };
                ws.stft_out[oc] = d[0];
                ws.stft_out[258 + oc] = d[1];
                ws.stft_out[2 * 258 + oc] = d[2];
                ws.stft_out[3 * 258 + oc] = d[3];
            }
        } else {
            for t in 0..4 {
                let x_slice = &ws.buf[t * 128..t * 128 + 256];
                let out_row = &mut ws.stft_out[t * 258..(t + 1) * 258];
                for oc in 0..258 {
                    let w_row = &self.stft_w[oc * 256..(oc + 1) * 256];
                    out_row[oc] = dot(x_slice, w_row, false);
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        for t in 0..4 {
            let x_slice = &ws.buf[t * 128..t * 128 + 256];
            let out_row = &mut ws.stft_out[t * 258..(t + 1) * 258];
            for oc in 0..258 {
                let w_row = &self.stft_w[oc * 256..(oc + 1) * 256];
                out_row[oc] = dot(x_slice, w_row, false);
            }
        }
        ws.mag_pad[..129].fill(0.0);
        ws.mag_pad[5 * 129..6 * 129].fill(0.0);
        for t in 0..4 {
            let st_row = &ws.stft_out[t * 258..(t + 1) * 258];
            let m_row = &mut ws.mag_pad[(t + 1) * 129..(t + 2) * 129];
            for c in 0..129 {
                let re = st_row[c];
                let im = st_row[c + 129];
                m_row[c] = (re * re + im * im).sqrt();
            }
        }

        conv1d_tc(&ws.mag_pad, 129, 4, &self.conv1_w, &self.conv1_b, 128, 1, &mut ws.c1_pad, true, self.use_avx2);
        conv1d_tc(&ws.c1_pad, 128, 4, &self.conv2_w, &self.conv2_b, 64, 2, &mut ws.c2_pad, true, self.use_avx2);
        conv1d_tc(&ws.c2_pad, 64, 2, &self.conv3_w, &self.conv3_b, 64, 2, &mut ws.c3_pad, true, self.use_avx2);
        conv1d_tc(&ws.c3_pad, 64, 1, &self.conv4_w, &self.conv4_b, 128, 1, &mut ws.c4, false, self.use_avx2);

        ws.zh[..128].copy_from_slice(&ws.c4);
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            let mut g = 0usize;
            while g < 512 {
                let d4 = unsafe { dot4_rows_avx2(&ws.zh, &self.lstm_w[g * 256..(g + 4) * 256], 256) };
                ws.gates[g] = self.lstm_b[g] + d4[0];
                ws.gates[g + 1] = self.lstm_b[g + 1] + d4[1];
                ws.gates[g + 2] = self.lstm_b[g + 2] + d4[2];
                ws.gates[g + 3] = self.lstm_b[g + 3] + d4[3];
                g += 4;
            }
        } else {
            for g in 0..512 {
                let w_row = &self.lstm_w[g * 256..(g + 1) * 256];
                ws.gates[g] = self.lstm_b[g] + dot(&ws.zh, w_row, false);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        for g in 0..512 {
            let w_row = &self.lstm_w[g * 256..(g + 1) * 256];
            ws.gates[g] = self.lstm_b[g] + dot(&ws.zh, w_row, false);
        }
        for k in 0..128 {
            let i_g = sigmoid(ws.gates[k]);
            let f_g = sigmoid(ws.gates[128 + k]);
            let g_g = ws.gates[256 + k].tanh();
            let o_g = sigmoid(ws.gates[384 + k]);
            let c_new = f_g * ws.c[k] + i_g * g_g;
            let h_new = o_g * c_new.tanh();
            ws.c[k] = c_new;
            ws.zh[128 + k] = h_new;
        }

        let mut logit = self.final_b;
        for k in 0..128 {
            logit += self.final_w[k] * ws.zh[128 + k].max(0.0);
        }
        sigmoid(logit)
    }

    /// Compute per-512-sample-frame speech probabilities for a 16 kHz mono signal.
    pub fn frame_probs(&self, audio: &[f32]) -> Vec<f32> {
        let n_frames = audio.len().div_ceil(WIN);
        if n_frames == 0 {
            return Vec::new();
        }
        let seq_frames_limit = 45 * SR / WIN;
        if n_frames <= seq_frames_limit {
            let mut ws = VadWorkspace::new();
            let mut probs = Vec::with_capacity(n_frames);
            let mut prev_ctx = [0.0_f32; CTX];
            let mut frame_buf = [0.0_f32; WIN];
            for f in 0..n_frames {
                let s = f * WIN;
                let e = (s + WIN).min(audio.len());
                frame_buf.fill(0.0);
                frame_buf[..e - s].copy_from_slice(&audio[s..e]);
                probs.push(self.step(&prev_ctx, &frame_buf, &mut ws));
                prev_ctx.copy_from_slice(&frame_buf[WIN - CTX..WIN]);
            }
            return probs;
        }

        let block_frames = 938usize;
        let warmup_frames = 32usize;
        let n_blocks = n_frames.div_ceil(block_frames);
        let block_probs: Vec<Vec<f32>> = (0..n_blocks)
            .into_par_iter()
            .map(|b| {
                let f_start = b * block_frames;
                let f_end = (f_start + block_frames).min(n_frames);
                let warm_start = f_start.saturating_sub(warmup_frames);
                let mut ws = VadWorkspace::new();
                let mut prev_ctx = [0.0_f32; CTX];
                if warm_start > 0 {
                    let cs = warm_start * WIN - CTX;
                    prev_ctx.copy_from_slice(&audio[cs..cs + CTX]);
                }
                let mut frame_buf = [0.0_f32; WIN];
                let mut out = Vec::with_capacity(f_end - f_start);
                for f in warm_start..f_end {
                    let s = f * WIN;
                    let e = (s + WIN).min(audio.len());
                    frame_buf.fill(0.0);
                    frame_buf[..e - s].copy_from_slice(&audio[s..e]);
                    let p = self.step(&prev_ctx, &frame_buf, &mut ws);
                    if f >= f_start {
                        out.push(p);
                    }
                    prev_ctx.copy_from_slice(&frame_buf[WIN - CTX..WIN]);
                }
                out
            })
            .collect();
        block_probs.into_iter().flatten().collect()
    }

    /// Detect speech segments `[(start_sample, end_sample)]` split to <= `max_chunk_s`.
    pub fn detect_speech_segments(&self, audio: &[f32], max_chunk_s: f64) -> Vec<VadSegment> {
        if audio.is_empty() {
            return Vec::new();
        }
        let rms = (audio.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / audio.len() as f64).sqrt();
        if rms < 1e-5 {
            return Vec::new();
        }
        let probs = self.frame_probs(audio);
        let thresh = 0.45_f32;
        let pad_frames = (250 * SR / 1000) / WIN;
        let merge_gap_frames = (400 * SR / 1000) / WIN;

        let mut runs: Vec<(usize, usize)> = Vec::new();
        let mut i = 0usize;
        while i < probs.len() {
            if probs[i] >= thresh {
                let mut j = i + 1;
                let mut p_max = probs[i];
                while j < probs.len() && probs[j] >= thresh {
                    p_max = p_max.max(probs[j]);
                    j += 1;
                }
                if (j - i) >= 10 || ((j - i) >= 3 && p_max >= 0.90) {
                    runs.push((i.saturating_sub(pad_frames), (j + pad_frames).min(probs.len())));
                }
                i = j;
            } else {
                i += 1;
            }
        }

        // RMS fallback for quiet far-field speech (e.g. AMI overlap): keep spans with >= 18 active frames (>=0.20)
        if runs.is_empty() && rms >= 0.001 && rms < 0.02 {
            let mut first_idx = None;
            let mut last_idx = 0usize;
            let mut cnt = 0usize;
            for (idx, &p) in probs.iter().enumerate() {
                if p >= 0.20 {
                    if first_idx.is_none() {
                        first_idx = Some(idx);
                    }
                    last_idx = idx + 1;
                    cnt += 1;
                }
            }
            if cnt >= 18 {
                if let Some(s) = first_idx {
                    runs.push((s.saturating_sub(pad_frames), (last_idx + pad_frames).min(probs.len())));
                }
            }
        }

        if runs.is_empty() {
            return Vec::new();
        }

        let max_samples = (max_chunk_s * SR as f64).round() as usize;
        let max_frames = (max_samples / WIN).max(1);
        let pack_gap_frames = (2500 * SR / 1000) / WIN; // pack brief pauses <= 2.5s within one chunk
        let mut merged = vec![runs[0]];
        for &(s, e) in &runs[1..] {
            let last = merged.last_mut().unwrap();
            let combined_end = last.1.max(e);
            if s <= last.1 + merge_gap_frames
                || (s <= last.1 + pack_gap_frames && combined_end - last.0 <= max_frames)
            {
                last.1 = combined_end;
            } else {
                merged.push((s, e));
            }
        }
        let mut out = Vec::new();
        for (fs, fe) in merged {
            let mut ss = fs * WIN;
            let ee = (fe * WIN).min(audio.len());
            while ee - ss > max_samples {
                let search_s = (ss + (max_samples * 85) / 100) / WIN;
                let search_e = ((ss + max_samples) / WIN).min(probs.len());
                let split_f = (search_s..search_e)
                    .min_by(|&a, &b| probs[a].total_cmp(&probs[b]))
                    .unwrap_or((ss + max_samples) / WIN);
                let split_sample = (split_f * WIN).max(ss + WIN).min(ss + max_samples);
                out.push(VadSegment {
                    start_sample: ss,
                    end_sample: split_sample,
                });
                ss = split_sample;
            }
            if ee > ss {
                out.push(VadSegment {
                    start_sample: ss,
                    end_sample: ee,
                });
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_produces_no_speech_segments() {
        let vad = SileroVad::load_embedded().unwrap();
        let silence = vec![0.0_f32; 16_000 * 2];
        assert!(vad.detect_speech_segments(&silence, 30.0).is_empty());
        let quiet_noise: Vec<f32> = (0..32_000).map(|i| ((i * 13) % 7) as f32 * 1e-6).collect();
        assert!(vad.detect_speech_segments(&quiet_noise, 30.0).is_empty());
    }
}
