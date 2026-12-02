//! Pure-Rust Granite Speech 5.0 feature extractor matching `GraniteSpeech5FeatureExtractor`.
//!
//! 80-bin HTK log10-mel spectrogram (`n_fft=512`, `win=400`, `hop=160`, reflect pad),
//! floored at `max - 8.0`, affine `(x / 4 + 1)`, plus 1st-order deltas (`win_length=3`),
//! stacked 2x -> `[T_in, 320]` FP32 features.
//! Accelerated with AVX2+FMA on x86_64 and parallelized across segments via `rayon`.

use crate::config::{FRAME_STACKING, HOP_LENGTH, IN_FEAT_DIM, LOGMEL_FLOOR_DB, N_FFT, N_MELS, SAMPLE_RATE, WIN_LENGTH};
use crate::vad::VadSegment;
use rayon::prelude::*;
use realfft::{RealFftPlanner, RealToComplex};
use std::sync::Arc;

const N_FREQS: usize = N_FFT / 2 + 1; // 257
const N_FREQS_PAD: usize = 264;       // padded multiple of 8 for branchless AVX2

pub struct MelExtractor {
    window: Vec<f32>, // [N_FFT]
    fb_pad: Vec<f32>, // [N_MELS, 264]
    r2c: Arc<dyn RealToComplex<f32>>,
    use_avx2: bool,
}

fn hz_to_mel_htk(f: f64) -> f64 {
    2595.0 * (1.0 + f / 700.0).log10()
}

fn mel_to_hz_htk(m: f64) -> f64 {
    700.0 * (10.0_f64.powf(m / 2595.0) - 1.0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_264_avx2(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i < 256 {
        unsafe {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i + 8)), _mm256_loadu_ps(b.add(i + 8)), acc1);
        }
        i += 16;
    }
    unsafe {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(256)), _mm256_loadu_ps(b.add(256)), acc0);
    }
    let sum8 = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps(sum8, 1);
    let lo = _mm256_castps256_ps128(sum8);
    let sum4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum4);
    let sums = _mm_add_ps(sum4, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

impl MelExtractor {
    pub fn new() -> Self {
        let mut window = vec![0.0_f32; N_FFT];
        let pad_left = (N_FFT - WIN_LENGTH) / 2;
        for n in 0..WIN_LENGTH {
            let w = 0.5 * (1.0 - (2.0 * std::f64::consts::PI * n as f64 / WIN_LENGTH as f64).cos());
            window[pad_left + n] = w as f32;
        }

        let f_max = (SAMPLE_RATE / 2) as f64;
        let m_min = hz_to_mel_htk(0.0);
        let m_max = hz_to_mel_htk(f_max);
        let mut f_pts = vec![0.0_f64; N_MELS + 2];
        for i in 0..(N_MELS + 2) {
            let m = m_min + (m_max - m_min) * (i as f64) / ((N_MELS + 1) as f64);
            f_pts[i] = mel_to_hz_htk(m);
        }

        let mut fb_pad = vec![0.0_f32; N_MELS * N_FREQS_PAD];
        for m in 0..N_MELS {
            let f_lo = f_pts[m];
            let f_mid = f_pts[m + 1];
            let f_hi = f_pts[m + 2];
            let d_up = (f_mid - f_lo).max(1e-12);
            let d_dn = (f_hi - f_mid).max(1e-12);
            for k in 0..N_FREQS {
                let freq = f_max * (k as f64) / ((N_FREQS - 1) as f64);
                let up = (freq - f_lo) / d_up;
                let dn = (f_hi - freq) / d_dn;
                fb_pad[m * N_FREQS_PAD + k] = up.min(dn).max(0.0) as f32;
            }
        }

        let mut planner = RealFftPlanner::<f32>::new();
        let r2c = planner.plan_fft_forward(N_FFT);
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        Self { window, fb_pad, r2c, use_avx2 }
    }

    pub fn extract(&self, audio: &[f32]) -> (Vec<f32>, usize) {
        let mel_frames = audio.len() / HOP_LENGTH;
        if mel_frames == 0 {
            return (Vec::new(), 0);
        }
        let num_frames = mel_frames.div_ceil(FRAME_STACKING) * FRAME_STACKING;
        let num_samples_needed = (num_frames - 1) * HOP_LENGTH + 1;
        let raw_len = audio.len().max(num_samples_needed);

        let pad_half = N_FFT / 2;
        let mut padded = vec![0.0_f32; raw_len + 2 * pad_half];
        padded[pad_half..pad_half + audio.len()].copy_from_slice(audio);
        for i in 0..pad_half {
            let l_idx = (i + 1).min(raw_len - 1);
            padded[pad_half - 1 - i] = padded[pad_half + l_idx];
            let r_idx = raw_len.saturating_sub(2 + i);
            padded[pad_half + raw_len + i] = padded[pad_half + r_idx];
        }

        let mut fft_in = vec![0.0_f32; N_FFT];
        let mut fft_out = self.r2c.make_output_vec();
        let mut scratch = self.r2c.make_scratch_vec();
        let mut pow_buf = [0.0_f32; N_FREQS_PAD];

        let mut logmel = vec![0.0_f32; num_frames * N_MELS];
        let mut mx = f32::NEG_INFINITY;

        for t in 0..num_frames {
            let s = t * HOP_LENGTH;
            for i in 0..N_FFT {
                fft_in[i] = padded[s + i] * self.window[i];
            }
            self.r2c
                .process_with_scratch(&mut fft_in, &mut fft_out, &mut scratch)
                .expect("r2c fft failed");
            for k in 0..N_FREQS {
                let c = fft_out[k];
                pow_buf[k] = c.re * c.re + c.im * c.im;
            }
            let row = &mut logmel[t * N_MELS..(t + 1) * N_MELS];
            for m in 0..N_MELS {
                let f_row = &self.fb_pad[m * N_FREQS_PAD..(m + 1) * N_FREQS_PAD];
                let acc = {
                    #[cfg(target_arch = "x86_64")]
                    if self.use_avx2 {
                        unsafe { dot_264_avx2(pow_buf.as_ptr(), f_row.as_ptr()) }
                    } else {
                        let mut s = 0.0_f32;
                        for k in 0..N_FREQS {
                            s += pow_buf[k] * f_row[k];
                        }
                        s
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        let mut s = 0.0_f32;
                        for k in 0..N_FREQS {
                            s += pow_buf[k] * f_row[k];
                        }
                        s
                    }
                };
                let lm = acc.max(1e-10).log10();
                if lm > mx {
                    mx = lm;
                }
                row[m] = lm;
            }
        }

        let floor_val = mx - LOGMEL_FLOOR_DB;
        for v in &mut logmel {
            *v = v.max(floor_val) * 0.25 + 1.0;
        }

        let t_in = num_frames / FRAME_STACKING;
        let mut out = vec![0.0_f32; t_in * IN_FEAT_DIM];
        for tp in 0..t_in {
            for sub in 0..FRAME_STACKING {
                let t = tp * FRAME_STACKING + sub;
                let t_prev = t.saturating_sub(1);
                let t_next = (t + 1).min(num_frames - 1);
                let base_dst = tp * IN_FEAT_DIM + sub * (2 * N_MELS);
                let cur = &logmel[t * N_MELS..(t + 1) * N_MELS];
                let prev = &logmel[t_prev * N_MELS..(t_prev + 1) * N_MELS];
                let next = &logmel[t_next * N_MELS..(t_next + 1) * N_MELS];
                out[base_dst..base_dst + N_MELS].copy_from_slice(cur);
                for m in 0..N_MELS {
                    out[base_dst + N_MELS + m] = (next[m] - prev[m]) * 0.5;
                }
            }
        }
        (out, t_in)
    }

    /// Extract features across multiple VAD segments in parallel via `rayon` when `segs.len() > 1`.
    pub fn extract_segments(&self, audio: &[f32], segs: &[VadSegment]) -> Vec<(Vec<f32>, usize, usize)> {
        if segs.len() <= 1 {
            return segs
                .iter()
                .enumerate()
                .map(|(i, s)| {
                    let (f, n) = self.extract(&audio[s.start_sample..s.end_sample]);
                    (f, n, i)
                })
                .collect();
        }
        segs.par_iter()
            .enumerate()
            .map(|(i, s)| {
                let (f, n) = self.extract(&audio[s.start_sample..s.end_sample]);
                (f, n, i)
            })
            .collect()
    }
}
