//! HuggingFace `GraniteSpeech5ForCTC` safetensors loader and FP8/W4A8 weight packer.
//!
//! - Reads `model.safetensors` (or sharded `model.safetensors.index.json` checkpoints).
//! - Folds `BatchNorm1d` (`running_mean`, `running_var`, `weight`, `bias`, eps=1e-5) into static `(bn_scale, bn_bias)`.
//! - Slices `rel_pos_emb` `[1025, 128]` to active Shaw offsets `384..=640` (`257` rows) pre-scaled by `1/sqrt(128)`.
//! - Quantizes linear weights once at load time to FP8 E4M3 (and optionally INT4 for hill-climbed FFN).

use anyhow::{Context, Result, bail};
use half::{bf16, f16};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;
use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use crate::config::*;
use crate::gpu::{self, DBuf};

#[derive(Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

pub struct WeightArchive {
    _mmaps: Vec<Mmap>,
    shards: Vec<SafeTensors<'static>>,
}

impl WeightArchive {
    pub fn open(dir: &Path) -> Result<Self> {
        let mut paths = Vec::new();
        let single = dir.join("model.safetensors");
        let index = dir.join("model.safetensors.index.json");
        if single.exists() {
            paths.push(single);
        } else if index.exists() {
            let raw = std::fs::read_to_string(&index)?;
            let idx: SafetensorsIndex = serde_json::from_str(&raw)?;
            let files: BTreeSet<String> = idx.weight_map.into_values().collect();
            for f in files {
                paths.push(dir.join(f));
            }
        } else {
            bail!("no model.safetensors or model.safetensors.index.json found in {}", dir.display());
        }

        let mut mmaps = Vec::with_capacity(paths.len());
        let mut shards = Vec::with_capacity(paths.len());
        for p in &paths {
            let file = std::fs::File::open(p).with_context(|| format!("opening {}", p.display()))?;
            let mmap = unsafe { Mmap::map(&file)? };
            let slice: &'static [u8] = unsafe { std::slice::from_raw_parts(mmap.as_ptr(), mmap.len()) };
            let st = SafeTensors::deserialize(slice)?;
            mmaps.push(mmap);
            shards.push(st);
        }
        Ok(Self { _mmaps: mmaps, shards })
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.shards.iter().any(|st| st.tensor(name).is_ok())
    }

    pub fn read_f32(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
        for st in &self.shards {
            if let Ok(t) = st.tensor(name) {
                if t.shape() != expected_shape {
                    bail!("{name}: expected shape {expected_shape:?}, got {:?}", t.shape());
                }
                let data = t.data();
                let n_elems: usize = expected_shape.iter().product();
                let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16);
                let par = n_elems >= 262_144 && threads > 1;
                return match t.dtype() {
                    Dtype::F32 => {
                        let mut out = vec![0.0_f32; n_elems];
                        if par {
                            let chunk = (n_elems / threads).max(16_384);
                            std::thread::scope(|sc| {
                                for (ci, out_c) in out.chunks_mut(chunk).enumerate() {
                                    let s = ci * chunk * 4;
                                    let bytes = &data[s..s + out_c.len() * 4];
                                    sc.spawn(move || {
                                        for (dst, b) in out_c.iter_mut().zip(bytes.chunks_exact(4)) {
                                            *dst = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                                        }
                                    });
                                }
                            });
                        } else {
                            for (dst, b) in out.iter_mut().zip(data.chunks_exact(4)) {
                                *dst = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                            }
                        }
                        Ok(out)
                    }
                    Dtype::BF16 => {
                        let mut out = vec![0.0_f32; n_elems];
                        if par {
                            let chunk = (n_elems / threads).max(16_384);
                            std::thread::scope(|sc| {
                                for (ci, out_c) in out.chunks_mut(chunk).enumerate() {
                                    let s = ci * chunk * 2;
                                    let bytes = &data[s..s + out_c.len() * 2];
                                    sc.spawn(move || {
                                        for (dst, b) in out_c.iter_mut().zip(bytes.chunks_exact(2)) {
                                            *dst = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
                                        }
                                    });
                                }
                            });
                        } else {
                            for (dst, b) in out.iter_mut().zip(data.chunks_exact(2)) {
                                *dst = bf16::from_le_bytes([b[0], b[1]]).to_f32();
                            }
                        }
                        Ok(out)
                    }
                    Dtype::F16 => Ok(data
                        .chunks_exact(2)
                        .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32())
                        .collect()),
                    other => bail!("{name}: unsupported dtype {other:?}"),
                };
            }
        }
        bail!("missing tensor {name}")
    }
}

#[inline(always)]
pub fn quantize_e4m3_val_fast(x: f32) -> u8 {
    let a = x.abs().min(FP8_MAX);
    let code = if a < 0.015625 {
        (a * 512.0).round_ties_even() as u8
    } else {
        let bits = a.to_bits();
        let rounded = bits + 0x0007_FFFF + ((bits >> 20) & 1);
        (((rounded - (120 << 23)) >> 20) as u8).min(0x7e)
    };
    code | if x < 0.0 && code != 0 { 0x80 } else { 0 }
}

fn quantize_row_chunk(w: &[f32], k: usize, q: &mut [u8], s: &mut [f32]) {
    for (r, row) in w.chunks_exact(k).enumerate() {
        let mut amax = 0.0_f32;
        for &v in row {
            amax = amax.max(v.abs());
        }
        let scale = amax.max(1e-12) / FP8_MAX;
        let inv = 1.0 / scale;
        s[r] = scale;
        for (dst, &v) in q[r * k..(r + 1) * k].iter_mut().zip(row) {
            *dst = quantize_e4m3_val_fast(v * inv);
        }
    }
}

pub fn quantize_rows_e4m3(w: &[f32], k: usize) -> (Vec<u8>, Vec<f32>) {
    let n = w.len() / k;
    let mut q = vec![0u8; n * k];
    let mut s = vec![0f32; n];
    let threads = std::thread::available_parallelism().map(|t| t.get()).unwrap_or(4).min(16);
    if w.len() >= 131_072 && n >= threads && threads > 1 {
        let rows_per = n.div_ceil(threads);
        std::thread::scope(|sc| {
            for (ci, (q_c, s_c)) in q.chunks_mut(rows_per * k).zip(s.chunks_mut(rows_per)).enumerate() {
                let w_c = &w[ci * rows_per * k..ci * rows_per * k + q_c.len()];
                sc.spawn(move || quantize_row_chunk(w_c, k, q_c, s_c));
            }
        });
    } else {
        quantize_row_chunk(w, k, &mut q, &mut s);
    }
    (q, s)
}

pub struct Fp8Lin {
    pub w: DBuf,
    pub s: DBuf,
    pub b: Option<DBuf>,
}

impl Fp8Lin {
    fn from_vec(w: &[f32], k: usize, bias: Option<&[f32]>) -> Result<(Self, usize)> {
        let (q, s) = quantize_rows_e4m3(w, k);
        let wd = gpu::upload(&q)?;
        let sd = gpu::upload(&s)?;
        let mut bytes = wd.bytes + sd.bytes;
        let bd = match bias {
            Some(bv) => {
                let d = gpu::upload(bv)?;
                bytes += d.bytes;
                Some(d)
            }
            None => None,
        };
        Ok((Self { w: wd, s: sd, b: bd }, bytes))
    }
}

pub struct LayerNormBuf {
    pub w: DBuf,
    pub b: DBuf,
}

impl LayerNormBuf {
    fn load(ar: &WeightArchive, prefix: &str) -> Result<(Self, usize)> {
        let w = gpu::upload(&ar.read_f32(&format!("{prefix}.weight"), &[HIDDEN])?)?;
        let b = gpu::upload(&ar.read_f32(&format!("{prefix}.bias"), &[HIDDEN])?)?;
        let bytes = w.bytes + b.bytes;
        Ok((Self { w, b }, bytes))
    }
}

pub struct ConformerLayerWeights {
    pub subsample: bool,
    pub norm_ff1: LayerNormBuf,
    pub ff1_l1: Fp8Lin,
    pub ff1_l2: Fp8Lin,
    pub norm_attn: LayerNormBuf,
    pub qkv_proj: Fp8Lin, // fused [3072, 1024]
    pub o_proj: Fp8Lin,
    pub rel_pos_f16: DBuf, // [257, 128] pre-scaled by 1/sqrt(128)
    pub norm_conv: LayerNormBuf,
    pub pw1: Fp8Lin,
    pub dw_conv_f32: DBuf, // [2048, 7]
    pub bn_scale: DBuf,    // [2048] folded BatchNorm scale
    pub bn_bias: DBuf,     // [2048] folded BatchNorm bias
    pub pw2: Fp8Lin,
    pub norm_ff2: LayerNormBuf,
    pub ff2_l1: Fp8Lin,
    pub ff2_l2: Fp8Lin,
    pub norm_out: LayerNormBuf,
}

pub struct GraniteWeights {
    pub input_lin: Fp8Lin,
    pub layers: Vec<ConformerLayerWeights>,
    pub out_proj: Fp8Lin,     // [16384, 1024]
    pub out_mid_proj: Fp8Lin, // [1024, 16384]
    pub total_vram_bytes: usize,
}

impl GraniteWeights {
    pub fn load(dir: &Path) -> Result<Self> {
        let _cfg = ModelJsonConfig::load(dir)?;
        let ar = WeightArchive::open(dir)?;
        let mut total = 0usize;

        let in_w = ar.read_f32("encoder.input_linear.weight", &[HIDDEN, IN_FEAT_DIM])?;
        let in_b = ar.read_f32("encoder.input_linear.bias", &[HIDDEN])?;
        let (input_lin, b) = Fp8Lin::from_vec(&in_w, IN_FEAT_DIM, Some(&in_b))?;
        total += b;

        let rel_scale = (HEAD_DIM as f32).sqrt().recip();
        let rel_lo = MAX_POS_EMB - CONTEXT_SIZE; // 384
        let rel_hi = MAX_POS_EMB + CONTEXT_SIZE; // 640

        let mut layers = Vec::with_capacity(NUM_LAYERS);
        for l in 0..NUM_LAYERS {
            let p = format!("encoder.layers.{l}.");
            let (norm_ff1, b0) = LayerNormBuf::load(&ar, &format!("{p}norm_feed_forward1"))?;
            let (ff1_l1, b1) = Fp8Lin::from_vec(
                &ar.read_f32(&format!("{p}feed_forward1.linear1.weight"), &[INTERMEDIATE, HIDDEN])?,
                HIDDEN,
                Some(&ar.read_f32(&format!("{p}feed_forward1.linear1.bias"), &[INTERMEDIATE])?),
            )?;
            let (ff1_l2, b2) = Fp8Lin::from_vec(
                &ar.read_f32(&format!("{p}feed_forward1.linear2.weight"), &[HIDDEN, INTERMEDIATE])?,
                INTERMEDIATE,
                Some(&ar.read_f32(&format!("{p}feed_forward1.linear2.bias"), &[HIDDEN])?),
            )?;

            let (norm_attn, b3) = LayerNormBuf::load(&ar, &format!("{p}norm_self_att"))?;
            let mut qkv_w = ar.read_f32(&format!("{p}self_attn.q_proj.weight"), &[HIDDEN, HIDDEN])?;
            qkv_w.extend(ar.read_f32(&format!("{p}self_attn.k_proj.weight"), &[HIDDEN, HIDDEN])?);
            qkv_w.extend(ar.read_f32(&format!("{p}self_attn.v_proj.weight"), &[HIDDEN, HIDDEN])?);
            let (qkv_proj, b4) = Fp8Lin::from_vec(&qkv_w, HIDDEN, None)?;
            let (o_proj, b5) = Fp8Lin::from_vec(
                &ar.read_f32(&format!("{p}self_attn.o_proj.weight"), &[HIDDEN, HIDDEN])?,
                HIDDEN,
                Some(&ar.read_f32(&format!("{p}self_attn.o_proj.bias"), &[HIDDEN])?),
            )?;
            let rel_full = ar.read_f32(&format!("{p}self_attn.rel_pos_emb.weight"), &[REL_POS_TABLE_LEN, HEAD_DIM])?;
            let rel_slice: Vec<u16> = rel_full[rel_lo * HEAD_DIM..(rel_hi + 1) * HEAD_DIM]
                .iter()
                .map(|&v| f16::from_f32(v * rel_scale).to_bits())
                .collect();
            let rel_pos_f16 = gpu::upload(&rel_slice)?;

            let (norm_conv, b6) = LayerNormBuf::load(&ar, &format!("{p}norm_conv"))?;
            let (pw1, b7) = Fp8Lin::from_vec(
                &ar.read_f32(&format!("{p}conv.pointwise_lin1.weight"), &[CONV_INNER * 2, HIDDEN])?,
                HIDDEN,
                Some(&ar.read_f32(&format!("{p}conv.pointwise_lin1.bias"), &[CONV_INNER * 2])?),
            )?;
            let dw_raw = ar.read_f32(&format!("{p}conv.depthwise_conv.weight"), &[CONV_INNER, 1, CONV_KERNEL])?;
            let mut dw_kc = vec![0.0_f32; CONV_KERNEL * CONV_INNER];
            for c in 0..CONV_INNER {
                for k in 0..CONV_KERNEL {
                    dw_kc[k * CONV_INNER + c] = dw_raw[c * CONV_KERNEL + k];
                }
            }
            let dw_conv_f32 = gpu::upload(&dw_kc)?;
            let bn_gamma = ar.read_f32(&format!("{p}conv.norm.weight"), &[CONV_INNER])?;
            let bn_beta = ar.read_f32(&format!("{p}conv.norm.bias"), &[CONV_INNER])?;
            let bn_mean = ar.read_f32(&format!("{p}conv.norm.running_mean"), &[CONV_INNER])?;
            let bn_var = ar.read_f32(&format!("{p}conv.norm.running_var"), &[CONV_INNER])?;
            let mut s_vec = vec![0.0_f32; CONV_INNER];
            let mut b_vec = vec![0.0_f32; CONV_INNER];
            for c in 0..CONV_INNER {
                let sc = bn_gamma[c] / (bn_var[c] + NORM_EPS).sqrt();
                s_vec[c] = sc;
                b_vec[c] = bn_beta[c] - sc * bn_mean[c];
            }
            let bn_scale = gpu::upload(&s_vec)?;
            let bn_bias = gpu::upload(&b_vec)?;
            let (pw2, b8) = Fp8Lin::from_vec(
                &ar.read_f32(&format!("{p}conv.pointwise_lin2.weight"), &[HIDDEN, CONV_INNER])?,
                CONV_INNER,
                Some(&ar.read_f32(&format!("{p}conv.pointwise_lin2.bias"), &[HIDDEN])?),
            )?;

            let (norm_ff2, b9) = LayerNormBuf::load(&ar, &format!("{p}norm_feed_forward2"))?;
            let (ff2_l1, b10) = Fp8Lin::from_vec(
                &ar.read_f32(&format!("{p}feed_forward2.linear1.weight"), &[INTERMEDIATE, HIDDEN])?,
                HIDDEN,
                Some(&ar.read_f32(&format!("{p}feed_forward2.linear1.bias"), &[INTERMEDIATE])?),
            )?;
            let (ff2_l2, b11) = Fp8Lin::from_vec(
                &ar.read_f32(&format!("{p}feed_forward2.linear2.weight"), &[HIDDEN, INTERMEDIATE])?,
                INTERMEDIATE,
                Some(&ar.read_f32(&format!("{p}feed_forward2.linear2.bias"), &[HIDDEN])?),
            )?;
            let (norm_out, b12) = LayerNormBuf::load(&ar, &format!("{p}norm_out"))?;

            total += b0 + b1 + b2 + b3 + b4 + b5 + rel_pos_f16.bytes
                + b6 + b7 + dw_conv_f32.bytes + bn_scale.bytes + bn_bias.bytes + b8
                + b9 + b10 + b11 + b12;

            layers.push(ConformerLayerWeights {
                subsample: l == 0 || l == 1,
                norm_ff1,
                ff1_l1,
                ff1_l2,
                norm_attn,
                qkv_proj,
                o_proj,
                rel_pos_f16,
                norm_conv,
                pw1,
                dw_conv_f32,
                bn_scale,
                bn_bias,
                pw2,
                norm_ff2,
                ff2_l1,
                ff2_l2,
                norm_out,
            });
        }

        let out_w_name = if ar.has_tensor("encoder.out.weight") { "encoder.out.weight" } else { "ctc_head.weight" };
        let out_b_name = if ar.has_tensor("encoder.out.bias") { "encoder.out.bias" } else { "ctc_head.bias" };
        let (out_proj, bo) = Fp8Lin::from_vec(
            &ar.read_f32(out_w_name, &[VOCAB_SIZE, HIDDEN])?,
            HIDDEN,
            Some(&ar.read_f32(out_b_name, &[VOCAB_SIZE])?),
        )?;
        let (out_mid_proj, bm) = Fp8Lin::from_vec(
            &ar.read_f32("encoder.out_mid.weight", &[HIDDEN, VOCAB_SIZE])?,
            VOCAB_SIZE,
            Some(&ar.read_f32("encoder.out_mid.bias", &[HIDDEN])?),
        )?;
        total += bo + bm;
        gpu::ctx_sync()?;

        Ok(Self {
            input_lin,
            layers,
            out_proj,
            out_mid_proj,
            total_vram_bytes: total,
        })
    }
}
