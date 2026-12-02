//! Pure-Rust sm_89 GPU inference engine (Sm89OxideEngine) for GraniteSpeech5ForCTC.
//!
//! - Zero Python, zero PyTorch, zero C++ runtime dependencies.
//! - Enforces 0 B local register spill check across all compiled sm_89 kernels at startup.
//! - Tiled Layer-7 self-conditioning & CTC head (T_tile = 256 -> <= 16 MiB logit buffer).
//! - Bucketed CUDA Graphs for short clips (B=1, S_in <= 1536) and batched chunks (B=2/4/8, S_in=1536).
//! - Identical FP8 W8A8 numerical path across all durations (zero duration-gated precision cliffs).

use anyhow::{Context, Result, bail};
use cuda_core::{CudaContext, LaunchConfig, Stream};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use crate::backend::{AsrBackend, ChunkFeatures, PrecisionMode};
use crate::config::*;
use crate::gpu::{self, DBuf, Graph, Pinned};
use crate::kernels::{
    self as k, CONV_C, EPI_BF16, EPI_BF16_SILU, EPI_F16, EPI_F32, EPI_RESID_BF16, GemmArgs, HEADS,
    HID, INTER, VOCAB, granite_sm89,
};
use crate::model::GraniteWeights;

pub const B_MAX: usize = 8;
pub const S_IN_MAX: usize = 1536;
pub const M_MAX: usize = B_MAX * S_IN_MAX; // 12,288 frames
pub const TILE_LOGIT: usize = 1536; // 1536 * 16384 * 4 B = 96 MiB <= scratch_main (97 MiB)

const GEMM_SMEM_BK64: usize = 24_576;
const GEMM_SMEM_BM128: usize = 33_792;
const ATTN_SMEM: usize = 57_344;

const S_IN_BUCKETS: [usize; 7] = [128, 256, 384, 512, 768, 1024, 1536];

#[derive(Hash, PartialEq, Eq, Clone, Copy)]
struct GraphKey {
    batch: usize,
    s_in: usize,
}

struct Workspace {
    feat_in: DBuf,      // [M_MAX, 320] F32 (~15 MiB)
    hidden_a: DBuf,     // [M_MAX + 128, 1024] BF16 (~24.25 MiB)
    hidden_b: DBuf,     // [M_MAX/2 + 128, 1024] BF16 (~12.25 MiB)
    aq: DBuf,           // max([M_MAX + 128, 4096], [TILE_LOGIT + 128, 16384]) E4M3 (~48.5 MiB)
    sa: DBuf,           // [M_MAX + 128] F32
    scratch_main: DBuf, // max([M_MAX + 128, 4096] BF16, [TILE_LOGIT, 16384] F32) (~97 MiB)
    scratch_aux: DBuf,  // [M_MAX + 128, 2048] BF16 (~48.5 MiB)
    valid_in_d: DBuf,   // [B_MAX] u32
    valid_s0_d: DBuf,   // [B_MAX] u32
    valid_s1_d: DBuf,   // [B_MAX] u32
    out_ids_d: DBuf,    // [M_MAX / 4 + 128] u32
    total_bytes: usize,
}

impl Workspace {
    fn new() -> Result<Self> {
        let feat_in = DBuf::new(M_MAX * IN_FEAT_DIM * 4)?;
        let hidden_a = DBuf::new((M_MAX + 128) * HID * 2)?;
        let hidden_b = DBuf::new((M_MAX / 2 + 128) * HID * 2)?;
        let aq_bytes = ((M_MAX + 128) * INTER).max((TILE_LOGIT + 128) * VOCAB);
        let aq = DBuf::new(aq_bytes)?;
        let sa = DBuf::new((M_MAX + 128) * 4)?;
        let main_bytes = ((M_MAX + 128) * INTER * 2).max(TILE_LOGIT * VOCAB * 4);
        let scratch_main = DBuf::new(main_bytes)?;
        let scratch_aux = DBuf::new((M_MAX + 128) * CONV_C * 2)?;
        let valid_in_d = DBuf::new(B_MAX * 4)?;
        let valid_s0_d = DBuf::new(B_MAX * 4)?;
        let valid_s1_d = DBuf::new(B_MAX * 4)?;
        let out_ids_d = DBuf::new((M_MAX / 4 + 128) * 4)?;
        let total_bytes = feat_in.bytes
            + hidden_a.bytes
            + hidden_b.bytes
            + aq.bytes
            + sa.bytes
            + scratch_main.bytes
            + scratch_aux.bytes
            + valid_in_d.bytes
            + valid_s0_d.bytes
            + valid_s1_d.bytes
            + out_ids_d.bytes;
        Ok(Self {
            feat_in,
            hidden_a,
            hidden_b,
            aq,
            sa,
            scratch_main,
            scratch_aux,
            valid_in_d,
            valid_s0_d,
            valid_s1_d,
            out_ids_d,
            total_bytes,
        })
    }
}

pub struct Sm89OxideEngine {
    weights: GraniteWeights,
    ws: Workspace,
    graphs: HashMap<GraphKey, Graph>,
    feat_h: Pinned<f32>,
    valid_h: Pinned<u32>,
    out_ids_h: Pinned<u32>,
    healthy: Arc<AtomicBool>,
    module: granite_sm89::LoadedModule,
    stream: Arc<Stream>,
    _ctx: Arc<CudaContext>,
}

impl Sm89OxideEngine {
    pub fn new(model_dir: &Path, verbose: bool) -> Result<Self> {
        let ctx = CudaContext::new(0)?;
        ctx.bind_to_thread()?;
        let stream = ctx.new_stream()?;
        let module = k::load(&ctx)?;
        let cm = module.as_cuda_module();

        let kernel_smem = [
            ("quant_input_320", 0),
            ("mask_bf16_1024", 0),
            ("layernorm_quant_1024", 0),
            ("layernorm_bf16_1024", 0),
            ("quant_bf16_row", 0),
            ("quant_bf16_tile_1024", 0),
            ("block_shaw_attn_128", ATTN_SMEM),
            ("conv_glu_mask", 0),
            ("dwconv_bn_silu_quant", 0),
            ("pair_avg_pool_1024", 0),
            ("softmax_quant_16384", 0),
            ("argmax_16384", 0),
            (k::gemm_bk64_name::<EPI_BF16, 0>(), GEMM_SMEM_BK64),
            (k::gemm_bk64_name::<EPI_BF16_SILU, 0>(), GEMM_SMEM_BK64),
            (k::gemm_bk64_name::<EPI_F16, 0>(), GEMM_SMEM_BK64),
            (k::gemm_bk64_name::<EPI_RESID_BF16, 0>(), GEMM_SMEM_BK64),
            (k::gemm_bk64_name::<EPI_RESID_BF16, 1>(), GEMM_SMEM_BK64),
            (k::gemm_bk64_name::<EPI_F32, 0>(), GEMM_SMEM_BK64),
            (k::gemm_bm128_name::<EPI_BF16, 0>(), GEMM_SMEM_BM128),
            (k::gemm_bm128_name::<EPI_BF16_SILU, 0>(), GEMM_SMEM_BM128),
            (k::gemm_bm128_name::<EPI_F16, 0>(), GEMM_SMEM_BM128),
            (k::gemm_bm128_name::<EPI_RESID_BF16, 0>(), GEMM_SMEM_BM128),
            (k::gemm_bm128_name::<EPI_RESID_BF16, 1>(), GEMM_SMEM_BM128),
            (k::gemm_bm128_name::<EPI_F32, 0>(), GEMM_SMEM_BM128),
        ];

        if verbose {
            eprintln!("granite-stt-l4: checking sm_89 kernels (0 B local spill gate)...");
        }
        for (name, smem_bytes) in kernel_smem {
            let f = cm
                .load_function(name)
                .with_context(|| format!("load_function({name}) failed"))?;
            let cu_f = unsafe { f.cu_function() };
            if smem_bytes > 0 {
                gpu::set_max_dyn_smem(cu_f, smem_bytes)?;
            }
            let (regs, local) = gpu::func_regs_local(cu_f);
            if verbose {
                eprintln!("  {name}: {regs} regs, {local} B local, {smem_bytes} B smem");
            }
            if local > 0 {
                bail!("kernel {name} has {local} B local memory spill (0 B required)");
            }
        }

        let t0 = std::time::Instant::now();
        let weights = GraniteWeights::load(model_dir)?;
        let ws = Workspace::new()?;
        if verbose {
            eprintln!(
                "granite-stt-l4: weights={:.1} MiB + workspace={:.1} MiB loaded in {:.2}s",
                weights.total_vram_bytes as f64 / (1024.0 * 1024.0),
                ws.total_bytes as f64 / (1024.0 * 1024.0),
                t0.elapsed().as_secs_f32()
            );
        }

        let feat_h = Pinned::new(M_MAX * IN_FEAT_DIM)?;
        let valid_h = Pinned::new(B_MAX)?;
        let out_ids_h = Pinned::new(M_MAX / 4 + 128)?;
        gpu::ctx_sync()?;

        let mut engine = Self {
            weights,
            ws,
            graphs: HashMap::new(),
            feat_h,
            valid_h,
            out_ids_h,
            healthy: Arc::new(AtomicBool::new(true)),
            module,
            stream,
            _ctx: ctx,
        };

        for &s_in in &S_IN_BUCKETS {
            engine.ensure_graph(GraphKey { batch: 1, s_in })?;
        }
        for &s_in in &[256usize, 512, 768, 1024, 1536] {
            engine.ensure_graph(GraphKey { batch: 8, s_in })?;
        }
        for &batch in &[2usize, 4] {
            for &s_in in &[256usize, 512, 1024, 1536] {
                engine.ensure_graph(GraphKey { batch, s_in })?;
            }
        }
        if verbose {
            eprintln!("granite-stt-l4: captured {} CUDA Graphs", engine.graphs.len());
        }

        Ok(engine)
    }

    pub fn debug_clip(&mut self, features: &[f32], n_frames: usize) -> Result<serde_json::Value> {
        let s_in = S_IN_BUCKETS
            .iter()
            .copied()
            .find(|&b| b >= n_frames)
            .unwrap_or_else(|| n_frames.div_ceil(128) * 128);
        let feat_slice = self.feat_h.as_mut_slice();
        feat_slice[..s_in * IN_FEAT_DIM].fill(0.0);
        feat_slice[..n_frames * IN_FEAT_DIM].copy_from_slice(&features[..n_frames * IN_FEAT_DIM]);
        self.valid_h.as_mut_slice()[0] = n_frames as u32;
        let cs = self.stream.cu_stream();
        gpu::htod_async(self.ws.feat_in.ptr, &self.feat_h, s_in * IN_FEAT_DIM, cs)?;
        gpu::htod_async(self.ws.valid_in_d.ptr, &self.valid_h, 1, cs)?;
        gpu::sync(cs)?;

        let ws = &self.ws;
        let dl_bf16 = |ptr_buf: &DBuf, n_u16: usize| -> Result<Vec<f32>> {
            let raw: Vec<u16> = gpu::download(ptr_buf, n_u16)?;
            Ok(raw.into_iter().map(|u| half::bf16::from_bits(u).to_f32()).collect())
        };
        let chk = |name: &str, v: &[f32]| -> serde_json::Value {
            let nans = v.iter().filter(|x| !x.is_finite()).count();
            let mx = v.iter().filter(|x| x.is_finite()).fold(0.0_f32, |a, &b| a.max(b.abs()));
            serde_json::json!({"op": name, "nans": nans, "max_abs": mx, "head8": &v[..v.len().min(8)]})
        };

        unsafe {
            self.module.quant_input_320(
                &self.stream,
                LaunchConfig { grid_dim: (s_in as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                ws.feat_in.ptr as *const f32,
                ws.valid_in_d.ptr as *const u32,
                ws.aq.ptr as *mut u32,
                ws.sa.ptr as *mut f32,
                s_in as u32,
                s_in as u32,
            )?;
        }
        self.gemm(EPI_BF16, 0, s_in, GemmArgs {
            a: ws.aq.ptr, sa: ws.sa.ptr, b: self.weights.input_lin.w.ptr, sb: self.weights.input_lin.s.ptr,
            bias: self.weights.input_lin.b.as_ref().unwrap().ptr,
            m: s_in as u32, k: IN_FEAT_DIM as u32, n: HID as u32, out0: ws.hidden_a.ptr,
        })?;
        unsafe {
            self.module.mask_bf16_1024(
                &self.stream,
                LaunchConfig { grid_dim: (s_in as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                ws.hidden_a.ptr as *mut u32,
                ws.valid_in_d.ptr as *const u32,
                s_in as u32,
                s_in as u32,
            )?;
        }

        let mut trace = Vec::new();
        let mut h_ptr = ws.hidden_a.ptr;
        let mut h_buf = &ws.hidden_a;
        let mut v_ptr = ws.valid_in_d.ptr;
        let mut cur_s = s_in;
        let mut cur_m = s_in;
        let mut cur_v = n_frames;

        for (l, ly) in self.weights.layers.iter().enumerate() {
            unsafe {
                self.module.layernorm_quant_1024(
                    &self.stream,
                    LaunchConfig { grid_dim: (cur_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    h_ptr as *const u32, ly.norm_ff1.w.ptr as *const f32, ly.norm_ff1.b.ptr as *const f32,
                    v_ptr as *const u32, ws.aq.ptr as *mut u32, ws.sa.ptr as *mut f32, cur_s as u32, cur_m as u32,
                )?;
            }
            self.gemm(EPI_BF16_SILU, 0, cur_m, GemmArgs {
                a: ws.aq.ptr, sa: ws.sa.ptr, b: ly.ff1_l1.w.ptr, sb: ly.ff1_l1.s.ptr, bias: ly.ff1_l1.b.as_ref().unwrap().ptr,
                m: cur_m as u32, k: HID as u32, n: INTER as u32, out0: ws.scratch_main.ptr,
            })?;
            unsafe {
                self.module.quant_bf16_row(
                    &self.stream,
                    LaunchConfig { grid_dim: (cur_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    ws.scratch_main.ptr as *const u32, v_ptr as *const u32, ws.aq.ptr as *mut u32, ws.sa.ptr as *mut f32,
                    INTER as u32, cur_s as u32, cur_m as u32,
                )?;
            }
            self.gemm(EPI_RESID_BF16, 1, cur_m, GemmArgs {
                a: ws.aq.ptr, sa: ws.sa.ptr, b: ly.ff1_l2.w.ptr, sb: ly.ff1_l2.s.ptr, bias: ly.ff1_l2.b.as_ref().unwrap().ptr,
                m: cur_m as u32, k: INTER as u32, n: HID as u32, out0: h_ptr,
            })?;
            gpu::sync(cs)?;
            if l == 0 {
                let v = dl_bf16(h_buf, cur_v * HID)?;
                trace.push(chk("l0_ff1", &v));
            }

            unsafe {
                self.module.layernorm_quant_1024(
                    &self.stream,
                    LaunchConfig { grid_dim: (cur_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    h_ptr as *const u32, ly.norm_attn.w.ptr as *const f32, ly.norm_attn.b.ptr as *const f32,
                    v_ptr as *const u32, ws.aq.ptr as *mut u32, ws.sa.ptr as *mut f32, cur_s as u32, cur_m as u32,
                )?;
            }
            self.gemm(EPI_F16, 0, cur_m, GemmArgs {
                a: ws.aq.ptr, sa: ws.sa.ptr, b: ly.qkv_proj.w.ptr, sb: ly.qkv_proj.s.ptr, bias: 0,
                m: cur_m as u32, k: HID as u32, n: (3 * HID) as u32, out0: ws.scratch_main.ptr,
            })?;
            let attn_blocks = cur_s.div_ceil(CONTEXT_SIZE);
            unsafe {
                self.module.block_shaw_attn_128(
                    &self.stream,
                    LaunchConfig { grid_dim: ((attn_blocks * 2) as u32, HEADS as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: ATTN_SMEM as u32 },
                    ws.scratch_main.ptr as *const u16, ly.rel_pos_f16.ptr as *const u16,
                    v_ptr as *const u32, ws.scratch_aux.ptr as *mut u32, cur_s as u32,
                )?;
                if l == 0 {
                    gpu::sync(cs)?;
                    let va = dl_bf16(&ws.scratch_aux, cur_v * HID)?;
                    trace.push(chk("l0_attn_ctx", &va));
                }
                self.module.quant_bf16_row(
                    &self.stream,
                    LaunchConfig { grid_dim: (cur_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    ws.scratch_aux.ptr as *const u32, v_ptr as *const u32, ws.aq.ptr as *mut u32, ws.sa.ptr as *mut f32,
                    HID as u32, cur_s as u32, cur_m as u32,
                )?;
            }
            self.gemm(EPI_RESID_BF16, 0, cur_m, GemmArgs {
                a: ws.aq.ptr, sa: ws.sa.ptr, b: ly.o_proj.w.ptr, sb: ly.o_proj.s.ptr, bias: ly.o_proj.b.as_ref().unwrap().ptr,
                m: cur_m as u32, k: HID as u32, n: HID as u32, out0: h_ptr,
            })?;
            gpu::sync(cs)?;
            if l == 0 {
                let v = dl_bf16(h_buf, cur_v * HID)?;
                trace.push(chk("l0_attn_resid", &v));
            }

            unsafe {
                self.module.layernorm_quant_1024(
                    &self.stream,
                    LaunchConfig { grid_dim: (cur_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    h_ptr as *const u32, ly.norm_conv.w.ptr as *const f32, ly.norm_conv.b.ptr as *const f32,
                    v_ptr as *const u32, ws.aq.ptr as *mut u32, ws.sa.ptr as *mut f32, cur_s as u32, cur_m as u32,
                )?;
            }
            self.gemm(EPI_BF16, 0, cur_m, GemmArgs {
                a: ws.aq.ptr, sa: ws.sa.ptr, b: ly.pw1.w.ptr, sb: ly.pw1.s.ptr, bias: ly.pw1.b.as_ref().unwrap().ptr,
                m: cur_m as u32, k: HID as u32, n: INTER as u32, out0: ws.scratch_main.ptr,
            })?;
            unsafe {
                self.module.conv_glu_mask(
                    &self.stream,
                    LaunchConfig { grid_dim: (cur_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    ws.scratch_main.ptr as *const u32, v_ptr as *const u32, ws.scratch_aux.ptr as *mut u32,
                    cur_s as u32, cur_m as u32,
                )?;
            }
            let conv_stride = if ly.subsample { 2 } else { 1 };
            let next_s = if ly.subsample { cur_s / 2 } else { cur_s };
            let next_m = next_s;
            let next_v = if ly.subsample { cur_v / 2 } else { cur_v };
            if l == 0 {
                gpu::sync(cs)?;
                let vpw1 = dl_bf16(&ws.scratch_main, cur_v * INTER)?;
                trace.push(chk("l0_pw1", &vpw1));
                let vglu = dl_bf16(&ws.scratch_aux, cur_v * CONV_C)?;
                trace.push(chk("l0_glu", &vglu));
            }
            let (next_h_ptr, next_h_buf, next_v_ptr) = if l == 0 {
                (ws.hidden_b.ptr, &ws.hidden_b, ws.valid_s0_d.ptr)
            } else if l == 1 {
                (ws.hidden_a.ptr, &ws.hidden_a, ws.valid_s1_d.ptr)
            } else {
                (h_ptr, h_buf, v_ptr)
            };
            unsafe {
                self.module.dwconv_bn_silu_quant(
                    &self.stream,
                    LaunchConfig { grid_dim: (next_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    ws.scratch_aux.ptr as *const u32, ly.dw_conv_f32.ptr as *const f32,
                    ly.bn_scale.ptr as *const f32, ly.bn_bias.ptr as *const f32,
                    v_ptr as *const u32, ws.aq.ptr as *mut u32, ws.sa.ptr as *mut f32,
                    cur_s as u32, next_s as u32, conv_stride, next_m as u32,
                )?;
                if ly.subsample {
                    self.module.pair_avg_pool_1024(
                        &self.stream,
                        LaunchConfig { grid_dim: (next_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                        h_ptr as *const u32, v_ptr as *const u32, next_h_ptr as *mut u32, next_v_ptr as *mut u32,
                        cur_s as u32, next_s as u32, next_m as u32,
                    )?;
                }
            }
            h_ptr = next_h_ptr;
            h_buf = next_h_buf;
            v_ptr = next_v_ptr;
            cur_s = next_s;
            cur_m = next_m;
            cur_v = next_v;
            if l == 0 {
                gpu::sync(cs)?;
                let sa_dw: Vec<f32> = gpu::download(&ws.sa, cur_v)?;
                let vpool = dl_bf16(h_buf, cur_v * HID)?;
                trace.push(serde_json::json!({"op": "l0_dw_sa", "nans": sa_dw.iter().filter(|x| !x.is_finite()).count(), "head8": &sa_dw[..sa_dw.len().min(8)]}));
                trace.push(chk("l0_pool", &vpool));
            }
            self.gemm(EPI_RESID_BF16, 0, cur_m, GemmArgs {
                a: ws.aq.ptr, sa: ws.sa.ptr, b: ly.pw2.w.ptr, sb: ly.pw2.s.ptr, bias: ly.pw2.b.as_ref().unwrap().ptr,
                m: cur_m as u32, k: CONV_C as u32, n: HID as u32, out0: h_ptr,
            })?;
            if l == 0 {
                gpu::sync(cs)?;
                let vpw2 = dl_bf16(h_buf, cur_v * HID)?;
                trace.push(chk("l0_pw2_resid", &vpw2));
            }
            unsafe {
                self.module.layernorm_quant_1024(
                    &self.stream,
                    LaunchConfig { grid_dim: (cur_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    h_ptr as *const u32, ly.norm_ff2.w.ptr as *const f32, ly.norm_ff2.b.ptr as *const f32,
                    v_ptr as *const u32, ws.aq.ptr as *mut u32, ws.sa.ptr as *mut f32, cur_s as u32, cur_m as u32,
                )?;
            }
            self.gemm(EPI_BF16_SILU, 0, cur_m, GemmArgs {
                a: ws.aq.ptr, sa: ws.sa.ptr, b: ly.ff2_l1.w.ptr, sb: ly.ff2_l1.s.ptr, bias: ly.ff2_l1.b.as_ref().unwrap().ptr,
                m: cur_m as u32, k: HID as u32, n: INTER as u32, out0: ws.scratch_main.ptr,
            })?;
            unsafe {
                self.module.quant_bf16_row(
                    &self.stream,
                    LaunchConfig { grid_dim: (cur_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    ws.scratch_main.ptr as *const u32, v_ptr as *const u32, ws.aq.ptr as *mut u32, ws.sa.ptr as *mut f32,
                    INTER as u32, cur_s as u32, cur_m as u32,
                )?;
            }
            self.gemm(EPI_RESID_BF16, 1, cur_m, GemmArgs {
                a: ws.aq.ptr, sa: ws.sa.ptr, b: ly.ff2_l2.w.ptr, sb: ly.ff2_l2.s.ptr, bias: ly.ff2_l2.b.as_ref().unwrap().ptr,
                m: cur_m as u32, k: INTER as u32, n: HID as u32, out0: h_ptr,
            })?;
            if l == 0 {
                gpu::sync(cs)?;
                let vff2 = dl_bf16(h_buf, cur_v * HID)?;
                trace.push(chk("l0_ff2_resid", &vff2));
            }
            unsafe {
                self.module.layernorm_bf16_1024(
                    &self.stream,
                    LaunchConfig { grid_dim: (cur_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    h_ptr as *mut u32, ly.norm_out.w.ptr as *const f32, ly.norm_out.b.ptr as *const f32,
                    v_ptr as *const u32, cur_s as u32, cur_m as u32,
                )?;
            }
            gpu::sync(cs)?;
            let vl = dl_bf16(h_buf, cur_v * HID)?;
            trace.push(chk(&format!("l{l}_out"), &vl));
            if l + 1 == NUM_LAYERS / 2 {
                let mut t0 = 0usize;
                while t0 < cur_m {
                    let t_len = (cur_m - t0).min(TILE_LOGIT);
                    let h_tile = h_ptr + (t0 * HID * 2) as u64;
                    unsafe {
                        self.module.quant_bf16_tile_1024(
                            &self.stream,
                            LaunchConfig { grid_dim: (t_len as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                            h_tile as *const u32, ws.aq.ptr as *mut u32, ws.sa.ptr as *mut f32, t_len as u32,
                        )?;
                    }
                    self.gemm(EPI_F32, 0, t_len, GemmArgs {
                        a: ws.aq.ptr, sa: ws.sa.ptr, b: self.weights.out_proj.w.ptr, sb: self.weights.out_proj.s.ptr,
                        bias: self.weights.out_proj.b.as_ref().unwrap().ptr,
                        m: t_len as u32, k: HID as u32, n: VOCAB as u32, out0: ws.scratch_main.ptr,
                    })?;
                    unsafe {
                        self.module.softmax_quant_16384(
                            &self.stream,
                            LaunchConfig { grid_dim: (t_len as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                            ws.scratch_main.ptr as *const f32, ws.aq.ptr as *mut u32, ws.sa.ptr as *mut f32, t_len as u32,
                        )?;
                    }
                    self.gemm(EPI_RESID_BF16, 0, t_len, GemmArgs {
                        a: ws.aq.ptr, sa: ws.sa.ptr, b: self.weights.out_mid_proj.w.ptr, sb: self.weights.out_mid_proj.s.ptr,
                        bias: self.weights.out_mid_proj.b.as_ref().unwrap().ptr,
                        m: t_len as u32, k: VOCAB as u32, n: HID as u32, out0: h_tile,
                    })?;
                    t0 += t_len;
                }
                gpu::sync(cs)?;
                let vl7 = dl_bf16(h_buf, cur_v * HID)?;
                trace.push(chk("l7_post_mid_ctc", &vl7));
            }
        }
        Ok(serde_json::json!({"trace": trace}))
    }

    pub fn profile_breakdown(&mut self, batch: usize, s_in: usize) -> Result<()> {
        let cs = self.stream.cu_stream();
        // Warmup
        self.launch_forward(batch, s_in)?;
        gpu::sync(cs)?;

        let ws = &self.ws;
        let m0 = batch * s_in;
        let mut evs = Vec::new();
        let make_ev = || -> Result<cuda_core::sys::CUevent> {
            let mut ev = std::ptr::null_mut();
            let rc = unsafe { cuda_core::sys::cuEventCreate(&mut ev, 0) };
            if rc != 0 { anyhow::bail!("cuEventCreate {rc:?}"); }
            Ok(ev)
        };
        let rec = |cs: cuda_core::sys::CUstream, ev: cuda_core::sys::CUevent| -> Result<()> {
            let rc = unsafe { cuda_core::sys::cuEventRecord(ev, cs) };
            if rc != 0 { anyhow::bail!("cuEventRecord {rc:?}"); }
            Ok(())
        };
        for _ in 0..17 { evs.push(make_ev()?); }

        let mut t_gemm = 0.0_f32;
        let mut t_attn = 0.0_f32;
        let mut t_conv = 0.0_f32;
        let mut t_norm = 0.0_f32;
        let mut t_ctc = 0.0_f32;

        let e0 = make_ev()?;
        let e1 = make_ev()?;
        let elapsed = |a, b| -> f32 {
            let mut ms = 0.0_f32;
            unsafe { cuda_core::sys::cuEventElapsedTime_v2(&mut ms, a, b) };
            ms
        };

        rec(cs, e0)?;
        unsafe {
            self.module.quant_input_320(&self.stream, LaunchConfig { grid_dim: (m0 as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                ws.feat_in.ptr as *const f32, ws.valid_in_d.ptr as *const u32, ws.aq.ptr as *mut u32, ws.sa.ptr as *mut f32, s_in as u32, m0 as u32)?;
        }
        rec(cs, e1)?; gpu::sync(cs)?; t_norm += elapsed(e0, e1);

        rec(cs, e0)?;
        self.gemm(EPI_BF16, 0, m0, GemmArgs { a: ws.aq.ptr, sa: ws.sa.ptr, b: self.weights.input_lin.w.ptr, sb: self.weights.input_lin.s.ptr,
            bias: self.weights.input_lin.b.as_ref().unwrap().ptr, m: m0 as u32, k: IN_FEAT_DIM as u32, n: HID as u32, out0: ws.hidden_a.ptr })?;
        rec(cs, e1)?; gpu::sync(cs)?; t_gemm += elapsed(e0, e1);

        unsafe {
            self.module.mask_bf16_1024(&self.stream, LaunchConfig { grid_dim: (m0 as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                ws.hidden_a.ptr as *mut u32, ws.valid_in_d.ptr as *const u32, s_in as u32, m0 as u32)?;
        }

        let mut h_ptr = ws.hidden_a.ptr;
        let mut v_ptr = ws.valid_in_d.ptr;
        let mut cur_s = s_in;
        let mut cur_m = m0;
        for (l, ly) in self.weights.layers.iter().enumerate() {
            rec(cs, e0)?;
            unsafe { self.module.layernorm_quant_1024(&self.stream, LaunchConfig { grid_dim: (cur_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                h_ptr as *const u32, ly.norm_ff1.w.ptr as *const f32, ly.norm_ff1.b.ptr as *const f32, v_ptr as *const u32, ws.aq.ptr as *mut u32, ws.sa.ptr as *mut f32, cur_s as u32, cur_m as u32)?; }
            rec(cs, e1)?; gpu::sync(cs)?; t_norm += elapsed(e0, e1);

            rec(cs, e0)?;
            self.gemm(EPI_BF16_SILU, 0, cur_m, GemmArgs { a: ws.aq.ptr, sa: ws.sa.ptr, b: ly.ff1_l1.w.ptr, sb: ly.ff1_l1.s.ptr, bias: ly.ff1_l1.b.as_ref().unwrap().ptr, m: cur_m as u32, k: HID as u32, n: INTER as u32, out0: ws.scratch_main.ptr })?;
            rec(cs, e1)?; gpu::sync(cs)?; t_gemm += elapsed(e0, e1);

            rec(cs, e0)?;
            unsafe { self.module.quant_bf16_row(&self.stream, LaunchConfig { grid_dim: (cur_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                ws.scratch_main.ptr as *const u32, v_ptr as *const u32, ws.aq.ptr as *mut u32, ws.sa.ptr as *mut f32, INTER as u32, cur_s as u32, cur_m as u32)?; }
            rec(cs, e1)?; gpu::sync(cs)?; t_norm += elapsed(e0, e1);

            rec(cs, e0)?;
            self.gemm(EPI_RESID_BF16, 1, cur_m, GemmArgs { a: ws.aq.ptr, sa: ws.sa.ptr, b: ly.ff1_l2.w.ptr, sb: ly.ff1_l2.s.ptr, bias: ly.ff1_l2.b.as_ref().unwrap().ptr, m: cur_m as u32, k: INTER as u32, n: HID as u32, out0: h_ptr })?;
            rec(cs, e1)?; gpu::sync(cs)?; t_gemm += elapsed(e0, e1);

            rec(cs, e0)?;
            unsafe { self.module.layernorm_quant_1024(&self.stream, LaunchConfig { grid_dim: (cur_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                h_ptr as *const u32, ly.norm_attn.w.ptr as *const f32, ly.norm_attn.b.ptr as *const f32, v_ptr as *const u32, ws.aq.ptr as *mut u32, ws.sa.ptr as *mut f32, cur_s as u32, cur_m as u32)?; }
            rec(cs, e1)?; gpu::sync(cs)?; t_norm += elapsed(e0, e1);

            rec(cs, e0)?;
            self.gemm(EPI_F16, 0, cur_m, GemmArgs { a: ws.aq.ptr, sa: ws.sa.ptr, b: ly.qkv_proj.w.ptr, sb: ly.qkv_proj.s.ptr, bias: 0, m: cur_m as u32, k: HID as u32, n: (3 * HID) as u32, out0: ws.scratch_main.ptr })?;
            rec(cs, e1)?; gpu::sync(cs)?; t_gemm += elapsed(e0, e1);

            rec(cs, e0)?;
            let attn_blocks = batch * cur_s.div_ceil(CONTEXT_SIZE);
            unsafe { self.module.block_shaw_attn_128(&self.stream, LaunchConfig { grid_dim: ((attn_blocks * 2) as u32, HEADS as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: ATTN_SMEM as u32 },
                ws.scratch_main.ptr as *const u16, ly.rel_pos_f16.ptr as *const u16, v_ptr as *const u32, ws.scratch_aux.ptr as *mut u32, cur_s as u32)?; }
            rec(cs, e1)?; gpu::sync(cs)?; t_attn += elapsed(e0, e1);

            rec(cs, e0)?;
            unsafe { self.module.quant_bf16_row(&self.stream, LaunchConfig { grid_dim: (cur_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                ws.scratch_aux.ptr as *const u32, v_ptr as *const u32, ws.aq.ptr as *mut u32, ws.sa.ptr as *mut f32, HID as u32, cur_s as u32, cur_m as u32)?; }
            rec(cs, e1)?; gpu::sync(cs)?; t_norm += elapsed(e0, e1);

            rec(cs, e0)?;
            self.gemm(EPI_RESID_BF16, 0, cur_m, GemmArgs { a: ws.aq.ptr, sa: ws.sa.ptr, b: ly.o_proj.w.ptr, sb: ly.o_proj.s.ptr, bias: ly.o_proj.b.as_ref().unwrap().ptr, m: cur_m as u32, k: HID as u32, n: HID as u32, out0: h_ptr })?;
            rec(cs, e1)?; gpu::sync(cs)?; t_gemm += elapsed(e0, e1);

            rec(cs, e0)?;
            unsafe { self.module.layernorm_quant_1024(&self.stream, LaunchConfig { grid_dim: (cur_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                h_ptr as *const u32, ly.norm_conv.w.ptr as *const f32, ly.norm_conv.b.ptr as *const f32, v_ptr as *const u32, ws.aq.ptr as *mut u32, ws.sa.ptr as *mut f32, cur_s as u32, cur_m as u32)?; }
            rec(cs, e1)?; gpu::sync(cs)?; t_norm += elapsed(e0, e1);

            rec(cs, e0)?;
            self.gemm(EPI_BF16, 0, cur_m, GemmArgs { a: ws.aq.ptr, sa: ws.sa.ptr, b: ly.pw1.w.ptr, sb: ly.pw1.s.ptr, bias: ly.pw1.b.as_ref().unwrap().ptr, m: cur_m as u32, k: HID as u32, n: INTER as u32, out0: ws.scratch_main.ptr })?;
            rec(cs, e1)?; gpu::sync(cs)?; t_gemm += elapsed(e0, e1);

            let conv_stride = if ly.subsample { 2 } else { 1 };
            let next_s = if ly.subsample { cur_s / 2 } else { cur_s };
            let next_m = batch * next_s;
            let (next_h_ptr, next_v_ptr) = if l == 0 { (ws.hidden_b.ptr, ws.valid_s0_d.ptr) } else if l == 1 { (ws.hidden_a.ptr, ws.valid_s1_d.ptr) } else { (h_ptr, v_ptr) };
            rec(cs, e0)?;
            unsafe {
                self.module.conv_glu_mask(&self.stream, LaunchConfig { grid_dim: (cur_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    ws.scratch_main.ptr as *const u32, v_ptr as *const u32, ws.scratch_aux.ptr as *mut u32, cur_s as u32, cur_m as u32)?;
                self.module.dwconv_bn_silu_quant(&self.stream, LaunchConfig { grid_dim: (next_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    ws.scratch_aux.ptr as *const u32, ly.dw_conv_f32.ptr as *const f32, ly.bn_scale.ptr as *const f32, ly.bn_bias.ptr as *const f32,
                    v_ptr as *const u32, ws.aq.ptr as *mut u32, ws.sa.ptr as *mut f32, cur_s as u32, next_s as u32, conv_stride, next_m as u32)?;
                if ly.subsample {
                    self.module.pair_avg_pool_1024(&self.stream, LaunchConfig { grid_dim: (next_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                        h_ptr as *const u32, v_ptr as *const u32, next_h_ptr as *mut u32, next_v_ptr as *mut u32, cur_s as u32, next_s as u32, next_m as u32)?;
                }
            }
            rec(cs, e1)?; gpu::sync(cs)?; t_conv += elapsed(e0, e1);

            h_ptr = next_h_ptr; v_ptr = next_v_ptr; cur_s = next_s; cur_m = next_m;
            rec(cs, e0)?;
            self.gemm(EPI_RESID_BF16, 0, cur_m, GemmArgs { a: ws.aq.ptr, sa: ws.sa.ptr, b: ly.pw2.w.ptr, sb: ly.pw2.s.ptr, bias: ly.pw2.b.as_ref().unwrap().ptr, m: cur_m as u32, k: CONV_C as u32, n: HID as u32, out0: h_ptr })?;
            rec(cs, e1)?; gpu::sync(cs)?; t_gemm += elapsed(e0, e1);

            rec(cs, e0)?;
            unsafe { self.module.layernorm_quant_1024(&self.stream, LaunchConfig { grid_dim: (cur_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                h_ptr as *const u32, ly.norm_ff2.w.ptr as *const f32, ly.norm_ff2.b.ptr as *const f32, v_ptr as *const u32, ws.aq.ptr as *mut u32, ws.sa.ptr as *mut f32, cur_s as u32, cur_m as u32)?; }
            rec(cs, e1)?; gpu::sync(cs)?; t_norm += elapsed(e0, e1);

            rec(cs, e0)?;
            self.gemm(EPI_BF16_SILU, 0, cur_m, GemmArgs { a: ws.aq.ptr, sa: ws.sa.ptr, b: ly.ff2_l1.w.ptr, sb: ly.ff2_l1.s.ptr, bias: ly.ff2_l1.b.as_ref().unwrap().ptr, m: cur_m as u32, k: HID as u32, n: INTER as u32, out0: ws.scratch_main.ptr })?;
            rec(cs, e1)?; gpu::sync(cs)?; t_gemm += elapsed(e0, e1);

            rec(cs, e0)?;
            unsafe { self.module.quant_bf16_row(&self.stream, LaunchConfig { grid_dim: (cur_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                ws.scratch_main.ptr as *const u32, v_ptr as *const u32, ws.aq.ptr as *mut u32, ws.sa.ptr as *mut f32, INTER as u32, cur_s as u32, cur_m as u32)?; }
            rec(cs, e1)?; gpu::sync(cs)?; t_norm += elapsed(e0, e1);

            rec(cs, e0)?;
            self.gemm(EPI_RESID_BF16, 1, cur_m, GemmArgs { a: ws.aq.ptr, sa: ws.sa.ptr, b: ly.ff2_l2.w.ptr, sb: ly.ff2_l2.s.ptr, bias: ly.ff2_l2.b.as_ref().unwrap().ptr, m: cur_m as u32, k: INTER as u32, n: HID as u32, out0: h_ptr })?;
            rec(cs, e1)?; gpu::sync(cs)?; t_gemm += elapsed(e0, e1);

            rec(cs, e0)?;
            unsafe { self.module.layernorm_bf16_1024(&self.stream, LaunchConfig { grid_dim: (cur_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                h_ptr as *mut u32, ly.norm_out.w.ptr as *const f32, ly.norm_out.b.ptr as *const f32, v_ptr as *const u32, cur_s as u32, cur_m as u32)?; }
            rec(cs, e1)?; gpu::sync(cs)?; t_norm += elapsed(e0, e1);

            if l + 1 == NUM_LAYERS / 2 {
                rec(cs, e0)?;
                let mut t0 = 0usize;
                while t0 < cur_m {
                    let t_len = (cur_m - t0).min(TILE_LOGIT);
                    let h_tile = h_ptr + (t0 * HID * 2) as u64;
                    unsafe { self.module.quant_bf16_tile_1024(&self.stream, LaunchConfig { grid_dim: (t_len as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                        h_tile as *const u32, ws.aq.ptr as *mut u32, ws.sa.ptr as *mut f32, t_len as u32)?; }
                    self.gemm(EPI_F32, 0, t_len, GemmArgs { a: ws.aq.ptr, sa: ws.sa.ptr, b: self.weights.out_proj.w.ptr, sb: self.weights.out_proj.s.ptr,
                        bias: self.weights.out_proj.b.as_ref().unwrap().ptr, m: t_len as u32, k: HID as u32, n: VOCAB as u32, out0: ws.scratch_main.ptr })?;
                    unsafe { self.module.softmax_quant_16384(&self.stream, LaunchConfig { grid_dim: (t_len as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                        ws.scratch_main.ptr as *const f32, ws.aq.ptr as *mut u32, ws.sa.ptr as *mut f32, t_len as u32)?; }
                    self.gemm(EPI_RESID_BF16, 0, t_len, GemmArgs { a: ws.aq.ptr, sa: ws.sa.ptr, b: self.weights.out_mid_proj.w.ptr, sb: self.weights.out_mid_proj.s.ptr,
                        bias: self.weights.out_mid_proj.b.as_ref().unwrap().ptr, m: t_len as u32, k: VOCAB as u32, n: HID as u32, out0: h_tile })?;
                    t0 += t_len;
                }
                rec(cs, e1)?; gpu::sync(cs)?; t_ctc += elapsed(e0, e1);
            }
        }
        rec(cs, e0)?;
        let mut t0 = 0usize;
        while t0 < cur_m {
            let t_len = (cur_m - t0).min(TILE_LOGIT);
            let h_tile = h_ptr + (t0 * HID * 2) as u64;
            let out_tile = ws.out_ids_d.ptr + (t0 * 4) as u64;
            unsafe { self.module.quant_bf16_tile_1024(&self.stream, LaunchConfig { grid_dim: (t_len as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                h_tile as *const u32, ws.aq.ptr as *mut u32, ws.sa.ptr as *mut f32, t_len as u32)?; }
            self.gemm(EPI_F32, 0, t_len, GemmArgs { a: ws.aq.ptr, sa: ws.sa.ptr, b: self.weights.out_proj.w.ptr, sb: self.weights.out_proj.s.ptr,
                bias: self.weights.out_proj.b.as_ref().unwrap().ptr, m: t_len as u32, k: HID as u32, n: VOCAB as u32, out0: ws.scratch_main.ptr })?;
            unsafe { self.module.argmax_16384(&self.stream, LaunchConfig { grid_dim: (t_len as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                ws.scratch_main.ptr as *const f32, out_tile as *mut u32, t_len as u32)?; }
            t0 += t_len;
        }
        rec(cs, e1)?; gpu::sync(cs)?; t_ctc += elapsed(e0, e1);
        for ev in evs { unsafe { cuda_core::sys::cuEventDestroy_v2(ev) }; }
        unsafe { cuda_core::sys::cuEventDestroy_v2(e0); cuda_core::sys::cuEventDestroy_v2(e1); }
        let tot = t_gemm + t_attn + t_conv + t_norm + t_ctc;
        eprintln!("GPU breakdown batch={batch} s_in={s_in}: total={tot:.2}ms | gemm={t_gemm:.2}ms attn={t_attn:.2}ms conv={t_conv:.2}ms norm_q={t_norm:.2}ms mid+head_ctc={t_ctc:.2}ms");
        Ok(())
    }

    pub fn health_flag(&self) -> Arc<AtomicBool> {
        self.healthy.clone()
    }

    fn gemm(&self, epi: u32, half_resid: u32, m_real: usize, a: GemmArgs) -> Result<()> {
        let mp = m_real.div_ceil(64).max(1) * 64;
        let use_bm128 = mp >= 256;
        let grid_x = if use_bm128 { mp.div_ceil(128) as u32 } else { (mp / 64) as u32 };
        let grid_y = a.n / 128;
        let cfg = LaunchConfig {
            grid_dim: (grid_x, grid_y, 1),
            block_dim: (if use_bm128 { 256 } else { 128 }, 1, 1),
            shared_mem_bytes: if use_bm128 { GEMM_SMEM_BM128 } else { GEMM_SMEM_BK64 } as u32,
        };
        unsafe {
            match (use_bm128, epi, half_resid) {
                (false, EPI_BF16, _) => self.module.gemm_fp8_bk64_bf16(&self.stream, cfg, a)?,
                (false, EPI_BF16_SILU, _) => self.module.gemm_fp8_bk64_silu(&self.stream, cfg, a)?,
                (false, EPI_F16, _) => self.module.gemm_fp8_bk64_f16(&self.stream, cfg, a)?,
                (false, EPI_RESID_BF16, 0) => self.module.gemm_fp8_bk64_resid1(&self.stream, cfg, a)?,
                (false, EPI_RESID_BF16, _) => self.module.gemm_fp8_bk64_resid_half(&self.stream, cfg, a)?,
                (false, _, _) => self.module.gemm_fp8_bk64_f32(&self.stream, cfg, a)?,
                (true, EPI_BF16, _) => self.module.gemm_fp8_bm128_bf16(&self.stream, cfg, a)?,
                (true, EPI_BF16_SILU, _) => self.module.gemm_fp8_bm128_silu(&self.stream, cfg, a)?,
                (true, EPI_F16, _) => self.module.gemm_fp8_bm128_f16(&self.stream, cfg, a)?,
                (true, EPI_RESID_BF16, 0) => self.module.gemm_fp8_bm128_resid1(&self.stream, cfg, a)?,
                (true, EPI_RESID_BF16, _) => self.module.gemm_fp8_bm128_resid_half(&self.stream, cfg, a)?,
                (true, _, _) => self.module.gemm_fp8_bm128_f32(&self.stream, cfg, a)?,
            }
        }
        Ok(())
    }

    fn launch_forward(&self, batch: usize, s_in: usize) -> Result<()> {
        let ws = &self.ws;
        let m0 = batch * s_in;

        unsafe {
            self.module.quant_input_320(
                &self.stream,
                LaunchConfig { grid_dim: (m0 as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                ws.feat_in.ptr as *const f32,
                ws.valid_in_d.ptr as *const u32,
                ws.aq.ptr as *mut u32,
                ws.sa.ptr as *mut f32,
                s_in as u32,
                m0 as u32,
            )?;
        }
        self.gemm(
            EPI_BF16,
            0,
            m0,
            GemmArgs {
                a: ws.aq.ptr,
                sa: ws.sa.ptr,
                b: self.weights.input_lin.w.ptr,
                sb: self.weights.input_lin.s.ptr,
                bias: self.weights.input_lin.b.as_ref().unwrap().ptr,
                m: m0 as u32,
                k: IN_FEAT_DIM as u32,
                n: HID as u32,
                out0: ws.hidden_a.ptr,
            },
        )?;
        unsafe {
            self.module.mask_bf16_1024(
                &self.stream,
                LaunchConfig { grid_dim: (m0 as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                ws.hidden_a.ptr as *mut u32,
                ws.valid_in_d.ptr as *const u32,
                s_in as u32,
                m0 as u32,
            )?;
        }

        let mut h_ptr = ws.hidden_a.ptr;
        let mut v_ptr = ws.valid_in_d.ptr;
        let mut cur_s = s_in;
        let mut cur_m = m0;

        for (l, ly) in self.weights.layers.iter().enumerate() {
            unsafe {
                self.module.layernorm_quant_1024(
                    &self.stream,
                    LaunchConfig { grid_dim: (cur_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    h_ptr as *const u32,
                    ly.norm_ff1.w.ptr as *const f32,
                    ly.norm_ff1.b.ptr as *const f32,
                    v_ptr as *const u32,
                    ws.aq.ptr as *mut u32,
                    ws.sa.ptr as *mut f32,
                    cur_s as u32,
                    cur_m as u32,
                )?;
            }
            self.gemm(
                EPI_BF16_SILU,
                0,
                cur_m,
                GemmArgs {
                    a: ws.aq.ptr,
                    sa: ws.sa.ptr,
                    b: ly.ff1_l1.w.ptr,
                    sb: ly.ff1_l1.s.ptr,
                    bias: ly.ff1_l1.b.as_ref().unwrap().ptr,
                    m: cur_m as u32,
                    k: HID as u32,
                    n: INTER as u32,
                    out0: ws.scratch_main.ptr,
                },
            )?;
            unsafe {
                self.module.quant_bf16_row(
                    &self.stream,
                    LaunchConfig { grid_dim: (cur_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    ws.scratch_main.ptr as *const u32,
                    v_ptr as *const u32,
                    ws.aq.ptr as *mut u32,
                    ws.sa.ptr as *mut f32,
                    INTER as u32,
                    cur_s as u32,
                    cur_m as u32,
                )?;
            }
            self.gemm(
                EPI_RESID_BF16,
                1,
                cur_m,
                GemmArgs {
                    a: ws.aq.ptr,
                    sa: ws.sa.ptr,
                    b: ly.ff1_l2.w.ptr,
                    sb: ly.ff1_l2.s.ptr,
                    bias: ly.ff1_l2.b.as_ref().unwrap().ptr,
                    m: cur_m as u32,
                    k: INTER as u32,
                    n: HID as u32,
                    out0: h_ptr,
                },
            )?;

            unsafe {
                self.module.layernorm_quant_1024(
                    &self.stream,
                    LaunchConfig { grid_dim: (cur_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    h_ptr as *const u32,
                    ly.norm_attn.w.ptr as *const f32,
                    ly.norm_attn.b.ptr as *const f32,
                    v_ptr as *const u32,
                    ws.aq.ptr as *mut u32,
                    ws.sa.ptr as *mut f32,
                    cur_s as u32,
                    cur_m as u32,
                )?;
            }
            self.gemm(
                EPI_F16,
                0,
                cur_m,
                GemmArgs {
                    a: ws.aq.ptr,
                    sa: ws.sa.ptr,
                    b: ly.qkv_proj.w.ptr,
                    sb: ly.qkv_proj.s.ptr,
                    bias: 0,
                    m: cur_m as u32,
                    k: HID as u32,
                    n: (3 * HID) as u32,
                    out0: ws.scratch_main.ptr,
                },
            )?;
            let attn_blocks = batch * cur_s.div_ceil(CONTEXT_SIZE);
            unsafe {
                self.module.block_shaw_attn_128(
                    &self.stream,
                    LaunchConfig {
                        grid_dim: ((attn_blocks * 2) as u32, HEADS as u32, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: ATTN_SMEM as u32,
                    },
                    ws.scratch_main.ptr as *const u16,
                    ly.rel_pos_f16.ptr as *const u16,
                    v_ptr as *const u32,
                    ws.scratch_aux.ptr as *mut u32,
                    cur_s as u32,
                )?;
                self.module.quant_bf16_row(
                    &self.stream,
                    LaunchConfig { grid_dim: (cur_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    ws.scratch_aux.ptr as *const u32,
                    v_ptr as *const u32,
                    ws.aq.ptr as *mut u32,
                    ws.sa.ptr as *mut f32,
                    HID as u32,
                    cur_s as u32,
                    cur_m as u32,
                )?;
            }
            self.gemm(
                EPI_RESID_BF16,
                0,
                cur_m,
                GemmArgs {
                    a: ws.aq.ptr,
                    sa: ws.sa.ptr,
                    b: ly.o_proj.w.ptr,
                    sb: ly.o_proj.s.ptr,
                    bias: ly.o_proj.b.as_ref().unwrap().ptr,
                    m: cur_m as u32,
                    k: HID as u32,
                    n: HID as u32,
                    out0: h_ptr,
                },
            )?;

            unsafe {
                self.module.layernorm_quant_1024(
                    &self.stream,
                    LaunchConfig { grid_dim: (cur_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    h_ptr as *const u32,
                    ly.norm_conv.w.ptr as *const f32,
                    ly.norm_conv.b.ptr as *const f32,
                    v_ptr as *const u32,
                    ws.aq.ptr as *mut u32,
                    ws.sa.ptr as *mut f32,
                    cur_s as u32,
                    cur_m as u32,
                )?;
            }
            self.gemm(
                EPI_BF16,
                0,
                cur_m,
                GemmArgs {
                    a: ws.aq.ptr,
                    sa: ws.sa.ptr,
                    b: ly.pw1.w.ptr,
                    sb: ly.pw1.s.ptr,
                    bias: ly.pw1.b.as_ref().unwrap().ptr,
                    m: cur_m as u32,
                    k: HID as u32,
                    n: INTER as u32,
                    out0: ws.scratch_main.ptr,
                },
            )?;
            unsafe {
                self.module.conv_glu_mask(
                    &self.stream,
                    LaunchConfig { grid_dim: (cur_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    ws.scratch_main.ptr as *const u32,
                    v_ptr as *const u32,
                    ws.scratch_aux.ptr as *mut u32,
                    cur_s as u32,
                    cur_m as u32,
                )?;
            }

            let conv_stride = if ly.subsample { 2 } else { 1 };
            let next_s = if ly.subsample { cur_s / 2 } else { cur_s };
            let next_m = batch * next_s;
            let (next_h_ptr, next_v_ptr) = if l == 0 {
                (ws.hidden_b.ptr, ws.valid_s0_d.ptr)
            } else if l == 1 {
                (ws.hidden_a.ptr, ws.valid_s1_d.ptr)
            } else {
                (h_ptr, v_ptr)
            };

            unsafe {
                self.module.dwconv_bn_silu_quant(
                    &self.stream,
                    LaunchConfig { grid_dim: (next_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    ws.scratch_aux.ptr as *const u32,
                    ly.dw_conv_f32.ptr as *const f32,
                    ly.bn_scale.ptr as *const f32,
                    ly.bn_bias.ptr as *const f32,
                    v_ptr as *const u32,
                    ws.aq.ptr as *mut u32,
                    ws.sa.ptr as *mut f32,
                    cur_s as u32,
                    next_s as u32,
                    conv_stride,
                    next_m as u32,
                )?;
                if ly.subsample {
                    self.module.pair_avg_pool_1024(
                        &self.stream,
                        LaunchConfig { grid_dim: (next_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                        h_ptr as *const u32,
                        v_ptr as *const u32,
                        next_h_ptr as *mut u32,
                        next_v_ptr as *mut u32,
                        cur_s as u32,
                        next_s as u32,
                        next_m as u32,
                    )?;
                }
            }
            h_ptr = next_h_ptr;
            v_ptr = next_v_ptr;
            cur_s = next_s;
            cur_m = next_m;

            self.gemm(
                EPI_RESID_BF16,
                0,
                cur_m,
                GemmArgs {
                    a: ws.aq.ptr,
                    sa: ws.sa.ptr,
                    b: ly.pw2.w.ptr,
                    sb: ly.pw2.s.ptr,
                    bias: ly.pw2.b.as_ref().unwrap().ptr,
                    m: cur_m as u32,
                    k: CONV_C as u32,
                    n: HID as u32,
                    out0: h_ptr,
                },
            )?;

            unsafe {
                self.module.layernorm_quant_1024(
                    &self.stream,
                    LaunchConfig { grid_dim: (cur_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    h_ptr as *const u32,
                    ly.norm_ff2.w.ptr as *const f32,
                    ly.norm_ff2.b.ptr as *const f32,
                    v_ptr as *const u32,
                    ws.aq.ptr as *mut u32,
                    ws.sa.ptr as *mut f32,
                    cur_s as u32,
                    cur_m as u32,
                )?;
            }
            self.gemm(
                EPI_BF16_SILU,
                0,
                cur_m,
                GemmArgs {
                    a: ws.aq.ptr,
                    sa: ws.sa.ptr,
                    b: ly.ff2_l1.w.ptr,
                    sb: ly.ff2_l1.s.ptr,
                    bias: ly.ff2_l1.b.as_ref().unwrap().ptr,
                    m: cur_m as u32,
                    k: HID as u32,
                    n: INTER as u32,
                    out0: ws.scratch_main.ptr,
                },
            )?;
            unsafe {
                self.module.quant_bf16_row(
                    &self.stream,
                    LaunchConfig { grid_dim: (cur_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    ws.scratch_main.ptr as *const u32,
                    v_ptr as *const u32,
                    ws.aq.ptr as *mut u32,
                    ws.sa.ptr as *mut f32,
                    INTER as u32,
                    cur_s as u32,
                    cur_m as u32,
                )?;
            }
            self.gemm(
                EPI_RESID_BF16,
                1,
                cur_m,
                GemmArgs {
                    a: ws.aq.ptr,
                    sa: ws.sa.ptr,
                    b: ly.ff2_l2.w.ptr,
                    sb: ly.ff2_l2.s.ptr,
                    bias: ly.ff2_l2.b.as_ref().unwrap().ptr,
                    m: cur_m as u32,
                    k: INTER as u32,
                    n: HID as u32,
                    out0: h_ptr,
                },
            )?;

            unsafe {
                self.module.layernorm_bf16_1024(
                    &self.stream,
                    LaunchConfig { grid_dim: (cur_m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    h_ptr as *mut u32,
                    ly.norm_out.w.ptr as *const f32,
                    ly.norm_out.b.ptr as *const f32,
                    v_ptr as *const u32,
                    cur_s as u32,
                    cur_m as u32,
                )?;
            }

            if l + 1 == NUM_LAYERS / 2 {
                let mut t0 = 0usize;
                while t0 < cur_m {
                    let t_len = (cur_m - t0).min(TILE_LOGIT);
                    let h_tile = h_ptr + (t0 * HID * 2) as u64;
                    unsafe {
                        self.module.quant_bf16_tile_1024(
                            &self.stream,
                            LaunchConfig { grid_dim: (t_len as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                            h_tile as *const u32,
                            ws.aq.ptr as *mut u32,
                            ws.sa.ptr as *mut f32,
                            t_len as u32,
                        )?;
                    }
                    self.gemm(
                        EPI_F32,
                        0,
                        t_len,
                        GemmArgs {
                            a: ws.aq.ptr,
                            sa: ws.sa.ptr,
                            b: self.weights.out_proj.w.ptr,
                            sb: self.weights.out_proj.s.ptr,
                            bias: self.weights.out_proj.b.as_ref().unwrap().ptr,
                            m: t_len as u32,
                            k: HID as u32,
                            n: VOCAB as u32,
                            out0: ws.scratch_main.ptr,
                        },
                    )?;
                    unsafe {
                        self.module.softmax_quant_16384(
                            &self.stream,
                            LaunchConfig { grid_dim: (t_len as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                            ws.scratch_main.ptr as *const f32,
                            ws.aq.ptr as *mut u32,
                            ws.sa.ptr as *mut f32,
                            t_len as u32,
                        )?;
                    }
                    self.gemm(
                        EPI_RESID_BF16,
                        0,
                        t_len,
                        GemmArgs {
                            a: ws.aq.ptr,
                            sa: ws.sa.ptr,
                            b: self.weights.out_mid_proj.w.ptr,
                            sb: self.weights.out_mid_proj.s.ptr,
                            bias: self.weights.out_mid_proj.b.as_ref().unwrap().ptr,
                            m: t_len as u32,
                            k: VOCAB as u32,
                            n: HID as u32,
                            out0: h_tile,
                        },
                    )?;
                    t0 += t_len;
                }
            }
        }

        let mut t0 = 0usize;
        while t0 < cur_m {
            let t_len = (cur_m - t0).min(TILE_LOGIT);
            let h_tile = h_ptr + (t0 * HID * 2) as u64;
            let out_tile = ws.out_ids_d.ptr + (t0 * 4) as u64;
            unsafe {
                self.module.quant_bf16_tile_1024(
                    &self.stream,
                    LaunchConfig { grid_dim: (t_len as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    h_tile as *const u32,
                    ws.aq.ptr as *mut u32,
                    ws.sa.ptr as *mut f32,
                    t_len as u32,
                )?;
            }
            self.gemm(
                EPI_F32,
                0,
                t_len,
                GemmArgs {
                    a: ws.aq.ptr,
                    sa: ws.sa.ptr,
                    b: self.weights.out_proj.w.ptr,
                    sb: self.weights.out_proj.s.ptr,
                    bias: self.weights.out_proj.b.as_ref().unwrap().ptr,
                    m: t_len as u32,
                    k: HID as u32,
                    n: VOCAB as u32,
                    out0: ws.scratch_main.ptr,
                },
            )?;
            unsafe {
                self.module.argmax_16384(
                    &self.stream,
                    LaunchConfig { grid_dim: (t_len as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                    ws.scratch_main.ptr as *const f32,
                    out_tile as *mut u32,
                    t_len as u32,
                )?;
            }
            t0 += t_len;
        }

        Ok(())
    }

    fn ensure_graph(&mut self, key: GraphKey) -> Result<()> {
        if self.graphs.contains_key(&key) {
            return Ok(());
        }
        let cs = self.stream.cu_stream();
        self.launch_forward(key.batch, key.s_in)?;
        gpu::sync(cs)?;
        let g = Graph::capture(cs, || self.launch_forward(key.batch, key.s_in))?;
        self.graphs.insert(key, g);
        Ok(())
    }

    fn run_batch(&mut self, chunks: &[ChunkFeatures]) -> Result<Vec<Vec<u32>>> {
        if chunks.is_empty() {
            return Ok(Vec::new());
        }
        let batch = chunks.len();
        assert!(batch <= B_MAX);
        let max_frames = chunks.iter().map(|c| c.n_frames).max().unwrap_or(0);
        if max_frames == 0 {
            return Ok(vec![Vec::new(); batch]);
        }
        let s_in = S_IN_BUCKETS
            .iter()
            .copied()
            .find(|&b| b >= max_frames)
            .unwrap_or_else(|| max_frames.div_ceil(128) * 128);
        if s_in > S_IN_MAX {
            bail!("chunk frames {max_frames} exceeds max {S_IN_MAX}");
        }

        let feat_slice = self.feat_h.as_mut_slice();
        let valid_slice = self.valid_h.as_mut_slice();
        for (b, ch) in chunks.iter().enumerate() {
            valid_slice[b] = ch.n_frames as u32;
            let dst_base = b * s_in * IN_FEAT_DIM;
            let copy_len = ch.n_frames * IN_FEAT_DIM;
            feat_slice[dst_base..dst_base + copy_len].copy_from_slice(&ch.features[..copy_len]);
        }

        let cs = self.stream.cu_stream();
        let key = GraphKey { batch, s_in };
        self.ensure_graph(key)?;

        gpu::htod_async(self.ws.feat_in.ptr, &self.feat_h, batch * s_in * IN_FEAT_DIM, cs)?;
        gpu::htod_async(self.ws.valid_in_d.ptr, &self.valid_h, batch, cs)?;
        self.graphs.get(&key).unwrap().launch(cs)?;

        let s_out = s_in / 4;
        let total_out = batch * s_out;
        gpu::dtoh_async(&mut self.out_ids_h, self.ws.out_ids_d.ptr, total_out, cs)?;
        gpu::sync(cs)?;

        let ids_slice = self.out_ids_h.as_slice();
        let mut results = Vec::with_capacity(batch);
        for (b, ch) in chunks.iter().enumerate() {
            let valid_out = ch.n_frames / 4;
            let base = b * s_out;
            results.push(ids_slice[base..base + valid_out].to_vec());
        }
        Ok(results)
    }
}

impl AsrBackend for Sm89OxideEngine {
    fn precision(&self) -> PrecisionMode {
        PrecisionMode::Fp8W8A8
    }

    fn weights_vram_bytes(&self) -> usize {
        self.weights.total_vram_bytes
    }

    fn check_healthy(&self) -> Result<()> {
        if !self.healthy.load(Relaxed) {
            bail!("CUDA engine marked unhealthy");
        }
        Ok(())
    }

    fn transcribe_chunks(&mut self, chunks: &[ChunkFeatures]) -> Result<Vec<Vec<u32>>> {
        if chunks.is_empty() {
            return Ok(Vec::new());
        }
        if chunks.len() <= B_MAX {
            match self.run_batch(chunks) {
                Ok(res) => return Ok(res),
                Err(e) => {
                    self.healthy.store(false, Relaxed);
                    return Err(e);
                }
            }
        }
        // Sort chunk indices by frame count so batches share tight length buckets without wasted padding
        let mut order: Vec<usize> = (0..chunks.len()).collect();
        order.sort_by_key(|&i| chunks[i].n_frames);
        let mut out = vec![Vec::new(); chunks.len()];
        for grp in order.chunks(B_MAX) {
            let batch_owned: Vec<ChunkFeatures> = grp
                .iter()
                .map(|&i| ChunkFeatures {
                    features: chunks[i].features.clone(),
                    n_frames: chunks[i].n_frames,
                })
                .collect();
            match self.run_batch(&batch_owned) {
                Ok(res) => {
                    for (&orig_i, tok) in grp.iter().zip(res) {
                        out[orig_i] = tok;
                    }
                }
                Err(e) => {
                    self.healthy.store(false, Relaxed);
                    return Err(e);
                }
            }
        }
        Ok(out)
    }
}
