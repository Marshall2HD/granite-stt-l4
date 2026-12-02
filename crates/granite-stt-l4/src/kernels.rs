//! `cuda-oxide` `sm_89` kernels for `GraniteSpeech5ForCTC` (zero C++, 0 B local spills).

#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use cuda_device::async_copy::{cp_async_cg_16, cp_async_commit_group, cp_async_wait_group};
use cuda_device::convert::cvt_rn_satfinite_e4m3x2_f32;
use cuda_device::float::{ex2_approx_ftz_f32, fma_rn_f32, rcp_approx_ftz_f32, rsqrt_approx_ftz_f32};
use cuda_device::shared::cvta_generic_to_shared_u32;
use cuda_device::thread::{blockIdx_x, blockIdx_y, sync_threads, threadIdx_x};
use cuda_device::warp::shuffle_xor_f32;
use cuda_device::wmma::{
    ldmatrix_x4_shared_u32, ldmatrix_x4_trans_shared_u32, mma_m16n8k16_f32_f16,
    mma_m16n8k32_fp8_f32_e4m3_e4m3,
};
use cuda_device::{DynamicSharedArray, SharedArray, kernel, launch_bounds, ptx_asm};
use cuda_host::cuda_module;

pub const HID: usize = 1024;
pub const INTER: usize = 4096;
pub const CONV_C: usize = 2048;
pub const HEADS: usize = 8;
pub const HD: usize = 128;
pub const CTX_SIZE: usize = 128;
pub const VOCAB: usize = 16_384;
pub const IN_FEAT: usize = 320;
pub const NORM_EPS: f32 = 1e-5;
pub const FP8_MAX: f32 = 448.0;

pub const EPI_BF16: u32 = 0;
pub const EPI_BF16_SILU: u32 = 1;
pub const EPI_F16: u32 = 2;
pub const EPI_RESID_BF16: u32 = 3;
pub const EPI_F32: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GemmArgs {
    pub a: u64,
    pub sa: u64,
    pub b: u64,
    pub sb: u64,
    pub bias: u64,
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub out0: u64,
}

#[inline(always)]
fn shuffle_xor_u32(v: u32, lane_mask: u32) -> u32 {
    let r: u32;
    unsafe {
        ptx_asm!("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;", out("=r") r, in("r") v, in("r") lane_mask, options(register_only));
    }
    r
}

#[inline(always)]
fn warp_sum(mut v: f32) -> f32 {
    v += shuffle_xor_f32(v, 16);
    v += shuffle_xor_f32(v, 8);
    v += shuffle_xor_f32(v, 4);
    v += shuffle_xor_f32(v, 2);
    v += shuffle_xor_f32(v, 1);
    v
}

#[inline(always)]
fn fmax(a: f32, b: f32) -> f32 {
    let r: f32;
    unsafe { ptx_asm!("max.f32 %0, %1, %2;", out("=f") r, in("f") a, in("f") b, options(register_only)) };
    r
}

#[inline(always)]
fn warp_max_pos(mut v: f32) -> f32 {
    v = fmax(v, shuffle_xor_f32(v, 16));
    v = fmax(v, shuffle_xor_f32(v, 8));
    v = fmax(v, shuffle_xor_f32(v, 4));
    v = fmax(v, shuffle_xor_f32(v, 2));
    v = fmax(v, shuffle_xor_f32(v, 1));
    v
}

#[inline(always)]
fn bf16x2_from_f32(a: f32, b: f32) -> u32 {
    let r: u32;
    unsafe { ptx_asm!("cvt.rn.bf16x2.f32 %0, %1, %2;", out("=r") r, in("f") b, in("f") a, options(register_only)) };
    r
}

#[inline(always)]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline(always)]
fn f16x2_from_f32(a: f32, b: f32) -> u32 {
    let r: u32;
    unsafe { ptx_asm!("cvt.rn.f16x2.f32 %0, %1, %2;", out("=r") r, in("f") b, in("f") a, options(register_only)) };
    r
}

#[inline(always)]
fn e4m3x4(a: f32, b: f32, c: f32, d: f32) -> u32 {
    (cvt_rn_satfinite_e4m3x2_f32(a, b) as u32) | ((cvt_rn_satfinite_e4m3x2_f32(c, d) as u32) << 16)
}

#[inline(always)]
fn expf_approx(x: f32) -> f32 {
    ex2_approx_ftz_f32(x * 1.442_695_f32)
}

#[inline(always)]
fn sigmoidf(x: f32) -> f32 {
    rcp_approx_ftz_f32(1.0 + expf_approx(-x))
}

#[inline(always)]
fn siluf(x: f32) -> f32 {
    x * sigmoidf(x)
}

#[inline(always)]
unsafe fn smem_addr(p: *const u8) -> u32 {
    unsafe { cvta_generic_to_shared_u32(p) }
}

#[inline(always)]
unsafe fn gemm_load_bk64(
    stage: *mut u8,
    a_row: *const u8,
    b_row: *const u8,
    ldst: usize,
    kdim: usize,
    kb: usize,
) {
    let mut ap = unsafe { a_row.add(kb * 64) };
    let mut bp = unsafe { b_row.add(kb * 64) };
    let mut sp = unsafe { stage.add(ldst) };
    for _ in 0..2 {
        unsafe { cp_async_cg_16(sp as *mut u32, ap as *const u32) };
        ap = unsafe { ap.add(32 * kdim) };
        sp = unsafe { sp.add(32 * 64) };
    }
    sp = unsafe { stage.add(64 * 64 + ldst) };
    for _ in 0..4 {
        unsafe { cp_async_cg_16(sp as *mut u32, bp as *const u32) };
        bp = unsafe { bp.add(32 * kdim) };
        sp = unsafe { sp.add(32 * 64) };
    }
}

#[inline(always)]
unsafe fn gemm_load_bm128_bk64(
    stage: *mut u8,
    a_row0: *const u8,
    a_row1: *const u8,
    b_row: *const u8,
    ldst: usize,
    kdim: usize,
    kb: usize,
) {
    let mut sp = unsafe { stage.add(ldst) };
    unsafe { cp_async_cg_16(sp as *mut u32, a_row0.add(kb * 64) as *const u32) };
    sp = unsafe { sp.add(64 * 64) };
    unsafe { cp_async_cg_16(sp as *mut u32, a_row1.add(kb * 64) as *const u32) };

    let mut bp = unsafe { b_row.add(kb * 64) };
    sp = unsafe { stage.add(128 * 64 + ldst) };
    for _ in 0..2 {
        unsafe { cp_async_cg_16(sp as *mut u32, bp as *const u32) };
        bp = unsafe { bp.add(64 * kdim) };
        sp = unsafe { sp.add(64 * 64) };
    }
}

#[inline(always)]
unsafe fn write_gemm_row<const EPI: u32, const HALF_RESID: u32>(
    ctile_row: *const f32,
    p: &GemmArgs,
    mr: usize,
    n0: usize,
    lane: usize,
    sr: f32,
    sb4: [f32; 4],
    bias4: [f32; 4],
) {
    let v4 = unsafe { *(ctile_row.add(lane * 4) as *const [f32; 4]) };
    let mut y0 = fma_rn_f32(v4[0], sr * sb4[0], bias4[0]);
    let mut y1 = fma_rn_f32(v4[1], sr * sb4[1], bias4[1]);
    let mut y2 = fma_rn_f32(v4[2], sr * sb4[2], bias4[2]);
    let mut y3 = fma_rn_f32(v4[3], sr * sb4[3], bias4[3]);

    if EPI == EPI_BF16_SILU {
        y0 = siluf(y0);
        y1 = siluf(y1);
        y2 = siluf(y2);
        y3 = siluf(y3);
    }

    if EPI == EPI_BF16 || EPI == EPI_BF16_SILU {
        let op = unsafe { (p.out0 as *mut u32).add(mr * (p.n as usize / 2) + (n0 + lane * 4) / 2) };
        unsafe {
            *op = bf16x2_from_f32(y0, y1);
            *op.add(1) = bf16x2_from_f32(y2, y3);
        }
    } else if EPI == EPI_F16 {
        let op = unsafe { (p.out0 as *mut u32).add(mr * (p.n as usize / 2) + (n0 + lane * 4) / 2) };
        unsafe {
            *op = f16x2_from_f32(y0, y1);
            *op.add(1) = f16x2_from_f32(y2, y3);
        }
    } else if EPI == EPI_RESID_BF16 {
        let scale = if HALF_RESID != 0 { 0.5_f32 } else { 1.0_f32 };
        let rp = unsafe { (p.out0 as *mut u32).add(mr * (p.n as usize / 2) + (n0 + lane * 4) / 2) };
        let pk = unsafe { *(rp as *const [u32; 2]) };
        let r0 = fma_rn_f32(y0, scale, bf16_to_f32(pk[0] as u16));
        let r1 = fma_rn_f32(y1, scale, bf16_to_f32((pk[0] >> 16) as u16));
        let r2 = fma_rn_f32(y2, scale, bf16_to_f32(pk[1] as u16));
        let r3 = fma_rn_f32(y3, scale, bf16_to_f32((pk[1] >> 16) as u16));
        unsafe {
            *rp = bf16x2_from_f32(r0, r1);
            *rp.add(1) = bf16x2_from_f32(r2, r3);
        }
    } else {
        let op = unsafe { (p.out0 as *mut f32).add(mr * (p.n as usize) + n0 + lane * 4) };
        unsafe { *(op as *mut [f32; 4]) = [y0, y1, y2, y3] };
    }
}

#[cuda_module]
pub mod granite_sm89 {
    use super::*;

    /// Quantize `[M, 320]` FP32 features to E4M3 + `sa`, zeroing padded rows `local_t >= valid_len[b]`.
    #[kernel]
    #[launch_bounds(256, 4)]
    pub unsafe fn quant_input_320(
        x_in: *const f32,
        valid_lens: *const u32,
        aq_out: *mut u32,
        sa_out: *mut f32,
        stride: u32,
        m_total: u32,
    ) {
        static mut MAX_BUF: SharedArray<f32, 8, 16> = SharedArray::UNINIT;
        let t = blockIdx_x() as usize;
        if t >= m_total as usize {
            return;
        }
        let s = stride as usize;
        let b = t / s;
        let lt = t % s;
        let vlen = unsafe { *valid_lens.add(b) } as usize;
        let tid = threadIdx_x() as usize;
        let warp = tid / 32;
        let lane = tid % 32;
        let active = tid < 80 && lt < vlen;

        let xv = if active {
            unsafe { *(x_in.add(t * IN_FEAT + tid * 4) as *const [f32; 4]) }
        } else {
            [0.0; 4]
        };
        let amax = fmax(fmax(xv[0].abs(), xv[1].abs()), fmax(xv[2].abs(), xv[3].abs()));
        let wm = warp_max_pos(amax);
        if lane == 0 {
            unsafe { *(&raw mut MAX_BUF as *mut f32).add(warp) = wm };
        }
        sync_threads();
        if warp == 0 {
            let v = if lane < 8 { unsafe { *(&raw const MAX_BUF as *const f32).add(lane) } } else { 0.0 };
            let mval = fmax(warp_max_pos(v), 1e-12);
            if lane == 0 {
                let sc = mval * (1.0 / FP8_MAX);
                unsafe {
                    *(&raw mut MAX_BUF as *mut f32) = sc;
                    *sa_out.add(t) = if lt < vlen { sc } else { 0.0 };
                }
            }
        }
        sync_threads();
        if tid < 80 {
            let inv_sc = rcp_approx_ftz_f32(unsafe { *(&raw const MAX_BUF as *const f32) });
            let q4 = if lt < vlen {
                e4m3x4(xv[0] * inv_sc, xv[1] * inv_sc, xv[2] * inv_sc, xv[3] * inv_sc)
            } else {
                0
            };
            unsafe { *aq_out.add(t * (IN_FEAT / 4) + tid) = q4 };
        }
    }

    /// Zero `[B * S, 1024]` BF16 rows where `local_t >= valid_lens[b]`.
    #[kernel]
    #[launch_bounds(256, 4)]
    pub unsafe fn mask_bf16_1024(x: *mut u32, valid_lens: *const u32, stride: u32, m_total: u32) {
        let t = blockIdx_x() as usize;
        if t >= m_total as usize {
            return;
        }
        let s = stride as usize;
        let b = t / s;
        let lt = t % s;
        let vlen = unsafe { *valid_lens.add(b) } as usize;
        if lt < vlen {
            return;
        }
        let tid = threadIdx_x() as usize;
        let p = unsafe { x.add(t * (HID / 2) + tid * 2) };
        unsafe {
            *p = 0;
            *p.add(1) = 0;
        }
    }

    /// LayerNorm(`dim = 1024`, `eps = 1e-5`) on BF16 `[M, 1024]` -> E4M3 `[M, 1024]` + `sa`.
    #[kernel]
    #[launch_bounds(256, 4)]
    pub unsafe fn layernorm_quant_1024(
        x_bf16: *const u32,
        w: *const f32,
        b: *const f32,
        valid_lens: *const u32,
        aq_out: *mut u32,
        sa_out: *mut f32,
        stride: u32,
        m_total: u32,
    ) {
        static mut SUM_BUF: SharedArray<f32, 8, 16> = SharedArray::UNINIT;
        static mut VAR_BUF: SharedArray<f32, 8, 16> = SharedArray::UNINIT;
        static mut MAX_BUF: SharedArray<f32, 8, 16> = SharedArray::UNINIT;

        let t = blockIdx_x() as usize;
        if t >= m_total as usize {
            return;
        }
        let s = stride as usize;
        let batch = t / s;
        let lt = t % s;
        let vlen = (unsafe { *valid_lens.add(batch) } as usize).min(s);
        let tid = threadIdx_x() as usize;
        let warp = tid / 32;
        let lane = tid % 32;

        if lt >= vlen {
            unsafe {
                *aq_out.add(t * (HID / 4) + tid) = 0;
                if tid == 0 {
                    *sa_out.add(t) = 0.0;
                }
            }
            return;
        }

        let pk = unsafe { *(x_bf16.add(t * (HID / 2) + tid * 2) as *const [u32; 2]) };
        let xv = [
            bf16_to_f32(pk[0] as u16),
            bf16_to_f32((pk[0] >> 16) as u16),
            bf16_to_f32(pk[1] as u16),
            bf16_to_f32((pk[1] >> 16) as u16),
        ];

        let ws1 = warp_sum(xv[0] + xv[1] + xv[2] + xv[3]);
        if lane == 0 {
            unsafe { *(&raw mut SUM_BUF as *mut f32).add(warp) = ws1 };
        }
        sync_threads();
        if warp == 0 {
            let v = if lane < 8 { unsafe { *(&raw const SUM_BUF as *const f32).add(lane) } } else { 0.0 };
            let tot = warp_sum(v);
            if lane == 0 {
                unsafe { *(&raw mut SUM_BUF as *mut f32) = tot * (1.0 / HID as f32) };
            }
        }
        sync_threads();
        let mean = unsafe { *(&raw const SUM_BUF as *const f32) };

        let mut dx = [0.0_f32; 4];
        let mut s2 = 0.0_f32;
        #[unroll]
        for i in 0..4 {
            dx[i] = xv[i] - mean;
            s2 = fma_rn_f32(dx[i], dx[i], s2);
        }
        let ws2 = warp_sum(s2);
        if lane == 0 {
            unsafe { *(&raw mut VAR_BUF as *mut f32).add(warp) = ws2 };
        }
        sync_threads();
        if warp == 0 {
            let v = if lane < 8 { unsafe { *(&raw const VAR_BUF as *const f32).add(lane) } } else { 0.0 };
            let tot = warp_sum(v);
            if lane == 0 {
                unsafe { *(&raw mut VAR_BUF as *mut f32) = rsqrt_approx_ftz_f32(tot * (1.0 / HID as f32) + NORM_EPS) };
            }
        }
        sync_threads();
        let inv = unsafe { *(&raw const VAR_BUF as *const f32) };

        let wv = unsafe { *(w.add(tid * 4) as *const [f32; 4]) };
        let bv = unsafe { *(b.add(tid * 4) as *const [f32; 4]) };
        let mut y = [0.0_f32; 4];
        let mut amax = 0.0_f32;
        #[unroll]
        for i in 0..4 {
            let val = fma_rn_f32(dx[i] * inv, wv[i], bv[i]);
            y[i] = val;
            amax = fmax(amax, val.abs());
        }

        let wm = warp_max_pos(amax);
        if lane == 0 {
            unsafe { *(&raw mut MAX_BUF as *mut f32).add(warp) = wm };
        }
        sync_threads();
        if warp == 0 {
            let v = if lane < 8 { unsafe { *(&raw const MAX_BUF as *const f32).add(lane) } } else { 0.0 };
            let mval = fmax(warp_max_pos(v), 1e-12);
            if lane == 0 {
                let sc = mval * (1.0 / FP8_MAX);
                unsafe {
                    *(&raw mut MAX_BUF as *mut f32) = sc;
                    *sa_out.add(t) = sc;
                }
            }
        }
        sync_threads();
        let inv_sc = rcp_approx_ftz_f32(unsafe { *(&raw const MAX_BUF as *const f32) });
        unsafe {
            *aq_out.add(t * (HID / 4) + tid) = e4m3x4(y[0] * inv_sc, y[1] * inv_sc, y[2] * inv_sc, y[3] * inv_sc);
        }
    }

    /// Quantize `[M, D]` BF16 (`D` multiple of `1024`, up to `4096`) -> E4M3 `[M, D]` + `sa`.
    #[kernel]
    #[launch_bounds(256, 4)]
    pub unsafe fn quant_bf16_row(
        x_bf16: *const u32,
        valid_lens: *const u32,
        aq_out: *mut u32,
        sa_out: *mut f32,
        dim: u32,
        stride: u32,
        m_total: u32,
    ) {
        static mut MAX_BUF: SharedArray<f32, 8, 16> = SharedArray::UNINIT;
        let t = blockIdx_x() as usize;
        if t >= m_total as usize {
            return;
        }
        let d = dim as usize;
        let chunks = d / 1024;
        let s = stride as usize;
        let b = t / s;
        let lt = t % s;
        let vlen = unsafe { *valid_lens.add(b) } as usize;
        let tid = threadIdx_x() as usize;
        let warp = tid / 32;
        let lane = tid % 32;

        if lt >= vlen {
            for c in 0..chunks {
                unsafe { *aq_out.add(t * (d / 4) + c * 256 + tid) = 0 };
            }
            if tid == 0 {
                unsafe { *sa_out.add(t) = 0.0 };
            }
            return;
        }

        let mut vals = [[0.0_f32; 4]; 4];
        let mut amax = 0.0_f32;
        for c in 0..chunks {
            let pk = unsafe { *(x_bf16.add(t * (d / 2) + c * 512 + tid * 2) as *const [u32; 2]) };
            vals[c] = [
                bf16_to_f32(pk[0] as u16),
                bf16_to_f32((pk[0] >> 16) as u16),
                bf16_to_f32(pk[1] as u16),
                bf16_to_f32((pk[1] >> 16) as u16),
            ];
            amax = fmax(amax, fmax(vals[c][0].abs(), vals[c][1].abs()));
            amax = fmax(amax, fmax(vals[c][2].abs(), vals[c][3].abs()));
        }

        let wm = warp_max_pos(amax);
        if lane == 0 {
            unsafe { *(&raw mut MAX_BUF as *mut f32).add(warp) = wm };
        }
        sync_threads();
        if warp == 0 {
            let v = if lane < 8 { unsafe { *(&raw const MAX_BUF as *const f32).add(lane) } } else { 0.0 };
            let mval = fmax(warp_max_pos(v), 1e-12);
            if lane == 0 {
                let sc = mval * (1.0 / FP8_MAX);
                unsafe {
                    *(&raw mut MAX_BUF as *mut f32) = sc;
                    *sa_out.add(t) = sc;
                }
            }
        }
        sync_threads();
        let inv_sc = rcp_approx_ftz_f32(unsafe { *(&raw const MAX_BUF as *const f32) });
        for c in 0..chunks {
            unsafe {
                *aq_out.add(t * (d / 4) + c * 256 + tid) = e4m3x4(
                    vals[c][0] * inv_sc,
                    vals[c][1] * inv_sc,
                    vals[c][2] * inv_sc,
                    vals[c][3] * inv_sc,
                );
            }
        }
    }

    macro_rules! unroll_idx {
        (2, |$i:ident| $body:block) => {
            { const $i: usize = 0; $body }
            { const $i: usize = 1; $body }
        };
        (4, |$i:ident| $body:block) => {
            { const $i: usize = 0; $body }
            { const $i: usize = 1; $body }
            { const $i: usize = 2; $body }
            { const $i: usize = 3; $body }
        };
        (8, |$i:ident| $body:block) => {
            { const $i: usize = 0; $body }
            { const $i: usize = 1; $body }
            { const $i: usize = 2; $body }
            { const $i: usize = 3; $body }
            { const $i: usize = 4; $body }
            { const $i: usize = 5; $body }
            { const $i: usize = 6; $body }
            { const $i: usize = 7; $body }
        };
    }

    /// High-occupancy `64x128x64` (`ST=2`, `24,576 B` SMEM -> `4 CTAs/SM`) FP8 GEMM impl.
    #[inline(always)]
    unsafe fn gemm_fp8_bk64_impl<const EPI: u32, const HALF_RESID: u32>(p: GemmArgs) {
        const BM: usize = 64;
        const SBYTES: usize = (64 + 128) * 64;
        let m_tiles = (p.m as usize).div_ceil(BM).max(1);
        let n_tiles = (p.n as usize) / 128;
        let bid = blockIdx_y() as usize * m_tiles + blockIdx_x() as usize;
        let gm = 8usize;
        let gsz = gm * n_tiles;
        let gid = bid / gsz;
        let first_m = gid * gm;
        let cur_gm = (m_tiles - first_m).min(gm);
        let ig = bid % gsz;
        let m0 = (first_m + (ig % cur_gm)) * BM;
        let n0 = (ig / cur_gm) * 128;

        let tid = threadIdx_x() as usize;
        let warp = tid / 32;
        let lane = tid % 32;
        let (wm, wn) = (warp / 2, warp % 2);
        let kdim = p.k as usize;
        let nblocks = kdim / 64;
        let smem = DynamicSharedArray::<u8, 128>::get();

        let (lr, lc) = (tid / 4, tid % 4);
        let a_row = unsafe { (p.a as *const u8).add((m0 + lr) * kdim + lc * 16) };
        let b_row = unsafe { (p.b as *const u8).add((n0 + lr) * kdim + lc * 16) };
        let ldst = lr * 64 + ((lc ^ ((lr >> 1) & 3)) << 4);

        let a_lane = ((wm * 32 + (lane & 15)) * 64) as u32;
        let b_lane = ((wn * 64 + (lane & 7) + ((lane >> 4) << 3)) * 64) as u32;
        let xsw = ((lane >> 1) & 3) as u32;

        if 0 < nblocks {
            unsafe { gemm_load_bk64(smem, a_row, b_row, ldst, kdim, 0) };
        }
        unsafe { cp_async_commit_group() };

        let mut acc = [[[0f32; 4]; 8]; 2];
        let mut kb = 0usize;
        while kb < nblocks {
            unsafe { cp_async_wait_group(0) };
            sync_threads();
            let nx = kb + 1;
            if nx < nblocks {
                unsafe { gemm_load_bk64(smem.add((nx & 1) * SBYTES), a_row, b_row, ldst, kdim, nx) };
            }
            unsafe { cp_async_commit_group() };

            let sbase = unsafe { smem.add((kb & 1) * SBYTES) };
            let sa_addr = unsafe { smem_addr(sbase) };
            let sb_addr = sa_addr + 4096;
            unroll_idx!(2, |kk| {
                let mut af = [[0u32; 4]; 2];
                unroll_idx!(2, |mi| {
                    let off = a_lane + (mi * 1024) as u32 + (((((kk as u32) << 1) | (lane >> 4) as u32) ^ xsw) << 4);
                    af[mi] = unsafe { ldmatrix_x4_shared_u32(sa_addr + off) };
                });
                unroll_idx!(4, |nj| {
                    let off = b_lane + (nj * 1024) as u32 + (((((kk as u32) << 1) | ((lane >> 3) & 1) as u32) ^ xsw) << 4);
                    let r = unsafe { ldmatrix_x4_shared_u32(sb_addr + off) };
                    unroll_idx!(2, |mi| {
                        acc[mi][nj * 2] = unsafe { mma_m16n8k32_fp8_f32_e4m3_e4m3(acc[mi][nj * 2], af[mi], [r[0], r[1]]) };
                        acc[mi][nj * 2 + 1] = unsafe { mma_m16n8k32_fp8_f32_e4m3_e4m3(acc[mi][nj * 2 + 1], af[mi], [r[2], r[3]]) };
                    });
                });
            });
            kb += 1;
        }
        unsafe { cp_async_wait_group(0) };
        sync_threads();

        let ctile = smem as *mut f32;
        const CS: usize = 132;
        let sb4 = unsafe { *((p.sb as *const f32).add(n0 + lane * 4) as *const [f32; 4]) };
        let bias4 = if p.bias != 0 {
            unsafe { *((p.bias as *const f32).add(n0 + lane * 4) as *const [f32; 4]) }
        } else {
            [0.0_f32; 4]
        };

        unroll_idx!(2, |mi| {
            unroll_idx!(8, |ni| {
                let r = wm * 16 + lane / 4;
                let c = wn * 64 + ni * 8 + (lane % 4) * 2;
                unsafe {
                    *(ctile.add(r * CS + c) as *mut [f32; 2]) = [acc[mi][ni][0], acc[mi][ni][1]];
                    *(ctile.add((r + 8) * CS + c) as *mut [f32; 2]) = [acc[mi][ni][2], acc[mi][ni][3]];
                }
            });
            sync_threads();

            let mut row = warp;
            while row < 32 {
                let local_m = (row / 16) * 32 + mi * 16 + (row % 16);
                let mr = m0 + local_m;
                if mr < p.m as usize {
                    let sr = unsafe { *(p.sa as *const f32).add(mr) };
                    unsafe {
                        write_gemm_row::<EPI, HALF_RESID>(
                            ctile.add(row * CS),
                            &p,
                            mr,
                            n0,
                            lane,
                            sr,
                            sb4,
                            bias4,
                        );
                    }
                }
                row += 4;
            }
            if mi == 0 {
                sync_threads();
            }
        });
    }

    /// 8-warp `128x128x64` (`ST=2`, `32,768 B` K-loop / `33,792 B` epilogue -> `2 CTAs/SM`) FP8 GEMM impl.
    #[inline(always)]
    unsafe fn gemm_fp8_bm128_bk64_impl<const EPI: u32, const HALF_RESID: u32>(p: GemmArgs) {
        const BM: usize = 128;
        const SBYTES: usize = (128 + 128) * 64;
        let m_tiles = (p.m as usize).div_ceil(BM).max(1);
        let n_tiles = (p.n as usize) / 128;
        let bid = blockIdx_y() as usize * m_tiles + blockIdx_x() as usize;
        let gm = 8usize;
        let gsz = gm * n_tiles;
        let gid = bid / gsz;
        let first_m = gid * gm;
        let cur_gm = (m_tiles - first_m).min(gm);
        let ig = bid % gsz;
        let m0 = (first_m + (ig % cur_gm)) * BM;
        let n0 = (ig / cur_gm) * 128;

        let tid = threadIdx_x() as usize;
        let warp = tid / 32;
        let lane = tid % 32;
        let (wm, wn) = (warp / 2, warp % 2);
        let kdim = p.k as usize;
        let nblocks = kdim / 64;
        let smem = DynamicSharedArray::<u8, 128>::get();

        let (lr, lc) = (tid / 4, tid % 4);
        let a_row0 = unsafe { (p.a as *const u8).add((m0 + lr) * kdim + lc * 16) };
        let a_row1 = unsafe { (p.a as *const u8).add((m0 + 64 + lr) * kdim + lc * 16) };
        let b_row = unsafe { (p.b as *const u8).add((n0 + lr) * kdim + lc * 16) };
        let ldst = lr * 64 + ((lc ^ ((lr >> 1) & 3)) << 4);

        let a_lane = ((wm * 32 + (lane & 15)) * 64) as u32;
        let b_lane = ((wn * 64 + (lane & 7) + ((lane >> 4) << 3)) * 64) as u32;
        let xsw = ((lane >> 1) & 3) as u32;

        if 0 < nblocks {
            unsafe { gemm_load_bm128_bk64(smem, a_row0, a_row1, b_row, ldst, kdim, 0) };
        }
        unsafe { cp_async_commit_group() };

        let mut acc = [[[0f32; 4]; 8]; 2];
        let mut kb = 0usize;
        while kb < nblocks {
            unsafe { cp_async_wait_group(0) };
            sync_threads();
            let nx = kb + 1;
            if nx < nblocks {
                unsafe { gemm_load_bm128_bk64(smem.add((nx & 1) * SBYTES), a_row0, a_row1, b_row, ldst, kdim, nx) };
            }
            unsafe { cp_async_commit_group() };

            let sbase = unsafe { smem.add((kb & 1) * SBYTES) };
            let sa_addr = unsafe { smem_addr(sbase) };
            let sb_addr = sa_addr + 8192;
            unroll_idx!(2, |kk| {
                let mut af = [[0u32; 4]; 2];
                unroll_idx!(2, |mi| {
                    let off = a_lane + (mi * 1024) as u32 + (((((kk as u32) << 1) | (lane >> 4) as u32) ^ xsw) << 4);
                    af[mi] = unsafe { ldmatrix_x4_shared_u32(sa_addr + off) };
                });
                unroll_idx!(4, |nj| {
                    let off = b_lane + (nj * 1024) as u32 + (((((kk as u32) << 1) | ((lane >> 3) & 1) as u32) ^ xsw) << 4);
                    let r = unsafe { ldmatrix_x4_shared_u32(sb_addr + off) };
                    unroll_idx!(2, |mi| {
                        acc[mi][nj * 2] = unsafe { mma_m16n8k32_fp8_f32_e4m3_e4m3(acc[mi][nj * 2], af[mi], [r[0], r[1]]) };
                        acc[mi][nj * 2 + 1] = unsafe { mma_m16n8k32_fp8_f32_e4m3_e4m3(acc[mi][nj * 2 + 1], af[mi], [r[2], r[3]]) };
                    });
                });
            });
            kb += 1;
        }
        unsafe { cp_async_wait_group(0) };
        sync_threads();

        let ctile = smem as *mut f32;
        const CS: usize = 132;
        let sb4 = unsafe { *((p.sb as *const f32).add(n0 + lane * 4) as *const [f32; 4]) };
        let bias4 = if p.bias != 0 {
            unsafe { *((p.bias as *const f32).add(n0 + lane * 4) as *const [f32; 4]) }
        } else {
            [0.0_f32; 4]
        };

        unroll_idx!(2, |mi| {
            unroll_idx!(8, |ni| {
                let r = wm * 16 + lane / 4;
                let c = wn * 64 + ni * 8 + (lane % 4) * 2;
                unsafe {
                    *(ctile.add(r * CS + c) as *mut [f32; 2]) = [acc[mi][ni][0], acc[mi][ni][1]];
                    *(ctile.add((r + 8) * CS + c) as *mut [f32; 2]) = [acc[mi][ni][2], acc[mi][ni][3]];
                }
            });
            sync_threads();

            let mut row = warp;
            while row < 64 {
                let local_m = (row / 16) * 32 + mi * 16 + (row % 16);
                let mr = m0 + local_m;
                if mr < p.m as usize {
                    let sr = unsafe { *(p.sa as *const f32).add(mr) };
                    unsafe {
                        write_gemm_row::<EPI, HALF_RESID>(
                            ctile.add(row * CS),
                            &p,
                            mr,
                            n0,
                            lane,
                            sr,
                            sb4,
                            bias4,
                        );
                    }
                }
                row += 8;
            }
            if mi == 0 {
                sync_threads();
            }
        });
    }

    #[kernel] #[launch_bounds(128, 4)] pub unsafe fn gemm_fp8_bk64_bf16(p: GemmArgs) { unsafe { gemm_fp8_bk64_impl::<0, 0>(p) } }
    #[kernel] #[launch_bounds(128, 4)] pub unsafe fn gemm_fp8_bk64_silu(p: GemmArgs) { unsafe { gemm_fp8_bk64_impl::<1, 0>(p) } }
    #[kernel] #[launch_bounds(128, 4)] pub unsafe fn gemm_fp8_bk64_f16(p: GemmArgs) { unsafe { gemm_fp8_bk64_impl::<2, 0>(p) } }
    #[kernel] #[launch_bounds(128, 4)] pub unsafe fn gemm_fp8_bk64_resid1(p: GemmArgs) { unsafe { gemm_fp8_bk64_impl::<3, 0>(p) } }
    #[kernel] #[launch_bounds(128, 4)] pub unsafe fn gemm_fp8_bk64_resid_half(p: GemmArgs) { unsafe { gemm_fp8_bk64_impl::<3, 1>(p) } }
    #[kernel] #[launch_bounds(128, 4)] pub unsafe fn gemm_fp8_bk64_f32(p: GemmArgs) { unsafe { gemm_fp8_bk64_impl::<4, 0>(p) } }

    #[kernel] #[launch_bounds(256, 2)] pub unsafe fn gemm_fp8_bm128_bf16(p: GemmArgs) { unsafe { gemm_fp8_bm128_bk64_impl::<0, 0>(p) } }
    #[kernel] #[launch_bounds(256, 2)] pub unsafe fn gemm_fp8_bm128_silu(p: GemmArgs) { unsafe { gemm_fp8_bm128_bk64_impl::<1, 0>(p) } }
    #[kernel] #[launch_bounds(256, 2)] pub unsafe fn gemm_fp8_bm128_f16(p: GemmArgs) { unsafe { gemm_fp8_bm128_bk64_impl::<2, 0>(p) } }
    #[kernel] #[launch_bounds(256, 2)] pub unsafe fn gemm_fp8_bm128_resid1(p: GemmArgs) { unsafe { gemm_fp8_bm128_bk64_impl::<3, 0>(p) } }
    #[kernel] #[launch_bounds(256, 2)] pub unsafe fn gemm_fp8_bm128_resid_half(p: GemmArgs) { unsafe { gemm_fp8_bm128_bk64_impl::<3, 1>(p) } }
    #[kernel] #[launch_bounds(256, 2)] pub unsafe fn gemm_fp8_bm128_f32(p: GemmArgs) { unsafe { gemm_fp8_bm128_bk64_impl::<4, 0>(p) } }

    /// Block-wise `context_size = 128` self-attention with Shaw relative positional embeddings (`head_dim = 128`).
    /// SMEM: `57,344 B` (`S_rel[64, 192]` F16 = `24,576 B` + `32,768 B` KV/R staging).
    #[kernel]
    #[launch_bounds(128, 1)]
    pub unsafe fn block_shaw_attn_128(
        qkv_f16: *const u16,
        rel_pos_f16: *const u16,
        valid_lens: *const u32,
        out_bf16: *mut u32,
        stride: u32,
    ) {
        let s = stride as usize;
        let blocks_per_chunk = s.div_ceil(CTX_SIZE);
        let g = blockIdx_x() as usize;
        let q_half = g & 1;
        let blk_global = g >> 1;
        let batch = blk_global / blocks_per_chunk;
        let blk_local = blk_global % blocks_per_chunk;
        let vlen = (unsafe { *valid_lens.add(batch) } as usize).min(s);
                let q0_local = blk_local * CTX_SIZE + q_half * 64;

        let h = blockIdx_y() as usize;
        let tid = threadIdx_x() as usize;
        let warp = tid / 32;
        let lane = tid % 32;
        let (grp, t4) = (lane / 4, lane % 4);

        let smem = DynamicSharedArray::<u8, 128>::get();
        let stage = unsafe { smem.add(24_576) };
        let q_smem = stage;

        {
            let r_t = tid / 16;
            let ch_t = tid % 16;
            for i in 0..8 {
                let r = r_t + i * 8;
                let q_loc = blk_local * CTX_SIZE + q_half * 64 + r;
                let tok = batch * s + q_loc.min(s - 1);
                let sw = ch_t ^ (r & 7);
                unsafe {
                    cp_async_cg_16(
                        q_smem.add(r * 256 + (sw << 4)) as *mut u32,
                        qkv_f16.add(tok * 3072 + h * HD + ch_t * 8) as *const u32,
                    );
                }
            }
        }
        unsafe {
            cp_async_commit_group();
            cp_async_wait_group(0);
        }
        sync_threads();

        let row_ld = lane & 15;
        let hi_ld = lane >> 4;
        let q_addr = unsafe { smem_addr(q_smem.add(warp * 4096)) };
        let mut qf = [[0u32; 4]; 8];
        #[unroll]
        for ks in 0..8 {
            let ch = ks * 2 + hi_ld;
            let off = (row_ld * 256 + ((ch ^ (row_ld & 7)) << 4)) as u32;
            qf[ks] = unsafe { ldmatrix_x4_shared_u32(q_addr + off) };
        }
        sync_threads();

        let r_base = if q_half == 0 { 1usize } else { 65usize };
        let k_row_base = (lane & 7) + ((lane >> 4) << 3);
        let k_hi_ld = (lane >> 3) & 1;
        let s_rel_f16 = smem as *mut u16;

        for rt in 0..3 {
            let r_t = tid / 16;
            let ch_t = tid % 16;
            for i in 0..8 {
                let r = r_t + i * 8;
                let r_row = r_base + rt * 64 + r;
                let sw = ch_t ^ (r & 7);
                unsafe {
                    cp_async_cg_16(
                        stage.add(r * 256 + (sw << 4)) as *mut u32,
                        rel_pos_f16.add(r_row * HD + ch_t * 8) as *const u32,
                    );
                }
            }
            unsafe {
                cp_async_commit_group();
                cp_async_wait_group(0);
            }
            sync_threads();

            let r_addr = unsafe { smem_addr(stage) };
            let mut r_acc = [[0.0_f32; 4]; 8];
            #[unroll]
            for ks in 0..8 {
                let b_ch = ks * 2 + k_hi_ld;
                #[unroll]
                for nj in 0..4 {
                    let rr = nj * 16 + k_row_base;
                    let b_off = (rr * 256 + ((b_ch ^ (rr & 7)) << 4)) as u32;
                    let rf = unsafe { ldmatrix_x4_shared_u32(r_addr + b_off) };
                    r_acc[nj * 2] = unsafe { mma_m16n8k16_f32_f16(r_acc[nj * 2], qf[ks], [rf[0], rf[1]]) };
                    r_acc[nj * 2 + 1] = unsafe { mma_m16n8k16_f32_f16(r_acc[nj * 2 + 1], qf[ks], [rf[2], rf[3]]) };
                }
            }
            let q_ra = warp * 16 + grp;
            let q_rb = q_ra + 8;
            #[unroll]
            for nt in 0..8 {
                let c0 = rt * 64 + nt * 8 + t4 * 2;
                let pk0 = f16x2_from_f32(r_acc[nt][0], r_acc[nt][1]);
                let pk1 = f16x2_from_f32(r_acc[nt][2], r_acc[nt][3]);
                unsafe {
                    *(s_rel_f16.add(q_ra * 192 + c0) as *mut u32) = pk0;
                    *(s_rel_f16.add(q_rb * 192 + c0) as *mut u32) = pk1;
                }
            }
            sync_threads();
        }

        const ATTN_SCALE: f32 = 0.088_388_35;
        const LOG2_E: f32 = 1.442_695_04;

        let load_kv_32 = |dst: *mut u8, kt: usize| {
            let r_t = tid / 16;
            let ch_t = tid % 16;
            for i in 0..4 {
                let r = r_t + i * 8;
                let k_loc = blk_local * CTX_SIZE + kt * 32 + r;
                let tok = batch * s + k_loc.min(s - 1);
                let sw = ch_t ^ (r & 7);
                unsafe {
                    cp_async_cg_16(
                        dst.add(r * 256 + (sw << 4)) as *mut u32,
                        qkv_f16.add(tok * 3072 + HID + h * HD + ch_t * 8) as *const u32,
                    );
                    cp_async_cg_16(
                        dst.add(8192 + r * 256 + (sw << 4)) as *mut u32,
                        qkv_f16.add(tok * 3072 + 2 * HID + h * HD + ch_t * 8) as *const u32,
                    );
                }
            }
        };

        load_kv_32(stage, 0);
        unsafe { cp_async_commit_group() };

        let mut o = [[0.0_f32; 4]; 16];
        let mut mrow = [-1.0e30_f32; 2];
        let mut lrow = [0.0_f32; 2];

        for kt in 0..4usize {
            if kt + 1 < 4 {
                load_kv_32(unsafe { stage.add(((kt + 1) & 1) * 16_384) }, kt + 1);
            }
            unsafe {
                cp_async_commit_group();
                cp_async_wait_group(1);
            }
            sync_threads();

            let cur_stage = unsafe { stage.add((kt & 1) * 16_384) };
            let k_addr = unsafe { smem_addr(cur_stage) };
            let v_addr = k_addr + 8_192;

            let mut s_acc = [[0.0_f32; 4]; 4];
            #[unroll]
            for ks in 0..8 {
                let b_ch = ks * 2 + k_hi_ld;
                #[unroll]
                for nj in 0..2 {
                    let kr = nj * 16 + k_row_base;
                    let b_off = (kr * 256 + ((b_ch ^ (kr & 7)) << 4)) as u32;
                    let kf = unsafe { ldmatrix_x4_shared_u32(k_addr + b_off) };
                    s_acc[nj * 2] = unsafe { mma_m16n8k16_f32_f16(s_acc[nj * 2], qf[ks], [kf[0], kf[1]]) };
                    s_acc[nj * 2 + 1] = unsafe { mma_m16n8k16_f32_f16(s_acc[nj * 2 + 1], qf[ks], [kf[2], kf[3]]) };
                }
            }

            let q_ra = warp * 16 + grp;
            let q_rb = q_ra + 8;
            let q_abs_a = q_half * 64 + q_ra;
            let q_abs_b = q_half * 64 + q_rb;
            #[unroll]
            for nt in 0..4 {
                let k_col0 = kt * 32 + nt * 8 + t4 * 2;
                let k_abs0 = blk_local * CTX_SIZE + k_col0;

                let rel_idx_a0 = (128 + q_abs_a - k_col0) - r_base;
                let rel_idx_b0 = (128 + q_abs_b - k_col0) - r_base;
                let rb_a0: f32;
                let rb_a1: f32;
                let rb_b0: f32;
                let rb_b1: f32;
                unsafe {
                    let pa0 = *s_rel_f16.add(q_ra * 192 + rel_idx_a0);
                    let pa1 = *s_rel_f16.add(q_ra * 192 + rel_idx_a0 - 1);
                    let pb0 = *s_rel_f16.add(q_rb * 192 + rel_idx_b0);
                    let pb1 = *s_rel_f16.add(q_rb * 192 + rel_idx_b0 - 1);
                    ptx_asm!("cvt.f32.f16 %0, %1;", out("=f") rb_a0, in("h") pa0, options(register_only));
                    ptx_asm!("cvt.f32.f16 %0, %1;", out("=f") rb_a1, in("h") pa1, options(register_only));
                    ptx_asm!("cvt.f32.f16 %0, %1;", out("=f") rb_b0, in("h") pb0, options(register_only));
                    ptx_asm!("cvt.f32.f16 %0, %1;", out("=f") rb_b1, in("h") pb1, options(register_only));
                }

                s_acc[nt][0] = if k_abs0 < vlen { fma_rn_f32(s_acc[nt][0], ATTN_SCALE, rb_a0) } else { -1.0e30 };
                s_acc[nt][1] = if k_abs0 + 1 < vlen { fma_rn_f32(s_acc[nt][1], ATTN_SCALE, rb_a1) } else { -1.0e30 };
                s_acc[nt][2] = if k_abs0 < vlen { fma_rn_f32(s_acc[nt][2], ATTN_SCALE, rb_b0) } else { -1.0e30 };
                s_acc[nt][3] = if k_abs0 + 1 < vlen { fma_rn_f32(s_acc[nt][3], ATTN_SCALE, rb_b1) } else { -1.0e30 };
            }

            let mut xm = [-1.0e30_f32; 2];
            #[unroll]
            for nt in 0..4 {
                xm[0] = fmax(xm[0], fmax(s_acc[nt][0], s_acc[nt][1]));
                xm[1] = fmax(xm[1], fmax(s_acc[nt][2], s_acc[nt][3]));
            }
            let mut mx = [0.0_f32; 2];
            let mut alpha = [0.0_f32; 2];
            #[unroll]
            for hf in 0..2 {
                xm[hf] = fmax(xm[hf], shuffle_xor_f32(xm[hf], 1));
                xm[hf] = fmax(xm[hf], shuffle_xor_f32(xm[hf], 2));
                let xm_l2 = xm[hf] * LOG2_E;
                mx[hf] = fmax(mrow[hf], xm_l2);
                alpha[hf] = ex2_approx_ftz_f32(mrow[hf] - mx[hf]);
                mrow[hf] = mx[hf];
            }

            let nmx = [-mx[0], -mx[1]];
            let mut rs = [0.0_f32; 2];
            #[unroll]
            for nt in 0..4 {
                #[unroll]
                for e in 0..4 {
                    let pv = ex2_approx_ftz_f32(fma_rn_f32(s_acc[nt][e], LOG2_E, nmx[e / 2]));
                    rs[e / 2] += pv;
                    s_acc[nt][e] = pv;
                }
            }
            lrow[0] = fma_rn_f32(lrow[0], alpha[0], rs[0]);
            lrow[1] = fma_rn_f32(lrow[1], alpha[1], rs[1]);

            #[unroll]
            for nd in 0..16 {
                o[nd][0] *= alpha[0];
                o[nd][1] *= alpha[0];
                o[nd][2] *= alpha[1];
                o[nd][3] *= alpha[1];
            }

            #[unroll]
            for ks in 0..2 {
                let nt0 = ks * 2;
                let nt1 = ks * 2 + 1;
                let pa = [
                    f16x2_from_f32(s_acc[nt0][0], s_acc[nt0][1]),
                    f16x2_from_f32(s_acc[nt0][2], s_acc[nt0][3]),
                    f16x2_from_f32(s_acc[nt1][0], s_acc[nt1][1]),
                    f16x2_from_f32(s_acc[nt1][2], s_acc[nt1][3]),
                ];
                let v_row = ks * 16 + row_ld;
                let v_sw = v_row & 7;
                #[unroll]
                for nj in 0..8 {
                    let v_ch = nj * 2 + hi_ld;
                    let v_off = (v_row * 256 + ((v_ch ^ v_sw) << 4)) as u32;
                    let vf = unsafe { ldmatrix_x4_trans_shared_u32(v_addr + v_off) };
                    o[nj * 2] = unsafe { mma_m16n8k16_f32_f16(o[nj * 2], pa, [vf[0], vf[1]]) };
                    o[nj * 2 + 1] = unsafe { mma_m16n8k16_f32_f16(o[nj * 2 + 1], pa, [vf[2], vf[3]]) };
                }
            }
            sync_threads();
        }

        let ra_local = q0_local + warp * 16 + grp;
        let rb_local = ra_local + 8;
        #[unroll]
        for hf in 0..2 {
            let loc = if hf == 0 { ra_local } else { rb_local };
            let mut l = lrow[hf];
            if loc >= s { continue; }
            let tok = batch * s + loc;
            l += shuffle_xor_f32(l, 1);
            l += shuffle_xor_f32(l, 2);
            let inv_l = if loc < vlen && l > 0.0 { rcp_approx_ftz_f32(l) } else { 0.0 };
            let op = unsafe { out_bf16.add(tok * (HID / 2) + (h * HD) / 2 + t4) };
            #[unroll]
            for nd in 0..16 {
                let v0 = o[nd][hf * 2] * inv_l;
                let v1 = o[nd][hf * 2 + 1] * inv_l;
                unsafe { *op.add(nd * 4) = bf16x2_from_f32(v0, v1) };
            }
        }
    }


    /// In-place LayerNorm(`dim = 1024`, `eps = 1e-5`) on BF16 `[M, 1024]` for `norm_out`.
    #[kernel]
    #[launch_bounds(256, 4)]
    pub unsafe fn layernorm_bf16_1024(
        x_bf16: *mut u32,
        w: *const f32,
        b: *const f32,
        valid_lens: *const u32,
        stride: u32,
        m_total: u32,
    ) {
        static mut SUM_BUF: SharedArray<f32, 8, 16> = SharedArray::UNINIT;
        static mut VAR_BUF: SharedArray<f32, 8, 16> = SharedArray::UNINIT;

        let t = blockIdx_x() as usize;
        if t >= m_total as usize {
            return;
        }
        let s = stride as usize;
        let batch = t / s;
        let lt = t % s;
        let vlen = unsafe { *valid_lens.add(batch) } as usize;
        let tid = threadIdx_x() as usize;
        let warp = tid / 32;
        let lane = tid % 32;

        if lt >= vlen {
            let p = unsafe { x_bf16.add(t * (HID / 2) + tid * 2) };
            unsafe {
                *p = 0;
                *p.add(1) = 0;
            }
            return;
        }

        let p = unsafe { x_bf16.add(t * (HID / 2) + tid * 2) };
        let pk = unsafe { *(p as *const [u32; 2]) };
        let xv = [
            bf16_to_f32(pk[0] as u16),
            bf16_to_f32((pk[0] >> 16) as u16),
            bf16_to_f32(pk[1] as u16),
            bf16_to_f32((pk[1] >> 16) as u16),
        ];

        let ws1 = warp_sum(xv[0] + xv[1] + xv[2] + xv[3]);
        if lane == 0 {
            unsafe { *(&raw mut SUM_BUF as *mut f32).add(warp) = ws1 };
        }
        sync_threads();
        if warp == 0 {
            let v = if lane < 8 { unsafe { *(&raw const SUM_BUF as *const f32).add(lane) } } else { 0.0 };
            let tot = warp_sum(v);
            if lane == 0 {
                unsafe { *(&raw mut SUM_BUF as *mut f32) = tot * (1.0 / HID as f32) };
            }
        }
        sync_threads();
        let mean = unsafe { *(&raw const SUM_BUF as *const f32) };

        let mut dx = [0.0_f32; 4];
        let mut s2 = 0.0_f32;
        #[unroll]
        for i in 0..4 {
            dx[i] = xv[i] - mean;
            s2 = fma_rn_f32(dx[i], dx[i], s2);
        }
        let ws2 = warp_sum(s2);
        if lane == 0 {
            unsafe { *(&raw mut VAR_BUF as *mut f32).add(warp) = ws2 };
        }
        sync_threads();
        if warp == 0 {
            let v = if lane < 8 { unsafe { *(&raw const VAR_BUF as *const f32).add(lane) } } else { 0.0 };
            let tot = warp_sum(v);
            if lane == 0 {
                unsafe { *(&raw mut VAR_BUF as *mut f32) = rsqrt_approx_ftz_f32(tot * (1.0 / HID as f32) + NORM_EPS) };
            }
        }
        sync_threads();
        let inv = unsafe { *(&raw const VAR_BUF as *const f32) };

        let wv = unsafe { *(w.add(tid * 4) as *const [f32; 4]) };
        let bv = unsafe { *(b.add(tid * 4) as *const [f32; 4]) };
        let y0 = fma_rn_f32(dx[0] * inv, wv[0], bv[0]);
        let y1 = fma_rn_f32(dx[1] * inv, wv[1], bv[1]);
        let y2 = fma_rn_f32(dx[2] * inv, wv[2], bv[2]);
        let y3 = fma_rn_f32(dx[3] * inv, wv[3], bv[3]);
        unsafe {
            *p = bf16x2_from_f32(y0, y1);
            *p.add(1) = bf16x2_from_f32(y2, y3);
        }
    }

    /// Quantize `[T_tile, 1024]` BF16 -> E4M3 `[T_tile, 1024]` + `sa` without stride checks.
    #[kernel]
    #[launch_bounds(256, 4)]
    pub unsafe fn quant_bf16_tile_1024(
        x_bf16: *const u32,
        aq_out: *mut u32,
        sa_out: *mut f32,
        t_tile: u32,
    ) {
        static mut MAX_BUF: SharedArray<f32, 8, 16> = SharedArray::UNINIT;
        let t = blockIdx_x() as usize;
        if t >= t_tile as usize {
            return;
        }
        let tid = threadIdx_x() as usize;
        let warp = tid / 32;
        let lane = tid % 32;

        let pk = unsafe { *(x_bf16.add(t * (HID / 2) + tid * 2) as *const [u32; 2]) };
        let y = [
            bf16_to_f32(pk[0] as u16),
            bf16_to_f32((pk[0] >> 16) as u16),
            bf16_to_f32(pk[1] as u16),
            bf16_to_f32((pk[1] >> 16) as u16),
        ];
        let amax = fmax(fmax(y[0].abs(), y[1].abs()), fmax(y[2].abs(), y[3].abs()));
        let wm = warp_max_pos(amax);
        if lane == 0 {
            unsafe { *(&raw mut MAX_BUF as *mut f32).add(warp) = wm };
        }
        sync_threads();
        if warp == 0 {
            let v = if lane < 8 { unsafe { *(&raw const MAX_BUF as *const f32).add(lane) } } else { 0.0 };
            let mval = fmax(warp_max_pos(v), 1e-12);
            if lane == 0 {
                let sc = mval * (1.0 / FP8_MAX);
                unsafe {
                    *(&raw mut MAX_BUF as *mut f32) = sc;
                    *sa_out.add(t) = sc;
                }
            }
        }
        sync_threads();
        let inv_sc = rcp_approx_ftz_f32(unsafe { *(&raw const MAX_BUF as *const f32) });
        unsafe {
            *aq_out.add(t * (HID / 4) + tid) = e4m3x4(y[0] * inv_sc, y[1] * inv_sc, y[2] * inv_sc, y[3] * inv_sc);
        }
    }

    /// GLU(PW1): `[M, 4096]` BF16 -> `[M, 2048]` BF16 with `valid_lens[b]` mask applied.
    #[kernel]
    #[launch_bounds(256, 4)]
    pub unsafe fn conv_glu_mask(
        pw1_bf16: *const u32,
        valid_lens: *const u32,
        glu_out: *mut u32,
        stride: u32,
        m_total: u32,
    ) {
        let t = blockIdx_x() as usize;
        if t >= m_total as usize {
            return;
        }
        let s = stride as usize;
        let b = t / s;
        let lt = t % s;
        let vlen = unsafe { *valid_lens.add(b) } as usize;
        let tid = threadIdx_x() as usize;

        if lt >= vlen {
            let op = unsafe { glu_out.add(t * (CONV_C / 2) + tid * 4) };
            unsafe {
                *op = 0;
                *op.add(1) = 0;
                *op.add(2) = 0;
                *op.add(3) = 0;
            }
            return;
        }

        let ap = unsafe { pw1_bf16.add(t * (INTER / 2) + tid * 4) };
        let bp = unsafe { pw1_bf16.add(t * (INTER / 2) + (CONV_C / 2) + tid * 4) };
        let op = unsafe { glu_out.add(t * (CONV_C / 2) + tid * 4) };
        for i in 0..4 {
            let aw = unsafe { *ap.add(i) };
            let bw = unsafe { *bp.add(i) };
            let y0 = bf16_to_f32(aw as u16) * sigmoidf(bf16_to_f32(bw as u16));
            let y1 = bf16_to_f32((aw >> 16) as u16) * sigmoidf(bf16_to_f32((bw >> 16) as u16));
            unsafe { *op.add(i) = bf16x2_from_f32(y0, y1) };
        }
    }

    /// Depthwise Conv1d (`k = 7, pad = 3, stride = 1 or 2`) + folded BatchNorm + SiLU + per-token E4M3 quantize (`dim = 2048`).
    #[kernel]
    #[launch_bounds(256, 4)]
    pub unsafe fn dwconv_bn_silu_quant(
        glu_bf16: *const u32,
        dw_w: *const f32,
        bn_scale: *const f32,
        bn_bias: *const f32,
        valid_in_lens: *const u32,
        aq_out: *mut u32,
        sa_out: *mut f32,
        s_in: u32,
        s_out: u32,
        conv_stride: u32,
        m_out: u32,
    ) {
        static mut MAX_BUF: SharedArray<f32, 8, 16> = SharedArray::UNINIT;
        let t_out_global = blockIdx_x() as usize;
        if t_out_global >= m_out as usize {
            return;
        }
        let so = s_out as usize;
        let si = s_in as usize;
        let b = t_out_global / so;
        let lt_out = t_out_global % so;
        let vin = unsafe { *valid_in_lens.add(b) } as usize;
        let cs = conv_stride as usize;
        let vout = if cs == 2 { vin / 2 } else { vin };
        let tid = threadIdx_x() as usize;
        let warp = tid / 32;
        let lane = tid % 32;

        if lt_out >= vout {
            unsafe {
                *aq_out.add(t_out_global * (CONV_C / 4) + tid * 2) = 0;
                *aq_out.add(t_out_global * (CONV_C / 4) + tid * 2 + 1) = 0;
                if tid == 0 {
                    *sa_out.add(t_out_global) = 0.0;
                }
            }
            return;
        }

        let center_in = lt_out * cs;
        let mut acc = [0.0_f32; 8];
        for k in 0..7usize {
            let lt_in = center_in as isize + (k as isize - 3);
            if lt_in >= 0 && (lt_in as usize) < vin {
                let tok = b * si + (lt_in as usize);
                let pk = unsafe { *(glu_bf16.add(tok * (CONV_C / 2) + tid * 4) as *const [u32; 4]) };
                let w8 = unsafe { *(dw_w.add(k * CONV_C + tid * 8) as *const [f32; 8]) };
                #[unroll]
                for i in 0..4 {
                    acc[i * 2] = fma_rn_f32(bf16_to_f32(pk[i] as u16), w8[i * 2], acc[i * 2]);
                    acc[i * 2 + 1] = fma_rn_f32(bf16_to_f32((pk[i] >> 16) as u16), w8[i * 2 + 1], acc[i * 2 + 1]);
                }
            }
        }

        let sc8 = unsafe { *(bn_scale.add(tid * 8) as *const [f32; 8]) };
        let bi8 = unsafe { *(bn_bias.add(tid * 8) as *const [f32; 8]) };
        let mut amax = 0.0_f32;
        #[unroll]
        for i in 0..8 {
            let y = siluf(fma_rn_f32(acc[i], sc8[i], bi8[i]));
            acc[i] = y;
            amax = fmax(amax, y.abs());
        }

        let wm = warp_max_pos(amax);
        if lane == 0 {
            unsafe { *(&raw mut MAX_BUF as *mut f32).add(warp) = wm };
        }
        sync_threads();
        if warp == 0 {
            let v = if lane < 8 { unsafe { *(&raw const MAX_BUF as *const f32).add(lane) } } else { 0.0 };
            let mval = fmax(warp_max_pos(v), 1e-12);
            if lane == 0 {
                let sc = mval * (1.0 / FP8_MAX);
                unsafe {
                    *(&raw mut MAX_BUF as *mut f32) = sc;
                    *sa_out.add(t_out_global) = sc;
                }
            }
        }
        sync_threads();
        let inv_sc = rcp_approx_ftz_f32(unsafe { *(&raw const MAX_BUF as *const f32) });
        unsafe {
            *aq_out.add(t_out_global * (CONV_C / 4) + tid * 2) =
                e4m3x4(acc[0] * inv_sc, acc[1] * inv_sc, acc[2] * inv_sc, acc[3] * inv_sc);
            *aq_out.add(t_out_global * (CONV_C / 4) + tid * 2 + 1) =
                e4m3x4(acc[4] * inv_sc, acc[5] * inv_sc, acc[6] * inv_sc, acc[7] * inv_sc);
        }
    }

    /// Pairwise average pooling `0.5 * (h[2*t] + h[2*t+1])` for subsampling layers `[0, 1]`.
    #[kernel]
    #[launch_bounds(256, 4)]
    pub unsafe fn pair_avg_pool_1024(
        h_in: *const u32,
        valid_in_lens: *const u32,
        h_out: *mut u32,
        valid_out_lens: *mut u32,
        s_in: u32,
        s_out: u32,
        m_out: u32,
    ) {
        let t_out = blockIdx_x() as usize;
        if t_out >= m_out as usize {
            return;
        }
        let so = s_out as usize;
        let si = s_in as usize;
        let b = t_out / so;
        let lt = t_out % so;
        let vin = unsafe { *valid_in_lens.add(b) } as usize;
        let vout = vin / 2;
        let tid = threadIdx_x() as usize;

        if lt == 0 && tid == 0 {
            unsafe { *valid_out_lens.add(b) = vout as u32 };
        }
        if lt >= vout {
            let op = unsafe { h_out.add(t_out * (HID / 2) + tid * 2) };
            unsafe {
                *op = 0;
                *op.add(1) = 0;
            }
            return;
        }

        let t0 = b * si + lt * 2;
        let t1 = t0 + 1;
        let p0 = unsafe { *(h_in.add(t0 * (HID / 2) + tid * 2) as *const [u32; 2]) };
        let p1 = unsafe { *(h_in.add(t1 * (HID / 2) + tid * 2) as *const [u32; 2]) };
        let y0 = 0.5_f32 * (bf16_to_f32(p0[0] as u16) + bf16_to_f32(p1[0] as u16));
        let y1 = 0.5_f32 * (bf16_to_f32((p0[0] >> 16) as u16) + bf16_to_f32((p1[0] >> 16) as u16));
        let y2 = 0.5_f32 * (bf16_to_f32(p0[1] as u16) + bf16_to_f32(p1[1] as u16));
        let y3 = 0.5_f32 * (bf16_to_f32((p0[1] >> 16) as u16) + bf16_to_f32((p1[1] >> 16) as u16));
        let op = unsafe { h_out.add(t_out * (HID / 2) + tid * 2) };
        unsafe {
            *op = bf16x2_from_f32(y0, y1);
            *op.add(1) = bf16x2_from_f32(y2, y3);
        }
    }

    /// Tiled `softmax(logits[t, 0..16384])` -> per-row E4M3 `[T_tile, 16384]` + `sa`.
    #[kernel]
    #[launch_bounds(256, 4)]
    pub unsafe fn softmax_quant_16384(
        logits_f32: *const f32,
        aq_out: *mut u32,
        sa_out: *mut f32,
        t_tile: u32,
    ) {
        static mut REDUCE_BUF: SharedArray<f32, 8, 16> = SharedArray::UNINIT;
        let t = blockIdx_x() as usize;
        if t >= t_tile as usize {
            return;
        }
        let tid = threadIdx_x() as usize;
        let warp = tid / 32;
        let lane = tid % 32;

        let row_ptr = unsafe { logits_f32.add(t * VOCAB + tid * 64) };
        let mut tmax = -1.0e30_f32;
        for c in 0..16 {
            let v = unsafe { *(row_ptr.add(c * 4) as *const [f32; 4]) };
            tmax = fmax(tmax, fmax(fmax(v[0], v[1]), fmax(v[2], v[3])));
        }
        let wmax = warp_max_pos(tmax);
        if lane == 0 {
            unsafe { *(&raw mut REDUCE_BUF as *mut f32).add(warp) = wmax };
        }
        sync_threads();
        if warp == 0 {
            let v = if lane < 8 { unsafe { *(&raw const REDUCE_BUF as *const f32).add(lane) } } else { -1.0e30 };
            let gmax = warp_max_pos(v);
            if lane == 0 {
                unsafe { *(&raw mut REDUCE_BUF as *mut f32) = gmax };
            }
        }
        sync_threads();
        let row_max = unsafe { *(&raw const REDUCE_BUF as *const f32) };

        let mut tsum = 0.0_f32;
        for c in 0..16 {
            let v = unsafe { *(row_ptr.add(c * 4) as *const [f32; 4]) };
            tsum += expf_approx(v[0] - row_max)
                + expf_approx(v[1] - row_max)
                + expf_approx(v[2] - row_max)
                + expf_approx(v[3] - row_max);
        }
        let wsum = warp_sum(tsum);
        if lane == 0 {
            unsafe { *(&raw mut REDUCE_BUF as *mut f32).add(warp) = wsum };
        }
        sync_threads();
        if warp == 0 {
            let v = if lane < 8 { unsafe { *(&raw const REDUCE_BUF as *const f32).add(lane) } } else { 0.0 };
            let gsum = warp_sum(v);
            if lane == 0 {
                let inv_sum = rcp_approx_ftz_f32(fmax(gsum, 1e-12));
                let sc = fmax(inv_sum, 1e-12) * (1.0 / FP8_MAX);
                unsafe {
                    *(&raw mut REDUCE_BUF as *mut f32) = inv_sum;
                    *(&raw mut REDUCE_BUF as *mut f32).add(1) = sc;
                    *sa_out.add(t) = sc;
                }
            }
        }
        sync_threads();
        let inv_sum = unsafe { *(&raw const REDUCE_BUF as *const f32) };
        let inv_sc = rcp_approx_ftz_f32(unsafe { *(&raw const REDUCE_BUF as *const f32).add(1) });
        let prob_scale = inv_sum * inv_sc;
        let out_ptr = unsafe { aq_out.add(t * (VOCAB / 4) + tid * 16) };
        for c in 0..16 {
            let v = unsafe { *(row_ptr.add(c * 4) as *const [f32; 4]) };
            let p0 = expf_approx(v[0] - row_max) * prob_scale;
            let p1 = expf_approx(v[1] - row_max) * prob_scale;
            let p2 = expf_approx(v[2] - row_max) * prob_scale;
            let p3 = expf_approx(v[3] - row_max) * prob_scale;
            unsafe { *out_ptr.add(c) = e4m3x4(p0, p1, p2, p3) };
        }
    }

    /// Row-wise `argmax` over `[T_tile, 16384]` F32 logits -> `[T_tile]` `u32` token IDs.
    #[kernel]
    #[launch_bounds(256, 4)]
    pub unsafe fn argmax_16384(logits_f32: *const f32, out_ids: *mut u32, t_tile: u32) {
        static mut VAL_BUF: SharedArray<f32, 8, 16> = SharedArray::UNINIT;
        static mut IDX_BUF: SharedArray<u32, 8, 16> = SharedArray::UNINIT;
        let t = blockIdx_x() as usize;
        if t >= t_tile as usize {
            return;
        }
        let tid = threadIdx_x() as usize;
        let warp = tid / 32;
        let lane = tid % 32;

        let base_col = tid * 64;
        let row_ptr = unsafe { logits_f32.add(t * VOCAB + base_col) };
        let mut best_v = -1.0e30_f32;
        let mut best_i = 0u32;
        for c in 0..64 {
            let v = unsafe { *row_ptr.add(c) };
            if v > best_v {
                best_v = v;
                best_i = (base_col + c) as u32;
            }
        }
        macro_rules! step_arg {
            ($bv:ident, $bi:ident, $off:expr) => {{
                let ov = shuffle_xor_f32($bv, $off);
                let oi = shuffle_xor_u32($bi, $off);
                if ov > $bv || (ov == $bv && oi < $bi) {
                    $bv = ov;
                    $bi = oi;
                }
            }};
        }
        step_arg!(best_v, best_i, 16);
        step_arg!(best_v, best_i, 8);
        step_arg!(best_v, best_i, 4);
        step_arg!(best_v, best_i, 2);
        step_arg!(best_v, best_i, 1);
        if lane == 0 {
            unsafe {
                *(&raw mut VAL_BUF as *mut f32).add(warp) = best_v;
                *(&raw mut IDX_BUF as *mut u32).add(warp) = best_i;
            }
        }
        sync_threads();
        if warp == 0 {
            let mut v = if lane < 8 { unsafe { *(&raw const VAL_BUF as *const f32).add(lane) } } else { -1.0e30 };
            let mut i = if lane < 8 { unsafe { *(&raw const IDX_BUF as *const u32).add(lane) } } else { 0 };
            step_arg!(v, i, 4);
            step_arg!(v, i, 2);
            step_arg!(v, i, 1);
            if lane == 0 {
                unsafe { *out_ids.add(t) = i };
            }
        }
    }
}

pub fn gemm_bk64_name<const EPI: u32, const HALF_RESID: u32>() -> &'static str {
    match (EPI, HALF_RESID) {
        (EPI_BF16, 0) => "gemm_fp8_bk64_bf16",
        (EPI_BF16_SILU, 0) => "gemm_fp8_bk64_silu",
        (EPI_F16, 0) => "gemm_fp8_bk64_f16",
        (EPI_RESID_BF16, 0) => "gemm_fp8_bk64_resid1",
        (EPI_RESID_BF16, 1) => "gemm_fp8_bk64_resid_half",
        (EPI_F32, 0) => "gemm_fp8_bk64_f32",
        _ => unreachable!(),
    }
}

pub fn gemm_bm128_name<const EPI: u32, const HALF_RESID: u32>() -> &'static str {
    match (EPI, HALF_RESID) {
        (EPI_BF16, 0) => "gemm_fp8_bm128_bf16",
        (EPI_BF16_SILU, 0) => "gemm_fp8_bm128_silu",
        (EPI_F16, 0) => "gemm_fp8_bm128_f16",
        (EPI_RESID_BF16, 0) => "gemm_fp8_bm128_resid1",
        (EPI_RESID_BF16, 1) => "gemm_fp8_bm128_resid_half",
        (EPI_F32, 0) => "gemm_fp8_bm128_f32",
        _ => unreachable!(),
    }
}

pub fn load(ctx: &std::sync::Arc<cuda_core::CudaContext>) -> anyhow::Result<granite_sm89::LoadedModule> {
    Ok(granite_sm89::load(ctx)?)
}
