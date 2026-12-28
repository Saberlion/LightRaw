//! Host-side DeformableSample for the BiRefNet NPU chain.
//!
//! The 20 DeformableSample calls between the six NPU phases are tiny in FLOPs
//! (about 5M sample points x 64 channels) but dominate the device-side chain
//! when run as custom NPU kernels (4.1 s of 5.85 s), and custom kernels do not
//! produce correct results inside an application process on X90. Running them
//! on the CPU keeps every NPU model free of custom operators.
//!
//! This mirrors `scripts/npu/birefnet/deform_sample_op/op_kernel/deformable_sample.cpp`
//! operation for operation, including the clamp order, the truncation, the
//! row-window clamp and the accumulation order, so the result matches the
//! validated kernel bit-for-bit up to the last floating-point ulp.
//!
//! Tensor layout (all NCHW, little endian):
//!   feat [1, C, Hp, Wp] fp16, loc [1, 2K, H, W] f32, mod [1, K, H, W] fp16,
//!   out  [1, C*K, H, W] fp16 with channel = c*K + k.

use anyhow::{Result, ensure};
use half::f16;
use rayon::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeformShapes {
    pub c: usize,
    pub k: usize,
    pub h: usize,
    pub w: usize,
    pub hp: usize,
    pub wp: usize,
}

/// Shapes of one `kernel_<Hp>x<K>.omc` step. The name carries the padded
/// feature size `Hp = Wp` (the pad grows with the kernel dilation: 34 for
/// K=1/9 at 32x32, 38 for K=49) and the kernel size `K`. The output is square,
/// so H = W = sqrt(loc elements / 2K).
pub fn shapes_from_tensors(
    model_file: &str,
    feat_bytes: usize,
    loc_bytes: usize,
    mod_bytes: usize,
) -> Result<DeformShapes> {
    let stem = model_file
        .strip_suffix(".omc")
        .and_then(|f| f.strip_prefix("kernel_"))
        .and_then(|f| f.split_once('x'))
        .and_then(|(hp, k)| Some((hp.parse::<usize>().ok()?, k.parse::<usize>().ok()?)));
    let Some((hp, k)) = stem else {
        anyhow::bail!("birefnet chain: cannot read Hp/K from kernel model name '{model_file}'");
    };
    // loc is [1, 2K, H, W] f32 with H == W; feat and mod are fp16.
    ensure!(
        feat_bytes % 2 == 0 && mod_bytes % 2 == 0,
        "odd fp16 tensor size"
    );
    let hw = loc_bytes / (8 * k.max(1));
    let h = (hw as f64).sqrt().round() as usize;
    ensure!(
        k > 0 && loc_bytes == 8 * k * hw && h * h == hw,
        "birefnet chain: {model_file}: loc has {loc_bytes} bytes, not [1,2*{k},H,W] f32 with H == W"
    );
    let w = h;
    anyhow::ensure!(
        w > 0 && w <= 256,
        "birefnet chain: {model_file}: width {w} is outside the validated 1..=256 range"
    );
    ensure!(
        mod_bytes == 2 * k * hw,
        "birefnet chain: {model_file}: mod has {mod_bytes} bytes, expected {}",
        2 * k * hw
    );
    let wp = hp;
    ensure!(
        feat_bytes % (2 * hp * wp) == 0,
        "birefnet chain: {model_file}: feat has {feat_bytes} bytes, not a multiple of [{hp},{wp}] fp16"
    );
    let c = feat_bytes / (2 * hp * wp);
    ensure!(c > 0, "birefnet chain: {model_file}: empty feature map");
    Ok(DeformShapes { c, k, h, w, hp, wp })
}

/// Run DeformableSample on the host and return the fp16 output bytes.
pub fn deformable_sample(feat: &[u8], loc: &[u8], modulation: &[u8], s: &DeformShapes) -> Vec<u8> {
    let (c, k, h, w, hp, wp) = (s.c, s.k, s.h, s.w, s.hp, s.wp);
    let hw = h * w;
    let feat_f32: Vec<f32> = feat
        .chunks_exact(2)
        .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32())
        .collect();
    let loc_f32: Vec<f32> = loc
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let mod_f32: Vec<f32> = modulation
        .chunks_exact(2)
        .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32())
        .collect();
    let mut out = vec![0u8; c * k * hw * 2];
    // Every row `hb` owns the disjoint byte ranges
    // [((c*k + kk)*hw + hb*w)*2, +w*2) for all of its channels, so the rows can
    // be filled in parallel through raw pointers.
    let out_ptr = OutPtr(out.as_mut_ptr());
    let hp_wp = hp * wp;
    let wm1 = (wp - 1) as f32;
    let hm1 = (hp - 1) as f32;
    // Per-sample kernel window of the NPU kernel: rows h-16..h+16 for K>=25,
    // h-3..h+5 otherwise.
    let (dmn, win) = if k >= 25 { (-16i32, 32usize) } else { (-3, 9) };

    (0..h).into_par_iter().for_each(|hb| {
        // Copy the wrapper so the closure captures the Sync wrapper itself,
        // not the raw pointer field (precise capture would capture `*mut u8`).
        let out_ptr = out_ptr;
        let mut ylo = hb as i32 + dmn;
        if ylo < 0 {
            ylo = 0;
        }
        let mut span = win;
        if ylo + span as i32 > hp as i32 {
            span = hp - ylo as usize;
        }
        let (y_lo, y_hi) = (ylo as f32, (ylo + span as i32 - 1) as f32);

        // Per-thread scratch reused for every k of this row.
        let (mut i00, mut i01, mut i10, mut i11) =
            ([0usize; 256], [0usize; 256], [0usize; 256], [0usize; 256]);
        let (mut w00, mut w01, mut w10, mut w11) =
            ([0f32; 256], [0f32; 256], [0f32; 256], [0f32; 256]);
        debug_assert!(w <= 256, "BiRefNet kernels have W <= 256");
        for kk in 0..k {
            let ly = &loc_f32[(kk * 2) * hw + hb * w..][..w];
            let lx = &loc_f32[(kk * 2 + 1) * hw + hb * w..][..w];
            for x in 0..w {
                // clamp to the padded feature, then split into integer corner + fraction
                let y = ly[x].max(0.0).min(hm1);
                let xx = lx[x].max(0.0).min(wm1);
                let (y0f, x0f) = (y.trunc(), xx.trunc());
                let wy = y - y0f;
                let wx = xx - x0f;
                let y0 = (y0f as i32).clamp(0, hp as i32 - 1) as usize;
                let x0 = (x0f as i32).clamp(0, wp as i32 - 1) as usize;
                let x1 = (x0 + 1).min(wp - 1);
                let y1 = (y0 + 1).min(hp - 1);
                // sampled rows clamped into the block's window
                let y0w = (y0 as f32).max(y_lo).min(y_hi) as usize;
                let y1w = (y1 as f32).max(y_lo).min(y_hi) as usize;
                i00[x] = y0w * wp + x0;
                i01[x] = y0w * wp + x1;
                i10[x] = y1w * wp + x0;
                i11[x] = y1w * wp + x1;
                let one_minus_wx = 1.0 - wx;
                let one_minus_wy = 1.0 - wy;
                w00[x] = one_minus_wy * one_minus_wx;
                w01[x] = one_minus_wy * wx;
                w10[x] = wy * one_minus_wx;
                w11[x] = wy * wx;
            }
            let pm = &mod_f32[kk * hw + hb * w..][..w];
            for ch in 0..c {
                let fb = ch * hp_wp;
                let ob = ((ch * k + kk) * hw + hb * w) * 2;
                for x in 0..w {
                    // One product and three accumulate steps, as in the kernel.
                    let mut acc = w00[x] * feat_f32[fb + i00[x]];
                    acc += w01[x] * feat_f32[fb + i01[x]];
                    acc += w10[x] * feat_f32[fb + i10[x]];
                    acc += w11[x] * feat_f32[fb + i11[x]];
                    // SAFETY: `ob` lies inside `out` (channel < c*k, row < h) and
                    // ranges of different rows never overlap (see `out_ptr`).
                    unsafe {
                        out_ptr
                            .0
                            .add(ob + x * 2)
                            .cast::<[u8; 2]>()
                            .write(f16::from_f32(acc * pm[x]).to_le_bytes());
                    }
                }
            }
        }
    });
    out
}

/// Raw output pointer shared by the row threads (see `deformable_sample`).
#[derive(Clone, Copy)]
struct OutPtr(*mut u8);

// SAFETY: the pointer is only used to write byte ranges that are disjoint per
// row, and the `Vec` it points into outlives the parallel iteration.
unsafe impl Send for OutPtr {}
unsafe impl Sync for OutPtr {}
