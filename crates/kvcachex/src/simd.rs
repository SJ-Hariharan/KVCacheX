//! Optional hardware SIMD kernels (`--features simd`, zero external dependencies).
//!
//! * On `aarch64`: baseline ARMv8.0-A NEON intrinsics (`core::arch::aarch64`) plus `fcvtl`/`fcvtn`
//!   hardware FP16 conversions.
//! * On `x86_64`: runtime-dispatched AVX2+FMA for `f32` kernels (scalar fallback otherwise).
//! * Other targets: clean safe chunked fallback.
//!
//! Default builds do not compile this module and remain `#![forbid(unsafe_code)]`.

// ---- aarch64 NEON + hardware fcvtl/fcvtn ----------------------------------------------

#[cfg(target_arch = "aarch64")]
mod imp {
    use core::arch::aarch64::*;
    use core::arch::asm;

    #[inline(always)]
    unsafe fn f16x8_to_f32x4x2(src: uint16x8_t) -> (float32x4_t, float32x4_t) {
        let lo: float32x4_t;
        let hi: float32x4_t;
        unsafe {
            asm!(
                "fcvtl {lo:v}.4s, {src:v}.4h",
                "fcvtl2 {hi:v}.4s, {src:v}.8h",
                src = in(vreg) src,
                lo = out(vreg) lo,
                hi = out(vreg) hi,
                options(pure, nomem, nostack),
            );
        }
        (lo, hi)
    }

    #[inline(always)]
    unsafe fn f32x4x2_to_f16x8(lo: float32x4_t, hi: float32x4_t) -> uint16x8_t {
        let mut dst: uint16x8_t;
        unsafe {
            asm!(
                "fcvtn {dst:v}.4h, {lo:v}.4s",
                "fcvtn2 {dst:v}.8h, {hi:v}.4s",
                lo = in(vreg) lo,
                hi = in(vreg) hi,
                dst = out(vreg) dst,
                options(pure, nomem, nostack),
            );
        }
        dst
    }

    #[inline]
    pub fn decode_f16(src: &[u16], dst: &mut [f32]) {
        assert_eq!(src.len(), dst.len());
        let n = src.len();
        let mut i = 0usize;
        unsafe {
            while i + 8 <= n {
                let h = vld1q_u16(src.as_ptr().add(i));
                let (lo, hi) = f16x8_to_f32x4x2(h);
                vst1q_f32(dst.as_mut_ptr().add(i), lo);
                vst1q_f32(dst.as_mut_ptr().add(i + 4), hi);
                i += 8;
            }
        }
        while i < n {
            dst[i] = crate::storage::format::f16_bits_to_f32(src[i]);
            i += 1;
        }
    }

    #[inline]
    pub fn encode_f16(src: &[f32], dst: &mut [u16]) {
        assert_eq!(src.len(), dst.len());
        let n = src.len();
        let mut i = 0usize;
        unsafe {
            while i + 8 <= n {
                let lo = vld1q_f32(src.as_ptr().add(i));
                let hi = vld1q_f32(src.as_ptr().add(i + 4));
                let h = f32x4x2_to_f16x8(lo, hi);
                vst1q_u16(dst.as_mut_ptr().add(i), h);
                i += 8;
            }
        }
        while i < n {
            dst[i] = crate::storage::format::f32_to_f16_bits(src[i]);
            i += 1;
        }
    }

    #[inline]
    pub fn dot4_f32(q0: &[f32], q1: &[f32], q2: &[f32], q3: &[f32], k: &[f32]) -> [f32; 4] {
        let n = k.len();
        debug_assert_eq!(q0.len(), n);
        debug_assert_eq!(q1.len(), n);
        debug_assert_eq!(q2.len(), n);
        debug_assert_eq!(q3.len(), n);
        let mut i = 0usize;
        unsafe {
            let (mut a0, mut a1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let (mut b0, mut b1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let (mut c0, mut c1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let (mut d0, mut d1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            while i + 8 <= n {
                let kv0 = vld1q_f32(k.as_ptr().add(i));
                let kv1 = vld1q_f32(k.as_ptr().add(i + 4));
                a0 = vfmaq_f32(a0, vld1q_f32(q0.as_ptr().add(i)), kv0);
                a1 = vfmaq_f32(a1, vld1q_f32(q0.as_ptr().add(i + 4)), kv1);
                b0 = vfmaq_f32(b0, vld1q_f32(q1.as_ptr().add(i)), kv0);
                b1 = vfmaq_f32(b1, vld1q_f32(q1.as_ptr().add(i + 4)), kv1);
                c0 = vfmaq_f32(c0, vld1q_f32(q2.as_ptr().add(i)), kv0);
                c1 = vfmaq_f32(c1, vld1q_f32(q2.as_ptr().add(i + 4)), kv1);
                d0 = vfmaq_f32(d0, vld1q_f32(q3.as_ptr().add(i)), kv0);
                d1 = vfmaq_f32(d1, vld1q_f32(q3.as_ptr().add(i + 4)), kv1);
                i += 8;
            }
            while i + 4 <= n {
                let kv0 = vld1q_f32(k.as_ptr().add(i));
                a0 = vfmaq_f32(a0, vld1q_f32(q0.as_ptr().add(i)), kv0);
                b0 = vfmaq_f32(b0, vld1q_f32(q1.as_ptr().add(i)), kv0);
                c0 = vfmaq_f32(c0, vld1q_f32(q2.as_ptr().add(i)), kv0);
                d0 = vfmaq_f32(d0, vld1q_f32(q3.as_ptr().add(i)), kv0);
                i += 4;
            }
            let mut r = [
                vaddvq_f32(vaddq_f32(a0, a1)),
                vaddvq_f32(vaddq_f32(b0, b1)),
                vaddvq_f32(vaddq_f32(c0, c1)),
                vaddvq_f32(vaddq_f32(d0, d1)),
            ];
            while i < n {
                let kv = k[i];
                r[0] += q0[i] * kv;
                r[1] += q1[i] * kv;
                r[2] += q2[i] * kv;
                r[3] += q3[i] * kv;
                i += 1;
            }
            r
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn axpy4_f32(
        o0: &mut [f32],
        o1: &mut [f32],
        o2: &mut [f32],
        o3: &mut [f32],
        v: &[f32],
        w0: f32,
        w1: f32,
        w2: f32,
        w3: f32,
    ) {
        let n = v.len();
        debug_assert_eq!(o0.len(), n);
        debug_assert_eq!(o1.len(), n);
        debug_assert_eq!(o2.len(), n);
        debug_assert_eq!(o3.len(), n);
        let mut i = 0usize;
        unsafe {
            let (vw0, vw1, vw2, vw3) = (vdupq_n_f32(w0), vdupq_n_f32(w1), vdupq_n_f32(w2), vdupq_n_f32(w3));
            while i + 8 <= n {
                let vv0 = vld1q_f32(v.as_ptr().add(i));
                let vv1 = vld1q_f32(v.as_ptr().add(i + 4));
                vst1q_f32(
                    o0.as_mut_ptr().add(i),
                    vfmaq_f32(vld1q_f32(o0.as_ptr().add(i)), vv0, vw0),
                );
                vst1q_f32(
                    o0.as_mut_ptr().add(i + 4),
                    vfmaq_f32(vld1q_f32(o0.as_ptr().add(i + 4)), vv1, vw0),
                );
                vst1q_f32(
                    o1.as_mut_ptr().add(i),
                    vfmaq_f32(vld1q_f32(o1.as_ptr().add(i)), vv0, vw1),
                );
                vst1q_f32(
                    o1.as_mut_ptr().add(i + 4),
                    vfmaq_f32(vld1q_f32(o1.as_ptr().add(i + 4)), vv1, vw1),
                );
                vst1q_f32(
                    o2.as_mut_ptr().add(i),
                    vfmaq_f32(vld1q_f32(o2.as_ptr().add(i)), vv0, vw2),
                );
                vst1q_f32(
                    o2.as_mut_ptr().add(i + 4),
                    vfmaq_f32(vld1q_f32(o2.as_ptr().add(i + 4)), vv1, vw2),
                );
                vst1q_f32(
                    o3.as_mut_ptr().add(i),
                    vfmaq_f32(vld1q_f32(o3.as_ptr().add(i)), vv0, vw3),
                );
                vst1q_f32(
                    o3.as_mut_ptr().add(i + 4),
                    vfmaq_f32(vld1q_f32(o3.as_ptr().add(i + 4)), vv1, vw3),
                );
                i += 8;
            }
            while i + 4 <= n {
                let vv0 = vld1q_f32(v.as_ptr().add(i));
                vst1q_f32(
                    o0.as_mut_ptr().add(i),
                    vfmaq_f32(vld1q_f32(o0.as_ptr().add(i)), vv0, vw0),
                );
                vst1q_f32(
                    o1.as_mut_ptr().add(i),
                    vfmaq_f32(vld1q_f32(o1.as_ptr().add(i)), vv0, vw1),
                );
                vst1q_f32(
                    o2.as_mut_ptr().add(i),
                    vfmaq_f32(vld1q_f32(o2.as_ptr().add(i)), vv0, vw2),
                );
                vst1q_f32(
                    o3.as_mut_ptr().add(i),
                    vfmaq_f32(vld1q_f32(o3.as_ptr().add(i)), vv0, vw3),
                );
                i += 4;
            }
            while i < n {
                let vv = v[i];
                o0[i] += w0 * vv;
                o1[i] += w1 * vv;
                o2[i] += w2 * vv;
                o3[i] += w3 * vv;
                i += 1;
            }
        }
    }

    #[inline]
    pub fn dot4_f16(q0: &[f32], q1: &[f32], q2: &[f32], q3: &[f32], k: &[u16]) -> [f32; 4] {
        let n = k.len();
        debug_assert_eq!(q0.len(), n);
        debug_assert_eq!(q1.len(), n);
        debug_assert_eq!(q2.len(), n);
        debug_assert_eq!(q3.len(), n);
        let mut i = 0usize;
        unsafe {
            let (mut a0, mut a1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let (mut b0, mut b1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let (mut c0, mut c1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let (mut d0, mut d1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            while i + 8 <= n {
                let (kv0, kv1) = f16x8_to_f32x4x2(vld1q_u16(k.as_ptr().add(i)));
                a0 = vfmaq_f32(a0, vld1q_f32(q0.as_ptr().add(i)), kv0);
                a1 = vfmaq_f32(a1, vld1q_f32(q0.as_ptr().add(i + 4)), kv1);
                b0 = vfmaq_f32(b0, vld1q_f32(q1.as_ptr().add(i)), kv0);
                b1 = vfmaq_f32(b1, vld1q_f32(q1.as_ptr().add(i + 4)), kv1);
                c0 = vfmaq_f32(c0, vld1q_f32(q2.as_ptr().add(i)), kv0);
                c1 = vfmaq_f32(c1, vld1q_f32(q2.as_ptr().add(i + 4)), kv1);
                d0 = vfmaq_f32(d0, vld1q_f32(q3.as_ptr().add(i)), kv0);
                d1 = vfmaq_f32(d1, vld1q_f32(q3.as_ptr().add(i + 4)), kv1);
                i += 8;
            }
            let mut r = [
                vaddvq_f32(vaddq_f32(a0, a1)),
                vaddvq_f32(vaddq_f32(b0, b1)),
                vaddvq_f32(vaddq_f32(c0, c1)),
                vaddvq_f32(vaddq_f32(d0, d1)),
            ];
            while i < n {
                let kv = crate::storage::format::f16_bits_to_f32(k[i]);
                r[0] += q0[i] * kv;
                r[1] += q1[i] * kv;
                r[2] += q2[i] * kv;
                r[3] += q3[i] * kv;
                i += 1;
            }
            r
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn axpy4_f16(
        o0: &mut [f32],
        o1: &mut [f32],
        o2: &mut [f32],
        o3: &mut [f32],
        v: &[u16],
        w0: f32,
        w1: f32,
        w2: f32,
        w3: f32,
    ) {
        let n = v.len();
        debug_assert_eq!(o0.len(), n);
        debug_assert_eq!(o1.len(), n);
        debug_assert_eq!(o2.len(), n);
        debug_assert_eq!(o3.len(), n);
        let mut i = 0usize;
        unsafe {
            let (vw0, vw1, vw2, vw3) = (vdupq_n_f32(w0), vdupq_n_f32(w1), vdupq_n_f32(w2), vdupq_n_f32(w3));
            while i + 8 <= n {
                let (vv0, vv1) = f16x8_to_f32x4x2(vld1q_u16(v.as_ptr().add(i)));
                vst1q_f32(
                    o0.as_mut_ptr().add(i),
                    vfmaq_f32(vld1q_f32(o0.as_ptr().add(i)), vv0, vw0),
                );
                vst1q_f32(
                    o0.as_mut_ptr().add(i + 4),
                    vfmaq_f32(vld1q_f32(o0.as_ptr().add(i + 4)), vv1, vw0),
                );
                vst1q_f32(
                    o1.as_mut_ptr().add(i),
                    vfmaq_f32(vld1q_f32(o1.as_ptr().add(i)), vv0, vw1),
                );
                vst1q_f32(
                    o1.as_mut_ptr().add(i + 4),
                    vfmaq_f32(vld1q_f32(o1.as_ptr().add(i + 4)), vv1, vw1),
                );
                vst1q_f32(
                    o2.as_mut_ptr().add(i),
                    vfmaq_f32(vld1q_f32(o2.as_ptr().add(i)), vv0, vw2),
                );
                vst1q_f32(
                    o2.as_mut_ptr().add(i + 4),
                    vfmaq_f32(vld1q_f32(o2.as_ptr().add(i + 4)), vv1, vw2),
                );
                vst1q_f32(
                    o3.as_mut_ptr().add(i),
                    vfmaq_f32(vld1q_f32(o3.as_ptr().add(i)), vv0, vw3),
                );
                vst1q_f32(
                    o3.as_mut_ptr().add(i + 4),
                    vfmaq_f32(vld1q_f32(o3.as_ptr().add(i + 4)), vv1, vw3),
                );
                i += 8;
            }
            while i < n {
                let vv = crate::storage::format::f16_bits_to_f32(v[i]);
                o0[i] += w0 * vv;
                o1[i] += w1 * vv;
                o2[i] += w2 * vv;
                o3[i] += w3 * vv;
                i += 1;
            }
        }
    }

    #[inline(always)]
    unsafe fn bf16x8_to_f32x4x2(src: uint16x8_t) -> (float32x4_t, float32x4_t) {
        let lo = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vget_low_u16(src))));
        let hi = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_high_u16(src)));
        (lo, hi)
    }

    #[inline]
    pub fn dot4_bf16(q0: &[f32], q1: &[f32], q2: &[f32], q3: &[f32], k: &[u16]) -> [f32; 4] {
        let n = k.len();
        debug_assert_eq!(q0.len(), n);
        debug_assert_eq!(q1.len(), n);
        debug_assert_eq!(q2.len(), n);
        debug_assert_eq!(q3.len(), n);
        let mut i = 0usize;
        unsafe {
            let (mut a0, mut a1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let (mut b0, mut b1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let (mut c0, mut c1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let (mut d0, mut d1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            while i + 8 <= n {
                let (kv0, kv1) = bf16x8_to_f32x4x2(vld1q_u16(k.as_ptr().add(i)));
                a0 = vfmaq_f32(a0, vld1q_f32(q0.as_ptr().add(i)), kv0);
                a1 = vfmaq_f32(a1, vld1q_f32(q0.as_ptr().add(i + 4)), kv1);
                b0 = vfmaq_f32(b0, vld1q_f32(q1.as_ptr().add(i)), kv0);
                b1 = vfmaq_f32(b1, vld1q_f32(q1.as_ptr().add(i + 4)), kv1);
                c0 = vfmaq_f32(c0, vld1q_f32(q2.as_ptr().add(i)), kv0);
                c1 = vfmaq_f32(c1, vld1q_f32(q2.as_ptr().add(i + 4)), kv1);
                d0 = vfmaq_f32(d0, vld1q_f32(q3.as_ptr().add(i)), kv0);
                d1 = vfmaq_f32(d1, vld1q_f32(q3.as_ptr().add(i + 4)), kv1);
                i += 8;
            }
            let mut r = [
                vaddvq_f32(vaddq_f32(a0, a1)),
                vaddvq_f32(vaddq_f32(b0, b1)),
                vaddvq_f32(vaddq_f32(c0, c1)),
                vaddvq_f32(vaddq_f32(d0, d1)),
            ];
            while i < n {
                let kv = crate::storage::format::bf16_bits_to_f32(k[i]);
                r[0] += q0[i] * kv;
                r[1] += q1[i] * kv;
                r[2] += q2[i] * kv;
                r[3] += q3[i] * kv;
                i += 1;
            }
            r
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn axpy4_bf16(
        o0: &mut [f32],
        o1: &mut [f32],
        o2: &mut [f32],
        o3: &mut [f32],
        v: &[u16],
        w0: f32,
        w1: f32,
        w2: f32,
        w3: f32,
    ) {
        let n = v.len();
        debug_assert_eq!(o0.len(), n);
        debug_assert_eq!(o1.len(), n);
        debug_assert_eq!(o2.len(), n);
        debug_assert_eq!(o3.len(), n);
        let mut i = 0usize;
        unsafe {
            let (vw0, vw1, vw2, vw3) = (vdupq_n_f32(w0), vdupq_n_f32(w1), vdupq_n_f32(w2), vdupq_n_f32(w3));
            while i + 8 <= n {
                let (vv0, vv1) = bf16x8_to_f32x4x2(vld1q_u16(v.as_ptr().add(i)));
                vst1q_f32(
                    o0.as_mut_ptr().add(i),
                    vfmaq_f32(vld1q_f32(o0.as_ptr().add(i)), vv0, vw0),
                );
                vst1q_f32(
                    o0.as_mut_ptr().add(i + 4),
                    vfmaq_f32(vld1q_f32(o0.as_ptr().add(i + 4)), vv1, vw0),
                );
                vst1q_f32(
                    o1.as_mut_ptr().add(i),
                    vfmaq_f32(vld1q_f32(o1.as_ptr().add(i)), vv0, vw1),
                );
                vst1q_f32(
                    o1.as_mut_ptr().add(i + 4),
                    vfmaq_f32(vld1q_f32(o1.as_ptr().add(i + 4)), vv1, vw1),
                );
                vst1q_f32(
                    o2.as_mut_ptr().add(i),
                    vfmaq_f32(vld1q_f32(o2.as_ptr().add(i)), vv0, vw2),
                );
                vst1q_f32(
                    o2.as_mut_ptr().add(i + 4),
                    vfmaq_f32(vld1q_f32(o2.as_ptr().add(i + 4)), vv1, vw2),
                );
                vst1q_f32(
                    o3.as_mut_ptr().add(i),
                    vfmaq_f32(vld1q_f32(o3.as_ptr().add(i)), vv0, vw3),
                );
                vst1q_f32(
                    o3.as_mut_ptr().add(i + 4),
                    vfmaq_f32(vld1q_f32(o3.as_ptr().add(i + 4)), vv1, vw3),
                );
                i += 8;
            }
            while i < n {
                let vv = crate::storage::format::bf16_bits_to_f32(v[i]);
                o0[i] += w0 * vv;
                o1[i] += w1 * vv;
                o2[i] += w2 * vv;
                o3[i] += w3 * vv;
                i += 1;
            }
        }
    }

    #[inline(always)]
    unsafe fn s8x16_to_f32x4x4(v: int8x16_t) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
        let lo16 = vmovl_s8(vget_low_s8(v));
        let hi16 = vmovl_high_s8(v);
        (
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))),
            vcvtq_f32_s32(vmovl_high_s16(lo16)),
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))),
            vcvtq_f32_s32(vmovl_high_s16(hi16)),
        )
    }

    #[inline]
    pub fn dot4_int8(q0: &[f32], q1: &[f32], q2: &[f32], q3: &[f32], k: &[i8]) -> [f32; 4] {
        let n = k.len();
        debug_assert_eq!(q0.len(), n);
        debug_assert_eq!(q1.len(), n);
        debug_assert_eq!(q2.len(), n);
        debug_assert_eq!(q3.len(), n);
        let mut i = 0usize;
        unsafe {
            let (mut a0, mut a1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let (mut b0, mut b1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let (mut c0, mut c1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let (mut d0, mut d1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            while i + 16 <= n {
                let (k0, k1, k2, k3) = s8x16_to_f32x4x4(vld1q_s8(k.as_ptr().add(i)));
                a0 = vfmaq_f32(a0, vld1q_f32(q0.as_ptr().add(i)), k0);
                a1 = vfmaq_f32(a1, vld1q_f32(q0.as_ptr().add(i + 4)), k1);
                a0 = vfmaq_f32(a0, vld1q_f32(q0.as_ptr().add(i + 8)), k2);
                a1 = vfmaq_f32(a1, vld1q_f32(q0.as_ptr().add(i + 12)), k3);

                b0 = vfmaq_f32(b0, vld1q_f32(q1.as_ptr().add(i)), k0);
                b1 = vfmaq_f32(b1, vld1q_f32(q1.as_ptr().add(i + 4)), k1);
                b0 = vfmaq_f32(b0, vld1q_f32(q1.as_ptr().add(i + 8)), k2);
                b1 = vfmaq_f32(b1, vld1q_f32(q1.as_ptr().add(i + 12)), k3);

                c0 = vfmaq_f32(c0, vld1q_f32(q2.as_ptr().add(i)), k0);
                c1 = vfmaq_f32(c1, vld1q_f32(q2.as_ptr().add(i + 4)), k1);
                c0 = vfmaq_f32(c0, vld1q_f32(q2.as_ptr().add(i + 8)), k2);
                c1 = vfmaq_f32(c1, vld1q_f32(q2.as_ptr().add(i + 12)), k3);

                d0 = vfmaq_f32(d0, vld1q_f32(q3.as_ptr().add(i)), k0);
                d1 = vfmaq_f32(d1, vld1q_f32(q3.as_ptr().add(i + 4)), k1);
                d0 = vfmaq_f32(d0, vld1q_f32(q3.as_ptr().add(i + 8)), k2);
                d1 = vfmaq_f32(d1, vld1q_f32(q3.as_ptr().add(i + 12)), k3);
                i += 16;
            }
            let mut r = [
                vaddvq_f32(vaddq_f32(a0, a1)),
                vaddvq_f32(vaddq_f32(b0, b1)),
                vaddvq_f32(vaddq_f32(c0, c1)),
                vaddvq_f32(vaddq_f32(d0, d1)),
            ];
            while i < n {
                let kv = k[i] as f32;
                r[0] += q0[i] * kv;
                r[1] += q1[i] * kv;
                r[2] += q2[i] * kv;
                r[3] += q3[i] * kv;
                i += 1;
            }
            r
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn axpy4_int8(
        o0: &mut [f32],
        o1: &mut [f32],
        o2: &mut [f32],
        o3: &mut [f32],
        v: &[i8],
        w0: f32,
        w1: f32,
        w2: f32,
        w3: f32,
    ) {
        let n = v.len();
        debug_assert_eq!(o0.len(), n);
        debug_assert_eq!(o1.len(), n);
        debug_assert_eq!(o2.len(), n);
        debug_assert_eq!(o3.len(), n);
        let mut i = 0usize;
        unsafe {
            let (vw0, vw1, vw2, vw3) = (vdupq_n_f32(w0), vdupq_n_f32(w1), vdupq_n_f32(w2), vdupq_n_f32(w3));
            while i + 16 <= n {
                let (v0, v1, v2, v3) = s8x16_to_f32x4x4(vld1q_s8(v.as_ptr().add(i)));
                for (off, vv) in [(i, v0), (i + 4, v1), (i + 8, v2), (i + 12, v3)] {
                    vst1q_f32(
                        o0.as_mut_ptr().add(off),
                        vfmaq_f32(vld1q_f32(o0.as_ptr().add(off)), vv, vw0),
                    );
                    vst1q_f32(
                        o1.as_mut_ptr().add(off),
                        vfmaq_f32(vld1q_f32(o1.as_ptr().add(off)), vv, vw1),
                    );
                    vst1q_f32(
                        o2.as_mut_ptr().add(off),
                        vfmaq_f32(vld1q_f32(o2.as_ptr().add(off)), vv, vw2),
                    );
                    vst1q_f32(
                        o3.as_mut_ptr().add(off),
                        vfmaq_f32(vld1q_f32(o3.as_ptr().add(off)), vv, vw3),
                    );
                }
                i += 16;
            }
            while i < n {
                let vv = v[i] as f32;
                o0[i] += w0 * vv;
                o1[i] += w1 * vv;
                o2[i] += w2 * vv;
                o3[i] += w3 * vv;
                i += 1;
            }
        }
    }

    #[inline(always)]
    unsafe fn unpack_i4x8_to_s8x16(packed: uint8x8_t) -> int8x16_t {
        let lo = vand_u8(packed, vdup_n_u8(0x0f));
        let hi = vshr_n_u8::<4>(packed);
        let interleaved = vcombine_u8(vzip1_u8(lo, hi), vzip2_u8(lo, hi));
        vsubq_s8(vreinterpretq_s8_u8(interleaved), vdupq_n_s8(7))
    }

    #[inline]
    pub fn dot4_int4(q0: &[f32], q1: &[f32], q2: &[f32], q3: &[f32], k_packed: &[u8]) -> [f32; 4] {
        let n = k_packed.len() * 2;
        debug_assert_eq!(q0.len(), n);
        debug_assert_eq!(q1.len(), n);
        debug_assert_eq!(q2.len(), n);
        debug_assert_eq!(q3.len(), n);
        let mut bi = 0usize;
        unsafe {
            let (mut a0, mut a1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let (mut b0, mut b1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let (mut c0, mut c1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let (mut d0, mut d1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            while bi + 8 <= k_packed.len() {
                let i = bi * 2;
                let s8 = unpack_i4x8_to_s8x16(vld1_u8(k_packed.as_ptr().add(bi)));
                let (k0, k1, k2, k3) = s8x16_to_f32x4x4(s8);
                a0 = vfmaq_f32(a0, vld1q_f32(q0.as_ptr().add(i)), k0);
                a1 = vfmaq_f32(a1, vld1q_f32(q0.as_ptr().add(i + 4)), k1);
                a0 = vfmaq_f32(a0, vld1q_f32(q0.as_ptr().add(i + 8)), k2);
                a1 = vfmaq_f32(a1, vld1q_f32(q0.as_ptr().add(i + 12)), k3);

                b0 = vfmaq_f32(b0, vld1q_f32(q1.as_ptr().add(i)), k0);
                b1 = vfmaq_f32(b1, vld1q_f32(q1.as_ptr().add(i + 4)), k1);
                b0 = vfmaq_f32(b0, vld1q_f32(q1.as_ptr().add(i + 8)), k2);
                b1 = vfmaq_f32(b1, vld1q_f32(q1.as_ptr().add(i + 12)), k3);

                c0 = vfmaq_f32(c0, vld1q_f32(q2.as_ptr().add(i)), k0);
                c1 = vfmaq_f32(c1, vld1q_f32(q2.as_ptr().add(i + 4)), k1);
                c0 = vfmaq_f32(c0, vld1q_f32(q2.as_ptr().add(i + 8)), k2);
                c1 = vfmaq_f32(c1, vld1q_f32(q2.as_ptr().add(i + 12)), k3);

                d0 = vfmaq_f32(d0, vld1q_f32(q3.as_ptr().add(i)), k0);
                d1 = vfmaq_f32(d1, vld1q_f32(q3.as_ptr().add(i + 4)), k1);
                d0 = vfmaq_f32(d0, vld1q_f32(q3.as_ptr().add(i + 8)), k2);
                d1 = vfmaq_f32(d1, vld1q_f32(q3.as_ptr().add(i + 12)), k3);
                bi += 8;
            }
            let mut r = [
                vaddvq_f32(vaddq_f32(a0, a1)),
                vaddvq_f32(vaddq_f32(b0, b1)),
                vaddvq_f32(vaddq_f32(c0, c1)),
                vaddvq_f32(vaddq_f32(d0, d1)),
            ];
            while bi < k_packed.len() {
                let byte = k_packed[bi];
                let i = bi * 2;
                let kv0 = ((byte & 0x0f) as i8 - 7) as f32;
                let kv1 = ((byte >> 4) as i8 - 7) as f32;
                r[0] += q0[i] * kv0 + q0[i + 1] * kv1;
                r[1] += q1[i] * kv0 + q1[i + 1] * kv1;
                r[2] += q2[i] * kv0 + q2[i + 1] * kv1;
                r[3] += q3[i] * kv0 + q3[i + 1] * kv1;
                bi += 1;
            }
            r
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn axpy4_int4(
        o0: &mut [f32],
        o1: &mut [f32],
        o2: &mut [f32],
        o3: &mut [f32],
        v_packed: &[u8],
        w0: f32,
        w1: f32,
        w2: f32,
        w3: f32,
    ) {
        let n = v_packed.len() * 2;
        debug_assert_eq!(o0.len(), n);
        debug_assert_eq!(o1.len(), n);
        debug_assert_eq!(o2.len(), n);
        debug_assert_eq!(o3.len(), n);
        let mut bi = 0usize;
        unsafe {
            let (vw0, vw1, vw2, vw3) = (vdupq_n_f32(w0), vdupq_n_f32(w1), vdupq_n_f32(w2), vdupq_n_f32(w3));
            while bi + 8 <= v_packed.len() {
                let i = bi * 2;
                let s8 = unpack_i4x8_to_s8x16(vld1_u8(v_packed.as_ptr().add(bi)));
                let (v0, v1, v2, v3) = s8x16_to_f32x4x4(s8);
                for (off, vv) in [(i, v0), (i + 4, v1), (i + 8, v2), (i + 12, v3)] {
                    vst1q_f32(
                        o0.as_mut_ptr().add(off),
                        vfmaq_f32(vld1q_f32(o0.as_ptr().add(off)), vv, vw0),
                    );
                    vst1q_f32(
                        o1.as_mut_ptr().add(off),
                        vfmaq_f32(vld1q_f32(o1.as_ptr().add(off)), vv, vw1),
                    );
                    vst1q_f32(
                        o2.as_mut_ptr().add(off),
                        vfmaq_f32(vld1q_f32(o2.as_ptr().add(off)), vv, vw2),
                    );
                    vst1q_f32(
                        o3.as_mut_ptr().add(off),
                        vfmaq_f32(vld1q_f32(o3.as_ptr().add(off)), vv, vw3),
                    );
                }
                bi += 8;
            }
            while bi < v_packed.len() {
                let byte = v_packed[bi];
                let i = bi * 2;
                let vv0 = ((byte & 0x0f) as i8 - 7) as f32;
                let vv1 = ((byte >> 4) as i8 - 7) as f32;
                o0[i] += w0 * vv0;
                o0[i + 1] += w0 * vv1;
                o1[i] += w1 * vv0;
                o1[i + 1] += w1 * vv1;
                o2[i] += w2 * vv0;
                o2[i + 1] += w2 * vv1;
                o3[i] += w3 * vv0;
                o3[i + 1] += w3 * vv1;
                bi += 1;
            }
        }
    }
}

// ---- x86_64 AVX2+FMA (runtime dispatched) + generic fallback --------------------------

#[cfg(target_arch = "x86_64")]
mod imp {
    use core::arch::x86_64::*;

    #[inline(always)]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum256(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps::<1>(v);
        let s = _mm_add_ps(lo, hi);
        let sh = _mm_movehdup_ps(s);
        let s2 = _mm_add_ps(s, sh);
        let sh2 = _mm_movehl_ps(s2, s2);
        _mm_cvtss_f32(_mm_add_ss(s2, sh2))
    }

    #[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
    unsafe fn decode_f16_f16c(src: &[u16], dst: &mut [f32]) {
        assert_eq!(src.len(), dst.len());
        let n = src.len();
        let mut i = 0usize;
        unsafe {
            while i + 8 <= n {
                let h = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
                let f = _mm256_cvtph_ps(h);
                _mm256_storeu_ps(dst.as_mut_ptr().add(i), f);
                i += 8;
            }
        }
        while i < n {
            dst[i] = crate::storage::format::f16_bits_to_f32(src[i]);
            i += 1;
        }
    }

    #[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
    unsafe fn encode_f16_f16c(src: &[f32], dst: &mut [u16]) {
        assert_eq!(src.len(), dst.len());
        let n = src.len();
        let mut i = 0usize;
        unsafe {
            while i + 8 <= n {
                let f = _mm256_loadu_ps(src.as_ptr().add(i));
                let h = _mm256_cvtps_ph::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(f);
                _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, h);
                i += 8;
            }
        }
        while i < n {
            dst[i] = crate::storage::format::f32_to_f16_bits(src[i]);
            i += 1;
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn dot4_f32_avx2(q0: &[f32], q1: &[f32], q2: &[f32], q3: &[f32], k: &[f32]) -> [f32; 4] {
        let n = k.len();
        let mut i = 0usize;
        unsafe {
            let (mut a, mut b, mut c, mut d) = (
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
            );
            while i + 8 <= n {
                let kv = _mm256_loadu_ps(k.as_ptr().add(i));
                a = _mm256_fmadd_ps(_mm256_loadu_ps(q0.as_ptr().add(i)), kv, a);
                b = _mm256_fmadd_ps(_mm256_loadu_ps(q1.as_ptr().add(i)), kv, b);
                c = _mm256_fmadd_ps(_mm256_loadu_ps(q2.as_ptr().add(i)), kv, c);
                d = _mm256_fmadd_ps(_mm256_loadu_ps(q3.as_ptr().add(i)), kv, d);
                i += 8;
            }
            let mut r = [hsum256(a), hsum256(b), hsum256(c), hsum256(d)];
            while i < n {
                let kv = k[i];
                r[0] += q0[i] * kv;
                r[1] += q1[i] * kv;
                r[2] += q2[i] * kv;
                r[3] += q3[i] * kv;
                i += 1;
            }
            r
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn axpy4_f32_avx2(
        o0: &mut [f32],
        o1: &mut [f32],
        o2: &mut [f32],
        o3: &mut [f32],
        v: &[f32],
        w0: f32,
        w1: f32,
        w2: f32,
        w3: f32,
    ) {
        let n = v.len();
        let mut i = 0usize;
        unsafe {
            let (vw0, vw1, vw2, vw3) = (
                _mm256_set1_ps(w0),
                _mm256_set1_ps(w1),
                _mm256_set1_ps(w2),
                _mm256_set1_ps(w3),
            );
            while i + 8 <= n {
                let vv = _mm256_loadu_ps(v.as_ptr().add(i));
                _mm256_storeu_ps(
                    o0.as_mut_ptr().add(i),
                    _mm256_fmadd_ps(vv, vw0, _mm256_loadu_ps(o0.as_ptr().add(i))),
                );
                _mm256_storeu_ps(
                    o1.as_mut_ptr().add(i),
                    _mm256_fmadd_ps(vv, vw1, _mm256_loadu_ps(o1.as_ptr().add(i))),
                );
                _mm256_storeu_ps(
                    o2.as_mut_ptr().add(i),
                    _mm256_fmadd_ps(vv, vw2, _mm256_loadu_ps(o2.as_ptr().add(i))),
                );
                _mm256_storeu_ps(
                    o3.as_mut_ptr().add(i),
                    _mm256_fmadd_ps(vv, vw3, _mm256_loadu_ps(o3.as_ptr().add(i))),
                );
                i += 8;
            }
            while i < n {
                let vv = v[i];
                o0[i] += w0 * vv;
                o1[i] += w1 * vv;
                o2[i] += w2 * vv;
                o3[i] += w3 * vv;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
    unsafe fn dot4_f16_f16c(q0: &[f32], q1: &[f32], q2: &[f32], q3: &[f32], k: &[u16]) -> [f32; 4] {
        let n = k.len();
        let mut i = 0usize;
        unsafe {
            let (mut a, mut b, mut c, mut d) = (
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
            );
            while i + 8 <= n {
                let kv = _mm256_cvtph_ps(_mm_loadu_si128(k.as_ptr().add(i) as *const __m128i));
                a = _mm256_fmadd_ps(_mm256_loadu_ps(q0.as_ptr().add(i)), kv, a);
                b = _mm256_fmadd_ps(_mm256_loadu_ps(q1.as_ptr().add(i)), kv, b);
                c = _mm256_fmadd_ps(_mm256_loadu_ps(q2.as_ptr().add(i)), kv, c);
                d = _mm256_fmadd_ps(_mm256_loadu_ps(q3.as_ptr().add(i)), kv, d);
                i += 8;
            }
            let mut r = [hsum256(a), hsum256(b), hsum256(c), hsum256(d)];
            while i < n {
                let kv = crate::storage::format::f16_bits_to_f32(k[i]);
                r[0] += q0[i] * kv;
                r[1] += q1[i] * kv;
                r[2] += q2[i] * kv;
                r[3] += q3[i] * kv;
                i += 1;
            }
            r
        }
    }

    #[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn axpy4_f16_f16c(
        o0: &mut [f32],
        o1: &mut [f32],
        o2: &mut [f32],
        o3: &mut [f32],
        v: &[u16],
        w0: f32,
        w1: f32,
        w2: f32,
        w3: f32,
    ) {
        let n = v.len();
        let mut i = 0usize;
        unsafe {
            let (vw0, vw1, vw2, vw3) = (
                _mm256_set1_ps(w0),
                _mm256_set1_ps(w1),
                _mm256_set1_ps(w2),
                _mm256_set1_ps(w3),
            );
            while i + 8 <= n {
                let vv = _mm256_cvtph_ps(_mm_loadu_si128(v.as_ptr().add(i) as *const __m128i));
                _mm256_storeu_ps(
                    o0.as_mut_ptr().add(i),
                    _mm256_fmadd_ps(vv, vw0, _mm256_loadu_ps(o0.as_ptr().add(i))),
                );
                _mm256_storeu_ps(
                    o1.as_mut_ptr().add(i),
                    _mm256_fmadd_ps(vv, vw1, _mm256_loadu_ps(o1.as_ptr().add(i))),
                );
                _mm256_storeu_ps(
                    o2.as_mut_ptr().add(i),
                    _mm256_fmadd_ps(vv, vw2, _mm256_loadu_ps(o2.as_ptr().add(i))),
                );
                _mm256_storeu_ps(
                    o3.as_mut_ptr().add(i),
                    _mm256_fmadd_ps(vv, vw3, _mm256_loadu_ps(o3.as_ptr().add(i))),
                );
                i += 8;
            }
            while i < n {
                let vv = crate::storage::format::f16_bits_to_f32(v[i]);
                o0[i] += w0 * vv;
                o1[i] += w1 * vv;
                o2[i] += w2 * vv;
                o3[i] += w3 * vv;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn dot4_bf16_avx2(q0: &[f32], q1: &[f32], q2: &[f32], q3: &[f32], k: &[u16]) -> [f32; 4] {
        let n = k.len();
        let mut i = 0usize;
        unsafe {
            let (mut a, mut b, mut c, mut d) = (
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
            );
            while i + 8 <= n {
                let u16v = _mm_loadu_si128(k.as_ptr().add(i) as *const __m128i);
                let kv = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(u16v)));
                a = _mm256_fmadd_ps(_mm256_loadu_ps(q0.as_ptr().add(i)), kv, a);
                b = _mm256_fmadd_ps(_mm256_loadu_ps(q1.as_ptr().add(i)), kv, b);
                c = _mm256_fmadd_ps(_mm256_loadu_ps(q2.as_ptr().add(i)), kv, c);
                d = _mm256_fmadd_ps(_mm256_loadu_ps(q3.as_ptr().add(i)), kv, d);
                i += 8;
            }
            let mut r = [hsum256(a), hsum256(b), hsum256(c), hsum256(d)];
            while i < n {
                let kv = crate::storage::format::bf16_bits_to_f32(k[i]);
                r[0] += q0[i] * kv;
                r[1] += q1[i] * kv;
                r[2] += q2[i] * kv;
                r[3] += q3[i] * kv;
                i += 1;
            }
            r
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn axpy4_bf16_avx2(
        o0: &mut [f32],
        o1: &mut [f32],
        o2: &mut [f32],
        o3: &mut [f32],
        v: &[u16],
        w0: f32,
        w1: f32,
        w2: f32,
        w3: f32,
    ) {
        let n = v.len();
        let mut i = 0usize;
        unsafe {
            let (vw0, vw1, vw2, vw3) = (
                _mm256_set1_ps(w0),
                _mm256_set1_ps(w1),
                _mm256_set1_ps(w2),
                _mm256_set1_ps(w3),
            );
            while i + 8 <= n {
                let u16v = _mm_loadu_si128(v.as_ptr().add(i) as *const __m128i);
                let vv = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(u16v)));
                _mm256_storeu_ps(
                    o0.as_mut_ptr().add(i),
                    _mm256_fmadd_ps(vv, vw0, _mm256_loadu_ps(o0.as_ptr().add(i))),
                );
                _mm256_storeu_ps(
                    o1.as_mut_ptr().add(i),
                    _mm256_fmadd_ps(vv, vw1, _mm256_loadu_ps(o1.as_ptr().add(i))),
                );
                _mm256_storeu_ps(
                    o2.as_mut_ptr().add(i),
                    _mm256_fmadd_ps(vv, vw2, _mm256_loadu_ps(o2.as_ptr().add(i))),
                );
                _mm256_storeu_ps(
                    o3.as_mut_ptr().add(i),
                    _mm256_fmadd_ps(vv, vw3, _mm256_loadu_ps(o3.as_ptr().add(i))),
                );
                i += 8;
            }
            while i < n {
                let vv = crate::storage::format::bf16_bits_to_f32(v[i]);
                o0[i] += w0 * vv;
                o1[i] += w1 * vv;
                o2[i] += w2 * vv;
                o3[i] += w3 * vv;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn dot4_int8_avx2(q0: &[f32], q1: &[f32], q2: &[f32], q3: &[f32], k: &[i8]) -> [f32; 4] {
        let n = k.len();
        let mut i = 0usize;
        unsafe {
            let (mut a, mut b, mut c, mut d) = (
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
            );
            while i + 8 <= n {
                let raw = _mm_loadl_epi64(k.as_ptr().add(i) as *const __m128i);
                let kv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(raw));
                a = _mm256_fmadd_ps(_mm256_loadu_ps(q0.as_ptr().add(i)), kv, a);
                b = _mm256_fmadd_ps(_mm256_loadu_ps(q1.as_ptr().add(i)), kv, b);
                c = _mm256_fmadd_ps(_mm256_loadu_ps(q2.as_ptr().add(i)), kv, c);
                d = _mm256_fmadd_ps(_mm256_loadu_ps(q3.as_ptr().add(i)), kv, d);
                i += 8;
            }
            let mut r = [hsum256(a), hsum256(b), hsum256(c), hsum256(d)];
            while i < n {
                let kv = k[i] as f32;
                r[0] += q0[i] * kv;
                r[1] += q1[i] * kv;
                r[2] += q2[i] * kv;
                r[3] += q3[i] * kv;
                i += 1;
            }
            r
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn axpy4_int8_avx2(
        o0: &mut [f32],
        o1: &mut [f32],
        o2: &mut [f32],
        o3: &mut [f32],
        v: &[i8],
        w0: f32,
        w1: f32,
        w2: f32,
        w3: f32,
    ) {
        let n = v.len();
        let mut i = 0usize;
        unsafe {
            let (vw0, vw1, vw2, vw3) = (
                _mm256_set1_ps(w0),
                _mm256_set1_ps(w1),
                _mm256_set1_ps(w2),
                _mm256_set1_ps(w3),
            );
            while i + 8 <= n {
                let raw = _mm_loadl_epi64(v.as_ptr().add(i) as *const __m128i);
                let vv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(raw));
                _mm256_storeu_ps(
                    o0.as_mut_ptr().add(i),
                    _mm256_fmadd_ps(vv, vw0, _mm256_loadu_ps(o0.as_ptr().add(i))),
                );
                _mm256_storeu_ps(
                    o1.as_mut_ptr().add(i),
                    _mm256_fmadd_ps(vv, vw1, _mm256_loadu_ps(o1.as_ptr().add(i))),
                );
                _mm256_storeu_ps(
                    o2.as_mut_ptr().add(i),
                    _mm256_fmadd_ps(vv, vw2, _mm256_loadu_ps(o2.as_ptr().add(i))),
                );
                _mm256_storeu_ps(
                    o3.as_mut_ptr().add(i),
                    _mm256_fmadd_ps(vv, vw3, _mm256_loadu_ps(o3.as_ptr().add(i))),
                );
                i += 8;
            }
            while i < n {
                let vv = v[i] as f32;
                o0[i] += w0 * vv;
                o1[i] += w1 * vv;
                o2[i] += w2 * vv;
                o3[i] += w3 * vv;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn dot4_int4_avx2(q0: &[f32], q1: &[f32], q2: &[f32], q3: &[f32], k_packed: &[u8]) -> [f32; 4] {
        let mut bi = 0usize;
        unsafe {
            let (mut a, mut b, mut c, mut d) = (
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
            );
            let mask0f = _mm_set1_epi8(0x0f);
            let bias7 = _mm_set1_epi8(7);
            while bi + 8 <= k_packed.len() {
                let bytes = _mm_loadl_epi64(k_packed.as_ptr().add(bi) as *const __m128i);
                let lo = _mm_and_si128(bytes, mask0f);
                let hi = _mm_and_si128(_mm_srli_epi16::<4>(bytes), mask0f);
                let nibbles = _mm_unpacklo_epi8(lo, hi);
                let signed = _mm_sub_epi8(nibbles, bias7);
                let kv0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(signed));
                let kv1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(signed)));
                let i = bi * 2;
                a = _mm256_fmadd_ps(_mm256_loadu_ps(q0.as_ptr().add(i)), kv0, a);
                b = _mm256_fmadd_ps(_mm256_loadu_ps(q1.as_ptr().add(i)), kv0, b);
                c = _mm256_fmadd_ps(_mm256_loadu_ps(q2.as_ptr().add(i)), kv0, c);
                d = _mm256_fmadd_ps(_mm256_loadu_ps(q3.as_ptr().add(i)), kv0, d);
                a = _mm256_fmadd_ps(_mm256_loadu_ps(q0.as_ptr().add(i + 8)), kv1, a);
                b = _mm256_fmadd_ps(_mm256_loadu_ps(q1.as_ptr().add(i + 8)), kv1, b);
                c = _mm256_fmadd_ps(_mm256_loadu_ps(q2.as_ptr().add(i + 8)), kv1, c);
                d = _mm256_fmadd_ps(_mm256_loadu_ps(q3.as_ptr().add(i + 8)), kv1, d);
                bi += 8;
            }
            let mut r = [hsum256(a), hsum256(b), hsum256(c), hsum256(d)];
            while bi < k_packed.len() {
                let byte = k_packed[bi];
                let i = bi * 2;
                let kv0 = ((byte & 0x0f) as i8 - 7) as f32;
                let kv1 = ((byte >> 4) as i8 - 7) as f32;
                r[0] += q0[i] * kv0 + q0[i + 1] * kv1;
                r[1] += q1[i] * kv0 + q1[i + 1] * kv1;
                r[2] += q2[i] * kv0 + q2[i + 1] * kv1;
                r[3] += q3[i] * kv0 + q3[i + 1] * kv1;
                bi += 1;
            }
            r
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn axpy4_int4_avx2(
        o0: &mut [f32],
        o1: &mut [f32],
        o2: &mut [f32],
        o3: &mut [f32],
        v_packed: &[u8],
        w0: f32,
        w1: f32,
        w2: f32,
        w3: f32,
    ) {
        let mut bi = 0usize;
        unsafe {
            let (vw0, vw1, vw2, vw3) = (
                _mm256_set1_ps(w0),
                _mm256_set1_ps(w1),
                _mm256_set1_ps(w2),
                _mm256_set1_ps(w3),
            );
            let mask0f = _mm_set1_epi8(0x0f);
            let bias7 = _mm_set1_epi8(7);
            while bi + 8 <= v_packed.len() {
                let bytes = _mm_loadl_epi64(v_packed.as_ptr().add(bi) as *const __m128i);
                let lo = _mm_and_si128(bytes, mask0f);
                let hi = _mm_and_si128(_mm_srli_epi16::<4>(bytes), mask0f);
                let nibbles = _mm_unpacklo_epi8(lo, hi);
                let signed = _mm_sub_epi8(nibbles, bias7);
                let vv0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(signed));
                let vv1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(signed)));
                let i = bi * 2;
                _mm256_storeu_ps(
                    o0.as_mut_ptr().add(i),
                    _mm256_fmadd_ps(vv0, vw0, _mm256_loadu_ps(o0.as_ptr().add(i))),
                );
                _mm256_storeu_ps(
                    o1.as_mut_ptr().add(i),
                    _mm256_fmadd_ps(vv0, vw1, _mm256_loadu_ps(o1.as_ptr().add(i))),
                );
                _mm256_storeu_ps(
                    o2.as_mut_ptr().add(i),
                    _mm256_fmadd_ps(vv0, vw2, _mm256_loadu_ps(o2.as_ptr().add(i))),
                );
                _mm256_storeu_ps(
                    o3.as_mut_ptr().add(i),
                    _mm256_fmadd_ps(vv0, vw3, _mm256_loadu_ps(o3.as_ptr().add(i))),
                );
                _mm256_storeu_ps(
                    o0.as_mut_ptr().add(i + 8),
                    _mm256_fmadd_ps(vv1, vw0, _mm256_loadu_ps(o0.as_ptr().add(i + 8))),
                );
                _mm256_storeu_ps(
                    o1.as_mut_ptr().add(i + 8),
                    _mm256_fmadd_ps(vv1, vw1, _mm256_loadu_ps(o1.as_ptr().add(i + 8))),
                );
                _mm256_storeu_ps(
                    o2.as_mut_ptr().add(i + 8),
                    _mm256_fmadd_ps(vv1, vw2, _mm256_loadu_ps(o2.as_ptr().add(i + 8))),
                );
                _mm256_storeu_ps(
                    o3.as_mut_ptr().add(i + 8),
                    _mm256_fmadd_ps(vv1, vw3, _mm256_loadu_ps(o3.as_ptr().add(i + 8))),
                );
                bi += 8;
            }
            while bi < v_packed.len() {
                let byte = v_packed[bi];
                let i = bi * 2;
                let vv0 = ((byte & 0x0f) as i8 - 7) as f32;
                let vv1 = ((byte >> 4) as i8 - 7) as f32;
                o0[i] += w0 * vv0;
                o0[i + 1] += w0 * vv1;
                o1[i] += w1 * vv0;
                o1[i + 1] += w1 * vv1;
                o2[i] += w2 * vv0;
                o2[i + 1] += w2 * vv1;
                o3[i] += w3 * vv0;
                o3[i + 1] += w3 * vv1;
                bi += 1;
            }
        }
    }

    pub fn decode_f16(src: &[u16], dst: &mut [f32]) {
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            unsafe { decode_f16_f16c(src, dst) };
            return;
        }
        super::fallback::decode_f16(src, dst);
    }
    pub fn encode_f16(src: &[f32], dst: &mut [u16]) {
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            unsafe { encode_f16_f16c(src, dst) };
            return;
        }
        super::fallback::encode_f16(src, dst);
    }
    pub fn dot4_f32(q0: &[f32], q1: &[f32], q2: &[f32], q3: &[f32], k: &[f32]) -> [f32; 4] {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { dot4_f32_avx2(q0, q1, q2, q3, k) };
        }
        super::fallback::dot4_f32(q0, q1, q2, q3, k)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn axpy4_f32(
        o0: &mut [f32],
        o1: &mut [f32],
        o2: &mut [f32],
        o3: &mut [f32],
        v: &[f32],
        w0: f32,
        w1: f32,
        w2: f32,
        w3: f32,
    ) {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe { axpy4_f32_avx2(o0, o1, o2, o3, v, w0, w1, w2, w3) };
            return;
        }
        super::fallback::axpy4_f32(o0, o1, o2, o3, v, w0, w1, w2, w3);
    }
    pub fn dot4_f16(q0: &[f32], q1: &[f32], q2: &[f32], q3: &[f32], k: &[u16]) -> [f32; 4] {
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            return unsafe { dot4_f16_f16c(q0, q1, q2, q3, k) };
        }
        super::fallback::dot4_f16(q0, q1, q2, q3, k)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn axpy4_f16(
        o0: &mut [f32],
        o1: &mut [f32],
        o2: &mut [f32],
        o3: &mut [f32],
        v: &[u16],
        w0: f32,
        w1: f32,
        w2: f32,
        w3: f32,
    ) {
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            unsafe { axpy4_f16_f16c(o0, o1, o2, o3, v, w0, w1, w2, w3) };
            return;
        }
        super::fallback::axpy4_f16(o0, o1, o2, o3, v, w0, w1, w2, w3);
    }
    pub fn dot4_bf16(q0: &[f32], q1: &[f32], q2: &[f32], q3: &[f32], k: &[u16]) -> [f32; 4] {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { dot4_bf16_avx2(q0, q1, q2, q3, k) };
        }
        super::fallback::dot4_bf16(q0, q1, q2, q3, k)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn axpy4_bf16(
        o0: &mut [f32],
        o1: &mut [f32],
        o2: &mut [f32],
        o3: &mut [f32],
        v: &[u16],
        w0: f32,
        w1: f32,
        w2: f32,
        w3: f32,
    ) {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe { axpy4_bf16_avx2(o0, o1, o2, o3, v, w0, w1, w2, w3) };
            return;
        }
        super::fallback::axpy4_bf16(o0, o1, o2, o3, v, w0, w1, w2, w3);
    }
    pub fn dot4_int8(q0: &[f32], q1: &[f32], q2: &[f32], q3: &[f32], k: &[i8]) -> [f32; 4] {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { dot4_int8_avx2(q0, q1, q2, q3, k) };
        }
        super::fallback::dot4_int8(q0, q1, q2, q3, k)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn axpy4_int8(
        o0: &mut [f32],
        o1: &mut [f32],
        o2: &mut [f32],
        o3: &mut [f32],
        v: &[i8],
        w0: f32,
        w1: f32,
        w2: f32,
        w3: f32,
    ) {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe { axpy4_int8_avx2(o0, o1, o2, o3, v, w0, w1, w2, w3) };
            return;
        }
        super::fallback::axpy4_int8(o0, o1, o2, o3, v, w0, w1, w2, w3);
    }
    pub fn dot4_int4(q0: &[f32], q1: &[f32], q2: &[f32], q3: &[f32], k_packed: &[u8]) -> [f32; 4] {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { dot4_int4_avx2(q0, q1, q2, q3, k_packed) };
        }
        super::fallback::dot4_int4(q0, q1, q2, q3, k_packed)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn axpy4_int4(
        o0: &mut [f32],
        o1: &mut [f32],
        o2: &mut [f32],
        o3: &mut [f32],
        v_packed: &[u8],
        w0: f32,
        w1: f32,
        w2: f32,
        w3: f32,
    ) {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe { axpy4_int4_avx2(o0, o1, o2, o3, v_packed, w0, w1, w2, w3) };
            return;
        }
        super::fallback::axpy4_int4(o0, o1, o2, o3, v_packed, w0, w1, w2, w3);
    }
}

#[cfg(not(target_arch = "aarch64"))]
mod fallback {
    use crate::storage::format;

    pub fn decode_f16(src: &[u16], dst: &mut [f32]) {
        let lut = format::f16_lut();
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = lut[s as usize];
        }
    }
    pub fn encode_f16(src: &[f32], dst: &mut [u16]) {
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = format::f32_to_f16_bits(s);
        }
    }
    pub fn dot4_f32(q0: &[f32], q1: &[f32], q2: &[f32], q3: &[f32], k: &[f32]) -> [f32; 4] {
        let mut r = [0.0f32; 4];
        for i in 0..k.len() {
            let kv = k[i];
            r[0] += q0[i] * kv;
            r[1] += q1[i] * kv;
            r[2] += q2[i] * kv;
            r[3] += q3[i] * kv;
        }
        r
    }
    #[allow(clippy::too_many_arguments)]
    pub fn axpy4_f32(
        o0: &mut [f32],
        o1: &mut [f32],
        o2: &mut [f32],
        o3: &mut [f32],
        v: &[f32],
        w0: f32,
        w1: f32,
        w2: f32,
        w3: f32,
    ) {
        for i in 0..v.len() {
            let vv = v[i];
            o0[i] += w0 * vv;
            o1[i] += w1 * vv;
            o2[i] += w2 * vv;
            o3[i] += w3 * vv;
        }
    }
    pub fn dot4_f16(q0: &[f32], q1: &[f32], q2: &[f32], q3: &[f32], k: &[u16]) -> [f32; 4] {
        let lut = format::f16_lut();
        let mut r = [0.0f32; 4];
        for i in 0..k.len() {
            let kv = lut[k[i] as usize];
            r[0] += q0[i] * kv;
            r[1] += q1[i] * kv;
            r[2] += q2[i] * kv;
            r[3] += q3[i] * kv;
        }
        r
    }
    #[allow(clippy::too_many_arguments)]
    pub fn axpy4_f16(
        o0: &mut [f32],
        o1: &mut [f32],
        o2: &mut [f32],
        o3: &mut [f32],
        v: &[u16],
        w0: f32,
        w1: f32,
        w2: f32,
        w3: f32,
    ) {
        let lut = format::f16_lut();
        for i in 0..v.len() {
            let vv = lut[v[i] as usize];
            o0[i] += w0 * vv;
            o1[i] += w1 * vv;
            o2[i] += w2 * vv;
            o3[i] += w3 * vv;
        }
    }
    pub fn dot4_bf16(q0: &[f32], q1: &[f32], q2: &[f32], q3: &[f32], k: &[u16]) -> [f32; 4] {
        let mut r = [0.0f32; 4];
        for i in 0..k.len() {
            let kv = format::bf16_bits_to_f32(k[i]);
            r[0] += q0[i] * kv;
            r[1] += q1[i] * kv;
            r[2] += q2[i] * kv;
            r[3] += q3[i] * kv;
        }
        r
    }
    #[allow(clippy::too_many_arguments)]
    pub fn axpy4_bf16(
        o0: &mut [f32],
        o1: &mut [f32],
        o2: &mut [f32],
        o3: &mut [f32],
        v: &[u16],
        w0: f32,
        w1: f32,
        w2: f32,
        w3: f32,
    ) {
        for i in 0..v.len() {
            let vv = format::bf16_bits_to_f32(v[i]);
            o0[i] += w0 * vv;
            o1[i] += w1 * vv;
            o2[i] += w2 * vv;
            o3[i] += w3 * vv;
        }
    }
    pub fn dot4_int8(q0: &[f32], q1: &[f32], q2: &[f32], q3: &[f32], k: &[i8]) -> [f32; 4] {
        let mut r = [0.0f32; 4];
        for i in 0..k.len() {
            let kv = k[i] as f32;
            r[0] += q0[i] * kv;
            r[1] += q1[i] * kv;
            r[2] += q2[i] * kv;
            r[3] += q3[i] * kv;
        }
        r
    }
    #[allow(clippy::too_many_arguments)]
    pub fn axpy4_int8(
        o0: &mut [f32],
        o1: &mut [f32],
        o2: &mut [f32],
        o3: &mut [f32],
        v: &[i8],
        w0: f32,
        w1: f32,
        w2: f32,
        w3: f32,
    ) {
        for i in 0..v.len() {
            let vv = v[i] as f32;
            o0[i] += w0 * vv;
            o1[i] += w1 * vv;
            o2[i] += w2 * vv;
            o3[i] += w3 * vv;
        }
    }
    pub fn dot4_int4(q0: &[f32], q1: &[f32], q2: &[f32], q3: &[f32], k_packed: &[u8]) -> [f32; 4] {
        let mut r = [0.0f32; 4];
        for (bi, &byte) in k_packed.iter().enumerate() {
            let i = bi * 2;
            let kv0 = ((byte & 0x0f) as i8 - 7) as f32;
            let kv1 = ((byte >> 4) as i8 - 7) as f32;
            r[0] += q0[i] * kv0 + q0[i + 1] * kv1;
            r[1] += q1[i] * kv0 + q1[i + 1] * kv1;
            r[2] += q2[i] * kv0 + q2[i + 1] * kv1;
            r[3] += q3[i] * kv0 + q3[i + 1] * kv1;
        }
        r
    }
    #[allow(clippy::too_many_arguments)]
    pub fn axpy4_int4(
        o0: &mut [f32],
        o1: &mut [f32],
        o2: &mut [f32],
        o3: &mut [f32],
        v_packed: &[u8],
        w0: f32,
        w1: f32,
        w2: f32,
        w3: f32,
    ) {
        for (bi, &byte) in v_packed.iter().enumerate() {
            let i = bi * 2;
            let vv0 = ((byte & 0x0f) as i8 - 7) as f32;
            let vv1 = ((byte >> 4) as i8 - 7) as f32;
            o0[i] += w0 * vv0;
            o0[i + 1] += w0 * vv1;
            o1[i] += w1 * vv0;
            o1[i + 1] += w1 * vv1;
            o2[i] += w2 * vv0;
            o2[i + 1] += w2 * vv1;
            o3[i] += w3 * vv0;
            o3[i + 1] += w3 * vv1;
        }
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
use fallback as imp;

pub(crate) use imp::{
    axpy4_bf16, axpy4_f16, axpy4_f32, axpy4_int4, axpy4_int8, decode_f16, dot4_bf16, dot4_f16, dot4_f32,
    dot4_int4, dot4_int8, encode_f16,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::format;

    fn pseudo(seed: u64, n: usize) -> Vec<f32> {
        let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((x >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn f16_simd_matches_scalar_all_65536() {
        let bits: Vec<u16> = (0..=u16::MAX).collect();
        let mut dec = vec![0.0f32; bits.len()];
        decode_f16(&bits, &mut dec);
        for (&h, &got) in bits.iter().zip(&dec) {
            let want = format::f16_bits_to_f32(h);
            if want.is_nan() {
                assert!(got.is_nan(), "h={h:#06x}");
            } else {
                assert_eq!(got.to_bits(), want.to_bits(), "h={h:#06x}");
            }
        }
        let mut enc = vec![0u16; bits.len()];
        encode_f16(&dec, &mut enc);
        for (&h, &got) in bits.iter().zip(&enc) {
            let is_nan = h & 0x7c00 == 0x7c00 && h & 0x3ff != 0;
            if is_nan {
                assert!(got & 0x7c00 == 0x7c00 && got & 0x3ff != 0, "h={h:#06x}");
            } else {
                assert_eq!(got, h, "h={h:#06x} got={got:#06x}");
            }
        }
    }

    #[test]
    fn dot4_and_axpy4_match_scalar_across_sizes() {
        for &n in &[0usize, 1, 2, 4, 7, 8, 15, 16, 32, 64, 128, 130] {
            let q0 = pseudo(1, n);
            let q1 = pseudo(2, n);
            let q2 = pseudo(3, n);
            let q3 = pseudo(4, n);
            let kf = pseudo(5, n);
            let vf = pseudo(6, n);
            let (w0, w1, w2, w3) = (0.125f32, -0.5, 0.75, 1.25);

            // f32
            let got = dot4_f32(&q0, &q1, &q2, &q3, &kf);
            for (h, q) in [&q0, &q1, &q2, &q3].iter().enumerate() {
                let want: f32 = q.iter().zip(&kf).map(|(a, b)| a * b).sum();
                assert!((got[h] - want).abs() <= 2e-5, "f32 dot n={n} h={h}");
            }
            let (mut o0, mut o1, mut o2, mut o3) =
                (vec![0.1f32; n], vec![0.2; n], vec![0.3; n], vec![0.4; n]);
            axpy4_f32(&mut o0, &mut o1, &mut o2, &mut o3, &vf, w0, w1, w2, w3);
            for i in 0..n {
                assert!((o0[i] - (0.1 + w0 * vf[i])).abs() <= 1e-6);
                assert!((o1[i] - (0.2 + w1 * vf[i])).abs() <= 1e-6);
                assert!((o2[i] - (0.3 + w2 * vf[i])).abs() <= 1e-6);
                assert!((o3[i] - (0.4 + w3 * vf[i])).abs() <= 1e-6);
            }

            // f16
            let kh: Vec<u16> = kf.iter().map(|&x| format::f32_to_f16_bits(x)).collect();
            let vh: Vec<u16> = vf.iter().map(|&x| format::f32_to_f16_bits(x)).collect();
            let got = dot4_f16(&q0, &q1, &q2, &q3, &kh);
            for (h, q) in [&q0, &q1, &q2, &q3].iter().enumerate() {
                let want: f32 = q
                    .iter()
                    .zip(&kh)
                    .map(|(a, &b)| a * format::f16_bits_to_f32(b))
                    .sum();
                assert!((got[h] - want).abs() <= 2e-5, "f16 dot n={n} h={h}");
            }
            let (mut o0, mut o1, mut o2, mut o3) =
                (vec![0.0f32; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            axpy4_f16(&mut o0, &mut o1, &mut o2, &mut o3, &vh, w0, w1, w2, w3);
            for i in 0..n {
                let fv = format::f16_bits_to_f32(vh[i]);
                assert!((o0[i] - w0 * fv).abs() <= 1e-6);
                assert!((o3[i] - w3 * fv).abs() <= 1e-6);
            }

            // bf16
            let kb: Vec<u16> = kf.iter().map(|&x| format::f32_to_bf16_bits(x)).collect();
            let vb: Vec<u16> = vf.iter().map(|&x| format::f32_to_bf16_bits(x)).collect();
            let got = dot4_bf16(&q0, &q1, &q2, &q3, &kb);
            for (h, q) in [&q0, &q1, &q2, &q3].iter().enumerate() {
                let want: f32 = q
                    .iter()
                    .zip(&kb)
                    .map(|(a, &b)| a * format::bf16_bits_to_f32(b))
                    .sum();
                assert!((got[h] - want).abs() <= 2e-5, "bf16 dot n={n} h={h}");
            }
            let (mut o0, mut o1, mut o2, mut o3) =
                (vec![0.0f32; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            axpy4_bf16(&mut o0, &mut o1, &mut o2, &mut o3, &vb, w0, w1, w2, w3);
            for i in 0..n {
                let fv = format::bf16_bits_to_f32(vb[i]);
                assert!((o0[i] - w0 * fv).abs() <= 1e-6);
                assert!((o2[i] - w2 * fv).abs() <= 1e-6);
            }

            // int8
            let k8: Vec<i8> = (0..n).map(|i| (((i * 37) % 255) as i16 - 127) as i8).collect();
            let v8: Vec<i8> = (0..n).map(|i| (((i * 53) % 255) as i16 - 127) as i8).collect();
            let got = dot4_int8(&q0, &q1, &q2, &q3, &k8);
            for (h, q) in [&q0, &q1, &q2, &q3].iter().enumerate() {
                let want: f32 = q.iter().zip(&k8).map(|(a, &b)| a * (b as f32)).sum();
                assert!((got[h] - want).abs() <= 1e-2, "int8 dot n={n} h={h}");
            }
            let (mut o0, mut o1, mut o2, mut o3) =
                (vec![0.0f32; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            axpy4_int8(&mut o0, &mut o1, &mut o2, &mut o3, &v8, w0, w1, w2, w3);
            for i in 0..n {
                let fv = v8[i] as f32;
                assert!((o0[i] - w0 * fv).abs() <= 1e-5);
                assert!((o3[i] - w3 * fv).abs() <= 1e-5);
            }

            // int4 (even lengths only)
            if n % 2 == 0 {
                let kp: Vec<u8> = (0..n / 2)
                    .map(|i| (((i * 3) % 15) as u8) | ((((i * 7 + 1) % 15) as u8) << 4))
                    .collect();
                let vp: Vec<u8> = (0..n / 2)
                    .map(|i| (((i * 5 + 2) % 15) as u8) | ((((i * 11) % 15) as u8) << 4))
                    .collect();
                let got = dot4_int4(&q0, &q1, &q2, &q3, &kp);
                for (h, q) in [&q0, &q1, &q2, &q3].iter().enumerate() {
                    let mut want = 0.0f32;
                    for (bi, &byte) in kp.iter().enumerate() {
                        want += q[bi * 2] * ((byte & 0x0f) as i8 - 7) as f32;
                        want += q[bi * 2 + 1] * ((byte >> 4) as i8 - 7) as f32;
                    }
                    assert!((got[h] - want).abs() <= 5e-4, "int4 dot n={n} h={h}");
                }
                let (mut o0, mut o1, mut o2, mut o3) =
                    (vec![0.0f32; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
                axpy4_int4(&mut o0, &mut o1, &mut o2, &mut o3, &vp, w0, w1, w2, w3);
                for (bi, &byte) in vp.iter().enumerate() {
                    let fv0 = ((byte & 0x0f) as i8 - 7) as f32;
                    let fv1 = ((byte >> 4) as i8 - 7) as f32;
                    assert!((o0[bi * 2] - w0 * fv0).abs() <= 1e-6);
                    assert!((o0[bi * 2 + 1] - w0 * fv1).abs() <= 1e-6);
                    assert!((o3[bi * 2] - w3 * fv0).abs() <= 1e-6);
                    assert!((o3[bi * 2 + 1] - w3 * fv1).abs() <= 1e-6);
                }
            }
        }
    }
}
