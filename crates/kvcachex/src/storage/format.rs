//! Physical element formats for stored K/V and checked conversions between them.
//!
//! The storage API exchanges `f32` values with callers ([`super::KvStorage`]); a backend may hold
//! them in a narrower **physical** format. Conversions are IEEE 754 round-to-nearest-even, written
//! out here (no dependency) and tested exhaustively over all 65,536 half-precision bit patterns.
//!
//! *Checked* means: a finite `f32` that would overflow to infinity in the target format is
//! rejected ([`check`]) instead of silently becoming `inf`. Values below the smallest
//! subnormal round to (signed) zero as IEEE requires; that loss is precision, not an error.
//! Non-finite inputs (`NaN`, `±inf`) are stored as non-finite values, exactly as `f32` storage
//! would keep them.
//!
//! # Int8 (`int8-absmax-token-head`)
//!
//! Every vector of `head_dim` values (one token, layer, KV head, K or V) is stored as `head_dim` signed
//! bytes `q` and one `f32` scale `s = max|x| / 127`; a value decodes as `q * s` (`s = 0` for an
//! all-zero vector). Vectors whose largest value is below 1.5e-36 are stored as zero, so that every scale is a
//! normal number and decoding, then encoding again, gives the same bits. The scale belongs to one token, so a slot is quantized the moment it is written
//! and never again. KIVI (Liu et al. 2024) instead scales keys per channel across a group of tokens,
//! which handles outlier channels better but ties a token's codes to its neighbours. Inputs must be
//! finite and at most `3.4e38` in magnitude (larger ones would decode to infinity).

use std::fmt;

use super::StorageError;

/// Element format in which a backend physically stores K/V values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum StorageFormat {
    /// IEEE binary32: exact, the reference format.
    #[default]
    F32,
    /// IEEE binary16 (10-bit mantissa, max 65504).
    F16,
    /// bfloat16 (8-bit exponent like f32, 7-bit mantissa).
    BF16,
    /// Signed bytes with one `f32` scale per head vector (see the module docs).
    Int8,
}

impl StorageFormat {
    /// Supported physical formats.
    pub const ALL: [StorageFormat; 4] = [
        StorageFormat::F32,
        StorageFormat::F16,
        StorageFormat::BF16,
        StorageFormat::Int8,
    ];

    /// Bytes one head vector of `head_dim` values takes, scale included.
    pub const fn vector_bytes(self, head_dim: usize) -> usize {
        match self {
            StorageFormat::F32 => 4 * head_dim,
            StorageFormat::F16 | StorageFormat::BF16 => 2 * head_dim,
            StorageFormat::Int8 => head_dim + 4,
        }
    }

    /// Parses a supported format name, returning `None` for unknown names.
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "f32" | "fp32" | "float32" => Some(StorageFormat::F32),
            "f16" | "fp16" | "float16" | "half" => Some(StorageFormat::F16),
            "bf16" | "bfloat16" => Some(StorageFormat::BF16),
            "int8" | "i8" => Some(StorageFormat::Int8),
            _ => None,
        }
    }

    /// The matching estimate dtype (for int8 the estimate leaves out the scales).
    pub const fn dtype(self) -> crate::DType {
        match self {
            StorageFormat::F32 => crate::DType::F32,
            StorageFormat::F16 => crate::DType::F16,
            StorageFormat::BF16 => crate::DType::BF16,
            StorageFormat::Int8 => crate::DType::Int8,
        }
    }
}

impl fmt::Display for StorageFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            StorageFormat::F32 => "f32",
            StorageFormat::F16 => "f16",
            StorageFormat::BF16 => "bf16",
            StorageFormat::Int8 => "int8",
        })
    }
}

/// `f32` → binary16 bits, round to nearest even. Finite values too large become `±inf`.
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x007f_ffff;
    if exp == 0xff {
        // inf stays inf; NaN stays a quiet NaN (top mantissa bit forced so it cannot become inf).
        return if man == 0 {
            sign | 0x7c00
        } else {
            sign | 0x7e00 | (man >> 13) as u16
        };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        // Subnormal (or zero) result: value = m16 * 2^-24 with m16 = m * 2^(e - 14).
        if e < -10 {
            return sign;
        }
        let m = man | 0x0080_0000;
        let shift = (14 - e) as u32; // 14..=24
        let q = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let r = if rem > half || (rem == half && q & 1 == 1) {
            q + 1
        } else {
            q
        };
        return sign | r as u16; // r may carry into the smallest normal: still correct
    }
    let mut h = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && h & 1 == 1) {
        h += 1; // a carry into the exponent is correct, up to and including inf
    }
    sign | h as u16
}

/// binary16 bits → `f32` (exact).
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            let (mut e, mut m) = (127 - 15 + 1, man);
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 112) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

/// `f32` → bfloat16 bits, round to nearest even. Finite values too large become `±inf`.
pub fn f32_to_bf16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return ((b >> 16) as u16) | 0x0040;
    }
    let lsb = (b >> 16) & 1;
    (b.wrapping_add(0x7fff + lsb) >> 16) as u16
}

/// bfloat16 bits → `f32` (exact).
pub fn bf16_bits_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// A value that the target format cannot represent: finite but too large, or not finite (int8).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Unrepresentable {
    /// Index of the rejected element.
    pub index: usize,
    /// The rejected value.
    pub value: f32,
    /// Target physical format.
    pub format: StorageFormat,
}

/// Checks that `format` can represent every value of `src` (see [`Unrepresentable`]).
pub fn check(format: StorageFormat, src: &[f32]) -> Result<(), Unrepresentable> {
    fn find(src: &[f32], bad: impl Fn(f32) -> bool) -> Option<usize> {
        // No early exit in the first pass, so that the usual case vectorizes.
        let any = src.iter().fold(false, |any, &x| any | bad(x));
        any.then(|| src.iter().position(|&x| bad(x)))?
    }
    let bad = match format {
        StorageFormat::F32 => None,
        // Values of at least 65520 round to infinity in binary16.
        StorageFormat::F16 => find(src, |x| (x.abs() >= 65520.0) & (x.abs() < f32::INFINITY)),
        StorageFormat::BF16 => find(src, |x| {
            (x.abs() < f32::INFINITY) & (f32_to_bf16_bits(x) & 0x7fff == 0x7f80)
        }),
        StorageFormat::Int8 => find(src, |x| x.is_nan() | (x.abs() > 3.4e38)),
    };
    match bad {
        None => Ok(()),
        Some(index) => Err(Unrepresentable {
            index,
            value: src[index],
            format,
        }),
    }
}

/// [`check`] of the K and V of one write, as the error every backend returns for it.
pub fn check_kv(format: StorageFormat, k: &[f32], v: &[f32]) -> Result<(), StorageError> {
    for (what, x) in [("k", k), ("v", v)] {
        check(format, x).map_err(|e| StorageError::Unrepresentable {
            what,
            index: e.index,
            value_bits: e.value.to_bits(),
            format: e.format,
        })?;
    }
    Ok(())
}

/// Encodes as binary16, round to nearest even; values too large become `±inf` ([`check`] first).
pub fn encode_f16(src: &[f32], dst: &mut [u16]) {
    assert_eq!(src.len(), dst.len());
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = f32_to_f16_bits(s);
    }
}

/// Encodes as bfloat16, round to nearest even; values too large become `±inf` ([`check`] first).
pub fn encode_bf16(src: &[f32], dst: &mut [u16]) {
    assert_eq!(src.len(), dst.len());
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = f32_to_bf16_bits(s);
    }
}

/// Decodes IEEE binary16 payloads into exact `f32` values.
pub fn decode_f16(src: &[u16], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = f16_bits_to_f32(s);
    }
}

/// Decodes bfloat16 payloads into exact `f32` values.
pub fn decode_bf16(src: &[u16], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = bf16_bits_to_f32(s);
    }
}

/// Vectors with a smaller `max|x|` are stored as zero: `max|x| / 127` would be subnormal.
const INT8_MIN_MAX: f32 = 127.0 * f32::MIN_POSITIVE;

/// Quantizes finite `src` in vectors of `head_dim` values into `q` (same length) and one scale per
/// vector (see the module docs). The CUDA write kernel is checked against this bit for bit.
pub fn encode_int8(src: &[f32], q: &mut [i8], scales: &mut [f32], head_dim: usize) {
    assert!(src.len() == q.len() && src.len() == scales.len() * head_dim);
    for ((x, qq), s) in src
        .chunks_exact(head_dim)
        .zip(q.chunks_exact_mut(head_dim))
        .zip(scales.iter_mut())
    {
        let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
        if amax < INT8_MIN_MAX {
            *s = 0.0;
            qq.fill(0);
            continue;
        }
        let inv = 127.0 / amax;
        *s = amax / 127.0;
        for (d, &v) in qq.iter_mut().zip(x) {
            *d = (v * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
}

/// `out = q * scale` per vector of `head_dim` values. [`encode_int8`] of the result gives `q` and
/// `scales` back.
pub fn decode_int8(q: &[i8], scales: &[f32], out: &mut [f32], head_dim: usize) {
    assert!(out.len() == q.len() && q.len() == scales.len() * head_dim);
    for ((o, qq), &s) in out
        .chunks_exact_mut(head_dim)
        .zip(q.chunks_exact(head_dim))
        .zip(scales)
    {
        for (d, &v) in o.iter_mut().zip(qq) {
            *d = v as f32 * s;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is_nan16(h: u16) -> bool {
        h & 0x7c00 == 0x7c00 && h & 0x3ff != 0
    }

    #[test]
    fn f16_round_trips_every_bit_pattern() {
        for h in 0..=u16::MAX {
            let x = f16_bits_to_f32(h);
            let back = f32_to_f16_bits(x);
            if is_nan16(h) {
                assert!(x.is_nan() && is_nan16(back), "{h:#06x}");
            } else {
                assert_eq!(back, h, "{h:#06x} -> {x:e}");
            }
        }
    }

    #[test]
    fn bf16_round_trips_every_bit_pattern() {
        for h in 0..=u16::MAX {
            let x = bf16_bits_to_f32(h);
            let back = f32_to_bf16_bits(x);
            if x.is_nan() {
                assert!(f32::from_bits((back as u32) << 16).is_nan(), "{h:#06x}");
            } else {
                assert_eq!(back, h, "{h:#06x}");
            }
        }
    }

    /// Midpoints between adjacent representable values are exact in f32 for both formats,
    /// so round-to-nearest-even can be checked exhaustively: the tie goes to the even
    /// neighbour, and one f32 ulp either side goes to the nearer one.
    fn check_midpoints(dec: fn(u16) -> f32, enc: fn(f32) -> u16, max_finite: u16) {
        for h in 0..max_finite {
            for sign in [0u16, 0x8000] {
                let (lo, hi) = (h | sign, (h + 1) | sign);
                let (a, b) = (dec(lo) as f64, dec(hi) as f64);
                let mid = ((a + b) / 2.0) as f32;
                assert_eq!(mid as f64, (a + b) / 2.0, "midpoint of {lo:#06x} not exact");
                let even = if lo & 1 == 0 { lo } else { hi };
                assert_eq!(enc(mid), even, "tie at {lo:#06x}");
                let toward_zero = f32::from_bits(mid.to_bits() - 1);
                let away = f32::from_bits(mid.to_bits() + 1);
                if mid != 0.0 {
                    assert_eq!(enc(toward_zero), lo, "below tie at {lo:#06x}");
                    assert_eq!(enc(away), hi, "above tie at {lo:#06x}");
                }
            }
        }
    }

    #[test]
    fn f16_rounds_to_nearest_even_everywhere() {
        check_midpoints(f16_bits_to_f32, f32_to_f16_bits, 0x7bff);
    }

    #[test]
    fn bf16_rounds_to_nearest_even_everywhere() {
        check_midpoints(bf16_bits_to_f32, f32_to_bf16_bits, 0x7f7f);
    }

    #[test]
    fn specials_and_overflow() {
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7c00);
        assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xfc00);
        assert!(is_nan16(f32_to_f16_bits(f32::NAN)));
        // A NaN whose payload sits only in the low 13 bits must not turn into inf.
        assert!(is_nan16(f32_to_f16_bits(f32::from_bits(0x7f80_0001))));
        assert_eq!(f32_to_f16_bits(65504.0), 0x7bff);
        assert_eq!(f32_to_f16_bits(65519.99), 0x7bff);
        assert_eq!(f32_to_f16_bits(65520.0), 0x7c00);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_f16_bits(1e-9), 0);
        assert_eq!(f32_to_bf16_bits(f32::MAX), 0x7f80); // rounds up to inf
        assert!(bf16_bits_to_f32(f32_to_bf16_bits(f32::NAN)).is_nan());

        let e = check(StorageFormat::F16, &[1.0, 7e4, 2.0]).unwrap_err();
        assert_eq!((e.index, e.value), (1, 7e4));
        assert!(check(StorageFormat::F16, &[65504.0, f32::INFINITY, f32::NAN]).is_ok());
        assert!(check(StorageFormat::BF16, &[f32::MAX]).is_err());
        assert!(check(StorageFormat::BF16, &[3.0e38]).is_ok());
        assert!(check(StorageFormat::Int8, &[1e30, f32::NAN]).is_err());
        assert!(check(StorageFormat::Int8, &[f32::NEG_INFINITY]).is_err());
        assert!(check(StorageFormat::Int8, &[f32::MAX]).is_err());
        assert!(check(StorageFormat::Int8, &[3.4e38, -0.0]).is_ok());
    }

    fn vals(seed: u32, n: usize) -> Vec<f32> {
        (0..n as u32)
            .map(|i| {
                i.wrapping_mul(2_654_435_761)
                    .wrapping_add(seed.wrapping_mul(40503))
            })
            .map(|x| ((x >> 8) as f32 / (1u32 << 24) as f32) * 4.0 - 2.0)
            .collect()
    }

    #[test]
    fn int8_error_is_at_most_half_a_step() {
        let x = vals(1, 64);
        let (mut q, mut s, mut y) = (vec![0i8; 64], vec![0f32; 8], vec![0f32; 64]);
        encode_int8(&x, &mut q, &mut s, 8);
        decode_int8(&q, &s, &mut y, 8);
        for (x, y) in x.chunks(8).zip(y.chunks(8)) {
            let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (x, y) in x.iter().zip(y) {
                assert!((x - y).abs() <= amax / 254.0 * 1.0001);
                // The largest value of each vector is reproduced (up to f32 rounding).
                assert!(x.abs() < amax || (x - y).abs() <= amax * 1e-6);
            }
        }
        encode_int8(&[0.0; 8], &mut q[..8], &mut s[..1], 8);
        assert_eq!((s[0], &q[..8]), (0.0, &[0i8; 8][..]));
        let ext = [1e30, -1e30, 1.0, 0.0, -1.0, f32::MIN_POSITIVE, 3.0, -3.0];
        encode_int8(&ext, &mut q[..8], &mut s[..1], 8);
        assert_eq!(q[..8], [127, -127, 0, 0, 0, 0, 0, 0]);
        // Subnormal and huge inputs stay finite.
        for m in [1e-45f32, 1e-39, 3.4e38] {
            encode_int8(&[m, -m, 0.0, m / 2.0], &mut q[..4], &mut s[..1], 4);
            decode_int8(&q[..4], &s[..1], &mut y[..4], 4);
            assert!(y[..4].iter().all(|y| y.is_finite()), "{m:e}: {:?}", &y[..4]);
        }
    }

    /// Decoding and encoding again gives the same codes and scale, so int8 blocks survive a trip
    /// through `f32`. The scale could only move if its significand were 64 modulo 128, and dividing by
    /// 127 never yields one: checked here for every significand of `max|x|`. All exponents behave alike,
    /// because the scale is a normal number for every vector that is not stored as zero.
    #[test]
    fn int8_survives_decoding_and_encoding_again() {
        for m in 0..1u32 << 23 {
            let amax = f32::from_bits(0x3f80_0000 | m);
            let s = amax / 127.0;
            assert_eq!((127.0 * s / 127.0).to_bits(), s.to_bits(), "max|x| = {amax:e}");
        }
        let (mut q, mut s, mut y) = ([0i8; 256], [0f32; 2], [0f32; 256]);
        let (mut q2, mut s2) = (q, s);
        let edges = [
            0.0,
            1e-45,
            1e-38,
            1.4929e-36,
            1.4931e-36,
            3.7321948e-37,
            1e-30,
            1e30,
            3.4e38,
        ];
        for i in 0..2000 + edges.len() {
            let mut x = vals(i as u32, 256);
            if let Some(max) = edges.get(i) {
                // `vals` lie in [-2, 2]; the first element makes `max` the largest.
                x.iter_mut().for_each(|x| *x *= max / 2.0);
                (x[0], x[128]) = (*max, -max);
            }
            encode_int8(&x, &mut q, &mut s, 128);
            assert!(s.iter().all(|s| *s == 0.0 || s.is_normal()));
            decode_int8(&q, &s, &mut y, 128);
            encode_int8(&y, &mut q2, &mut s2, 128);
            assert_eq!((q, s.map(f32::to_bits)), (q2, s2.map(f32::to_bits)));
        }
    }
}
