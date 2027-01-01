//! Physical element formats for stored K/V and checked conversions between them.
//!
//! The storage API exchanges `f32` values with callers ([`super::KvStorage`]); a backend may hold
//! them in a narrower **physical** format. Conversions are IEEE 754 round-to-nearest-even, written
//! out here (no dependency) and tested exhaustively over all bit patterns (`f16`, `bf16`,
//! `fp8-e4m3`) and idempotence (`int8`, `int4`).
//!
//! *Checked* means: a finite `f32` that would overflow to infinity (or NaN in `fp8-e4m3`) in
//! the target format is rejected ([`check`]) instead of silently corrupting. Values below the
//! smallest subnormal round to (signed) zero as IEEE requires; that loss is precision, not an
//! error.
//!
//! # FP8 E4M3FN (`fp8-e4m3`)
//!
//! OCP/NVIDIA E4M3FN: 1 sign bit, 4 exponent bits (bias 7), 3 mantissa bits, no infinities.
//! `0x7f` and `0xff` encode NaN. Max finite magnitude is `448.0`. Values with `|x| >= 464.0`
//! (which would round to NaN) or `±inf` are rejected by [`check`]. 1 byte/element, zero scales.
//!
//! # Int8 (`int8-absmax-token-head`)
//!
//! Every vector of `head_dim` values (one token, layer, KV head, K or V) is stored as `head_dim`
//! signed bytes `q` and one `f32` scale `s = max|x| / 127`; a value decodes as `q * s`. Vectors
//! whose largest value is below `1.5e-36` are stored as zero so every scale is normal and
//! decoding then encoding again gives identical bits.
//!
//! # Int4 (`int4-absmax-token-head`)
//!
//! Symmetric 4-bit quantization packed two values per byte (`lo | (hi << 4)`), with nibbles
//! encoding `q + 7` for `q in -7..=7` and one `f32` scale per head vector (`head_dim` must be
//! even and `>= 2`). To guarantee bit-exact decode/re-encode idempotence, the bottom 3 mantissa
//! bits of `s = max|x| / 7.0` are cleared (`s = f32::from_bits(s.to_bits() & !0x7)`). Because
//! `s` has at most 21 significant bits and `|q| <= 7 < 2^3`, `q as f32 * s` is exact in
//! IEEE-754 `f32` with zero rounding error!

use std::fmt;
use std::sync::OnceLock;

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
    /// OCP/NVIDIA FP8 E4M3FN (4-bit exponent, 3-bit mantissa, no infinities, max 448).
    Fp8E4M3,
    /// Signed bytes with one `f32` scale per head vector.
    Int8,
    /// Packed symmetric 4-bit integers (`-7..=7`) with one exact-idempotent `f32` scale per head vector.
    Int4,
    /// Hadamard-rotated (Walsh-Hadamard, QuaRot / TurboQuant-style) packed 4-bit integers with
    /// one `f32` scale per head vector. Spreads outlier channels uniformly across all dimensions
    /// for 3x-8x lower attention error on realistic LLM KV caches at 7.53x compression, and runs
    /// paged attention directly in Hadamard space with zero per-token inverse transforms.
    TurboInt4,
}

impl StorageFormat {
    /// All supported physical formats.
    pub const ALL: [StorageFormat; 7] = [
        StorageFormat::F32,
        StorageFormat::F16,
        StorageFormat::BF16,
        StorageFormat::Fp8E4M3,
        StorageFormat::Int8,
        StorageFormat::Int4,
        StorageFormat::TurboInt4,
    ];

    /// Formats that are bit-exact idempotent across a decode-to-`f32` and re-encode round trip.
    pub const F32_IDEMPOTENT: [StorageFormat; 6] = [
        StorageFormat::F32,
        StorageFormat::F16,
        StorageFormat::BF16,
        StorageFormat::Fp8E4M3,
        StorageFormat::Int8,
        StorageFormat::Int4,
    ];

    /// Compact numeric tag used in persistent disk manifests.
    pub const fn tag(self) -> u8 {
        match self {
            StorageFormat::F32 => 0,
            StorageFormat::F16 => 1,
            StorageFormat::BF16 => 2,
            StorageFormat::Fp8E4M3 => 3,
            StorageFormat::Int8 => 4,
            StorageFormat::Int4 => 5,
            StorageFormat::TurboInt4 => 6,
        }
    }

    /// Bytes one head vector of `head_dim` values takes, scale included.
    pub const fn vector_bytes(self, head_dim: usize) -> usize {
        match self {
            StorageFormat::F32 => 4 * head_dim,
            StorageFormat::F16 | StorageFormat::BF16 => 2 * head_dim,
            StorageFormat::Fp8E4M3 => head_dim,
            StorageFormat::Int8 => head_dim + 4,
            StorageFormat::Int4 | StorageFormat::TurboInt4 => head_dim / 2 + 4,
        }
    }

    /// Parses a supported format name, returning `None` for unknown names.
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "f32" | "fp32" | "float32" => Some(StorageFormat::F32),
            "f16" | "fp16" | "float16" | "half" => Some(StorageFormat::F16),
            "bf16" | "bfloat16" => Some(StorageFormat::BF16),
            "fp8" | "f8" | "e4m3" | "fp8-e4m3" => Some(StorageFormat::Fp8E4M3),
            "int8" | "i8" => Some(StorageFormat::Int8),
            "int4" | "i4" | "q4" => Some(StorageFormat::Int4),
            "turbo-int4" | "turbo4" | "hadamard-int4" | "wht4" => Some(StorageFormat::TurboInt4),
            _ => None,
        }
    }

    /// The matching estimate dtype (for int8/int4 the estimate leaves out the scales).
    pub const fn dtype(self) -> crate::DType {
        match self {
            StorageFormat::F32 => crate::DType::F32,
            StorageFormat::F16 => crate::DType::F16,
            StorageFormat::BF16 => crate::DType::BF16,
            StorageFormat::Fp8E4M3 => crate::DType::Fp8,
            StorageFormat::Int8 => crate::DType::Int8,
            StorageFormat::Int4 | StorageFormat::TurboInt4 => crate::DType::Int4,
        }
    }
}

impl fmt::Display for StorageFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            StorageFormat::F32 => "f32",
            StorageFormat::F16 => "f16",
            StorageFormat::BF16 => "bf16",
            StorageFormat::Fp8E4M3 => "fp8-e4m3",
            StorageFormat::Int8 => "int8",
            StorageFormat::Int4 => "int4",
            StorageFormat::TurboInt4 => "turbo-int4",
        })
    }
}

// ---- binary16 -------------------------------------------------------------------------

/// `f32` → binary16 bits, round to nearest even. Finite values too large become `±inf`.
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x007f_ffff;
    if exp == 0xff {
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
        return sign | r as u16;
    }
    let mut h = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && h & 1 == 1) {
        h += 1;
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

/// Lazily initialized 65,536-entry `f16 -> f32` lookup table (256 KiB, shared across threads).
pub fn f16_lut() -> &'static [f32; 65536] {
    static LUT: OnceLock<Box<[f32; 65536]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = vec![0.0f32; 65536].into_boxed_slice();
        for (i, slot) in table.iter_mut().enumerate() {
            *slot = f16_bits_to_f32(i as u16);
        }
        table.try_into().expect("exact 65536 entries")
    })
}

// ---- bfloat16 -------------------------------------------------------------------------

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
#[inline]
pub fn bf16_bits_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

// ---- FP8 E4M3FN -----------------------------------------------------------------------

const fn fp8_e4m3_to_f32_const(bits: u8) -> f32 {
    let sign = ((bits & 0x80) as u32) << 24;
    let exp = ((bits >> 3) & 0x0f) as u32;
    let man = (bits & 0x07) as u32;
    if exp == 0x0f && man == 0x07 {
        return f32::from_bits(sign | 0x7fc0_0000); // quiet NaN
    }
    if exp == 0 {
        if man == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: value = man * 2^-9.
        let mut e = 127 - 7 + 1;
        let mut m = man;
        while m & 0x08 == 0 {
            m <<= 1;
            e -= 1;
        }
        return f32::from_bits(sign | (e << 23) | ((m & 0x07) << 20));
    }
    // Normal: value = (1 + man/8) * 2^(exp - 7).
    let f32_exp = exp + (127 - 7);
    f32::from_bits(sign | (f32_exp << 23) | (man << 20))
}

const fn build_fp8_e4m3_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    let mut i = 0;
    while i < 256 {
        lut[i] = fp8_e4m3_to_f32_const(i as u8);
        i += 1;
    }
    lut
}

/// 1 KiB L1-resident lookup table decoding every FP8 E4M3FN byte to exact `f32`.
pub const FP8_E4M3_LUT: [f32; 256] = build_fp8_e4m3_lut();

/// Decodes one FP8 E4M3FN byte to exact `f32`.
#[inline]
pub fn fp8_e4m3_bits_to_f32(b: u8) -> f32 {
    FP8_E4M3_LUT[b as usize]
}

/// `f32` → OCP/NVIDIA FP8 E4M3FN byte, round to nearest even.
///
/// Finite values with `|x| >= 464.0` and `±inf` map to `sign | 0x7f` (NaN); use [`check`]
/// first to reject them.
pub fn f32_to_fp8_e4m3_bits(x: f32) -> u8 {
    let b = x.to_bits();
    let sign = ((b >> 24) & 0x80) as u8;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7f; // NaN (or inf, rejected by `check`)
    }
    let e = exp - 127 + 7; // E4M3 biased exponent
    if e > 15 {
        return sign | 0x7f;
    }
    if e <= 0 {
        // Subnormal or zero: value = m8 * 2^-9, where m8 = (1.man) * 2^(e - 1 + 3).
        if e < -3 {
            return sign;
        }
        let m = man | 0x0080_0000;
        let shift = (21 - e) as u32; // 21..=24
        let q = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let r = if rem > half || (rem == half && q & 1 == 1) {
            q + 1
        } else {
            q
        };
        return sign | r as u8; // r==8 carries cleanly into exp=1, man=0 (smallest normal 2^-6)
    }
    let mut r = ((e as u32) << 3) | (man >> 20);
    let rem = man & 0x000f_ffff;
    if rem > 0x0008_0000 || (rem == 0x0008_0000 && r & 1 == 1) {
        r += 1;
    }
    if r >= 0x7f {
        return sign | 0x7f;
    }
    sign | r as u8
}

// ---- Validation -----------------------------------------------------------------------

/// A value that the target format cannot represent: finite but too large, or not finite (int8/int4/inf in fp8).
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
        // FP8 E4M3FN has no infinities; |x| >= 464.0 rounds to 0x7f (NaN).
        StorageFormat::Fp8E4M3 => find(src, |x| x.is_infinite() | (x.abs() >= 464.0)),
        StorageFormat::Int8 | StorageFormat::Int4 | StorageFormat::TurboInt4 => {
            find(src, |x| x.is_nan() | (x.abs() > 3.4e38))
        }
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

// ---- Batch encode/decode --------------------------------------------------------------

/// Encodes as binary16, round to nearest even; values too large become `±inf` ([`check`] first).
pub fn encode_f16(src: &[f32], dst: &mut [u16]) {
    assert_eq!(src.len(), dst.len());
    #[cfg(feature = "simd")]
    {
        crate::simd::encode_f16(src, dst);
    }
    #[cfg(not(feature = "simd"))]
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
///
/// Uses a branchless ALU fast path for normal-only chunks (avoiding the 256 KiB LUT cache
/// footprint), falling back to [`f16_lut`] for subnormals, zeros, infinities, and NaNs.
/// With `--features simd`, dispatches to hardware `fcvtl`/`fcvtl2` on aarch64.
pub fn decode_f16(src: &[u16], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());
    #[cfg(feature = "simd")]
    {
        crate::simd::decode_f16(src, dst);
    }
    #[cfg(not(feature = "simd"))]
    {
        let (sc, sr) = src.as_chunks::<8>();
        let (dc, dr) = dst.as_chunks_mut::<8>();
        for (s, d) in sc.iter().zip(dc.iter_mut()) {
            let all_normal = s.iter().all(|&h| ((h & 0x7c00).wrapping_sub(0x0400)) < 0x7800);
            if all_normal {
                for i in 0..8 {
                    let h = s[i] as u32;
                    let sign = (h & 0x8000) << 16;
                    let body = ((h & 0x7fff) << 13) + 0x3800_0000;
                    d[i] = f32::from_bits(sign | body);
                }
            } else {
                let lut = f16_lut();
                for i in 0..8 {
                    d[i] = lut[s[i] as usize];
                }
            }
        }
        if !sr.is_empty() {
            let lut = f16_lut();
            for (d, &s) in dr.iter_mut().zip(sr) {
                *d = lut[s as usize];
            }
        }
    }
}

/// Decodes bfloat16 payloads into exact `f32` values.
pub fn decode_bf16(src: &[u16], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = bf16_bits_to_f32(s);
    }
}

/// Encodes as OCP FP8 E4M3FN, round to nearest even ([`check`] first).
pub fn encode_fp8_e4m3(src: &[f32], dst: &mut [u8]) {
    assert_eq!(src.len(), dst.len());
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = f32_to_fp8_e4m3_bits(s);
    }
}

/// Decodes OCP FP8 E4M3FN bytes into exact `f32` values using the L1-resident LUT.
pub fn decode_fp8_e4m3(src: &[u8], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = FP8_E4M3_LUT[s as usize];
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

/// Floor below which an int4 vector is stored as zero so the masked scale is always normal.
const INT4_MIN_MAX: f32 = 16.0 * f32::MIN_POSITIVE;

/// Quantizes finite `src` into packed 4-bit symmetric nibbles (`q in -7..=7` stored as `q + 7`,
/// two values per byte: `lo | (hi << 4)`) with one exact-idempotent `f32` scale per `head_dim`.
pub fn encode_int4(src: &[f32], packed: &mut [u8], scales: &mut [f32], head_dim: usize) {
    assert!(head_dim >= 2 && head_dim.is_multiple_of(2));
    assert_eq!(src.len(), scales.len() * head_dim);
    assert_eq!(packed.len(), src.len() / 2);
    let pdim = head_dim / 2;
    for ((x, pp), s_out) in src
        .chunks_exact(head_dim)
        .zip(packed.chunks_exact_mut(pdim))
        .zip(scales.iter_mut())
    {
        let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
        if amax < INT4_MIN_MAX {
            *s_out = 0.0;
            pp.fill(0x77); // both nibbles = 7 => q = 0
            continue;
        }
        // Mask the bottom 3 mantissa bits so `q as f32 * s` (|q| <= 7) is 100% exact in IEEE f32.
        let s = f32::from_bits((amax / 7.0).to_bits() & !0x7);
        if s == 0.0 || !s.is_normal() {
            *s_out = 0.0;
            pp.fill(0x77);
            continue;
        }
        let inv = 1.0 / s;
        *s_out = s;
        for (byte, pair) in pp.iter_mut().zip(x.as_chunks::<2>().0) {
            let lo = (pair[0] * inv).round().clamp(-7.0, 7.0) as i8 + 7;
            let hi = (pair[1] * inv).round().clamp(-7.0, 7.0) as i8 + 7;
            *byte = (lo as u8) | ((hi as u8) << 4);
        }
    }
}

/// Decodes packed 4-bit symmetric nibbles and scales into `f32`.
/// [`encode_int4`] of the result recovers `packed` and `scales` bit-for-bit.
pub fn decode_int4(packed: &[u8], scales: &[f32], out: &mut [f32], head_dim: usize) {
    assert!(head_dim >= 2 && head_dim.is_multiple_of(2));
    assert_eq!(out.len(), scales.len() * head_dim);
    assert_eq!(packed.len(), out.len() / 2);
    let pdim = head_dim / 2;
    for ((o, pp), &s) in out
        .chunks_exact_mut(head_dim)
        .zip(packed.chunks_exact(pdim))
        .zip(scales)
    {
        for (pair, &byte) in o.as_chunks_mut::<2>().0.iter_mut().zip(pp) {
            let q0 = (byte & 0x0f) as i8 - 7;
            let q1 = (byte >> 4) as i8 - 7;
            pair[0] = q0 as f32 * s;
            pair[1] = q1 as f32 * s;
        }
    }
}

#[inline]
fn fwht_pow2_inplace(x: &mut [f32]) {
    let n = x.len();
    debug_assert!(n.is_power_of_two() && n >= 2);
    let mut len = 1usize;
    while len < n {
        let step = len * 2;
        for chunk in x.chunks_exact_mut(step) {
            let (lo, hi) = chunk.split_at_mut(len);
            for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
                let u = *a;
                let v = *b;
                *a = u + v;
                *b = u - v;
            }
        }
        len = step;
    }
    let inv_sqrt = 1.0 / (n as f32).sqrt();
    for v in x.iter_mut() {
        *v *= inv_sqrt;
    }
}

/// Normalized in-place Fast Walsh-Hadamard Transform (`H_n = (1/sqrt(n)) * WHT_n`).
///
/// Orthogonal and self-inverse (`H^T = H`, `H^2 = I`): `(H q) · (H k) == q · k`, and
/// `H(sum_j w_j (H v_j)) == sum_j w_j v_j`. For power-of-two lengths (e.g. 64, 128, 256)
/// applies one full FWHT; for other even lengths (e.g. 48 = 32+16, 96 = 64+32) applies an
/// exact block-diagonal orthogonal FWHT over power-of-two sub-blocks.
#[inline]
pub fn fwht_inplace(x: &mut [f32]) {
    let n = x.len();
    debug_assert!(n >= 2 && n.is_multiple_of(2));
    if n.is_power_of_two() {
        fwht_pow2_inplace(x);
        return;
    }
    let mut offset = 0;
    while offset < n {
        let rem = n - offset;
        let chunk = 1usize << (usize::BITS - 1 - rem.leading_zeros());
        fwht_pow2_inplace(&mut x[offset..offset + chunk]);
        offset += chunk;
    }
}

/// Encodes `src` in Hadamard space (QuaRot / TurboQuant-style): applies normalized FWHT to each
/// `head_dim` vector to flatten channel outliers, then quantizes to packed symmetric 4-bit nibbles.
pub fn encode_turbo_int4(src: &[f32], packed: &mut [u8], scales: &mut [f32], head_dim: usize) {
    assert!(head_dim >= 2 && head_dim.is_multiple_of(2));
    assert_eq!(src.len(), scales.len() * head_dim);
    assert_eq!(packed.len(), src.len() / 2);
    let pdim = head_dim / 2;
    let mut rot = vec![0.0f32; head_dim];
    for ((x, pp), s_out) in src
        .chunks_exact(head_dim)
        .zip(packed.chunks_exact_mut(pdim))
        .zip(scales.iter_mut())
    {
        rot.copy_from_slice(x);
        fwht_inplace(&mut rot);
        let amax = rot.iter().fold(0f32, |m, v| m.max(v.abs()));
        if amax < INT4_MIN_MAX || !amax.is_finite() {
            *s_out = 0.0;
            pp.fill(0x77);
            continue;
        }
        let s = f32::from_bits((amax / 7.0).to_bits() & !0x7);
        if s == 0.0 || !s.is_normal() {
            *s_out = 0.0;
            pp.fill(0x77);
            continue;
        }
        let inv = 1.0 / s;
        *s_out = s;
        for (byte, pair) in pp.iter_mut().zip(rot.as_chunks::<2>().0) {
            let lo = (pair[0] * inv).round().clamp(-7.0, 7.0) as i8 + 7;
            let hi = (pair[1] * inv).round().clamp(-7.0, 7.0) as i8 + 7;
            *byte = (lo as u8) | ((hi as u8) << 4);
        }
    }
}

/// Decodes Hadamard-space packed 4-bit nibbles back into original-space `f32` via inverse FWHT.
pub fn decode_turbo_int4(packed: &[u8], scales: &[f32], out: &mut [f32], head_dim: usize) {
    assert!(head_dim >= 2 && head_dim.is_multiple_of(2));
    decode_int4(packed, scales, out, head_dim);
    for vec in out.chunks_exact_mut(head_dim) {
        fwht_inplace(vec);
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
        let lut = f16_lut();
        for h in 0..=u16::MAX {
            let x = f16_bits_to_f32(h);
            assert_eq!(lut[h as usize].to_bits(), x.to_bits());
            let back = f32_to_f16_bits(x);
            if is_nan16(h) {
                assert!(x.is_nan() && is_nan16(back), "{h:#06x}");
            } else {
                assert_eq!(back, h, "{h:#06x} -> {x:e}");
            }
        }
    }

    #[test]
    fn decode_f16_batch_matches_scalar_all_65536() {
        let all_bits: Vec<u16> = (0..=u16::MAX).collect();
        let mut decoded = vec![0.0f32; all_bits.len()];
        decode_f16(&all_bits, &mut decoded);
        for (h, &got) in all_bits.iter().zip(&decoded) {
            let want = f16_bits_to_f32(*h);
            if want.is_nan() {
                assert!(got.is_nan(), "bit pattern {h:#06x} should decode to NaN");
            } else {
                assert_eq!(got.to_bits(), want.to_bits(), "bit pattern {h:#06x}");
            }
        }
        // Also verify a normal-only chunk and tail remainder.
        let normals: Vec<u16> = (0x3c00..0x3c00 + 13).collect();
        let mut out = vec![0.0f32; normals.len()];
        decode_f16(&normals, &mut out);
        for (&h, &got) in normals.iter().zip(&out) {
            assert_eq!(got.to_bits(), f16_bits_to_f32(h).to_bits());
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

    #[test]
    fn fp8_e4m3_round_trips_every_bit_pattern_and_midpoints() {
        for b in 0..=u8::MAX {
            let x = fp8_e4m3_bits_to_f32(b);
            let back = f32_to_fp8_e4m3_bits(x);
            if b & 0x7f == 0x7f {
                assert!(x.is_nan() && back & 0x7f == 0x7f, "{b:#04x}");
            } else {
                assert_eq!(back, b, "{b:#04x} -> {x:e} -> {back:#04x}");
            }
        }
        assert_eq!(fp8_e4m3_bits_to_f32(0x7e), 448.0);
        assert_eq!(fp8_e4m3_bits_to_f32(0xfe), -448.0);
        assert_eq!(fp8_e4m3_bits_to_f32(0x01), 2.0f32.powi(-9));
        // Midpoints between every adjacent finite pair (exact in f32).
        for b in 0u8..0x7e {
            for sign in [0u8, 0x80] {
                let (lo, hi) = (b | sign, (b + 1) | sign);
                let (a, c) = (fp8_e4m3_bits_to_f32(lo) as f64, fp8_e4m3_bits_to_f32(hi) as f64);
                let mid = ((a + c) / 2.0) as f32;
                assert_eq!(mid as f64, (a + c) / 2.0);
                let even = if lo & 1 == 0 { lo } else { hi };
                assert_eq!(f32_to_fp8_e4m3_bits(mid), even, "tie at {lo:#04x}");
                if mid != 0.0 {
                    let down = f32::from_bits(mid.to_bits() - 1);
                    let up = f32::from_bits(mid.to_bits() + 1);
                    assert_eq!(f32_to_fp8_e4m3_bits(down), lo, "below tie at {lo:#04x}");
                    assert_eq!(f32_to_fp8_e4m3_bits(up), hi, "above tie at {lo:#04x}");
                }
            }
        }
        assert!(check(StorageFormat::Fp8E4M3, &[448.0, -448.0, f32::NAN]).is_ok());
        assert!(check(StorageFormat::Fp8E4M3, &[464.0]).is_err());
        assert!(check(StorageFormat::Fp8E4M3, &[-500.0]).is_err());
        assert!(check(StorageFormat::Fp8E4M3, &[f32::INFINITY]).is_err());
    }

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
        assert!(is_nan16(f32_to_f16_bits(f32::from_bits(0x7f80_0001))));
        assert_eq!(f32_to_f16_bits(65504.0), 0x7bff);
        assert_eq!(f32_to_f16_bits(65519.99), 0x7bff);
        assert_eq!(f32_to_f16_bits(65520.0), 0x7c00);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_f16_bits(1e-9), 0);
        assert_eq!(f32_to_bf16_bits(f32::MAX), 0x7f80);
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
        assert!(check(StorageFormat::Int4, &[f32::NAN]).is_err());
        assert!(check(StorageFormat::Int4, &[f32::MAX]).is_err());
        assert!(check(StorageFormat::Int4, &[3.4e38, -0.0]).is_ok());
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
                assert!(x.abs() < amax || (x - y).abs() <= amax * 1e-6);
            }
        }
        encode_int8(&[0.0; 8], &mut q[..8], &mut s[..1], 8);
        assert_eq!((s[0], &q[..8]), (0.0, &[0i8; 8][..]));
        for m in [1e-45f32, 1e-39, 3.4e38] {
            encode_int8(&[m, -m, 0.0, m / 2.0], &mut q[..4], &mut s[..1], 4);
            decode_int8(&q[..4], &s[..1], &mut y[..4], 4);
            assert!(y[..4].iter().all(|y| y.is_finite()), "{m:e}: {:?}", &y[..4]);
        }
    }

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

    #[test]
    fn int4_survives_decoding_and_encoding_again_exhaustively() {
        // Exhaustively verify every 2^23 significand with masked bottom 3 mantissa bits.
        for m in 0..1u32 << 23 {
            let amax = f32::from_bits(0x3f80_0000 | m);
            let s = f32::from_bits((amax / 7.0).to_bits() & !0x7);
            let rec_amax = 7.0 * s;
            let s2 = f32::from_bits((rec_amax / 7.0).to_bits() & !0x7);
            assert_eq!(s2.to_bits(), s.to_bits(), "max|x| = {amax:e}");
            let inv = 1.0 / s;
            for q in -7i8..=7 {
                let decoded = q as f32 * s;
                let q2 = (decoded * inv).round().clamp(-7.0, 7.0) as i8;
                assert_eq!(q2, q, "m={m} q={q} s={s:e}");
            }
        }
        let (mut p, mut s, mut y) = ([0u8; 128], [0f32; 2], [0f32; 256]);
        let (mut p2, mut s2) = (p, s);
        let edges = [0.0, 1e-45, 1e-38, 1e-36, 1e-30, 1e30, 3.4e38];
        for i in 0..2000 + edges.len() {
            let mut x = vals(i as u32, 256);
            if let Some(max) = edges.get(i) {
                x.iter_mut().for_each(|x| *x *= max / 2.0);
                (x[0], x[128]) = (*max, -max);
            }
            encode_int4(&x, &mut p, &mut s, 128);
            assert!(s.iter().all(|s| *s == 0.0 || s.is_normal()));
            decode_int4(&p, &s, &mut y, 128);
            encode_int4(&y, &mut p2, &mut s2, 128);
            assert_eq!((p, s.map(f32::to_bits)), (p2, s2.map(f32::to_bits)));
        }
    }

    #[test]
    fn turbo_int4_fwht_is_orthogonal_and_crushes_outlier_error() {
        // 1. Exact orthogonality & self-inverse property of FWHT.
        let orig = vals(42, 128);
        let mut rot = orig.clone();
        fwht_inplace(&mut rot);
        let mut back = rot.clone();
        fwht_inplace(&mut back);
        for (&a, &b) in orig.iter().zip(&back) {
            assert!((a - b).abs() < 2e-6, "fwht inverse mismatch: {a} vs {b}");
        }
        let q = vals(7, 128);
        let mut q_rot = q.clone();
        fwht_inplace(&mut q_rot);
        let dot_orig: f32 = q.iter().zip(&orig).map(|(a, b)| a * b).sum();
        let dot_rot: f32 = q_rot.iter().zip(&rot).map(|(a, b)| a * b).sum();
        assert!((dot_orig - dot_rot).abs() < 2e-5);

        // 2. Realistic LLM KV vector with 2 huge outlier channels (25x magnitude):
        // TurboInt4 must achieve dramatically lower RMSE than plain Int4.
        let mut outlier_vec = vals(99, 128);
        outlier_vec[3] = 25.0;
        outlier_vec[71] = -22.0;
        let (mut p_plain, mut s_plain, mut y_plain) = ([0u8; 64], [0f32; 1], [0f32; 128]);
        let (mut p_turbo, mut s_turbo, mut y_turbo) = ([0u8; 64], [0f32; 1], [0f32; 128]);
        encode_int4(&outlier_vec, &mut p_plain, &mut s_plain, 128);
        decode_int4(&p_plain, &s_plain, &mut y_plain, 128);
        encode_turbo_int4(&outlier_vec, &mut p_turbo, &mut s_turbo, 128);
        decode_turbo_int4(&p_turbo, &s_turbo, &mut y_turbo, 128);
        let rmse = |y: &[f32]| -> f32 {
            (outlier_vec
                .iter()
                .zip(y)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                / 128.0)
                .sqrt()
        };
        let err_plain = rmse(&y_plain);
        let err_turbo = rmse(&y_turbo);
        assert!(
            err_turbo * 3.0 < err_plain,
            "expected TurboInt4 to beat Int4 by >3x on outlier KV: turbo={err_turbo:.4} vs plain={err_plain:.4}"
        );

        // 3. Non-power-of-two even head dims (e.g. 48 = 32+16 for stories15M, 96 = 64+32 for Phi-3)
        // must preserve exact orthogonality & self-inverse property via block-diagonal FWHT.
        for &hd in &[48usize, 96] {
            let v = vals(123 + hd as u32, hd);
            let qv = vals(456 + hd as u32, hd);
            let mut vr = v.clone();
            let mut qr = qv.clone();
            fwht_inplace(&mut vr);
            fwht_inplace(&mut qr);
            let d0: f32 = qv.iter().zip(&v).map(|(a, b)| a * b).sum();
            let d1: f32 = qr.iter().zip(&vr).map(|(a, b)| a * b).sum();
            assert!((d0 - d1).abs() < 2e-5, "hd={hd}: dot {d0} vs {d1}");
            fwht_inplace(&mut vr);
            for (&a, &b) in v.iter().zip(&vr) {
                assert!((a - b).abs() < 2e-6, "hd={hd}: inverse {a} vs {b}");
            }
        }
    }
}
