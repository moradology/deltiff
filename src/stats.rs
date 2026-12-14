//! Decode-time `f32` nodata normalization and min/max statistics during TIFF decode.
//!
//! Computes extrema and validity during Predictor 1, 2 or 3 decoding. Depending on the
//! backend, reduction runs in the decoder or immediately after each row.

use crate::error::{BufferRole, Error, Result};
use crate::layout::{ByteOrder, Layout};

#[cfg(all(target_arch = "x86_64", not(deltiff_force_scalar)))]
#[inline]
fn has_avx2() -> bool {
    #[cfg(feature = "std")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(target_feature = "avx2")
    }
}

/// Per-band validity and finite extrema accumulated during an `f32` decode pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct F32Stats {
    /// `true` if at least one non-nodata, non-NaN sample was observed.
    pub any_valid: bool,
    /// `true` if at least one nodata or NaN sample was observed.
    pub any_nodata: bool,
    /// Minimum valid sample (`f32::INFINITY` when `!any_valid`).
    pub min: f32,
    /// Maximum valid sample (`f32::NEG_INFINITY` when `!any_valid`).
    pub max: f32,
}

impl F32Stats {
    /// Identity accumulator with no samples observed yet.
    pub const EMPTY: Self = Self {
        any_valid: false,
        any_nodata: false,
        min: f32::INFINITY,
        max: f32::NEG_INFINITY,
    };

    /// The `(min, max)` of the valid samples, or `None` if no valid sample was observed.
    ///
    /// Avoids checking for the `±INFINITY` sentinels of an empty accumulator.
    #[inline]
    pub fn range(&self) -> Option<(f32, f32)> {
        if self.any_valid {
            Some((self.min, self.max))
        } else {
            None
        }
    }

    #[inline(always)]
    fn record_checked(&mut self, v: f32, finite_nodata: Option<f32>) -> f32 {
        if v.is_nan() || finite_nodata == Some(v) {
            self.any_nodata = true;
            f32::NAN
        } else {
            self.any_valid = true;
            if v < self.min {
                self.min = v;
            }
            if v > self.max {
                self.max = v;
            }
            v
        }
    }
}

impl Default for F32Stats {
    fn default() -> Self {
        Self::EMPTY
    }
}

#[inline]
fn validate_dst_len(dst_len: usize, needed: usize) -> Result<()> {
    if dst_len < needed {
        return Err(Error::BufferTooSmall {
            buffer: BufferRole::Output,
            needed,
            got: dst_len,
        });
    }
    Ok(())
}

#[inline]
fn validate_src_len(src_len: usize, needed: usize) -> Result<()> {
    if src_len < needed {
        return Err(Error::BufferTooSmall {
            buffer: BufferRole::Input,
            needed,
            got: src_len,
        });
    }
    Ok(())
}

// ============================================================================
// Portable SIMD f32 stats primitives (AVX2, NEON, WASM simd128)
// ============================================================================

#[cfg(all(target_arch = "x86_64", not(deltiff_force_scalar)))]
mod simd_f32 {
    use core::arch::x86_64::*;

    #[derive(Clone, Copy)]
    pub(super) struct State {
        v_min: __m256,
        v_max: __m256,
        v_any_valid: __m256,
        v_any_nodata: __m256,
        v_nd: __m256,
        v_nan: __m256,
        all_ones: __m256,
        has_nd: bool,
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn init(finite_nodata: Option<f32>) -> State {
        State {
            v_min: _mm256_set1_ps(f32::INFINITY),
            v_max: _mm256_set1_ps(f32::NEG_INFINITY),
            v_any_valid: _mm256_setzero_ps(),
            v_any_nodata: _mm256_setzero_ps(),
            v_nd: _mm256_set1_ps(finite_nodata.unwrap_or(0.0)),
            v_nan: _mm256_set1_ps(f32::NAN),
            all_ones: _mm256_castsi256_ps(_mm256_set1_epi32(-1)),
            has_nd: finite_nodata.is_some(),
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn update(fv: __m256, st: &mut State) -> __m256 {
        let not_nan = _mm256_cmp_ps::<_CMP_ORD_Q>(fv, fv);
        let valid = if st.has_nd {
            _mm256_andnot_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(fv, st.v_nd), not_nan)
        } else {
            not_nan
        };
        st.v_any_valid = _mm256_or_ps(st.v_any_valid, valid);
        st.v_any_nodata = _mm256_or_ps(st.v_any_nodata, _mm256_andnot_ps(valid, st.all_ones));
        st.v_min = _mm256_min_ps(st.v_min, _mm256_blendv_ps(st.v_min, fv, valid));
        st.v_max = _mm256_max_ps(st.v_max, _mm256_blendv_ps(st.v_max, fv, valid));
        _mm256_blendv_ps(st.v_nan, fv, valid)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn reduce(st: &State, out: &mut super::F32Stats) {
        // SAFETY: AVX2 is enabled on this function (caller contract); `_mm256_storeu_ps` writes 8 `f32`s into the 8-element stack arrays `mn`/`mx`, unaligned stores permitted.
        unsafe {
            if _mm256_movemask_ps(st.v_any_valid) != 0 {
                out.any_valid = true;
                let mut mn = [0.0f32; 8];
                let mut mx = [0.0f32; 8];
                _mm256_storeu_ps(mn.as_mut_ptr(), st.v_min);
                _mm256_storeu_ps(mx.as_mut_ptr(), st.v_max);
                for k in 0..8 {
                    if mn[k] < out.min {
                        out.min = mn[k];
                    }
                    if mx[k] > out.max {
                        out.max = mx[k];
                    }
                }
            }
            if _mm256_movemask_ps(st.v_any_nodata) != 0 {
                out.any_nodata = true;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn decode_p2_f32_le(
        src: &[u8],
        w: usize,
        h: usize,
        dst: &mut [f32],
        finite_nodata: Option<f32>,
    ) -> super::F32Stats {
        // SAFETY: AVX2 is enabled on this function (caller contract). Caller guarantees `src.len() >= w * h * 4` and `dst.len() >= w * h`, so row pointers `y * row_bytes` / `y * w` stay in bounds and each `x + 8 <= w` iteration reads 32 bytes and writes 8 `f32`s within the row; all loads/stores are unaligned (`loadu`/`storeu`).
        unsafe {
            let mut st = init(finite_nodata);
            let mut out_stats = super::F32Stats::EMPTY;
            let row_bytes = w * 4;

            for y in 0..h {
                let s_row = src.as_ptr().add(y * row_bytes);
                let d_row = dst.as_mut_ptr().add(y * w);
                let mut carry = _mm256_setzero_si256();
                let mut x = 0usize;

                while x + 8 <= w {
                    // SAFETY: `x + 8 <= w` bounds 32-byte unaligned load/store.
                    let mut v = _mm256_loadu_si256(s_row.add(x * 4) as *const __m256i);
                    v = _mm256_add_epi32(v, _mm256_slli_si256::<4>(v));
                    v = _mm256_add_epi32(v, _mm256_slli_si256::<8>(v));
                    let hi_carry =
                        _mm256_shuffle_epi32::<0xFF>(_mm256_permute2x128_si256::<0x08>(v, v));
                    v = _mm256_add_epi32(v, hi_carry);
                    let bcast =
                        _mm256_shuffle_epi32::<0xFF>(_mm256_permute2x128_si256::<0x11>(v, v));
                    let sum = _mm256_add_epi32(v, carry);
                    carry = _mm256_add_epi32(carry, bcast);
                    let fv = update(_mm256_castsi256_ps(sum), &mut st);
                    // SAFETY: `x + 8 <= w` bounds 8 writable `f32`s at `d_row.add(x)`.
                    _mm256_storeu_ps(d_row.add(x), fv);
                    x += 8;
                }

                if x < w {
                    let mut acc = _mm_cvtsi128_si32(_mm256_castsi256_si128(carry)) as u32;
                    while x < w {
                        let off = y * row_bytes + x * 4;
                        let d = u32::from_le_bytes([
                            src[off],
                            src[off + 1],
                            src[off + 2],
                            src[off + 3],
                        ]);
                        acc = acc.wrapping_add(d);
                        let v = out_stats.record_checked(f32::from_bits(acc), finite_nodata);
                        dst[y * w + x] = v;
                        x += 1;
                    }
                }
            }

            reduce(&st, &mut out_stats);
            out_stats
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn deinterleave_plane_48(p: *const u8) -> (__m128i, __m128i, __m128i) {
        // SAFETY: AVX2 (and thus SSSE3) is enabled on this function; caller guarantees `p` points to at least 48 readable bytes; loads are unaligned (`loadu`).
        unsafe {
            let a = _mm_loadu_si128(p as *const __m128i);
            let b = _mm_loadu_si128(p.add(16) as *const __m128i);
            let c = _mm_loadu_si128(p.add(32) as *const __m128i);

            let sh_a0 = _mm_setr_epi8(0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
            let sh_b0 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14, -1, -1, -1, -1, -1);
            let sh_c0 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 4, 7, 10, 13);
            let c0 = _mm_or_si128(
                _mm_or_si128(_mm_shuffle_epi8(a, sh_a0), _mm_shuffle_epi8(b, sh_b0)),
                _mm_shuffle_epi8(c, sh_c0),
            );

            let sh_a1 = _mm_setr_epi8(1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
            let sh_b1 = _mm_setr_epi8(-1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1);
            let sh_c1 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14);
            let c1 = _mm_or_si128(
                _mm_or_si128(_mm_shuffle_epi8(a, sh_a1), _mm_shuffle_epi8(b, sh_b1)),
                _mm_shuffle_epi8(c, sh_c1),
            );

            let sh_a2 = _mm_setr_epi8(2, 5, 8, 11, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
            let sh_b2 = _mm_setr_epi8(-1, -1, -1, -1, -1, 1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1);
            let sh_c2 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15);
            let c2 = _mm_or_si128(
                _mm_or_si128(_mm_shuffle_epi8(a, sh_a2), _mm_shuffle_epi8(b, sh_b2)),
                _mm_shuffle_epi8(c, sh_c2),
            );

            (c0, c1, c2)
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn transpose_store_16_stats(bytes: [__m128i; 4], dst_p: *mut f32, st: &mut State) {
        // SAFETY: AVX2 is enabled on this function; caller guarantees `dst_p` points to at least 16 writable `f32`s; stores are unaligned (`storeu`).
        unsafe {
            let [b0, b1, b2, b3] = bytes;
            let lo01 = _mm_unpacklo_epi8(b0, b1);
            let hi01 = _mm_unpackhi_epi8(b0, b1);
            let lo23 = _mm_unpacklo_epi8(b2, b3);
            let hi23 = _mm_unpackhi_epi8(b2, b3);

            let f0 = _mm_castsi128_ps(_mm_unpacklo_epi16(lo01, lo23));
            let f1 = _mm_castsi128_ps(_mm_unpackhi_epi16(lo01, lo23));
            let f2 = _mm_castsi128_ps(_mm_unpacklo_epi16(hi01, hi23));
            let f3 = _mm_castsi128_ps(_mm_unpackhi_epi16(hi01, hi23));

            let v0 = update(
                _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(f0), f1),
                st,
            );
            let v1 = update(
                _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(f2), f3),
                st,
            );
            _mm256_storeu_ps(dst_p, v0);
            _mm256_storeu_ps(dst_p.add(8), v1);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn decode_p3_f32_1b(
        raw: &mut [u8],
        w: usize,
        h: usize,
        dst: &mut [f32],
        finite_nodata: Option<f32>,
    ) -> super::F32Stats {
        // SAFETY: AVX2 is enabled on this function (caller contract). `row` is exactly `4 * w` bytes, so plane pointers `p0..p3` (offsets `0, w, 2w, 3w`) plus `x + 32 <= w` stay inside `row`; the stride-1 prefix sum touches `ptr.add(i)..+16` with `i + 16 <= row_bytes`; `dst_row` has `w` elements so `d_ptr.add(x..x + 32)` is in bounds. Loads/stores are unaligned.
        unsafe {
            let mut st = init(finite_nodata);
            let mut out_stats = super::F32Stats::EMPTY;
            let row_bytes = w * 4;

            for y in 0..h {
                let row = &mut raw[y * row_bytes..(y + 1) * row_bytes];
                // Prefix-sum stride 1
                let mut carry = crate::simd::decode::carry1_zero();
                let ptr = row.as_mut_ptr();
                let mut i = 0usize;
                while i + 16 <= row_bytes {
                    crate::simd::decode::prefix_sum_u8_stride1_16(ptr.add(i), &mut carry);
                    i += 16;
                }
                if i < row_bytes {
                    let mut acc = if i > 0 { row[i - 1] } else { 0 };
                    for b in &mut row[i..] {
                        acc = acc.wrapping_add(*b);
                        *b = acc;
                    }
                }

                let p0 = row.as_ptr();
                let p1 = p0.add(w);
                let p2 = p0.add(2 * w);
                let p3 = p0.add(3 * w);
                let dst_row = &mut dst[y * w..(y + 1) * w];
                let d_ptr = dst_row.as_mut_ptr();
                let mut x = 0usize;

                while x + 32 <= w {
                    let b0 = _mm256_loadu_si256(p3.add(x) as *const __m256i);
                    let b1 = _mm256_loadu_si256(p2.add(x) as *const __m256i);
                    let b2 = _mm256_loadu_si256(p1.add(x) as *const __m256i);
                    let b3 = _mm256_loadu_si256(p0.add(x) as *const __m256i);

                    let lo01 = _mm256_unpacklo_epi8(b0, b1);
                    let hi01 = _mm256_unpackhi_epi8(b0, b1);
                    let lo23 = _mm256_unpacklo_epi8(b2, b3);
                    let hi23 = _mm256_unpackhi_epi8(b2, b3);

                    let ll = _mm256_unpacklo_epi16(lo01, lo23);
                    let lh = _mm256_unpackhi_epi16(lo01, lo23);
                    let hl = _mm256_unpacklo_epi16(hi01, hi23);
                    let hh = _mm256_unpackhi_epi16(hi01, hi23);

                    let f0 = update(
                        _mm256_castsi256_ps(_mm256_permute2x128_si256::<0x20>(ll, lh)),
                        &mut st,
                    );
                    let f1 = update(
                        _mm256_castsi256_ps(_mm256_permute2x128_si256::<0x20>(hl, hh)),
                        &mut st,
                    );
                    let f2 = update(
                        _mm256_castsi256_ps(_mm256_permute2x128_si256::<0x31>(ll, lh)),
                        &mut st,
                    );
                    let f3 = update(
                        _mm256_castsi256_ps(_mm256_permute2x128_si256::<0x31>(hl, hh)),
                        &mut st,
                    );

                    _mm256_storeu_ps(d_ptr.add(x), f0);
                    _mm256_storeu_ps(d_ptr.add(x + 8), f1);
                    _mm256_storeu_ps(d_ptr.add(x + 16), f2);
                    _mm256_storeu_ps(d_ptr.add(x + 24), f3);
                    x += 32;
                }
                while x < w {
                    let v_raw =
                        f32::from_le_bytes([row[3 * w + x], row[2 * w + x], row[w + x], row[x]]);
                    dst_row[x] = out_stats.record_checked(v_raw, finite_nodata);
                    x += 1;
                }
            }

            reduce(&st, &mut out_stats);
            out_stats
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn decode_p3_f32_3b(
        raw: &mut [u8],
        w: usize,
        h: usize,
        dst0: &mut [f32],
        dst1: &mut [f32],
        dst2: &mut [f32],
        finite_nodata: Option<f32>,
    ) -> [super::F32Stats; 3] {
        // SAFETY: AVX2 is enabled on this function (caller contract). `row` is `4 * spr` bytes with `spr = 3 * w`, so plane pointers `p0..p3` plus `x * 3 + 48 <= spr` (from `x + 16 <= w`) stay inside `row`; the stride-3 prefix sum reads `STRIDE3_READ_BYTES` at `i` only when that fits in `row_bytes`. Caller guarantees each `dstN.len() >= w * h`, so `dN.add(x..x + 16)` is in bounds. Loads/stores are unaligned.
        unsafe {
            let mut states = [init(finite_nodata); 3];
            let mut out_stats = [super::F32Stats::EMPTY; 3];
            let spr = w * 3;
            let row_bytes = spr * 4;

            for y in 0..h {
                let row = &mut raw[y * row_bytes..(y + 1) * row_bytes];
                let mut carry = crate::simd::decode::carry3_zero();
                let ptr = row.as_mut_ptr();
                let mut i = 0usize;
                while i + crate::simd::decode::STRIDE3_READ_BYTES <= row_bytes {
                    crate::simd::decode::prefix_sum_u8_stride3_chunk(ptr.add(i), &mut carry);
                    i += crate::simd::decode::STRIDE3_ADVANCE_BYTES;
                }
                if i < row_bytes {
                    let mut idx = i.max(3);
                    while idx < row_bytes {
                        row[idx] = row[idx].wrapping_add(row[idx - 3]);
                        idx += 1;
                    }
                }

                let p0 = row.as_ptr();
                let p1 = p0.add(spr);
                let p2 = p0.add(2 * spr);
                let p3 = p0.add(3 * spr);
                let row_off = y * w;
                let d0 = dst0.as_mut_ptr().add(row_off);
                let d1 = dst1.as_mut_ptr().add(row_off);
                let d2 = dst2.as_mut_ptr().add(row_off);
                let mut x = 0usize;

                while x + 16 <= w {
                    let off = x * 3;
                    let a3 = deinterleave_plane_48(p3.add(off));
                    let a2 = deinterleave_plane_48(p2.add(off));
                    let a1 = deinterleave_plane_48(p1.add(off));
                    let a0 = deinterleave_plane_48(p0.add(off));
                    transpose_store_16_stats([a3.0, a2.0, a1.0, a0.0], d0.add(x), &mut states[0]);
                    transpose_store_16_stats([a3.1, a2.1, a1.1, a0.1], d1.add(x), &mut states[1]);
                    transpose_store_16_stats([a3.2, a2.2, a1.2, a0.2], d2.add(x), &mut states[2]);
                    x += 16;
                }
                while x < w {
                    let base = x * 3;
                    let v0 = f32::from_le_bytes([
                        row[3 * spr + base],
                        row[2 * spr + base],
                        row[spr + base],
                        row[base],
                    ]);
                    let v1 = f32::from_le_bytes([
                        row[3 * spr + base + 1],
                        row[2 * spr + base + 1],
                        row[spr + base + 1],
                        row[base + 1],
                    ]);
                    let v2 = f32::from_le_bytes([
                        row[3 * spr + base + 2],
                        row[2 * spr + base + 2],
                        row[spr + base + 2],
                        row[base + 2],
                    ]);
                    dst0[row_off + x] = out_stats[0].record_checked(v0, finite_nodata);
                    dst1[row_off + x] = out_stats[1].record_checked(v1, finite_nodata);
                    dst2[row_off + x] = out_stats[2].record_checked(v2, finite_nodata);
                    x += 1;
                }
            }

            for b in 0..3 {
                reduce(&states[b], &mut out_stats[b]);
            }
            out_stats
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn copy_f32_le_with_stats(
        src: &[u8],
        dst: &mut [f32],
        finite_nodata: Option<f32>,
    ) -> super::F32Stats {
        // SAFETY: AVX2 is enabled on this function (caller contract). Caller guarantees `src.len() >= dst.len() * 4`, so with `n = dst.len()` every `s_ptr.add(i..i + 8k)` read and `d_ptr.add(..)` write is in bounds; `_mm256_loadu_ps`/`_mm256_storeu_ps` have no alignment requirement, so the `u8 -> f32` pointer cast is sound.
        unsafe {
            let mut st = init(finite_nodata);
            let mut out_stats = super::F32Stats::EMPTY;
            let n = dst.len();
            let s_ptr = src.as_ptr() as *const f32;
            let d_ptr = dst.as_mut_ptr();
            let mut i = 0usize;
            while i + 32 <= n {
                let f0 = update(_mm256_loadu_ps(s_ptr.add(i)), &mut st);
                let f1 = update(_mm256_loadu_ps(s_ptr.add(i + 8)), &mut st);
                let f2 = update(_mm256_loadu_ps(s_ptr.add(i + 16)), &mut st);
                let f3 = update(_mm256_loadu_ps(s_ptr.add(i + 24)), &mut st);
                _mm256_storeu_ps(d_ptr.add(i), f0);
                _mm256_storeu_ps(d_ptr.add(i + 8), f1);
                _mm256_storeu_ps(d_ptr.add(i + 16), f2);
                _mm256_storeu_ps(d_ptr.add(i + 24), f3);
                i += 32;
            }
            while i + 8 <= n {
                let f0 = update(_mm256_loadu_ps(s_ptr.add(i)), &mut st);
                _mm256_storeu_ps(d_ptr.add(i), f0);
                i += 8;
            }
            reduce(&st, &mut out_stats);
            while i < n {
                let off = i * 4;
                let v = f32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]]);
                dst[i] = out_stats.record_checked(v, finite_nodata);
                i += 1;
            }
            out_stats
        }
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little",
    not(deltiff_force_scalar)
))]
mod simd_f32 {
    use core::arch::aarch64::*;

    #[derive(Clone, Copy)]
    pub(super) struct State {
        v_min: float32x4_t,
        v_max: float32x4_t,
        v_any_valid: uint32x4_t,
        v_any_nodata: uint32x4_t,
        v_nd: float32x4_t,
        v_nan: float32x4_t,
        has_nd: bool,
    }

    #[inline(always)]
    pub(super) unsafe fn init(finite_nodata: Option<f32>) -> State {
        // SAFETY: NEON is statically enabled (`target_feature = "neon"` cfg on this module); register-only splat intrinsics.
        unsafe {
            State {
                v_min: vdupq_n_f32(f32::INFINITY),
                v_max: vdupq_n_f32(f32::NEG_INFINITY),
                v_any_valid: vdupq_n_u32(0),
                v_any_nodata: vdupq_n_u32(0),
                v_nd: vdupq_n_f32(finite_nodata.unwrap_or(0.0)),
                v_nan: vdupq_n_f32(f32::NAN),
                has_nd: finite_nodata.is_some(),
            }
        }
    }

    #[inline(always)]
    pub(super) unsafe fn update(fv: float32x4_t, st: &mut State) -> float32x4_t {
        // SAFETY: NEON is statically enabled (`target_feature = "neon"` cfg on this module); register-only compare/select/min/max intrinsics.
        unsafe {
            let not_nan = vceqq_f32(fv, fv);
            let valid = if st.has_nd {
                vbicq_u32(not_nan, vceqq_f32(fv, st.v_nd))
            } else {
                not_nan
            };
            st.v_any_valid = vorrq_u32(st.v_any_valid, valid);
            st.v_any_nodata = vorrq_u32(st.v_any_nodata, vmvnq_u32(valid));
            st.v_min = vminq_f32(st.v_min, vbslq_f32(valid, fv, st.v_min));
            st.v_max = vmaxq_f32(st.v_max, vbslq_f32(valid, fv, st.v_max));
            vbslq_f32(valid, fv, st.v_nan)
        }
    }

    #[inline(always)]
    pub(super) unsafe fn reduce(st: &State, out: &mut super::F32Stats) {
        // SAFETY: NEON is statically enabled (`target_feature = "neon"` cfg on this module); register-only horizontal reductions.
        unsafe {
            if vmaxvq_u32(st.v_any_valid) != 0 {
                out.any_valid = true;
                let m = vminvq_f32(st.v_min);
                if m < out.min {
                    out.min = m;
                }
                let x = vmaxvq_f32(st.v_max);
                if x > out.max {
                    out.max = x;
                }
            }
            if vmaxvq_u32(st.v_any_nodata) != 0 {
                out.any_nodata = true;
            }
        }
    }

    #[inline]
    pub(super) unsafe fn copy_f32_le_with_stats(
        src: &[u8],
        dst: &mut [f32],
        finite_nodata: Option<f32>,
    ) -> super::F32Stats {
        // SAFETY: NEON is statically enabled (module cfg). Caller guarantees `src.len() >= dst.len() * 4`, so with `n = dst.len()` every `s_ptr.add(i..i + 4k)` read and `d_ptr.add(..)` write is in bounds. `vld1q_f32`/`vst1q_f32` lower to `ld1`/`st1`, which AArch64 permits on unaligned addresses in normal memory, and the little-endian cfg gate makes the `u8 -> f32` reinterpretation match LE samples.
        unsafe {
            let mut st = init(finite_nodata);
            let mut out_stats = super::F32Stats::EMPTY;
            let n = dst.len();
            let s_ptr = src.as_ptr() as *const f32;
            let d_ptr = dst.as_mut_ptr();
            let mut i = 0usize;
            while i + 16 <= n {
                let f0 = update(vld1q_f32(s_ptr.add(i)), &mut st);
                let f1 = update(vld1q_f32(s_ptr.add(i + 4)), &mut st);
                let f2 = update(vld1q_f32(s_ptr.add(i + 8)), &mut st);
                let f3 = update(vld1q_f32(s_ptr.add(i + 12)), &mut st);
                vst1q_f32(d_ptr.add(i), f0);
                vst1q_f32(d_ptr.add(i + 4), f1);
                vst1q_f32(d_ptr.add(i + 8), f2);
                vst1q_f32(d_ptr.add(i + 12), f3);
                i += 16;
            }
            while i + 4 <= n {
                let f0 = update(vld1q_f32(s_ptr.add(i)), &mut st);
                vst1q_f32(d_ptr.add(i), f0);
                i += 4;
            }
            reduce(&st, &mut out_stats);
            while i < n {
                let off = i * 4;
                let v = f32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]]);
                dst[i] = out_stats.record_checked(v, finite_nodata);
                i += 1;
            }
            out_stats
        }
    }

    #[inline]
    pub(super) unsafe fn decode_p2_f32_le(
        src: &[u8],
        w: usize,
        h: usize,
        dst: &mut [f32],
        finite_nodata: Option<f32>,
    ) -> super::F32Stats {
        // SAFETY: NEON is statically enabled (module cfg). Caller guarantees `src.len() >= w * h * 4` and `dst.len() >= w * h`, so row pointers and each `x + 4 <= w` 16-byte load / 4-`f32` store stay in bounds. AArch64 `ld1`/`st1` tolerate unaligned addresses in normal memory, and the little-endian cfg gate makes the lane interpretation match LE samples.
        unsafe {
            let mut st = init(finite_nodata);
            let mut out_stats = super::F32Stats::EMPTY;
            let row_bytes = w * 4;
            let zero = vdupq_n_u32(0);

            for y in 0..h {
                let s_row = src.as_ptr().add(y * row_bytes);
                let d_row = dst.as_mut_ptr().add(y * w);
                let mut carry = vdupq_n_u32(0);
                let mut x = 0usize;
                while x + 4 <= w {
                    let mut v = vld1q_u32(s_row.add(x * 4) as *const u32);
                    v = vaddq_u32(v, vextq_u32(zero, v, 3));
                    v = vaddq_u32(v, vextq_u32(zero, v, 2));
                    let sum = vaddq_u32(v, carry);
                    carry = vdupq_laneq_u32::<3>(sum);
                    let fv = update(vreinterpretq_f32_u32(sum), &mut st);
                    vst1q_f32(d_row.add(x), fv);
                    x += 4;
                }
                if x < w {
                    let mut acc = vgetq_lane_u32::<0>(carry);
                    while x < w {
                        let off = y * row_bytes + x * 4;
                        let d = u32::from_le_bytes([
                            src[off],
                            src[off + 1],
                            src[off + 2],
                            src[off + 3],
                        ]);
                        acc = acc.wrapping_add(d);
                        dst[y * w + x] =
                            out_stats.record_checked(f32::from_bits(acc), finite_nodata);
                        x += 1;
                    }
                }
            }
            reduce(&st, &mut out_stats);
            out_stats
        }
    }
}

/// Copy little-endian `f32` samples from `src` to `dst`, normalizing `nodata`/`NaN` to `f32::NAN`
/// and accumulating [`F32Stats`] in a single SIMD pass.
pub fn copy_f32_le_with_stats(
    src: &[u8],
    dst: &mut [f32],
    nodata: Option<f32>,
) -> Result<F32Stats> {
    let needed = dst.len().checked_mul(4).ok_or(Error::LayoutOverflow)?;
    validate_src_len(src.len(), needed)?;
    let finite_nodata = nodata.filter(|v| !v.is_nan());
    if dst.is_empty() {
        return Ok(F32Stats::EMPTY);
    }

    #[cfg(all(target_arch = "x86_64", not(deltiff_force_scalar)))]
    if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 and `src.len() >= dst.len() * 4`.
        return Ok(unsafe { simd_f32::copy_f32_le_with_stats(src, dst, finite_nodata) });
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little",
        not(deltiff_force_scalar)
    ))]
    {
        // SAFETY: `target_feature = "neon"` is enabled and `src.len() >= dst.len() * 4`.
        return Ok(unsafe { simd_f32::copy_f32_le_with_stats(src, dst, finite_nodata) });
    }

    #[allow(unreachable_code)]
    {
        let mut stats = F32Stats::EMPTY;
        for (i, slot) in dst.iter_mut().enumerate() {
            let off = i * 4;
            let v = f32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]]);
            *slot = stats.record_checked(v, finite_nodata);
        }
        Ok(stats)
    }
}

/// Out-of-place, register-fused single-band `f32` Predictor 2 decode + nodata/min/max stats.
pub fn decode_f32_predictor2_with_stats(
    src: &[u8],
    layout: Layout,
    order: ByteOrder,
    nodata: Option<f32>,
    dst: &mut [f32],
) -> Result<F32Stats> {
    if layout.samples_per_pixel() != 1 {
        return Err(Error::UnsupportedSamplesPerPixel {
            got: layout.samples_per_pixel(),
        });
    }
    let pixels = layout
        .width()
        .checked_mul(layout.height())
        .ok_or(Error::LayoutOverflow)?;
    let needed_src = pixels.checked_mul(4).ok_or(Error::LayoutOverflow)?;
    validate_src_len(src.len(), needed_src)?;
    validate_dst_len(dst.len(), pixels)?;
    let finite_nodata = nodata.filter(|v| !v.is_nan());
    if pixels == 0 {
        return Ok(F32Stats::EMPTY);
    }

    let w = layout.width();
    let h = layout.height();

    if order == ByteOrder::Little {
        #[cfg(all(target_arch = "x86_64", not(deltiff_force_scalar)))]
        if has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 and lengths checked above.
            return Ok(unsafe {
                simd_f32::decode_p2_f32_le(src, w, h, &mut dst[..pixels], finite_nodata)
            });
        }
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little",
            not(deltiff_force_scalar)
        ))]
        {
            // SAFETY: `target_feature = "neon"` is enabled and lengths checked above.
            return Ok(unsafe {
                simd_f32::decode_p2_f32_le(src, w, h, &mut dst[..pixels], finite_nodata)
            });
        }
    }

    let mut stats = F32Stats::EMPTY;
    for y in 0..h {
        let mut acc = 0u32;
        for x in 0..w {
            let off = (y * w + x) * 4;
            let bytes = [src[off], src[off + 1], src[off + 2], src[off + 3]];
            let delta = match order {
                ByteOrder::Little => u32::from_le_bytes(bytes),
                ByteOrder::Big => u32::from_be_bytes(bytes),
            };
            acc = acc.wrapping_add(delta);
            dst[y * w + x] = stats.record_checked(f32::from_bits(acc), finite_nodata);
        }
    }
    Ok(stats)
}

/// Row-wise `f32` Predictor 3 decode directly into planar per-band slices + [`F32Stats`].
pub fn decode_f32_predictor3_to_planar_with_stats(
    raw: &mut [u8],
    layout: Layout,
    nodata: Option<f32>,
    dst_bands: &mut [&mut [f32]],
    stats: &mut [F32Stats],
) -> Result<()> {
    let bands = layout.samples_per_pixel();
    let pixels = layout
        .width()
        .checked_mul(layout.height())
        .ok_or(Error::LayoutOverflow)?;
    let spr = layout
        .width()
        .checked_mul(bands)
        .ok_or(Error::LayoutOverflow)?;
    let row_bytes = spr.checked_mul(4).ok_or(Error::LayoutOverflow)?;
    let needed_raw = row_bytes
        .checked_mul(layout.height())
        .ok_or(Error::LayoutOverflow)?;
    validate_src_len(raw.len(), needed_raw)?;
    if dst_bands.len() < bands || stats.len() < bands {
        return Err(Error::BufferTooSmall {
            buffer: BufferRole::Output,
            needed: bands,
            got: dst_bands.len().min(stats.len()),
        });
    }
    // Validate every band before touching any caller-owned output: an error must leave
    // `raw`, `dst_bands` and `stats` unmodified.
    for dst in &dst_bands[..bands] {
        validate_dst_len(dst.len(), pixels)?;
    }
    stats[..bands].fill(F32Stats::EMPTY);
    let finite_nodata = nodata.filter(|v| !v.is_nan());
    if pixels == 0 {
        return Ok(());
    }

    let w = layout.width();
    let h = layout.height();

    #[cfg(all(target_arch = "x86_64", not(deltiff_force_scalar)))]
    if has_avx2() {
        if bands == 1 {
            // SAFETY: `has_avx2()` verified AVX2 and buffer lengths checked above.
            stats[0] = unsafe {
                simd_f32::decode_p3_f32_1b(raw, w, h, &mut dst_bands[0][..pixels], finite_nodata)
            };
            return Ok(());
        } else if bands == 3 {
            let (first, rest) = dst_bands.split_at_mut(1);
            let (second, third) = rest.split_at_mut(1);
            // SAFETY: `has_avx2()` verified AVX2 and buffer lengths checked above.
            let s = unsafe {
                simd_f32::decode_p3_f32_3b(
                    raw,
                    w,
                    h,
                    &mut first[0][..pixels],
                    &mut second[0][..pixels],
                    &mut third[0][..pixels],
                    finite_nodata,
                )
            };
            stats[0] = s[0];
            stats[1] = s[1];
            stats[2] = s[2];
            return Ok(());
        }
    }

    if bands == 1 {
        // Reuse the row codec's SIMD unshuffle. Reduce while the row is hot.
        let codec = crate::predictor3::RowCodec::new(layout);
        let mut acc = F32Stats::EMPTY;
        for (row, dst) in raw[..needed_raw]
            .chunks_exact_mut(row_bytes)
            .zip(dst_bands[0][..pixels].chunks_exact_mut(w))
        {
            codec.decode_row_to_planar_in_place(row, dst)?;
            for sample in dst {
                *sample = acc.record_checked(*sample, finite_nodata);
            }
        }
        stats[0] = acc;
        return Ok(());
    }
    let simd = crate::rows::SimdToken::detect();
    for y in 0..h {
        let row = &mut raw[y * row_bytes..(y + 1) * row_bytes];
        crate::predictor3::prefix_sum_bytes(row, bands, simd);
        let row_off = y * w;
        if bands == 4 {
            let planes = [
                &row[..spr],
                &row[spr..2 * spr],
                &row[2 * spr..3 * spr],
                &row[3 * spr..4 * spr],
            ];
            let (d0, rest) = dst_bands.split_at_mut(1);
            let (d1, rest) = rest.split_at_mut(1);
            let (d2, d3) = rest.split_at_mut(1);
            crate::rows::unshuffle_row_f32_stride4(
                planes,
                [
                    &mut d0[0][row_off..row_off + w],
                    &mut d1[0][row_off..row_off + w],
                    &mut d2[0][row_off..row_off + w],
                    &mut d3[0][row_off..row_off + w],
                ],
                simd,
            );
        } else {
            for (b, dst) in dst_bands[..bands].iter_mut().enumerate() {
                for (x, out) in dst[row_off..row_off + w].iter_mut().enumerate() {
                    let idx = x * bands + b;
                    *out = f32::from_le_bytes([
                        row[3 * spr + idx],
                        row[2 * spr + idx],
                        row[spr + idx],
                        row[idx],
                    ]);
                }
            }
        }
        // Reduce each band's row while it is hot, over contiguous samples.
        for (dst, st) in dst_bands[..bands].iter_mut().zip(stats.iter_mut()) {
            for sample in &mut dst[row_off..row_off + w] {
                *sample = st.record_checked(*sample, finite_nodata);
            }
        }
    }
    Ok(())
}

#[cfg(all(test, target_arch = "aarch64"))]
mod neon_gate_tests {
    use super::*;

    /// AArch64 targets without the `neon` feature (e.g. `aarch64-unknown-none-softfloat`)
    /// must compile and execute scalar fallbacks for `stats::*` without invoking NEON.
    #[cfg(not(target_feature = "neon"))]
    #[test]
    fn no_neon_feature_uses_scalar_stats_paths() {
        let vals = [1.0f32, -2.5, -9999.0, 4.25, f32::NAN, 7.5];
        let mut src = [0u8; 24];
        for (i, v) in vals.iter().enumerate() {
            src[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        let mut dst = [0.0f32; 6];
        let st = copy_f32_le_with_stats(&src, &mut dst, Some(-9999.0)).unwrap();
        assert!(st.any_valid && st.any_nodata);
        assert_eq!(st.min, -2.5);
        assert_eq!(st.max, 7.5);
        assert!(dst[2].is_nan() && dst[4].is_nan());

        // Predictor 2 delta-encoded stream for `[1.0, 2.0, 3.0, 4.0, 5.0]`
        let raw = [1.0f32, 2.0, 3.0, 4.0, 5.0];
        let mut p2_src = [0u8; 20];
        let mut prev = 0u32;
        for (i, &v) in raw.iter().enumerate() {
            let bits = v.to_bits();
            let delta = bits.wrapping_sub(prev);
            prev = bits;
            p2_src[i * 4..(i + 1) * 4].copy_from_slice(&delta.to_le_bytes());
        }
        let mut p2_dst = [0.0f32; 5];
        let layout = Layout::new(5, 1, 1).unwrap();
        let st2 =
            decode_f32_predictor2_with_stats(&p2_src, layout, ByteOrder::Little, None, &mut p2_dst)
                .unwrap();
        assert_eq!(p2_dst, raw);
        assert!(st2.any_valid && !st2.any_nodata);
        assert_eq!(st2.min, 1.0);
        assert_eq!(st2.max, 5.0);
    }

    #[cfg(target_feature = "neon")]
    #[test]
    fn neon_feature_stats_match_expected_results() {
        let vals = [1.0f32, -2.5, -9999.0, 4.25, f32::NAN, 7.5];
        let mut src = [0u8; 24];
        for (i, v) in vals.iter().enumerate() {
            src[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        let mut dst = [0.0f32; 6];
        let st = copy_f32_le_with_stats(&src, &mut dst, Some(-9999.0)).unwrap();
        assert!(st.any_valid && st.any_nodata);
        assert_eq!(st.min, -2.5);
        assert_eq!(st.max, 7.5);
        assert!(dst[2].is_nan() && dst[4].is_nan());
    }
}

#[cfg(test)]
mod multiband_p3_unit_tests {
    use super::*;
    use std::vec;
    use std::vec::Vec;

    #[test]
    fn multiband_predictor3_stats_runs_in_lib_for_wasm_and_miri() {
        for bands in [2usize, 3, 4, 5] {
            let width = 19usize;
            let height = 2usize;
            let layout = Layout::new(width, height, bands).unwrap();
            let row_samples = width * bands;
            let row_bytes = row_samples * 4;
            let mut src = vec![0u8; row_bytes * height];
            let mut expected = vec![vec![0.0f32; width * height]; bands];
            for y in 0..height {
                let mut shuffled = vec![0u8; row_bytes];
                for x in 0..width {
                    for (b, exp_band) in expected.iter_mut().enumerate() {
                        let v = ((y * 100 + x * 3 + b) as f32) * 0.25 - 2.0;
                        exp_band[y * width + x] = v;
                        let be = v.to_be_bytes();
                        let s = x * bands + b;
                        for plane in 0..4 {
                            shuffled[plane * row_samples + s] = be[plane];
                        }
                    }
                }
                let dst_row = &mut src[y * row_bytes..(y + 1) * row_bytes];
                for i in 0..row_bytes {
                    dst_row[i] = if i < bands {
                        shuffled[i]
                    } else {
                        shuffled[i].wrapping_sub(shuffled[i - bands])
                    };
                }
            }
            let mut out = vec![vec![0.0f32; width * height]; bands];
            let mut refs: Vec<&mut [f32]> = out.iter_mut().map(|v| v.as_mut_slice()).collect();
            let mut stats = vec![F32Stats::EMPTY; bands];
            decode_f32_predictor3_to_planar_with_stats(
                &mut src, layout, None, &mut refs, &mut stats,
            )
            .unwrap();
            for b in 0..bands {
                assert_eq!(out[b], expected[b], "bands={bands} b={b}");
                assert!(stats[b].any_valid && !stats[b].any_nodata);
            }
        }
    }
}
