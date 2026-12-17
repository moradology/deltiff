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

/// Per-band validity and extrema accumulated during an `f32` decode pass.
/// NaNs and samples equal to the configured nodata value are excluded.
/// Both infinities are valid unless they match that value.
/// When both zero signs occur, minima prefer `-0.0` and maxima prefer `+0.0`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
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

    /// Combine another tile's statistics for this band into this accumulator.
    /// Tiles with no valid samples contribute only their nodata flag.
    #[must_use]
    pub fn merge(mut self, other: Self) -> Self {
        self.any_nodata |= other.any_nodata;
        if other.any_valid {
            if self.any_valid {
                self.merge_extrema(other.min, other.max);
            } else {
                self.min = other.min;
                self.max = other.max;
                self.any_valid = true;
            }
        }
        self
    }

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
    fn merge_extrema(&mut self, min: f32, max: f32) {
        if min.total_cmp(&self.min).is_lt() {
            self.min = min;
        }
        if max.total_cmp(&self.max).is_gt() {
            self.max = max;
        }
    }

    #[inline(always)]
    fn record_checked(&mut self, v: f32, finite_nodata: Option<f32>) -> f32 {
        if v.is_nan() || finite_nodata == Some(v) {
            self.any_nodata = true;
            f32::NAN
        } else {
            self.any_valid = true;
            self.merge_extrema(v, v);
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
// Portable SIMD f32 stats primitives (AVX2, NEON)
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
    pub(super) fn init(finite_nodata: Option<f32>) -> State {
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
    pub(super) fn update(fv: __m256, st: &mut State) -> __m256 {
        let not_nan = _mm256_cmp_ps::<_CMP_ORD_Q>(fv, fv);
        let valid = if st.has_nd {
            _mm256_andnot_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(fv, st.v_nd), not_nan)
        } else {
            not_nan
        };
        st.v_any_valid = _mm256_or_ps(st.v_any_valid, valid);
        st.v_any_nodata = _mm256_or_ps(st.v_any_nodata, _mm256_andnot_ps(valid, st.all_ones));
        // AVX min/max select the second operand on ties. Combine both orders so
        // mixed zeros retain the sign bit for min and clear it for max.
        let mn = _mm256_blendv_ps(st.v_min, fv, valid);
        let mx = _mm256_blendv_ps(st.v_max, fv, valid);
        st.v_min = _mm256_or_ps(_mm256_min_ps(st.v_min, mn), _mm256_min_ps(mn, st.v_min));
        st.v_max = _mm256_and_ps(_mm256_max_ps(st.v_max, mx), _mm256_max_ps(mx, st.v_max));
        _mm256_blendv_ps(st.v_nan, fv, valid)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) fn reduce(st: &State, out: &mut super::F32Stats) {
        if _mm256_movemask_ps(st.v_any_valid) != 0 {
            out.any_valid = true;
            let mut mn = [0.0f32; 8];
            let mut mx = [0.0f32; 8];
            // SAFETY: `mn`/`mx` are 8-element `f32` stack arrays, exactly the 32 bytes each
            // unaligned `storeu` writes.
            unsafe {
                _mm256_storeu_ps(mn.as_mut_ptr(), st.v_min);
                _mm256_storeu_ps(mx.as_mut_ptr(), st.v_max);
            }
            for k in 0..8 {
                out.merge_extrema(mn[k], mx[k]);
            }
        }
        if _mm256_movemask_ps(st.v_any_nodata) != 0 {
            out.any_nodata = true;
        }
    }

    /// # Safety
    ///
    /// The CPU must support AVX2, `src.len() >= w * h * 4`, and `dst.len() >= w * h`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn decode_p2_f32_le(
        src: &[u8],
        w: usize,
        h: usize,
        dst: &mut [f32],
        finite_nodata: Option<f32>,
    ) -> super::F32Stats {
        let mut st = init(finite_nodata);
        let mut out_stats = super::F32Stats::EMPTY;
        let row_bytes = w * 4;

        for y in 0..h {
            let s_row = &src[y * row_bytes..(y + 1) * row_bytes];
            let d_row = &mut dst[y * w..(y + 1) * w];
            let mut carry = _mm256_setzero_si256();
            let mut x = 0usize;

            while x + 8 <= w {
                // SAFETY: `x + 8 <= w` and `s_row.len() == 4 * w`, so the 32-byte unaligned load
                // at byte `4 * x` is in bounds.
                let mut v = unsafe { _mm256_loadu_si256(s_row.as_ptr().add(x * 4).cast()) };
                v = _mm256_add_epi32(v, _mm256_slli_si256::<4>(v));
                v = _mm256_add_epi32(v, _mm256_slli_si256::<8>(v));
                let hi_carry =
                    _mm256_shuffle_epi32::<0xFF>(_mm256_permute2x128_si256::<0x08>(v, v));
                v = _mm256_add_epi32(v, hi_carry);
                let bcast = _mm256_shuffle_epi32::<0xFF>(_mm256_permute2x128_si256::<0x11>(v, v));
                let sum = _mm256_add_epi32(v, carry);
                carry = _mm256_add_epi32(carry, bcast);
                let fv = update(_mm256_castsi256_ps(sum), &mut st);
                // SAFETY: `x + 8 <= w == d_row.len()`, so 8 unaligned `f32` writes are in bounds.
                unsafe { _mm256_storeu_ps(d_row.as_mut_ptr().add(x), fv) };
                x += 8;
            }

            if x < w {
                let mut acc = _mm_cvtsi128_si32(_mm256_castsi256_si128(carry)) as u32;
                while x < w {
                    let off = x * 4;
                    let d = u32::from_le_bytes([
                        s_row[off],
                        s_row[off + 1],
                        s_row[off + 2],
                        s_row[off + 3],
                    ]);
                    acc = acc.wrapping_add(d);
                    d_row[x] = out_stats.record_checked(f32::from_bits(acc), finite_nodata);
                    x += 1;
                }
            }
        }

        reduce(&st, &mut out_stats);
        out_stats
    }

    /// # Safety
    ///
    /// The CPU must support AVX2, and `p` must be valid for reading 48 bytes.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn deinterleave_plane_48(p: *const u8) -> (__m128i, __m128i, __m128i) {
        // SAFETY: the caller guarantees `p..p + 48` is readable; loads are unaligned.
        let (a, b, c) = unsafe {
            (
                _mm_loadu_si128(p.cast()),
                _mm_loadu_si128(p.add(16).cast()),
                _mm_loadu_si128(p.add(32).cast()),
            )
        };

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

    /// # Safety
    ///
    /// The CPU must support AVX2, and `dst_p` must be valid for writing 16 `f32`s.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn transpose_store_16_stats(bytes: [__m128i; 4], dst_p: *mut f32, st: &mut State) {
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
        // SAFETY: the caller guarantees `dst_p..dst_p + 16` is writable; stores are unaligned.
        unsafe {
            _mm256_storeu_ps(dst_p, v0);
            _mm256_storeu_ps(dst_p.add(8), v1);
        }
    }

    /// # Safety
    ///
    /// The CPU must support AVX2, `raw.len() >= w * h * 4`, and `dst.len() >= w * h`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn decode_p3_f32_1b(
        raw: &mut [u8],
        w: usize,
        h: usize,
        dst: &mut [f32],
        finite_nodata: Option<f32>,
    ) -> super::F32Stats {
        let mut st = init(finite_nodata);
        let mut out_stats = super::F32Stats::EMPTY;
        let row_bytes = w * 4;

        for y in 0..h {
            let row = &mut raw[y * row_bytes..(y + 1) * row_bytes];
            // Prefix-sum stride 1
            // SAFETY: AVX2 is enabled on this function; register-only.
            let mut carry = unsafe { crate::simd::decode::carry1_zero() };
            let mut i = 0usize;
            while i + 16 <= row_bytes {
                // SAFETY: AVX2 is enabled; `i + 16 <= row.len()`, so the 16-byte unaligned
                // read-modify-write at `i` is in bounds.
                unsafe {
                    crate::simd::decode::prefix_sum_u8_stride1_16(
                        row.as_mut_ptr().add(i),
                        &mut carry,
                    )
                };
                i += 16;
            }
            if i < row_bytes {
                let mut acc = if i > 0 { row[i - 1] } else { 0 };
                for b in &mut row[i..] {
                    acc = acc.wrapping_add(*b);
                    *b = acc;
                }
            }

            let row: &[u8] = row;
            let (p0, rest) = row.split_at(w);
            let (p1, rest) = rest.split_at(w);
            let (p2, p3) = rest.split_at(w);
            let dst_row = &mut dst[y * w..(y + 1) * w];
            let mut x = 0usize;

            while x + 32 <= w {
                // SAFETY: each plane is `w` bytes and `x + 32 <= w`, so every 32-byte unaligned
                // load is in bounds.
                let (b0, b1, b2, b3) = unsafe {
                    (
                        _mm256_loadu_si256(p3.as_ptr().add(x).cast()),
                        _mm256_loadu_si256(p2.as_ptr().add(x).cast()),
                        _mm256_loadu_si256(p1.as_ptr().add(x).cast()),
                        _mm256_loadu_si256(p0.as_ptr().add(x).cast()),
                    )
                };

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

                // SAFETY: `dst_row.len() == w` and `x + 32 <= w`, so 32 unaligned `f32` writes
                // are in bounds.
                unsafe {
                    let d_ptr = dst_row.as_mut_ptr().add(x);
                    _mm256_storeu_ps(d_ptr, f0);
                    _mm256_storeu_ps(d_ptr.add(8), f1);
                    _mm256_storeu_ps(d_ptr.add(16), f2);
                    _mm256_storeu_ps(d_ptr.add(24), f3);
                }
                x += 32;
            }
            while x < w {
                let v_raw = f32::from_le_bytes([p3[x], p2[x], p1[x], p0[x]]);
                dst_row[x] = out_stats.record_checked(v_raw, finite_nodata);
                x += 1;
            }
        }

        reduce(&st, &mut out_stats);
        out_stats
    }

    /// # Safety
    ///
    /// The CPU must support AVX2, `raw.len() >= w * h * 12`, and each of `dst0`, `dst1`,
    /// `dst2` must have `len() >= w * h`.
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
        let mut states = [init(finite_nodata); 3];
        let mut out_stats = [super::F32Stats::EMPTY; 3];
        let spr = w * 3;
        let row_bytes = spr * 4;

        for y in 0..h {
            let row = &mut raw[y * row_bytes..(y + 1) * row_bytes];
            // SAFETY: AVX2 is enabled on this function; register-only.
            let mut carry = unsafe { crate::simd::decode::carry3_zero() };
            let mut i = 0usize;
            while i + crate::simd::decode::STRIDE3_READ_BYTES <= row_bytes {
                // SAFETY: AVX2 is enabled; `i + STRIDE3_READ_BYTES <= row.len()`, which is the
                // span the chunk kernel reads and writes.
                unsafe {
                    crate::simd::decode::prefix_sum_u8_stride3_chunk(
                        row.as_mut_ptr().add(i),
                        &mut carry,
                    )
                };
                i += crate::simd::decode::STRIDE3_ADVANCE_BYTES;
            }
            if i < row_bytes {
                let mut idx = i.max(3);
                while idx < row_bytes {
                    row[idx] = row[idx].wrapping_add(row[idx - 3]);
                    idx += 1;
                }
            }

            let row: &[u8] = row;
            let (p0, rest) = row.split_at(spr);
            let (p1, rest) = rest.split_at(spr);
            let (p2, p3) = rest.split_at(spr);
            let row_off = y * w;
            let d0 = &mut dst0[row_off..row_off + w];
            let d1 = &mut dst1[row_off..row_off + w];
            let d2 = &mut dst2[row_off..row_off + w];
            let mut x = 0usize;

            while x + 16 <= w {
                let off = x * 3;
                // SAFETY: AVX2 is enabled. Each plane is `spr = 3 * w` bytes and `x + 16 <= w`
                // gives `off + 48 <= spr`, so every 48-byte read is in bounds; each `dN` is `w`
                // long, so the 16-`f32` writes at `x` are in bounds.
                unsafe {
                    let a3 = deinterleave_plane_48(p3.as_ptr().add(off));
                    let a2 = deinterleave_plane_48(p2.as_ptr().add(off));
                    let a1 = deinterleave_plane_48(p1.as_ptr().add(off));
                    let a0 = deinterleave_plane_48(p0.as_ptr().add(off));
                    transpose_store_16_stats(
                        [a3.0, a2.0, a1.0, a0.0],
                        d0.as_mut_ptr().add(x),
                        &mut states[0],
                    );
                    transpose_store_16_stats(
                        [a3.1, a2.1, a1.1, a0.1],
                        d1.as_mut_ptr().add(x),
                        &mut states[1],
                    );
                    transpose_store_16_stats(
                        [a3.2, a2.2, a1.2, a0.2],
                        d2.as_mut_ptr().add(x),
                        &mut states[2],
                    );
                }
                x += 16;
            }
            while x < w {
                let base = x * 3;
                let v0 = f32::from_le_bytes([p3[base], p2[base], p1[base], p0[base]]);
                let v1 =
                    f32::from_le_bytes([p3[base + 1], p2[base + 1], p1[base + 1], p0[base + 1]]);
                let v2 =
                    f32::from_le_bytes([p3[base + 2], p2[base + 2], p1[base + 2], p0[base + 2]]);
                d0[x] = out_stats[0].record_checked(v0, finite_nodata);
                d1[x] = out_stats[1].record_checked(v1, finite_nodata);
                d2[x] = out_stats[2].record_checked(v2, finite_nodata);
                x += 1;
            }
        }

        for b in 0..3 {
            reduce(&states[b], &mut out_stats[b]);
        }
        out_stats
    }

    /// # Safety
    ///
    /// The CPU must support AVX2, and `src.len() >= dst.len() * 4`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn copy_f32_le_with_stats(
        src: &[u8],
        dst: &mut [f32],
        finite_nodata: Option<f32>,
    ) -> super::F32Stats {
        let mut st = init(finite_nodata);
        let mut out_stats = super::F32Stats::EMPTY;
        let n = dst.len();
        let src = &src[..n * 4];
        // Unaligned loads only, so viewing the byte pointer as `*const f32` is sound.
        let s_ptr = src.as_ptr().cast::<f32>();
        let d_ptr = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 32 <= n {
            // SAFETY: `i + 32 <= n`, `src` holds `n` `f32`s worth of bytes and `dst` holds `n`
            // `f32`s, so these 32-lane unaligned loads/stores are in bounds.
            unsafe {
                let f0 = update(_mm256_loadu_ps(s_ptr.add(i)), &mut st);
                let f1 = update(_mm256_loadu_ps(s_ptr.add(i + 8)), &mut st);
                let f2 = update(_mm256_loadu_ps(s_ptr.add(i + 16)), &mut st);
                let f3 = update(_mm256_loadu_ps(s_ptr.add(i + 24)), &mut st);
                _mm256_storeu_ps(d_ptr.add(i), f0);
                _mm256_storeu_ps(d_ptr.add(i + 8), f1);
                _mm256_storeu_ps(d_ptr.add(i + 16), f2);
                _mm256_storeu_ps(d_ptr.add(i + 24), f3);
            }
            i += 32;
        }
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`; same bounds argument as above.
            unsafe {
                let f0 = update(_mm256_loadu_ps(s_ptr.add(i)), &mut st);
                _mm256_storeu_ps(d_ptr.add(i), f0);
            }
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

    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn init(finite_nodata: Option<f32>) -> State {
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

    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn update(fv: float32x4_t, st: &mut State) -> float32x4_t {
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

    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn reduce(st: &State, out: &mut super::F32Stats) {
        if vmaxvq_u32(st.v_any_valid) != 0 {
            out.any_valid = true;
            out.merge_extrema(vminvq_f32(st.v_min), vmaxvq_f32(st.v_max));
        }
        if vmaxvq_u32(st.v_any_nodata) != 0 {
            out.any_nodata = true;
        }
    }

    /// # Safety
    ///
    /// NEON must be available (guaranteed by this module's cfg) and `src.len() >= dst.len() * 4`.
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) unsafe fn copy_f32_le_with_stats(
        src: &[u8],
        dst: &mut [f32],
        finite_nodata: Option<f32>,
    ) -> super::F32Stats {
        let mut st = init(finite_nodata);
        let mut out_stats = super::F32Stats::EMPTY;
        let n = dst.len();
        let src = &src[..n * 4];
        // `ld1` tolerates unaligned addresses in normal memory and the little-endian cfg gate
        // makes the lane interpretation match LE samples, so the `u8 -> f32` cast is sound.
        let s_ptr = src.as_ptr().cast::<f32>();
        let d_ptr = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`, `src` holds `n` `f32`s worth of bytes and `dst` holds `n`
            // `f32`s, so these 16-lane loads/stores are in bounds.
            unsafe {
                let f0 = update(vld1q_f32(s_ptr.add(i)), &mut st);
                let f1 = update(vld1q_f32(s_ptr.add(i + 4)), &mut st);
                let f2 = update(vld1q_f32(s_ptr.add(i + 8)), &mut st);
                let f3 = update(vld1q_f32(s_ptr.add(i + 12)), &mut st);
                vst1q_f32(d_ptr.add(i), f0);
                vst1q_f32(d_ptr.add(i + 4), f1);
                vst1q_f32(d_ptr.add(i + 8), f2);
                vst1q_f32(d_ptr.add(i + 12), f3);
            }
            i += 16;
        }
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n`; same bounds argument as above.
            unsafe {
                let f0 = update(vld1q_f32(s_ptr.add(i)), &mut st);
                vst1q_f32(d_ptr.add(i), f0);
            }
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

    /// # Safety
    ///
    /// NEON must be available (guaranteed by this module's cfg), `src.len() >= w * h * 4`, and
    /// `dst.len() >= w * h`.
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) unsafe fn decode_p2_f32_le(
        src: &[u8],
        w: usize,
        h: usize,
        dst: &mut [f32],
        finite_nodata: Option<f32>,
    ) -> super::F32Stats {
        let mut st = init(finite_nodata);
        let mut out_stats = super::F32Stats::EMPTY;
        let row_bytes = w * 4;
        let zero = vdupq_n_u32(0);

        for y in 0..h {
            let s_row = &src[y * row_bytes..(y + 1) * row_bytes];
            let d_row = &mut dst[y * w..(y + 1) * w];
            let mut carry = vdupq_n_u32(0);
            let mut x = 0usize;
            while x + 4 <= w {
                // SAFETY: `s_row.len() == 4 * w` and `x + 4 <= w`, so the 16-byte load at byte
                // `4 * x` is in bounds; `ld1` tolerates unaligned addresses.
                let mut v = unsafe { vld1q_u32(s_row.as_ptr().add(x * 4).cast()) };
                v = vaddq_u32(v, vextq_u32(zero, v, 3));
                v = vaddq_u32(v, vextq_u32(zero, v, 2));
                let sum = vaddq_u32(v, carry);
                carry = vdupq_laneq_u32::<3>(sum);
                let fv = update(vreinterpretq_f32_u32(sum), &mut st);
                // SAFETY: `d_row.len() == w` and `x + 4 <= w`, so 4 `f32` writes are in bounds.
                unsafe { vst1q_f32(d_row.as_mut_ptr().add(x), fv) };
                x += 4;
            }
            if x < w {
                let mut acc = vgetq_lane_u32::<0>(carry);
                while x < w {
                    let off = x * 4;
                    let d = u32::from_le_bytes([
                        s_row[off],
                        s_row[off + 1],
                        s_row[off + 2],
                        s_row[off + 3],
                    ]);
                    acc = acc.wrapping_add(d);
                    d_row[x] = out_stats.record_checked(f32::from_bits(acc), finite_nodata);
                    x += 1;
                }
            }
        }
        reduce(&st, &mut out_stats);
        out_stats
    }
}

#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(deltiff_force_scalar)
))]
mod wasm_f32 {
    use super::F32Stats;
    use core::arch::wasm32::*;

    // Copy is a single little-endian row. Predictor 2 resets its carry per row.
    pub(super) fn run<const P2: bool, const BIG: bool>(
        src: &[u8],
        dst: &mut [f32],
        width: usize,
        nodata: Option<f32>,
    ) -> F32Stats {
        let mut stats = F32Stats::EMPTY;
        let mut lo = f32x4_splat(f32::INFINITY);
        let mut hi = f32x4_splat(f32::NEG_INFINITY);
        let nan = f32x4_splat(f32::NAN);
        let sentinel = f32x4_splat(nodata.unwrap_or(f32::NAN));
        let mut invalid = u32x4_splat(0);
        let mut valid = u32x4_splat(0);

        for (bytes, row) in src.chunks_exact(width * 4).zip(dst.chunks_exact_mut(width)) {
            let mut carry = u32x4_splat(0);
            let (blocks, rest) = bytes.as_chunks::<16>();
            let (out, tail) = row.as_chunks_mut::<4>();
            for (block, slots) in blocks.iter().zip(out) {
                // SAFETY: each block contains 16 bytes and v128_load permits unaligned access.
                let mut v = unsafe { v128_load(block.as_ptr().cast()) };
                if BIG {
                    v = i8x16_shuffle::<3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12>(v, v);
                }
                if P2 {
                    v = crate::simd::decode::p2_f32_prefix(v, &mut carry);
                }

                let mask = v128_or(f32x4_ne(v, v), f32x4_eq(v, sentinel));
                invalid = v128_or(invalid, mask);
                valid = v128_or(valid, v128_not(mask));
                // Wasm min/max order signed zeros but propagate NaNs. Keep the
                // previous extrema in masked lanes before either operation.
                lo = f32x4_min(lo, v128_bitselect(lo, v, mask));
                hi = f32x4_max(hi, v128_bitselect(hi, v, mask));
                // SAFETY: four writable f32 slots, with no alignment requirement.
                unsafe { v128_store(slots.as_mut_ptr().cast(), v128_bitselect(nan, v, mask)) };
            }
            let mut acc = u32x4_extract_lane::<0>(carry);
            for (&bytes, slot) in rest.as_chunks::<4>().0.iter().zip(tail) {
                let bits = if BIG {
                    u32::from_be_bytes(bytes)
                } else {
                    u32::from_le_bytes(bytes)
                };
                acc = if P2 { acc.wrapping_add(bits) } else { bits };
                *slot = stats.record_checked(f32::from_bits(acc), nodata);
            }
        }
        stats.any_valid |= v128_any_true(valid);
        stats.any_nodata |= v128_any_true(invalid);
        stats.merge_extrema(f32x4_extract_lane::<0>(lo), f32x4_extract_lane::<0>(hi));
        stats.merge_extrema(f32x4_extract_lane::<1>(lo), f32x4_extract_lane::<1>(hi));
        stats.merge_extrema(f32x4_extract_lane::<2>(lo), f32x4_extract_lane::<2>(hi));
        stats.merge_extrema(f32x4_extract_lane::<3>(lo), f32x4_extract_lane::<3>(hi));
        stats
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

    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        not(deltiff_force_scalar)
    ))]
    return Ok(wasm_f32::run::<false, false>(
        src,
        dst,
        dst.len(),
        finite_nodata,
    ));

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
    if order == ByteOrder::Little {
        #[cfg(all(target_arch = "x86_64", not(deltiff_force_scalar)))]
        if has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 and lengths checked above.
            return Ok(unsafe {
                simd_f32::decode_p2_f32_le(
                    src,
                    w,
                    layout.height(),
                    &mut dst[..pixels],
                    finite_nodata,
                )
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
                simd_f32::decode_p2_f32_le(
                    src,
                    w,
                    layout.height(),
                    &mut dst[..pixels],
                    finite_nodata,
                )
            });
        }
    }

    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        not(deltiff_force_scalar)
    ))]
    return Ok(match order {
        ByteOrder::Little => {
            wasm_f32::run::<true, false>(src, &mut dst[..pixels], w, finite_nodata)
        }
        ByteOrder::Big => wasm_f32::run::<true, true>(src, &mut dst[..pixels], w, finite_nodata),
    });

    #[allow(unreachable_code)]
    {
        let mut stats = F32Stats::EMPTY;
        for y in 0..layout.height() {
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

#[cfg(test)]
mod merge_tests {
    use super::*;

    fn tile(value: f32, nodata: Option<f32>) -> F32Stats {
        // Include a vector block and a scalar tail.
        let bytes = value.to_le_bytes().repeat(17);
        copy_f32_le_with_stats(&bytes, &mut [0.0; 17], nodata).unwrap()
    }

    #[test]
    fn empty_tiles_are_identity() {
        let mut stats = F32Stats::EMPTY;
        stats = stats.merge(F32Stats::EMPTY);
        assert_eq!(stats, F32Stats::EMPTY);
        let valid = tile(3.0, None);
        stats = stats.merge(valid);
        assert_eq!(stats, valid);
        stats = stats.merge(F32Stats::EMPTY);
        assert_eq!(stats, valid);
        stats = stats.merge(tile(-2.0, None));
        assert_eq!(stats.range(), Some((-2.0, 3.0)));
    }

    #[test]
    fn nodata_only_tiles_preserve_flags_and_signed_zero() {
        let mut stats = tile(f32::NAN, None);
        assert_eq!(stats.range(), None);
        stats = stats.merge(tile(0.0, None));
        assert!(stats.any_nodata);
        stats = stats.merge(tile(-0.0, None));
        assert_eq!(stats.min.to_bits(), (-0.0f32).to_bits());
        assert_eq!(stats.max.to_bits(), 0);
    }

    #[test]
    fn infinities_are_valid_unless_selected_as_nodata() {
        let mut stats = F32Stats::EMPTY;
        for value in [f32::INFINITY, f32::NEG_INFINITY] {
            let valid = tile(value, None);
            assert_eq!(valid.range(), Some((value, value)));
            assert!(!valid.any_nodata);
            stats = stats.merge(valid);
            let missing = tile(value, Some(value));
            assert_eq!(missing.range(), None);
            stats = stats.merge(missing);
            assert!(stats.any_nodata);
        }
        assert_eq!(stats.range(), Some((f32::NEG_INFINITY, f32::INFINITY)));
    }
}
