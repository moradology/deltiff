//! Thin per-architecture SIMD primitives for TIFF Predictor 2 & 3 row kernels.
//!
//! - [`ops`]: 16-byte forward-differencing primitives (`aarch64` NEON, `x86_64` AVX2).
//! - [`decode`]: inverse Predictor 2 (`u8` prefix-sum, `u16`, `u32`) and Predictor 3
//!   (`f32` byte-unshuffle stride-1 and stride-3) chunk primitives across
//!   `aarch64` NEON, `x86_64` AVX2, and `wasm32` `simd128`.
//!
//! Every helper is `#[inline(always)]` (or `#[target_feature(enable = "avx2")] #[inline]` on
//! `x86_64`) so the row drivers compile down to the exact native SIMD instruction sequences.
//! All intrinsics use unaligned loads/stores; no alignment is required of callers.
//!
//! # Safety contract
//!
//! Every `unsafe fn` here requires the SIMD feature its module is compiled for: AVX2 on
//! `x86_64` (callers check a `rows::SimdToken`), NEON on `aarch64` (cfg-gated on `target_feature = "neon"`), or
//! `simd128` on `wasm32` (compile-time). Functions taking pointers additionally document how
//! many bytes must be readable/writable from each pointer in their `# Safety` section.

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
pub(crate) mod ops {
    use core::arch::aarch64::*;

    pub(crate) type V128 = uint8x16_t;

    #[inline(always)]
    pub(crate) unsafe fn zero() -> V128 {
        // SAFETY: register-only intrinsics; the SIMD target feature is guaranteed by this function's contract (see module docs).
        unsafe { vdupq_n_u8(0) }
    }

    /// # Safety
    /// `ptr` must be valid for 16 bytes of reads.
    #[inline(always)]
    pub(crate) unsafe fn load16(ptr: *const u8) -> V128 {
        // SAFETY: the caller guarantees 16 readable bytes at `ptr`; the load is unaligned.
        unsafe { vld1q_u8(ptr) }
    }

    /// # Safety
    /// `ptr` must be valid for 16 bytes of writes.
    #[inline(always)]
    pub(crate) unsafe fn store16(ptr: *mut u8, v: V128) {
        // SAFETY: the caller guarantees 16 writable bytes at `ptr`; the store is unaligned.
        unsafe { vst1q_u8(ptr, v) };
    }

    /// Concatenate `[prev, v]` and shift right by `16 - ELEM_BYTES` bytes, yielding the
    /// lane-wise predecessor vector for `v`.
    #[inline(always)]
    pub(crate) unsafe fn alignr_prev<const ELEM_BYTES: usize>(prev: V128, v: V128) -> V128 {
        // SAFETY: register-only NEON intrinsics; NEON is mandatory on `aarch64`.
        unsafe {
            match ELEM_BYTES {
                1 => vextq_u8::<15>(prev, v),
                2 => vextq_u8::<14>(prev, v),
                4 => vextq_u8::<12>(prev, v),
                8 => vextq_u8::<8>(prev, v),
                _ => unreachable!(),
            }
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn sub_elem<const ELEM_BYTES: usize>(a: V128, b: V128) -> V128 {
        // SAFETY: register-only NEON intrinsics; NEON is mandatory on `aarch64`.
        unsafe {
            match ELEM_BYTES {
                1 => vsubq_u8(a, b),
                2 => vreinterpretq_u8_u16(vsubq_u16(
                    vreinterpretq_u16_u8(a),
                    vreinterpretq_u16_u8(b),
                )),
                4 => vreinterpretq_u8_u32(vsubq_u32(
                    vreinterpretq_u32_u8(a),
                    vreinterpretq_u32_u8(b),
                )),
                8 => vreinterpretq_u8_u64(vsubq_u64(
                    vreinterpretq_u64_u8(a),
                    vreinterpretq_u64_u8(b),
                )),
                _ => unreachable!(),
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod ops {
    use core::arch::x86_64::*;

    pub(crate) type V128 = __m128i;

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn zero() -> V128 {
        _mm_setzero_si128()
    }

    /// # Safety
    /// `ptr` must be valid for 16 bytes of reads.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn load16(ptr: *const u8) -> V128 {
        // SAFETY: the caller guarantees 16 readable bytes at `ptr`; the load is unaligned.
        unsafe { _mm_loadu_si128(ptr as *const __m128i) }
    }

    /// # Safety
    /// `ptr` must be valid for 16 bytes of writes.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn store16(ptr: *mut u8, v: V128) {
        // SAFETY: the caller guarantees 16 writable bytes at `ptr`; the store is unaligned.
        unsafe { _mm_storeu_si128(ptr as *mut __m128i, v) };
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn alignr_prev<const ELEM_BYTES: usize>(prev: V128, v: V128) -> V128 {
        match ELEM_BYTES {
            1 => _mm_alignr_epi8::<15>(v, prev),
            2 => _mm_alignr_epi8::<14>(v, prev),
            4 => _mm_alignr_epi8::<12>(v, prev),
            8 => _mm_alignr_epi8::<8>(v, prev),
            _ => unreachable!(),
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn sub_elem<const ELEM_BYTES: usize>(a: V128, b: V128) -> V128 {
        match ELEM_BYTES {
            1 => _mm_sub_epi8(a, b),
            2 => _mm_sub_epi16(a, b),
            4 => _mm_sub_epi32(a, b),
            8 => _mm_sub_epi64(a, b),
            _ => unreachable!(),
        }
    }
}

// ============================================================================
// Inverse Predictor 2 & Predictor 3 Decode Primitives
// ============================================================================

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
pub(crate) mod decode {
    use core::arch::aarch64::*;

    pub(crate) type Carry1 = uint8x16_t;
    pub(crate) type Carry3 = [uint8x16_t; 3];
    pub(crate) const STRIDE3_READ_BYTES: usize = 48;
    pub(crate) const STRIDE3_ADVANCE_BYTES: usize = 48;

    pub(crate) const P2_F32_LANES: usize = 4;
    pub(crate) type P2F32Carry = uint32x4_t;

    pub(crate) type P2U16Carry = uint16x8_t;

    pub(crate) const P3_STRIDE1_LANES: usize = 16;
    pub(crate) const P3_U16_STRIDE1_LANES: usize = 16;
    pub(crate) const P3_F64_STRIDE1_LANES: usize = 16;

    #[inline(always)]
    pub(crate) unsafe fn carry1_zero() -> Carry1 {
        // SAFETY: register-only intrinsics; the SIMD target feature is guaranteed by this function's contract (see module docs).
        unsafe { vdupq_n_u8(0) }
    }

    /// # Safety
    /// `ptr` must be valid for 16 bytes of reads and writes.
    #[inline(always)]
    pub(crate) unsafe fn prefix_sum_u8_stride1_16(ptr: *mut u8, carry: &mut Carry1) {
        // SAFETY: the caller guarantees 16 readable/writable bytes at `ptr`; accesses are unaligned.
        unsafe {
            let zero = vdupq_n_u8(0);
            let mut v = vld1q_u8(ptr);
            v = vaddq_u8(v, vextq_u8::<15>(zero, v));
            v = vaddq_u8(v, vextq_u8::<14>(zero, v));
            v = vaddq_u8(v, vextq_u8::<12>(zero, v));
            v = vaddq_u8(v, vextq_u8::<8>(zero, v));
            let bcast = vdupq_laneq_u8::<15>(v);
            let out = vaddq_u8(v, *carry);
            vst1q_u8(ptr, out);
            *carry = vaddq_u8(*carry, bcast);
        }
    }

    /// # Safety
    /// `ptr` must be valid for 16 bytes of reads and writes.
    #[inline(always)]
    pub(crate) unsafe fn prefix_sum_u8_stride4_16(ptr: *mut u8, carry: &mut Carry1) {
        // SAFETY: the caller guarantees 16 readable/writable bytes at `ptr`; accesses are unaligned.
        unsafe {
            let zero = vdupq_n_u8(0);
            let mut v = vld1q_u8(ptr);
            v = vaddq_u8(v, vextq_u8::<12>(zero, v));
            v = vaddq_u8(v, vextq_u8::<8>(zero, v));
            let bcast = vreinterpretq_u8_u32(vdupq_laneq_u32::<3>(vreinterpretq_u32_u8(v)));
            let out = vaddq_u8(v, *carry);
            vst1q_u8(ptr, out);
            *carry = vaddq_u8(*carry, bcast);
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn carry3_zero() -> Carry3 {
        // SAFETY: register-only intrinsics; the SIMD target feature is guaranteed by this function's contract (see module docs).
        unsafe { [vdupq_n_u8(0); 3] }
    }

    #[inline(always)]
    unsafe fn kstone_u8_16(mut ch: uint8x16_t, carry: &mut uint8x16_t) -> uint8x16_t {
        // SAFETY: register-only intrinsics; the SIMD target feature is guaranteed by this function's contract (see module docs).
        unsafe {
            let zero = vdupq_n_u8(0);
            ch = vaddq_u8(ch, vextq_u8::<15>(zero, ch));
            ch = vaddq_u8(ch, vextq_u8::<14>(zero, ch));
            ch = vaddq_u8(ch, vextq_u8::<12>(zero, ch));
            ch = vaddq_u8(ch, vextq_u8::<8>(zero, ch));
            let bcast = vdupq_laneq_u8::<15>(ch);
            let out = vaddq_u8(ch, *carry);
            *carry = vaddq_u8(*carry, bcast);
            out
        }
    }

    /// # Safety
    /// `ptr` must be valid for `STRIDE3_READ_BYTES` bytes of reads and writes.
    #[inline(always)]
    pub(crate) unsafe fn prefix_sum_u8_stride3_chunk(ptr: *mut u8, carry: &mut Carry3) {
        // SAFETY: the caller guarantees `STRIDE3_READ_BYTES` readable/writable bytes at `ptr` (writes touch no more than that); accesses are unaligned.
        unsafe {
            let mut v = vld3q_u8(ptr);
            v.0 = kstone_u8_16(v.0, &mut carry[0]);
            v.1 = kstone_u8_16(v.1, &mut carry[1]);
            v.2 = kstone_u8_16(v.2, &mut carry[2]);
            vst3q_u8(ptr, v);
        }
    }

    // ---- Predictor 2 F32 ----

    #[inline(always)]
    pub(crate) unsafe fn p2_f32_carry_zero() -> P2F32Carry {
        // SAFETY: register-only intrinsics; the SIMD target feature is guaranteed by this function's contract (see module docs).
        unsafe { vdupq_n_u32(0) }
    }

    #[inline(always)]
    pub(crate) unsafe fn p2_f32_carry_scalar(carry: P2F32Carry) -> u32 {
        // SAFETY: register-only intrinsics; the SIMD target feature is guaranteed by this function's contract (see module docs).
        unsafe { vgetq_lane_u32::<0>(carry) }
    }

    /// # Safety
    /// `src_ptr` must be valid for `P2_F32_LANES * 4` bytes of reads and `dst_ptr` for as many bytes of writes (they may alias).
    #[inline(always)]
    pub(crate) unsafe fn p2_f32_step_chunk(
        src_ptr: *const u8,
        dst_ptr: *mut u8,
        carry: &mut P2F32Carry,
    ) {
        // SAFETY: the caller guarantees `P2_F32_LANES * 4` readable bytes at `src_ptr` and writable bytes at `dst_ptr`; accesses are unaligned.
        unsafe {
            let zero = vdupq_n_u32(0);
            // Byte load + reinterpret: no alignment assumption on the `u8` pointer.
            let mut v = vreinterpretq_u32_u8(vld1q_u8(src_ptr));
            v = vaddq_u32(v, vextq_u32::<3>(zero, v));
            v = vaddq_u32(v, vextq_u32::<2>(zero, v));
            let bcast = vdupq_laneq_u32::<3>(v);
            let out = vaddq_u32(v, *carry);
            *carry = vaddq_u32(*carry, bcast);
            vst1q_u8(dst_ptr, vreinterpretq_u8_u32(out));
        }
    }

    // ---- Predictor 2 U16 ----

    #[inline(always)]
    pub(crate) unsafe fn p2_u16_carry_zero() -> P2U16Carry {
        // SAFETY: register-only intrinsics; the SIMD target feature is guaranteed by this function's contract (see module docs).
        unsafe { vdupq_n_u16(0) }
    }

    /// # Safety
    /// `src_ptr` must be valid for 16 bytes of reads and `dst_ptr` for 16 bytes of writes (they may alias).
    #[inline(always)]
    pub(crate) unsafe fn p2_u16_step_8(
        src_ptr: *const u8,
        dst_ptr: *mut u8,
        carry: &mut P2U16Carry,
    ) {
        // SAFETY: the caller guarantees 16 readable bytes at `src_ptr` and 16 writable bytes at `dst_ptr`; accesses are unaligned.
        unsafe {
            let zero = vdupq_n_u16(0);
            // Byte load + reinterpret: no alignment assumption on the `u8` pointer.
            let mut v = vreinterpretq_u16_u8(vld1q_u8(src_ptr));
            v = vaddq_u16(v, vextq_u16::<7>(zero, v));
            v = vaddq_u16(v, vextq_u16::<6>(zero, v));
            v = vaddq_u16(v, vextq_u16::<4>(zero, v));
            let bcast = vdupq_laneq_u16::<7>(v);
            let out = vaddq_u16(v, *carry);
            *carry = vaddq_u16(*carry, bcast);
            vst1q_u8(dst_ptr, vreinterpretq_u8_u16(out));
        }
    }

    // ---- Predictor 3 Byte Unshuffle ----

    /// # Safety
    /// `dst_f32` must be valid for 16 `f32` writes.
    #[inline(always)]
    unsafe fn transpose_and_store_16_f32(
        bytes: [uint8x16_t; 4], // [LSB (p3), byte 1 (p2), byte 2 (p1), MSB (p0)]
        dst_f32: *mut f32,
    ) {
        // SAFETY: the caller guarantees 16 writable `f32`s at `dst_f32`; stores are unaligned.
        unsafe {
            let [b0, b1, b2, b3] = bytes;
            let lo01 = vzip1q_u8(b0, b1);
            let hi01 = vzip2q_u8(b0, b1);
            let lo23 = vzip1q_u8(b2, b3);
            let hi23 = vzip2q_u8(b2, b3);

            let f0 = vreinterpretq_f32_u16(vzip1q_u16(
                vreinterpretq_u16_u8(lo01),
                vreinterpretq_u16_u8(lo23),
            ));
            let f1 = vreinterpretq_f32_u16(vzip2q_u16(
                vreinterpretq_u16_u8(lo01),
                vreinterpretq_u16_u8(lo23),
            ));
            let f2 = vreinterpretq_f32_u16(vzip1q_u16(
                vreinterpretq_u16_u8(hi01),
                vreinterpretq_u16_u8(hi23),
            ));
            let f3 = vreinterpretq_f32_u16(vzip2q_u16(
                vreinterpretq_u16_u8(hi01),
                vreinterpretq_u16_u8(hi23),
            ));

            vst1q_f32(dst_f32, f0);
            vst1q_f32(dst_f32.add(4), f1);
            vst1q_f32(dst_f32.add(8), f2);
            vst1q_f32(dst_f32.add(12), f3);
        }
    }

    /// # Safety
    /// each plane pointer must be valid for `P3_STRIDE1_LANES` bytes of reads and `dst` for `P3_STRIDE1_LANES` `f32` writes.
    #[inline(always)]
    pub(crate) unsafe fn p3_unshuffle_stride1_chunk(planes: [*const u8; 4], dst: *mut f32) {
        // SAFETY: the caller guarantees `P3_STRIDE1_LANES` readable bytes per plane and as many writable `f32`s at `dst`; accesses are unaligned.
        unsafe {
            let [p0, p1, p2, p3] = planes;
            let b0 = vld1q_u8(p3);
            let b1 = vld1q_u8(p2);
            let b2 = vld1q_u8(p1);
            let b3 = vld1q_u8(p0);
            transpose_and_store_16_f32([b0, b1, b2, b3], dst);
        }
    }

    /// # Safety
    /// each plane pointer must be valid for 48 bytes of reads and each `dsts[k]` for 16 `f32` writes.
    #[inline(always)]
    pub(crate) unsafe fn p3_unshuffle_stride3_16(planes: [*const u8; 4], dsts: [*mut f32; 3]) {
        // SAFETY: the caller guarantees 48 readable bytes per plane and 16 writable `f32`s per destination, exactly what the callees require.
        unsafe {
            let [p0, p1, p2, p3] = planes;
            let d3 = vld3q_u8(p3);
            let d2 = vld3q_u8(p2);
            let d1 = vld3q_u8(p1);
            let d0 = vld3q_u8(p0);
            transpose_and_store_16_f32([d3.0, d2.0, d1.0, d0.0], dsts[0]);
            transpose_and_store_16_f32([d3.1, d2.1, d1.1, d0.1], dsts[1]);
            transpose_and_store_16_f32([d3.2, d2.2, d1.2, d0.2], dsts[2]);
        }
    }

    /// # Safety
    /// each plane pointer must be valid for 64 bytes of reads and each `dsts[k]` for 16 `f32` writes.
    #[inline(always)]
    pub(crate) unsafe fn p3_unshuffle_stride4_16(planes: [*const u8; 4], dsts: [*mut f32; 4]) {
        // SAFETY: the caller guarantees 64 readable bytes per plane and 16 writable `f32`s per destination, exactly what the callees require.
        unsafe {
            let [p0, p1, p2, p3] = planes;
            let d3 = vld4q_u8(p3);
            let d2 = vld4q_u8(p2);
            let d1 = vld4q_u8(p1);
            let d0 = vld4q_u8(p0);
            transpose_and_store_16_f32([d3.0, d2.0, d1.0, d0.0], dsts[0]);
            transpose_and_store_16_f32([d3.1, d2.1, d1.1, d0.1], dsts[1]);
            transpose_and_store_16_f32([d3.2, d2.2, d1.2, d0.2], dsts[2]);
            transpose_and_store_16_f32([d3.3, d2.3, d1.3, d0.3], dsts[3]);
        }
    }

    /// Interleave 2 MSB-first byte planes (`[p0, p1]`) into 16 little-endian `u16` samples.
    ///
    /// # Safety
    /// each plane pointer must be valid for `P3_U16_STRIDE1_LANES` bytes of reads and `dst`
    /// for `P3_U16_STRIDE1_LANES` `u16` writes.
    #[inline(always)]
    pub(crate) unsafe fn p3_unshuffle_u16_stride1_chunk(planes: [*const u8; 2], dst: *mut u16) {
        // SAFETY: the caller guarantees 16 readable bytes per plane and 32 writable bytes at `dst`; accesses are unaligned.
        unsafe {
            let [p0, p1] = planes;
            let b0 = vld1q_u8(p1); // LSB
            let b1 = vld1q_u8(p0); // MSB
            let lo = vzip1q_u8(b0, b1);
            let hi = vzip2q_u8(b0, b1);
            let d = dst as *mut u8;
            vst1q_u8(d, lo);
            vst1q_u8(d.add(16), hi);
        }
    }

    /// Interleave 8 MSB-first byte planes (`[p0..p7]`) into 16 little-endian `f64` samples.
    ///
    /// # Safety
    /// each plane pointer must be valid for `P3_F64_STRIDE1_LANES` bytes of reads and `dst`
    /// for `P3_F64_STRIDE1_LANES` `f64` writes.
    #[inline(always)]
    pub(crate) unsafe fn p3_unshuffle_f64_stride1_chunk(planes: [*const u8; 8], dst: *mut f64) {
        // SAFETY: the caller guarantees 16 readable bytes per plane and 128 writable bytes at `dst`; accesses are unaligned.
        unsafe {
            let [p0, p1, p2, p3, p4, p5, p6, p7] = planes;
            let b0 = vld1q_u8(p7);
            let b1 = vld1q_u8(p6);
            let b2 = vld1q_u8(p5);
            let b3 = vld1q_u8(p4);
            let b4 = vld1q_u8(p3);
            let b5 = vld1q_u8(p2);
            let b6 = vld1q_u8(p1);
            let b7 = vld1q_u8(p0);

            let lo0 = vzip1q_u8(b0, b4);
            let lo1 = vzip1q_u8(b1, b5);
            let lo2 = vzip1q_u8(b2, b6);
            let lo3 = vzip1q_u8(b3, b7);

            let hi0 = vzip2q_u8(b0, b4);
            let hi1 = vzip2q_u8(b1, b5);
            let hi2 = vzip2q_u8(b2, b6);
            let hi3 = vzip2q_u8(b3, b7);

            let d = dst as *mut u8;
            vst4q_u8(d, uint8x16x4_t(lo0, lo1, lo2, lo3));
            vst4q_u8(d.add(64), uint8x16x4_t(hi0, hi1, hi2, hi3));
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod decode {
    use core::arch::x86_64::*;

    pub(crate) type Carry1 = __m128i;
    pub(crate) type Carry3 = __m128i;
    pub(crate) const STRIDE3_READ_BYTES: usize = 16;
    pub(crate) const STRIDE3_ADVANCE_BYTES: usize = 12;

    pub(crate) const P2_F32_LANES: usize = 8;
    pub(crate) type P2F32Carry = __m256i;

    pub(crate) type P2U16Carry = __m128i;

    pub(crate) const P3_STRIDE1_LANES: usize = 32;
    pub(crate) const P3_U16_STRIDE1_LANES: usize = 32;
    pub(crate) const P3_F64_STRIDE1_LANES: usize = 16;

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn carry1_zero() -> Carry1 {
        _mm_setzero_si128()
    }

    /// # Safety
    /// `ptr` must be valid for 16 bytes of reads and writes.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn prefix_sum_u8_stride1_16(ptr: *mut u8, carry: &mut Carry1) {
        let bcast_last = _mm_set1_epi8(15);
        // SAFETY: the caller guarantees 16 readable/writable bytes at `ptr`; accesses are unaligned.
        let mut v = unsafe { _mm_loadu_si128(ptr as *const __m128i) };
        v = _mm_add_epi8(v, _mm_slli_si128::<1>(v));
        v = _mm_add_epi8(v, _mm_slli_si128::<2>(v));
        v = _mm_add_epi8(v, _mm_slli_si128::<4>(v));
        v = _mm_add_epi8(v, _mm_slli_si128::<8>(v));
        let bcast = _mm_shuffle_epi8(v, bcast_last);
        let out = _mm_add_epi8(v, *carry);
        // SAFETY: the caller guarantees 16 readable/writable bytes at `ptr`; accesses are unaligned.
        unsafe { _mm_storeu_si128(ptr as *mut __m128i, out) };
        *carry = _mm_add_epi8(*carry, bcast);
    }

    /// # Safety
    /// `ptr` must be valid for 16 bytes of reads and writes.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn prefix_sum_u8_stride4_16(ptr: *mut u8, carry: &mut Carry1) {
        // SAFETY: the caller guarantees 16 readable/writable bytes at `ptr`; accesses are unaligned.
        let mut v = unsafe { _mm_loadu_si128(ptr as *const __m128i) };
        v = _mm_add_epi8(v, _mm_slli_si128::<4>(v));
        v = _mm_add_epi8(v, _mm_slli_si128::<8>(v));
        let bcast = _mm_shuffle_epi32::<0xFF>(v);
        let out = _mm_add_epi8(v, *carry);
        // SAFETY: the caller guarantees 16 readable/writable bytes at `ptr`; accesses are unaligned.
        unsafe { _mm_storeu_si128(ptr as *mut __m128i, out) };
        *carry = _mm_add_epi8(*carry, bcast);
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn carry3_zero() -> Carry3 {
        _mm_setzero_si128()
    }

    /// # Safety
    /// `ptr` must be valid for `STRIDE3_READ_BYTES` bytes of reads and writes.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn prefix_sum_u8_stride3_chunk(ptr: *mut u8, carry: &mut Carry3) {
        let bcast_last3 = _mm_setr_epi8(9, 10, 11, 9, 10, 11, 9, 10, 11, 9, 10, 11, -1, -1, -1, -1);
        // SAFETY: the caller guarantees `STRIDE3_READ_BYTES` readable/writable bytes at `ptr` (writes touch no more than that); accesses are unaligned.
        let mut v = unsafe { _mm_loadu_si128(ptr as *const __m128i) };
        v = _mm_add_epi8(v, _mm_slli_si128::<3>(v));
        v = _mm_add_epi8(v, _mm_slli_si128::<6>(v));
        let bcast = _mm_shuffle_epi8(v, bcast_last3);
        let out = _mm_add_epi8(v, *carry);
        // SAFETY: the caller guarantees `STRIDE3_READ_BYTES` readable/writable bytes at `ptr` (writes touch no more than that); accesses are unaligned.
        unsafe {
            _mm_storel_epi64(ptr as *mut __m128i, out);
            (ptr.add(8) as *mut i32).write_unaligned(_mm_extract_epi32::<2>(out));
        }
        *carry = _mm_add_epi8(*carry, bcast);
    }

    // ---- Predictor 2 F32 ----

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn p2_f32_carry_zero() -> P2F32Carry {
        _mm256_setzero_si256()
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn p2_f32_carry_scalar(carry: P2F32Carry) -> u32 {
        _mm_cvtsi128_si32(_mm256_castsi256_si128(carry)) as u32
    }

    /// # Safety
    /// `src_ptr` must be valid for `P2_F32_LANES * 4` bytes of reads and `dst_ptr` for as many bytes of writes (they may alias).
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn p2_f32_step_chunk(
        src_ptr: *const u8,
        dst_ptr: *mut u8,
        carry: &mut P2F32Carry,
    ) {
        // SAFETY: the caller guarantees `P2_F32_LANES * 4` readable bytes at `src_ptr` and writable bytes at `dst_ptr`; accesses are unaligned.
        let mut v = unsafe { _mm256_loadu_si256(src_ptr as *const __m256i) };
        v = _mm256_add_epi32(v, _mm256_slli_si256::<4>(v));
        v = _mm256_add_epi32(v, _mm256_slli_si256::<8>(v));
        let hi_carry = _mm256_shuffle_epi32::<0xFF>(_mm256_permute2x128_si256::<0x08>(v, v));
        v = _mm256_add_epi32(v, hi_carry);
        let bcast = _mm256_shuffle_epi32::<0xFF>(_mm256_permute2x128_si256::<0x11>(v, v));
        let out = _mm256_add_epi32(v, *carry);
        *carry = _mm256_add_epi32(*carry, bcast);
        let fv = _mm256_castsi256_ps(out);
        // SAFETY: the caller guarantees `P2_F32_LANES * 4` readable bytes at `src_ptr` and writable bytes at `dst_ptr`; accesses are unaligned.
        unsafe { _mm256_storeu_ps(dst_ptr as *mut f32, fv) };
    }

    // ---- Predictor 2 U16 ----

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn p2_u16_carry_zero() -> P2U16Carry {
        _mm_setzero_si128()
    }

    /// # Safety
    /// `src_ptr` must be valid for 16 bytes of reads and `dst_ptr` for 16 bytes of writes (they may alias).
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn p2_u16_step_8(
        src_ptr: *const u8,
        dst_ptr: *mut u8,
        carry: &mut P2U16Carry,
    ) {
        // SAFETY: the caller guarantees 16 readable bytes at `src_ptr` and 16 writable bytes at `dst_ptr`; accesses are unaligned.
        let mut v = unsafe { _mm_loadu_si128(src_ptr as *const __m128i) };
        v = _mm_add_epi16(v, _mm_slli_si128::<2>(v));
        v = _mm_add_epi16(v, _mm_slli_si128::<4>(v));
        v = _mm_add_epi16(v, _mm_slli_si128::<8>(v));
        let bcast = _mm_shuffle_epi8(
            v,
            _mm_setr_epi8(
                14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15,
            ),
        );
        let out = _mm_add_epi16(v, *carry);
        *carry = _mm_add_epi16(*carry, bcast);
        // SAFETY: the caller guarantees 16 readable bytes at `src_ptr` and 16 writable bytes at `dst_ptr`; accesses are unaligned.
        unsafe { _mm_storeu_si128(dst_ptr as *mut __m128i, out) };
    }

    // ---- Predictor 3 Byte Unshuffle ----

    /// # Safety
    /// each plane pointer must be valid for `P3_STRIDE1_LANES` bytes of reads and `dst` for `P3_STRIDE1_LANES` `f32` writes.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn p3_unshuffle_stride1_chunk(planes: [*const u8; 4], dst: *mut f32) {
        let [p0, p1, p2, p3] = planes;
        // SAFETY: the caller guarantees `P3_STRIDE1_LANES` readable bytes per plane and as many writable `f32`s at `dst`; accesses are unaligned.
        let (b0, b1, b2, b3) = unsafe {
            (
                _mm256_loadu_si256(p3 as *const __m256i),
                _mm256_loadu_si256(p2 as *const __m256i),
                _mm256_loadu_si256(p1 as *const __m256i),
                _mm256_loadu_si256(p0 as *const __m256i),
            )
        };
        let lo01 = _mm256_unpacklo_epi8(b0, b1);
        let hi01 = _mm256_unpackhi_epi8(b0, b1);
        let lo23 = _mm256_unpacklo_epi8(b2, b3);
        let hi23 = _mm256_unpackhi_epi8(b2, b3);

        let t0 = _mm256_unpacklo_epi16(lo01, lo23);
        let t1 = _mm256_unpackhi_epi16(lo01, lo23);
        let t2 = _mm256_unpacklo_epi16(hi01, hi23);
        let t3 = _mm256_unpackhi_epi16(hi01, hi23);

        let f0 = _mm256_castsi256_ps(_mm256_permute2x128_si256::<0x20>(t0, t1));
        let f1 = _mm256_castsi256_ps(_mm256_permute2x128_si256::<0x20>(t2, t3));
        let f2 = _mm256_castsi256_ps(_mm256_permute2x128_si256::<0x31>(t0, t1));
        let f3 = _mm256_castsi256_ps(_mm256_permute2x128_si256::<0x31>(t2, t3));

        // SAFETY: the caller guarantees `P3_STRIDE1_LANES` readable bytes per plane and as many writable `f32`s at `dst`; accesses are unaligned.
        unsafe {
            _mm256_storeu_ps(dst, f0);
            _mm256_storeu_ps(dst.add(8), f1);
            _mm256_storeu_ps(dst.add(16), f2);
            _mm256_storeu_ps(dst.add(24), f3);
        }
    }

    /// # Safety
    /// `p` must be valid for 48 bytes of reads.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn deinterleave_plane_48(p: *const u8) -> (__m128i, __m128i, __m128i) {
        let r_a = _mm_setr_epi8(0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let r_b = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14, -1, -1, -1, -1, -1);
        let r_c = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 4, 7, 10, 13);

        let g_a = _mm_setr_epi8(1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let g_b = _mm_setr_epi8(-1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1);
        let g_c = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14);

        let b_a = _mm_setr_epi8(2, 5, 8, 11, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let b_b = _mm_setr_epi8(-1, -1, -1, -1, -1, 1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1);
        let b_c = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15);

        // SAFETY: the caller guarantees 48 readable bytes at `p`; loads are unaligned.
        let (a, b, c) = unsafe {
            (
                _mm_loadu_si128(p as *const __m128i),
                _mm_loadu_si128(p.add(16) as *const __m128i),
                _mm_loadu_si128(p.add(32) as *const __m128i),
            )
        };
        let c0 = _mm_or_si128(
            _mm_or_si128(_mm_shuffle_epi8(a, r_a), _mm_shuffle_epi8(b, r_b)),
            _mm_shuffle_epi8(c, r_c),
        );
        let c1 = _mm_or_si128(
            _mm_or_si128(_mm_shuffle_epi8(a, g_a), _mm_shuffle_epi8(b, g_b)),
            _mm_shuffle_epi8(c, g_c),
        );
        let c2 = _mm_or_si128(
            _mm_or_si128(_mm_shuffle_epi8(a, b_a), _mm_shuffle_epi8(b, b_b)),
            _mm_shuffle_epi8(c, b_c),
        );
        (c0, c1, c2)
    }

    /// # Safety
    /// `dst_p` must be valid for 16 `f32` writes.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn transpose_store_16(bytes: [__m128i; 4], dst_p: *mut f32) {
        let [b0, b1, b2, b3] = bytes;
        let lo01 = _mm_unpacklo_epi8(b0, b1);
        let hi01 = _mm_unpackhi_epi8(b0, b1);
        let lo23 = _mm_unpacklo_epi8(b2, b3);
        let hi23 = _mm_unpackhi_epi8(b2, b3);

        let f0 = _mm_castsi128_ps(_mm_unpacklo_epi16(lo01, lo23));
        let f1 = _mm_castsi128_ps(_mm_unpackhi_epi16(lo01, lo23));
        let f2 = _mm_castsi128_ps(_mm_unpacklo_epi16(hi01, hi23));
        let f3 = _mm_castsi128_ps(_mm_unpackhi_epi16(hi01, hi23));

        let v0 = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(f0), f1);
        let v1 = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(f2), f3);
        // SAFETY: the caller guarantees 16 writable `f32`s at `dst_p`; stores are unaligned.
        unsafe {
            _mm256_storeu_ps(dst_p, v0);
            _mm256_storeu_ps(dst_p.add(8), v1);
        }
    }

    /// # Safety
    /// each plane pointer must be valid for 48 bytes of reads and each `dsts[k]` for 16 `f32` writes.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn p3_unshuffle_stride3_16(planes: [*const u8; 4], dsts: [*mut f32; 3]) {
        let [p0, p1, p2, p3] = planes;
        // SAFETY: the caller guarantees 48 readable bytes per plane and 16 writable `f32`s per destination, exactly what the callees require.
        let d3 = unsafe { deinterleave_plane_48(p3) };
        // SAFETY: the caller guarantees 48 readable bytes per plane and 16 writable `f32`s per destination, exactly what the callees require.
        let d2 = unsafe { deinterleave_plane_48(p2) };
        // SAFETY: the caller guarantees 48 readable bytes per plane and 16 writable `f32`s per destination, exactly what the callees require.
        let d1 = unsafe { deinterleave_plane_48(p1) };
        // SAFETY: the caller guarantees 48 readable bytes per plane and 16 writable `f32`s per destination, exactly what the callees require.
        let d0 = unsafe { deinterleave_plane_48(p0) };
        // SAFETY: the caller guarantees 48 readable bytes per plane and 16 writable `f32`s per destination, exactly what the callees require.
        unsafe {
            transpose_store_16([d3.0, d2.0, d1.0, d0.0], dsts[0]);
            transpose_store_16([d3.1, d2.1, d1.1, d0.1], dsts[1]);
            transpose_store_16([d3.2, d2.2, d1.2, d0.2], dsts[2]);
        }
    }

    /// Interleave 2 MSB-first byte planes (`[p0, p1]`) into 32 little-endian `u16` samples.
    ///
    /// # Safety
    /// each plane pointer must be valid for `P3_U16_STRIDE1_LANES` bytes of reads and `dst`
    /// for `P3_U16_STRIDE1_LANES` `u16` writes.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn p3_unshuffle_u16_stride1_chunk(planes: [*const u8; 2], dst: *mut u16) {
        let [p0, p1] = planes;
        // SAFETY: caller guarantees 32 readable bytes per plane.
        let (b0, b1) = unsafe {
            (
                _mm256_loadu_si256(p1 as *const __m256i),
                _mm256_loadu_si256(p0 as *const __m256i),
            )
        };
        let lo = _mm256_unpacklo_epi8(b0, b1);
        let hi = _mm256_unpackhi_epi8(b0, b1);
        let out0 = _mm256_permute2x128_si256::<0x20>(lo, hi);
        let out1 = _mm256_permute2x128_si256::<0x31>(lo, hi);
        let d = dst as *mut u8;
        // SAFETY: caller guarantees 64 writable bytes at `dst`.
        unsafe {
            _mm256_storeu_si256(d as *mut __m256i, out0);
            _mm256_storeu_si256(d.add(32) as *mut __m256i, out1);
        }
    }

    /// Interleave 8 MSB-first byte planes (`[p0..p7]`) into 16 little-endian `f64` samples.
    ///
    /// # Safety
    /// each plane pointer must be valid for `P3_F64_STRIDE1_LANES` bytes of reads and `dst`
    /// for `P3_F64_STRIDE1_LANES` `f64` writes.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn p3_unshuffle_f64_stride1_chunk(planes: [*const u8; 8], dst: *mut f64) {
        let [p0, p1, p2, p3, p4, p5, p6, p7] = planes;
        // SAFETY: caller guarantees 16 readable bytes per plane.
        let (b0, b1, b2, b3, b4, b5, b6, b7) = unsafe {
            (
                _mm_loadu_si128(p7 as *const __m128i),
                _mm_loadu_si128(p6 as *const __m128i),
                _mm_loadu_si128(p5 as *const __m128i),
                _mm_loadu_si128(p4 as *const __m128i),
                _mm_loadu_si128(p3 as *const __m128i),
                _mm_loadu_si128(p2 as *const __m128i),
                _mm_loadu_si128(p1 as *const __m128i),
                _mm_loadu_si128(p0 as *const __m128i),
            )
        };
        let s01_lo = _mm_unpacklo_epi8(b0, b1);
        let s01_hi = _mm_unpackhi_epi8(b0, b1);
        let s23_lo = _mm_unpacklo_epi8(b2, b3);
        let s23_hi = _mm_unpackhi_epi8(b2, b3);
        let s45_lo = _mm_unpacklo_epi8(b4, b5);
        let s45_hi = _mm_unpackhi_epi8(b4, b5);
        let s67_lo = _mm_unpacklo_epi8(b6, b7);
        let s67_hi = _mm_unpackhi_epi8(b6, b7);

        let q0_0 = _mm_unpacklo_epi16(s01_lo, s23_lo);
        let q0_1 = _mm_unpackhi_epi16(s01_lo, s23_lo);
        let q0_2 = _mm_unpacklo_epi16(s01_hi, s23_hi);
        let q0_3 = _mm_unpackhi_epi16(s01_hi, s23_hi);

        let q1_0 = _mm_unpacklo_epi16(s45_lo, s67_lo);
        let q1_1 = _mm_unpackhi_epi16(s45_lo, s67_lo);
        let q1_2 = _mm_unpacklo_epi16(s45_hi, s67_hi);
        let q1_3 = _mm_unpackhi_epi16(s45_hi, s67_hi);

        let d = dst as *mut u8;
        // SAFETY: caller guarantees 128 writable bytes at `dst`.
        unsafe {
            _mm_storeu_si128(d as *mut __m128i, _mm_unpacklo_epi32(q0_0, q1_0));
            _mm_storeu_si128(d.add(16) as *mut __m128i, _mm_unpackhi_epi32(q0_0, q1_0));
            _mm_storeu_si128(d.add(32) as *mut __m128i, _mm_unpacklo_epi32(q0_1, q1_1));
            _mm_storeu_si128(d.add(48) as *mut __m128i, _mm_unpackhi_epi32(q0_1, q1_1));
            _mm_storeu_si128(d.add(64) as *mut __m128i, _mm_unpacklo_epi32(q0_2, q1_2));
            _mm_storeu_si128(d.add(80) as *mut __m128i, _mm_unpackhi_epi32(q0_2, q1_2));
            _mm_storeu_si128(d.add(96) as *mut __m128i, _mm_unpacklo_epi32(q0_3, q1_3));
            _mm_storeu_si128(d.add(112) as *mut __m128i, _mm_unpackhi_epi32(q0_3, q1_3));
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) mod decode {
    use core::arch::wasm32::*;

    pub(crate) type Carry1 = v128;
    pub(crate) type Carry3 = v128;
    pub(crate) const STRIDE3_READ_BYTES: usize = 16;
    pub(crate) const STRIDE3_ADVANCE_BYTES: usize = 12;

    pub(crate) const P2_F32_LANES: usize = 4;
    pub(crate) type P2F32Carry = v128;

    pub(crate) type P2U16Carry = v128;

    pub(crate) const P3_STRIDE1_LANES: usize = 16;
    pub(crate) const P3_U16_STRIDE1_LANES: usize = 16;
    pub(crate) const P3_F64_STRIDE1_LANES: usize = 16;

    #[inline(always)]
    pub(crate) unsafe fn carry1_zero() -> Carry1 {
        u8x16_splat(0)
    }

    /// # Safety
    /// `ptr` must be valid for 16 bytes of reads and writes.
    #[inline(always)]
    pub(crate) unsafe fn prefix_sum_u8_stride1_16(ptr: *mut u8, carry: &mut Carry1) {
        let zero = u8x16_splat(0);
        // SAFETY: the caller guarantees 16 readable/writable bytes at `ptr`; accesses are unaligned.
        unsafe {
            let mut v = v128_load(ptr as *const v128);
            v = u8x16_add(
                v,
                i8x16_shuffle::<15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30>(
                    zero, v,
                ),
            );
            v = u8x16_add(
                v,
                i8x16_shuffle::<14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29>(
                    zero, v,
                ),
            );
            v = u8x16_add(
                v,
                i8x16_shuffle::<12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27>(
                    zero, v,
                ),
            );
            v = u8x16_add(
                v,
                i8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23>(
                    zero, v,
                ),
            );
            let bcast =
                i8x16_shuffle::<15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15>(
                    v, v,
                );
            let out = u8x16_add(v, *carry);
            v128_store(ptr as *mut v128, out);
            *carry = u8x16_add(*carry, bcast);
        }
    }

    /// # Safety
    /// `ptr` must be valid for 16 bytes of reads and writes.
    #[inline(always)]
    pub(crate) unsafe fn prefix_sum_u8_stride4_16(ptr: *mut u8, carry: &mut Carry1) {
        let zero = u8x16_splat(0);
        // SAFETY: the caller guarantees 16 readable/writable bytes at `ptr`; accesses are unaligned.
        unsafe {
            let mut v = v128_load(ptr as *const v128);
            v = u8x16_add(
                v,
                i8x16_shuffle::<12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27>(
                    zero, v,
                ),
            );
            v = u8x16_add(
                v,
                i8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23>(
                    zero, v,
                ),
            );
            let bcast = u32x4_shuffle::<3, 3, 3, 3>(v, v);
            let out = u8x16_add(v, *carry);
            v128_store(ptr as *mut v128, out);
            *carry = u8x16_add(*carry, bcast);
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn carry3_zero() -> Carry3 {
        u8x16_splat(0)
    }

    /// # Safety
    /// `ptr` must be valid for `STRIDE3_READ_BYTES` bytes of reads and writes.
    #[inline(always)]
    pub(crate) unsafe fn prefix_sum_u8_stride3_chunk(ptr: *mut u8, carry: &mut Carry3) {
        let zero = u8x16_splat(0);
        // SAFETY: the caller guarantees `STRIDE3_READ_BYTES` readable/writable bytes at `ptr` (writes touch no more than that); accesses are unaligned.
        unsafe {
            let mut v = v128_load(ptr as *const v128);
            v = u8x16_add(
                v,
                i8x16_shuffle::<13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28>(
                    zero, v,
                ),
            );
            v = u8x16_add(
                v,
                i8x16_shuffle::<10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25>(
                    zero, v,
                ),
            );
            let bcast = i8x16_shuffle::<9, 10, 11, 9, 10, 11, 9, 10, 11, 9, 10, 11, 16, 16, 16, 16>(
                v, zero,
            );
            let out = u8x16_add(v, *carry);
            v128_store64_lane::<0>(out, ptr as *mut u64);
            v128_store32_lane::<2>(out, ptr.add(8) as *mut u32);
            *carry = u8x16_add(*carry, bcast);
        }
    }

    // ---- Predictor 2 F32 ----

    #[inline(always)]
    pub(crate) unsafe fn p2_f32_carry_zero() -> P2F32Carry {
        u32x4_splat(0)
    }

    #[inline(always)]
    pub(crate) unsafe fn p2_f32_carry_scalar(carry: P2F32Carry) -> u32 {
        u32x4_extract_lane::<0>(carry)
    }

    /// # Safety
    /// `src_ptr` must be valid for `P2_F32_LANES * 4` bytes of reads and `dst_ptr` for as many bytes of writes (they may alias).
    #[inline(always)]
    pub(crate) unsafe fn p2_f32_step_chunk(
        src_ptr: *const u8,
        dst_ptr: *mut u8,
        carry: &mut P2F32Carry,
    ) {
        // SAFETY: the caller guarantees 16 readable and writable bytes, possibly unaligned.
        unsafe {
            let v = v128_load(src_ptr.cast());
            v128_store(dst_ptr.cast(), p2_f32_prefix(v, carry));
        }
    }

    #[inline(always)]
    pub(crate) fn p2_f32_prefix(mut v: v128, carry: &mut P2F32Carry) -> v128 {
        let zero = u32x4_splat(0);
        v = u32x4_add(v, u32x4_shuffle::<3, 4, 5, 6>(zero, v));
        v = u32x4_add(v, u32x4_shuffle::<2, 3, 4, 5>(zero, v));
        let bcast = u32x4_shuffle::<3, 3, 3, 3>(v, v);
        let out = u32x4_add(v, *carry);
        *carry = u32x4_add(*carry, bcast);
        out
    }

    // ---- Predictor 2 U16 ----

    #[inline(always)]
    pub(crate) unsafe fn p2_u16_carry_zero() -> P2U16Carry {
        u16x8_splat(0)
    }

    /// # Safety
    /// `src_ptr` must be valid for 16 bytes of reads and `dst_ptr` for 16 bytes of writes (they may alias).
    #[inline(always)]
    pub(crate) unsafe fn p2_u16_step_8(
        src_ptr: *const u8,
        dst_ptr: *mut u8,
        carry: &mut P2U16Carry,
    ) {
        // SAFETY: the caller guarantees 16 readable bytes at `src_ptr` and 16 writable bytes at `dst_ptr`; accesses are unaligned.
        unsafe {
            let zero = u16x8_splat(0);
            let mut v = v128_load(src_ptr as *const v128);
            v = u16x8_add(v, u16x8_shuffle::<7, 8, 9, 10, 11, 12, 13, 14>(zero, v));
            v = u16x8_add(v, u16x8_shuffle::<6, 7, 8, 9, 10, 11, 12, 13>(zero, v));
            v = u16x8_add(v, u16x8_shuffle::<4, 5, 6, 7, 8, 9, 10, 11>(zero, v));
            let bcast = u16x8_shuffle::<7, 7, 7, 7, 7, 7, 7, 7>(v, v);
            let out = u16x8_add(v, *carry);
            *carry = u16x8_add(*carry, bcast);
            v128_store(dst_ptr as *mut v128, out);
        }
    }

    // ---- Predictor 3 Byte Unshuffle ----

    /// # Safety
    /// each plane pointer must be valid for `P3_STRIDE1_LANES` bytes of reads and `dst` for `P3_STRIDE1_LANES` `f32` writes.
    #[inline(always)]
    pub(crate) unsafe fn p3_unshuffle_stride1_chunk(planes: [*const u8; 4], dst: *mut f32) {
        // SAFETY: the caller guarantees `P3_STRIDE1_LANES` readable bytes per plane and as many writable `f32`s at `dst`; accesses are unaligned.
        unsafe {
            let [p0, p1, p2, p3] = planes;
            let b0 = v128_load(p3 as *const v128);
            let b1 = v128_load(p2 as *const v128);
            let b2 = v128_load(p1 as *const v128);
            let b3 = v128_load(p0 as *const v128);

            let lo01 =
                i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(b0, b1);
            let hi01 = i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                b0, b1,
            );
            let lo23 =
                i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(b2, b3);
            let hi23 = i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                b2, b3,
            );

            let f0 = u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(lo01, lo23);
            let f1 = u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(lo01, lo23);
            let f2 = u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(hi01, hi23);
            let f3 = u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(hi01, hi23);

            v128_store(dst as *mut v128, f0);
            v128_store(dst.add(4) as *mut v128, f1);
            v128_store(dst.add(8) as *mut v128, f2);
            v128_store(dst.add(12) as *mut v128, f3);
        }
    }

    /// Interleave 2 MSB-first byte planes (`[p0, p1]`) into 16 little-endian `u16` samples.
    ///
    /// # Safety
    /// each plane pointer must be valid for `P3_U16_STRIDE1_LANES` bytes of reads and `dst`
    /// for `P3_U16_STRIDE1_LANES` `u16` writes.
    #[inline(always)]
    pub(crate) unsafe fn p3_unshuffle_u16_stride1_chunk(planes: [*const u8; 2], dst: *mut u16) {
        // SAFETY: caller guarantees 16 readable bytes per plane and 32 writable bytes at `dst`.
        unsafe {
            let [p0, p1] = planes;
            let a = v128_load(p1 as *const v128);
            let b = v128_load(p0 as *const v128);
            let lo = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(a, b);
            let hi =
                i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(a, b);
            let d = dst as *mut u8;
            v128_store(d as *mut v128, lo);
            v128_store(d.add(16) as *mut v128, hi);
        }
    }

    /// Interleave 8 MSB-first byte planes (`[p0..p7]`) into 16 little-endian `f64` samples.
    ///
    /// # Safety
    /// each plane pointer must be valid for `P3_F64_STRIDE1_LANES` bytes of reads and `dst`
    /// for `P3_F64_STRIDE1_LANES` `f64` writes.
    #[inline(always)]
    pub(crate) unsafe fn p3_unshuffle_f64_stride1_chunk(planes: [*const u8; 8], dst: *mut f64) {
        // SAFETY: caller guarantees 16 readable bytes per plane and 128 writable bytes at `dst`.
        unsafe {
            let [p0, p1, p2, p3, p4, p5, p6, p7] = planes;
            let b0 = v128_load(p7 as *const v128);
            let b1 = v128_load(p6 as *const v128);
            let b2 = v128_load(p5 as *const v128);
            let b3 = v128_load(p4 as *const v128);
            let b4 = v128_load(p3 as *const v128);
            let b5 = v128_load(p2 as *const v128);
            let b6 = v128_load(p1 as *const v128);
            let b7 = v128_load(p0 as *const v128);

            let s01_lo =
                i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(b0, b1);
            let s01_hi =
                i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                    b0, b1,
                );
            let s23_lo =
                i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(b2, b3);
            let s23_hi =
                i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                    b2, b3,
                );
            let s45_lo =
                i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(b4, b5);
            let s45_hi =
                i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                    b4, b5,
                );
            let s67_lo =
                i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(b6, b7);
            let s67_hi =
                i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                    b6, b7,
                );

            let q0_0 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(s01_lo, s23_lo);
            let q0_1 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(s01_lo, s23_lo);
            let q0_2 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(s01_hi, s23_hi);
            let q0_3 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(s01_hi, s23_hi);

            let q1_0 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(s45_lo, s67_lo);
            let q1_1 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(s45_lo, s67_lo);
            let q1_2 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(s45_hi, s67_hi);
            let q1_3 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(s45_hi, s67_hi);

            let d = dst as *mut u8;
            v128_store(d as *mut v128, i32x4_shuffle::<0, 4, 1, 5>(q0_0, q1_0));
            v128_store(
                d.add(16) as *mut v128,
                i32x4_shuffle::<2, 6, 3, 7>(q0_0, q1_0),
            );
            v128_store(
                d.add(32) as *mut v128,
                i32x4_shuffle::<0, 4, 1, 5>(q0_1, q1_1),
            );
            v128_store(
                d.add(48) as *mut v128,
                i32x4_shuffle::<2, 6, 3, 7>(q0_1, q1_1),
            );
            v128_store(
                d.add(64) as *mut v128,
                i32x4_shuffle::<0, 4, 1, 5>(q0_2, q1_2),
            );
            v128_store(
                d.add(80) as *mut v128,
                i32x4_shuffle::<2, 6, 3, 7>(q0_2, q1_2),
            );
            v128_store(
                d.add(96) as *mut v128,
                i32x4_shuffle::<0, 4, 1, 5>(q0_3, q1_3),
            );
            v128_store(
                d.add(112) as *mut v128,
                i32x4_shuffle::<2, 6, 3, 7>(q0_3, q1_3),
            );
        }
    }
}
