//! Adapted from blosc-decode's shuffle/simd_neon.rs. The same 16-element
//! zip stages serve all three widths. Callers supply planes in output order.
use core::arch::aarch64::*;

#[inline]
#[target_feature(enable = "neon")]
fn zip4(a: uint8x16_t, b: uint8x16_t, c: uint8x16_t, d: uint8x16_t) -> [uint8x16_t; 4] {
    let ab0 = vreinterpretq_u16_u8(vzip1q_u8(a, b));
    let ab1 = vreinterpretq_u16_u8(vzip2q_u8(a, b));
    let cd0 = vreinterpretq_u16_u8(vzip1q_u8(c, d));
    let cd1 = vreinterpretq_u16_u8(vzip2q_u8(c, d));
    [
        vreinterpretq_u8_u16(vzip1q_u16(ab0, cd0)),
        vreinterpretq_u8_u16(vzip2q_u16(ab0, cd0)),
        vreinterpretq_u8_u16(vzip1q_u16(ab1, cd1)),
        vreinterpretq_u8_u16(vzip2q_u16(ab1, cd1)),
    ]
}

#[inline]
pub(crate) fn unshuffle<const N: usize>(planes: [&[u8]; N], dst: &mut [u8]) {
    const { assert!(matches!(N, 2 | 4 | 8)) };
    let count = planes.iter().fold(dst.len() / N, |n, p| n.min(p.len()));
    let done = count / 16 * 16;
    for i in (0..done).step_by(16) {
        // SAFETY: NEON is enabled by the module cfg. Each plane has at least
        // i + 16 bytes and (i + 16) * N <= count * N <= dst.len(). The stores
        // cover exactly N consecutive vectors. Byte loads/stores allow unaligned data.
        unsafe {
            let v = planes.map(|p| vld1q_u8(p.as_ptr().add(i)));
            let out = dst.as_mut_ptr().add(i * N);
            if N == 2 {
                vst1q_u8(out, vzip1q_u8(v[0], v[1]));
                vst1q_u8(out.add(16), vzip2q_u8(v[0], v[1]));
            } else {
                let lo = zip4(v[0], v[1], v[2], v[3]);
                if N == 4 {
                    for (k, x) in lo.into_iter().enumerate() {
                        vst1q_u8(out.add(k * 16), x);
                    }
                } else {
                    let hi = zip4(v[4], v[5], v[6], v[7]);
                    for k in 0..4 {
                        let a = vreinterpretq_u32_u8(lo[k]);
                        let b = vreinterpretq_u32_u8(hi[k]);
                        vst1q_u8(out.add(k * 32), vreinterpretq_u8_u32(vzip1q_u32(a, b)));
                        vst1q_u8(out.add(k * 32 + 16), vreinterpretq_u8_u32(vzip2q_u32(a, b)));
                    }
                }
            }
        }
    }
    super::unshuffle_tail(planes, &mut dst[done * N..count * N], done);
}
