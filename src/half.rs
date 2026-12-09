/// Convert an IEEE 754 binary16 bit pattern to `f32` (exact; NaN payload bits are preserved).
#[inline]
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let f_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal: normalize to binary32.
            let mut m = mant;
            let mut e = 127u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        // Inf or NaN (preserve quiet/signaling payload bits).
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f_bits)
}

/// Convert an `f32` to an IEEE 754 binary16 bit pattern (round-to-nearest-even).
///
/// Values beyond the binary16 range saturate to infinity; every NaN maps to the canonical
/// quiet NaN `0x7E00` (with the sign preserved).
#[inline]
#[must_use]
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp32 = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp32 == 255 {
        if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00
        }
    } else {
        let mut exp16 = exp32 - 127 + 15;
        if exp16 >= 31 {
            sign | 0x7C00
        } else if exp16 <= 0 {
            if exp16 < -10 {
                sign
            } else {
                let shift = (14 - exp16) as u32;
                let full = mant | 0x0080_0000;
                let half = 1u32 << (shift - 1);
                let rem = full & ((1u32 << shift) - 1);
                let mut m16 = full >> shift;
                if rem > half || (rem == half && (m16 & 1) != 0) {
                    m16 += 1;
                }
                sign | (m16 as u16)
            }
        } else {
            let half = mant & 0x1FFF;
            let mut m16 = mant >> 13;
            if half > 0x1000 || (half == 0x1000 && (m16 & 1) != 0) {
                m16 += 1;
            }
            if m16 == 0x0400 {
                m16 = 0;
                exp16 += 1;
            }
            if exp16 >= 31 {
                sign | 0x7C00
            } else {
                sign | ((exp16 as u16) << 10) | (m16 as u16)
            }
        }
    }
}
