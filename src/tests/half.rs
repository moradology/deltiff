use crate::{f16_to_f32, f32_to_f16_bits};

// Expected values are exact bit patterns rather than `powi` results: Miri (and the language
// spec) allow `powi` to be imprecise.
#[test]
fn f16_to_f32_handles_normals_subnormals_inf_nan_and_neg_zero() {
    assert_eq!(f16_to_f32(0x3C00), 1.0);
    assert_eq!(f16_to_f32(0xC000), -2.0);
    assert_eq!(f16_to_f32(0x7BFF), 65504.0);
    assert_eq!(f16_to_f32(0x0001), f32::from_bits(0x3380_0000)); // 2^-24, smallest subnormal
    assert_eq!(f16_to_f32(0x03FF), f32::from_bits(0x387F_C000)); // 1023 * 2^-24, largest subnormal
    assert_eq!(f16_to_f32(0x0400), f32::from_bits(0x3880_0000)); // 2^-14, smallest normal
    assert_eq!(f16_to_f32(0x7C00), f32::INFINITY);
    assert_eq!(f16_to_f32(0xFC00), f32::NEG_INFINITY);
    assert!(f16_to_f32(0x7E00).is_nan());
    let nz = f16_to_f32(0x8000);
    assert_eq!(nz, 0.0);
    assert!(nz.is_sign_negative());
    // NaN payload is preserved.
    assert_eq!(f16_to_f32(0x7D55).to_bits() & 0x007F_FFFF, 0x155 << 13);
}

#[test]
fn f32_to_f16_bits_rounds_saturates_and_roundtrips_every_non_nan_pattern() {
    for bits in 0..=u16::MAX {
        let v = f16_to_f32(bits);
        if v.is_nan() {
            assert!(f16_to_f32(f32_to_f16_bits(v)).is_nan(), "bits={bits:#06x}");
        } else {
            assert_eq!(f32_to_f16_bits(v), bits, "bits={bits:#06x}");
        }
    }
    assert_eq!(f32_to_f16_bits(65520.0), 0x7C00); // rounds up to infinity
    assert_eq!(f32_to_f16_bits(1.0e9), 0x7C00);
    assert_eq!(f32_to_f16_bits(-1.0e9), 0xFC00);
    assert_eq!(f32_to_f16_bits(1.0e-12), 0x0000);
    assert_eq!(f32_to_f16_bits(-1.0e-12), 0x8000);
    assert_eq!(f32_to_f16_bits(f32::NAN) & 0x7C00, 0x7C00);
    // Ties to even: 1 + 2^-11 is exactly halfway between 1.0 and 1 + 2^-10.
    assert_eq!(f32_to_f16_bits(f32::from_bits(0x3F80_1000)), 0x3C00);
    assert_eq!(f32_to_f16_bits(f32::from_bits(0x3F80_3000)), 0x3C02);
    // -9999.0 quantizes to -10000.0 in binary16.
    assert_eq!(f16_to_f32(f32_to_f16_bits(-9999.0)), -10000.0);
}
