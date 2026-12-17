//! Unit tests (crate-internal: they exercise private SIMD kernels against scalar references).

#![allow(unknown_lints)]
#![allow(clippy::chunks_exact_to_as_chunks)]

mod half;
mod kernels;
mod p2;
mod p3;
mod shuffle;

/// Deterministic xorshift byte generator.
pub(crate) fn bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8
        })
        .collect()
}

/// Start offsets for misalignment sweeps. Miri gets a representative subset (every residue
/// mod 2/4/8 is still covered) because the full sweep takes far too long under interpretation.
pub(crate) fn offsets() -> Vec<usize> {
    if cfg!(miri) {
        vec![0, 1, 2, 3, 5, 7]
    } else {
        (0..32).collect()
    }
}

/// Under Miri, keep every `n`-th item of an exhaustive parameter list.
pub(crate) fn thin<T: Copy>(items: &[T], n: usize) -> Vec<T> {
    if cfg!(miri) {
        items.iter().copied().step_by(n).collect()
    } else {
        items.to_vec()
    }
}

pub(super) fn assert_same_codec<T: Eq + std::hash::Hash + std::fmt::Debug>(auto: T, scalar: T) {
    use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher};
    let hasher = BuildHasherDefault::<DefaultHasher>::default();
    assert_eq!(auto, scalar);
    assert_eq!(hasher.hash_one(auto), hasher.hash_one(scalar));
}

#[test]
fn default_tile_is_empty_and_single_band() {
    let dims = crate::TileDims::default();
    assert_eq!((dims.width, dims.height, dims.samples_per_pixel), (0, 0, 1));
    assert_eq!(crate::Layout::from_dims(dims), crate::Layout::new(0, 0, 1));
}
