//! Unit tests (crate-internal: they exercise private SIMD kernels against scalar references).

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
