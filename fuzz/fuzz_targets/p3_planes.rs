//! `p3_planes(layout, sample_bits, alignment, bytes)`
//!
//! Predictor 3 copying decode, in-place decode and the `*_with_scratch` variants are compared
//! against a scalar plane-transpose reference; encoded bytes are checked independently against
//! a scalar reference encoder (typed band-planar and chunky in-place). Floating-point values are
//! compared by **bits** (NaN payloads, signed zero, raw f16). Byte buffers start at offsets
//! 0..=31, may be one short or oversized, and padding / tails must stay untouched. Extreme
//! layouts with tiny buffers must be rejected.
#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use tiff_predictor::{Error, TileLayout, f16_to_f32, predictor3};

const PAD: u8 = 0x6B;

#[derive(Debug, Arbitrary)]
enum Len {
    Exact,
    OneShort,
    Oversized(u8),
}

#[derive(Debug, Arbitrary)]
struct Input {
    width: u8,
    height: u8,
    spp: u8,
    sample_bits: u8,
    alignment: u8,
    len: Len,
    extreme: Option<u8>,
    bytes: Vec<u8>,
}

/// Reference decode: per row, prefix-sum bytes with stride `spp`, then gather MSB-first planes
/// into band-planar little-endian samples.
fn ref_decode(enc: &[u8], l: TileLayout, b: usize) -> Vec<Vec<u8>> {
    let (w, h, spp) = (l.width, l.height, l.samples_per_pixel);
    let spr = w * spp;
    let pixels = w * h;
    let mut out = vec![vec![0u8; b]; pixels * spp];
    for y in 0..h {
        let mut row = enc[y * spr * b..(y + 1) * spr * b].to_vec();
        for i in spp..row.len() {
            row[i] = row[i].wrapping_add(row[i - spp]);
        }
        for x in 0..w {
            for s in 0..spp {
                let idx = x * spp + s;
                let sample = &mut out[s * pixels + y * w + x];
                for k in 0..b {
                    sample[b - 1 - k] = row[k * spr + idx];
                }
            }
        }
    }
    out
}

/// Reference encode of band-planar little-endian samples.
fn ref_encode(samples: &[Vec<u8>], l: TileLayout, b: usize) -> Vec<u8> {
    let (w, h, spp) = (l.width, l.height, l.samples_per_pixel);
    let spr = w * spp;
    let pixels = w * h;
    let mut out = vec![0u8; spr * b * h];
    for y in 0..h {
        let row = &mut out[y * spr * b..(y + 1) * spr * b];
        for x in 0..w {
            for s in 0..spp {
                let v = &samples[s * pixels + y * w + x];
                for k in 0..b {
                    row[k * spr + x * spp + s] = v[b - 1 - k];
                }
            }
        }
        for i in (spp..row.len()).rev() {
            row[i] = row[i].wrapping_sub(row[i - spp]);
        }
    }
    out
}

/// Band-planar samples -> chunky little-endian bytes (the `encode_in_place` input layout).
fn chunky(samples: &[Vec<u8>], l: TileLayout, b: usize) -> Vec<u8> {
    let (w, h, spp) = (l.width, l.height, l.samples_per_pixel);
    let mut out = vec![0u8; w * h * spp * b];
    for y in 0..h {
        for x in 0..w {
            for s in 0..spp {
                let o = ((y * w + x) * spp + s) * b;
                out[o..o + b].copy_from_slice(&samples[s * w * h + y * w + x]);
            }
        }
    }
    out
}

macro_rules! typed {
    ($t:ty, $n:literal) => {{
        (
            |s: &[Vec<u8>]| -> Vec<$t> {
                s.iter()
                    .map(|v| <$t>::from_le_bytes(<[u8; $n]>::try_from(&v[..]).unwrap()))
                    .collect()
            },
            |v: &[$t]| -> Vec<Vec<u8>> { v.iter().map(|x| x.to_le_bytes().to_vec()).collect() },
        )
    }};
}

/// Check every decode/encode entry point for one sample type.
macro_rules! check_type {
    ($t:ty, $n:literal, $dec:ident, $dec_s:ident, $dec_ip:ident, $enc:ident, $enc_s:ident,
     $data:expr, $l:expr, $off:expr, $need:expr, $len:expr) => {{
        let (data, l, off, need, len): (&[u8], TileLayout, usize, usize, usize) =
            ($data, $l, $off, $need, $len);
        let (to_typed, to_bytes) = typed!($t, $n);
        let n = l.width * l.height * l.samples_per_pixel;
        let sentinel: $t = <$t>::from_le_bytes([0xEE; $n]);
        let mut backing = vec![PAD; off + len + 16];
        backing[off..off + len].copy_from_slice(data);
        let src = &backing[off..off + len];
        let mut scratch = vec![PAD; predictor3::scratch_len(l, $n).unwrap() + 7];

        if len < need {
            let mut dst = vec![sentinel; n + 3];
            assert!(predictor3::$dec(src, l, &mut dst).is_err());
            assert!(predictor3::$dec_s(src, l, &mut dst, &mut scratch).is_err());
            let mut ip = backing.clone();
            assert!(predictor3::$dec_ip(&mut ip[off..off + len], l, &mut dst).is_err());
            assert!(predictor3::encode_in_place(&mut ip[off..off + len], l, $n).is_err());
            assert_eq!(ip, backing);
            assert!(
                dst.iter()
                    .all(|v| v.to_le_bytes() == sentinel.to_le_bytes())
            );
            return;
        }

        // Decode arbitrary bytes, compare against the scalar transpose (bitwise).
        let want = ref_decode(&src[..need], l, $n);
        let mut dst = vec![sentinel; n + 3];
        predictor3::$dec(src, l, &mut dst).unwrap();
        assert_eq!(to_bytes(&dst[..n]), want, "copying decode");
        assert!(
            dst[n..]
                .iter()
                .all(|v| v.to_le_bytes() == sentinel.to_le_bytes())
        );
        assert_eq!(
            &backing[off..off + len],
            data,
            "copying decode modified source"
        );

        let mut dst_s = vec![sentinel; n];
        predictor3::$dec_s(src, l, &mut dst_s, &mut scratch).unwrap();
        assert_eq!(to_bytes(&dst_s), want, "decode with scratch");
        let row = predictor3::scratch_len(l, $n).unwrap();
        assert!(
            scratch[row..].iter().all(|&b| b == PAD),
            "scratch tail touched"
        );

        let mut ip = backing.clone();
        let mut dst_ip = vec![sentinel; n];
        predictor3::$dec_ip(&mut ip[off..off + len], l, &mut dst_ip).unwrap();
        assert_eq!(to_bytes(&dst_ip), want, "in-place decode");
        assert!(ip[..off].iter().all(|&b| b == PAD));
        assert_eq!(
            &ip[off + need..off + len],
            &data[need..],
            "in-place decode touched tail"
        );
        assert!(ip[off + len..].iter().all(|&b| b == PAD));

        // Encode independently: typed band-planar samples taken straight from the input bytes.
        let samples: Vec<Vec<u8>> = data[..need].chunks_exact($n).map(|c| c.to_vec()).collect();
        let typed_src = to_typed(&samples);
        let want_enc = ref_encode(&samples, l, $n);
        let mut enc = vec![PAD; off + len + 16];
        predictor3::$enc(&typed_src, l, &mut enc[off..off + len]).unwrap();
        assert_eq!(&enc[off..off + need], &want_enc[..], "typed encode");
        assert!(
            enc[..off]
                .iter()
                .chain(&enc[off + need..])
                .all(|&b| b == PAD)
        );

        let mut enc_s = vec![0u8; need];
        predictor3::$enc_s(&typed_src, l, &mut enc_s, &mut scratch).unwrap();
        assert_eq!(enc_s, want_enc, "typed encode with scratch");

        let mut ch = vec![PAD; off + len + 16];
        ch[off..off + need].copy_from_slice(&chunky(&samples, l, $n));
        predictor3::encode_in_place(&mut ch[off..off + len], l, $n).unwrap();
        assert_eq!(&ch[off..off + need], &want_enc[..], "encode_in_place");
        assert!(
            ch[..off].iter().chain(&ch[off + len..]).all(|&b| b == PAD),
            "encode_in_place padding modified"
        );
        assert!(
            ch[off + need..off + len].iter().all(|&b| b == PAD),
            "encode_in_place touched tail"
        );
        let mut ch2 = vec![0u8; need];
        ch2.copy_from_slice(&chunky(&samples, l, $n));
        predictor3::encode_in_place_with_scratch(&mut ch2, l, $n, &mut scratch).unwrap();
        assert_eq!(ch2, want_enc, "encode_in_place_with_scratch");

        // Round trip, bitwise.
        let mut back = vec![sentinel; n];
        predictor3::$dec(&want_enc, l, &mut back).unwrap();
        assert_eq!(to_bytes(&back), samples, "round trip");
        want
    }};
}

fuzz_target!(|inp: Input| {
    let b = match inp.sample_bits % 3 {
        0 => 2usize,
        1 => 4,
        _ => 8,
    };
    let off = usize::from(inp.alignment % 32);

    if let Some(e) = inp.extreme {
        let l = TileLayout::new(usize::MAX >> (e % 24), 3, 1 + usize::from(e % 4));
        let tiny = vec![0u8; 64];
        assert!(matches!(
            predictor3::decode_f32(&tiny, l, &mut [0.0; 16]),
            Err(Error::SizeMismatch { .. })
        ));
        assert!(predictor3::decode_f64(&tiny, l, &mut [0.0; 8]).is_err());
        assert!(predictor3::decode_f16_bits(&tiny, l, &mut [0; 32]).is_err());
        assert!(predictor3::encode_f32(&[0.0; 16], l, &mut tiny.clone()).is_err());
        assert!(predictor3::encode_in_place(&mut tiny.clone(), l, b).is_err());
        return;
    }

    let spp = match inp.spp % 6 {
        0 | 1 => 1,
        2 => 3,
        3 => 4,
        4 => 2,
        _ => 5,
    };
    let l = TileLayout::new(
        usize::from(inp.width % 64),
        usize::from(inp.height % 5),
        spp,
    );
    let need = l.width * l.height * spp * b;
    let len = match inp.len {
        Len::Exact => need,
        Len::OneShort => need.saturating_sub(1),
        Len::Oversized(n) => need + usize::from(n % 64),
    };
    let mut data: Vec<u8> = inp.bytes.iter().copied().cycle().take(len).collect();
    data.resize(len, 0x3C);

    match b {
        2 => {
            let want = check_type!(
                u16,
                2,
                decode_f16_bits,
                decode_f16_bits_with_scratch,
                decode_f16_bits_in_place,
                encode_f16_bits,
                encode_f16_bits_with_scratch,
                &data,
                l,
                off,
                need,
                len
            );
            // Widening decode must equal f16_to_f32 of the raw bits, bit for bit.
            let n = want.len();
            let mut wide = vec![0f32; n];
            predictor3::decode_f16(&data, l, &mut wide).unwrap();
            for (w, raw) in wide.iter().zip(&want) {
                let bits = u16::from_le_bytes([raw[0], raw[1]]);
                assert_eq!(w.to_bits(), f16_to_f32(bits).to_bits());
            }
        }
        4 => {
            check_type!(
                f32,
                4,
                decode_f32,
                decode_f32_with_scratch,
                decode_f32_in_place,
                encode_f32,
                encode_f32_with_scratch,
                &data,
                l,
                off,
                need,
                len
            );
        }
        _ => {
            check_type!(
                f64,
                8,
                decode_f64,
                decode_f64_with_scratch,
                decode_f64_in_place,
                encode_f64,
                encode_f64_with_scratch,
                &data,
                l,
                off,
                need,
                len
            );
        }
    }
});
