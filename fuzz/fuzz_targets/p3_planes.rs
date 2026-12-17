//! `p3_planes(layout, sample_bits, alignment, bytes)`
//!
//! Predictor 3 copying decode (with dirty, oversized scratch) and in-place decode are compared
//! against a scalar plane-transpose reference; encoded bytes are checked independently against
//! a scalar reference encoder (typed band-planar and chunky in-place). Floating-point values are
//! compared by **bits** (NaN payloads, signed zero, raw f16). Byte buffers start at offsets
//! 0..=31, may be one short or oversized, and padding / tails (including the scratch tail) must
//! stay untouched. Extreme layouts with tiny buffers must be rejected, either by `Layout::new`
//! or by the length checks.
#![no_main]

use arbitrary::Arbitrary;
use deltiff::{ByteOrder, Error, FloatWidth, Layout};
use deltiff::{FloatSample, Predictor3};
use libfuzzer_sys::fuzz_target;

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
fn ref_decode(enc: &[u8], l: Layout, b: usize) -> Vec<Vec<u8>> {
    let (w, h, spp) = (l.width(), l.height(), l.samples_per_pixel());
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
fn ref_encode(samples: &[Vec<u8>], l: Layout, b: usize) -> Vec<u8> {
    let (w, h, spp) = (l.width(), l.height(), l.samples_per_pixel());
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

/// Band-planar samples -> chunky little-endian bytes (the `encode_chunky_in_place` layout).
fn chunky(samples: &[Vec<u8>], l: Layout, b: usize) -> Vec<u8> {
    let (w, h, spp) = (l.width(), l.height(), l.samples_per_pixel());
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

/// Little-endian byte conversions for the sample types under test.
trait Sample: FloatSample + std::fmt::Debug {
    fn from_le(b: &[u8]) -> Self;
    fn to_le(self) -> Vec<u8>;
}

macro_rules! sample {
    ($t:ty, $n:literal) => {
        impl Sample for $t {
            fn from_le(b: &[u8]) -> Self {
                <$t>::from_le_bytes(<[u8; $n]>::try_from(b).unwrap())
            }
            fn to_le(self) -> Vec<u8> {
                self.to_le_bytes().to_vec()
            }
        }
    };
}
sample!(u16, 2);
sample!(f32, 4);
sample!(f64, 8);

fn to_bytes<T: Sample>(v: &[T]) -> Vec<Vec<u8>> {
    v.iter().map(|x| x.to_le()).collect()
}

/// Check every decode/encode entry point for one sample type.
fn check_type<T: Sample>(data: &[u8], l: Layout, off: usize, need: usize, len: usize) {
    let b = T::WIDTH.bytes();
    let n = l.sample_count();
    let sentinel = T::from_le(&vec![0xEE; b]);
    let mut backing = vec![PAD; off + len + 16];
    backing[off..off + len].copy_from_slice(data);
    let src = &backing[off..off + len];
    let row = Predictor3::new(l).scratch_len(T::WIDTH);
    let mut scratch = vec![PAD; row + 7];

    if len < need {
        let mut dst = vec![sentinel; n + 3];
        assert!(
            Predictor3::new(l)
                .decode_to_planar(src, &mut dst, &mut scratch)
                .is_err()
        );
        let mut ip = backing.clone();
        assert!(
            Predictor3::new(l)
                .decode_to_planar_in_place(&mut ip[off..off + len], &mut dst)
                .is_err()
        );
        assert!(
            Predictor3::new(l)
                .encode_chunky_in_place(
                    &mut ip[off..off + len],
                    T::WIDTH,
                    ByteOrder::Little,
                    &mut scratch
                )
                .is_err()
        );
        assert!(
            Predictor3::new(l)
                .decode_chunky_in_place(
                    &mut ip[off..off + len],
                    T::WIDTH,
                    ByteOrder::Big,
                    &mut scratch
                )
                .is_err()
        );
        assert_eq!(ip, backing);
        assert!(dst.iter().all(|v| v.to_le() == sentinel.to_le()));
        assert!(
            scratch.iter().all(|&b| b == PAD),
            "scratch touched on error"
        );
        return;
    }

    // Decode arbitrary bytes, compare against the scalar transpose (bitwise).
    let want = ref_decode(&src[..need], l, b);
    let mut dst = vec![sentinel; n + 3];
    Predictor3::new(l)
        .decode_to_planar(src, &mut dst, &mut scratch)
        .unwrap();
    assert_eq!(to_bytes(&dst[..n]), want, "copying decode");
    assert!(dst[n..].iter().all(|v| v.to_le() == sentinel.to_le()));
    assert_eq!(
        &backing[off..off + len],
        data,
        "copying decode modified source"
    );
    assert!(
        scratch[row..].iter().all(|&b| b == PAD),
        "scratch tail touched"
    );

    let mut ip = backing.clone();
    let mut dst_ip = vec![sentinel; n];
    Predictor3::new(l)
        .decode_to_planar_in_place(&mut ip[off..off + len], &mut dst_ip)
        .unwrap();
    assert_eq!(to_bytes(&dst_ip), want, "in-place decode");
    assert!(ip[..off].iter().all(|&b| b == PAD));
    assert_eq!(
        &ip[off + need..off + len],
        &data[need..],
        "in-place decode touched tail"
    );
    assert!(ip[off + len..].iter().all(|&b| b == PAD));

    // Encode independently: typed band-planar samples taken straight from the input bytes.
    let samples: Vec<Vec<u8>> = data[..need].chunks_exact(b).map(|c| c.to_vec()).collect();
    let typed_src: Vec<T> = samples.iter().map(|s| T::from_le(s)).collect();
    let want_enc = ref_encode(&samples, l, b);
    let mut enc = vec![PAD; off + len + 16];
    Predictor3::new(l)
        .encode_from_planar(&typed_src, &mut enc[off..off + len], &mut scratch)
        .unwrap();
    assert_eq!(&enc[off..off + need], &want_enc[..], "typed encode");
    assert!(
        enc[..off]
            .iter()
            .chain(&enc[off + need..])
            .all(|&b| b == PAD)
    );
    assert!(
        scratch[row..].iter().all(|&b| b == PAD),
        "scratch tail touched"
    );

    let mut ch = vec![PAD; off + len + 16];
    let chunky_orig = chunky(&samples, l, b);
    ch[off..off + need].copy_from_slice(&chunky_orig);
    Predictor3::new(l)
        .encode_chunky_in_place(
            &mut ch[off..off + len],
            T::WIDTH,
            ByteOrder::Little,
            &mut scratch,
        )
        .unwrap();
    assert_eq!(
        &ch[off..off + need],
        &want_enc[..],
        "encode_chunky_in_place"
    );
    assert!(
        ch[..off].iter().chain(&ch[off + len..]).all(|&b| b == PAD),
        "encode_chunky_in_place padding modified"
    );
    assert!(
        ch[off + need..off + len].iter().all(|&b| b == PAD),
        "encode_chunky_in_place touched tail"
    );
    assert!(
        scratch[row..].iter().all(|&b| b == PAD),
        "scratch tail touched"
    );

    // Chunky decode round-trip (LE).
    Predictor3::new(l)
        .decode_chunky_in_place(
            &mut ch[off..off + len],
            T::WIDTH,
            ByteOrder::Little,
            &mut scratch,
        )
        .unwrap();
    assert_eq!(
        &ch[off..off + need],
        &chunky_orig[..],
        "decode_chunky_in_place"
    );
    assert!(
        ch[..off].iter().chain(&ch[off + len..]).all(|&b| b == PAD),
        "decode_chunky_in_place padding modified"
    );
    assert!(
        ch[off + need..off + len].iter().all(|&b| b == PAD),
        "decode_chunky_in_place touched tail"
    );
    assert!(
        scratch[row..].iter().all(|&b| b == PAD),
        "scratch tail touched"
    );

    // Round trip, bitwise.
    let mut back = vec![sentinel; n];
    Predictor3::new(l)
        .decode_to_planar(&want_enc, &mut back, &mut scratch)
        .unwrap();
    assert_eq!(to_bytes(&back), samples, "round trip");
}

fuzz_target!(|inp: Input| {
    let width = match inp.sample_bits % 4 {
        0 => FloatWidth::F16,
        1 => FloatWidth::F32,
        2 => FloatWidth::F64,
        _ => FloatWidth::CF64,
    };
    let off = usize::from(inp.alignment % 32);

    if let Some(e) = inp.extreme {
        let l = match Layout::new(usize::MAX >> (e % 24), 3, 1 + usize::from(e % 4)) {
            Ok(l) => l,
            Err(err) => {
                assert_eq!(err, Error::LayoutOverflow);
                return;
            }
        };
        let tiny = vec![0u8; 64];
        let mut scratch = [0u8; 64];
        assert!(matches!(
            Predictor3::new(l).decode_to_planar(&tiny, &mut [0f32; 16], &mut scratch),
            Err(Error::BufferTooSmall { .. })
        ));
        assert!(
            Predictor3::new(l)
                .decode_to_planar(&tiny, &mut [0f64; 8], &mut scratch)
                .is_err()
        );
        assert!(
            Predictor3::new(l)
                .decode_to_planar(&tiny, &mut [0u16; 32], &mut scratch)
                .is_err()
        );
        assert!(
            Predictor3::new(l)
                .decode_to_planar_in_place(&mut tiny.clone(), &mut [0f32; 16])
                .is_err()
        );
        assert!(
            Predictor3::new(l)
                .encode_from_planar(&[0f32; 16], &mut tiny.clone(), &mut scratch)
                .is_err()
        );
        assert!(
            Predictor3::new(l)
                .encode_chunky_in_place(&mut tiny.clone(), width, ByteOrder::Little, &mut scratch)
                .is_err()
        );
        assert!(
            Predictor3::new(l)
                .decode_chunky_in_place(&mut tiny.clone(), width, ByteOrder::Big, &mut scratch)
                .is_err()
        );
        return;
    }

    let spp = match inp.spp % 6 {
        0 | 1 => 1,
        2 => 3,
        3 => 4,
        4 => 2,
        _ => 5,
    };
    let l = Layout::new(
        usize::from(inp.width % 64),
        usize::from(inp.height % 5),
        spp,
    )
    .unwrap();
    let need = l.float_byte_len(width);
    let len = match inp.len {
        Len::Exact => need,
        Len::OneShort => need.saturating_sub(1),
        Len::Oversized(n) => need + usize::from(n % 64),
    };
    let mut data: Vec<u8> = inp.bytes.iter().copied().cycle().take(len).collect();
    data.resize(len, 0x3C);

    match width {
        FloatWidth::F16 => check_type::<u16>(&data, l, off, need, len),
        FloatWidth::F32 => check_type::<f32>(&data, l, off, need, len),
        FloatWidth::F64 => check_type::<f64>(&data, l, off, need, len),
        FloatWidth::CF64 => {
            let mut scratch = vec![0u8; Predictor3::new(l).scratch_len(FloatWidth::CF64)];
            if len < need {
                assert!(
                    Predictor3::new(l)
                        .encode_chunky_in_place(
                            &mut data.clone(),
                            FloatWidth::CF64,
                            ByteOrder::Little,
                            &mut scratch
                        )
                        .is_err()
                );
                assert!(
                    Predictor3::new(l)
                        .decode_chunky_in_place(
                            &mut data.clone(),
                            FloatWidth::CF64,
                            ByteOrder::Big,
                            &mut scratch
                        )
                        .is_err()
                );
                return;
            }
            for order in [ByteOrder::Little, ByteOrder::Big] {
                let mut buf = data[..need].to_vec();
                Predictor3::new(l)
                    .encode_chunky_in_place(&mut buf, FloatWidth::CF64, order, &mut scratch)
                    .unwrap();
                Predictor3::new(l)
                    .decode_chunky_in_place(&mut buf, FloatWidth::CF64, order, &mut scratch)
                    .unwrap();
                assert_eq!(buf, data[..need], "cf64 round trip {order:?}");
            }
        }
        _ => unreachable!(),
    }
});
