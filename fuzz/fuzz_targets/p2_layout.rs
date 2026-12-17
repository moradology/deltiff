//! `p2_layout(layout, byte_order, sample_width, alignment, bytes)`
//!
//! Predictor 2 encode and decode are each checked independently against a scalar
//! wrapping-arithmetic reference, then round-tripped. Buffers start at offsets 0..=31 inside a
//! padded backing allocation, may be one byte short or oversized, and the padding and any tail
//! beyond the tile must be left untouched. Extreme layouts paired with tiny buffers must be
//! rejected without modifying the buffer (or, if they overflow, by `Layout::new`).
#![no_main]

use arbitrary::Arbitrary;
use deltiff::{BufferRole, ByteOrder, Error, Layout, Predictor2, SampleWidth};
use libfuzzer_sys::fuzz_target;

const PAD: u8 = 0xA5;

#[derive(Debug, Arbitrary)]
enum Len {
    Exact,
    OneShort,
    Oversized(u8),
}

#[derive(Debug, Arbitrary)]
struct Input {
    /// Small widths cluster around the 8/16/32/48-sample vector boundaries.
    width: u8,
    height: u8,
    /// Selects strides 1, 2, 3, 4 (and occasionally larger).
    spp: u8,
    width_sel: u8,
    big_endian: bool,
    alignment: u8,
    len: Len,
    /// Occasionally use an absurd layout with a tiny real buffer.
    extreme: Option<(u8, u8)>,
    bytes: Vec<u8>,
}

fn load(c: &[u8], bo: ByteOrder) -> u64 {
    let mut v = 0u64;
    match bo {
        ByteOrder::Little => c.iter().rev().for_each(|&b| v = (v << 8) | u64::from(b)),
        ByteOrder::Big => c.iter().for_each(|&b| v = (v << 8) | u64::from(b)),
    }
    v
}

fn store(mut v: u64, out: &mut [u8], bo: ByteOrder) {
    let n = out.len();
    for i in 0..n {
        let byte = v as u8;
        v >>= 8;
        match bo {
            ByteOrder::Little => out[i] = byte,
            ByteOrder::Big => out[n - 1 - i] = byte,
        }
    }
}

/// Scalar reference: `encode = true` differences, `false` prefix-sums, per channel, wrapping
/// at the sample width.
fn reference(buf: &[u8], l: Layout, sw: SampleWidth, bo: ByteOrder, encode: bool) -> Vec<u8> {
    let bps = sw.bytes();
    let spp = l.samples_per_pixel();
    let mask = if bps == 8 {
        u64::MAX
    } else {
        (1u64 << (8 * bps)) - 1
    };
    let mut out = buf.to_vec();
    let spr = l.width() * spp;
    let row = spr * bps;
    for y in 0..l.height() {
        let r = &mut out[y * row..(y + 1) * row];
        let order: Box<dyn Iterator<Item = usize>> = if encode {
            Box::new((spp..spr).rev())
        } else {
            Box::new(spp..spr)
        };
        for i in order {
            let cur = load(&r[i * bps..][..bps], bo);
            let prev = load(&r[(i - spp) * bps..][..bps], bo);
            let v = if encode {
                cur.wrapping_sub(prev)
            } else {
                cur.wrapping_add(prev)
            };
            store(v & mask, &mut r[i * bps..][..bps], bo);
        }
    }
    out
}

fuzz_target!(|inp: Input| {
    let sw = [
        SampleWidth::One,
        SampleWidth::Two,
        SampleWidth::Four,
        SampleWidth::Eight,
    ][usize::from(inp.width_sel % 4)];
    let bo = if inp.big_endian {
        ByteOrder::Big
    } else {
        ByteOrder::Little
    };
    let off = usize::from(inp.alignment % 32);

    if let Some((a, b)) = inp.extreme {
        // Extreme dimensions with a tiny real buffer: must fail cleanly and touch nothing.
        let l = match Layout::new(
            usize::MAX >> (a % 16),
            1 + (usize::MAX >> (usize::BITS / 2 + u32::from(b) % (usize::BITS / 2))),
            1 + usize::from(b % 4),
        ) {
            Ok(l) => l,
            Err(e) => {
                assert_eq!(e, Error::LayoutOverflow);
                return;
            }
        };
        let mut buf = inp.bytes.clone();
        buf.truncate(4096);
        let keep = buf.clone();
        let too_small = Err(Error::BufferTooSmall {
            buffer: BufferRole::InPlace,
            needed: l.byte_len(sw),
            got: buf.len(),
        });
        assert_eq!(
            Predictor2::new(l, sw, bo).decode_in_place(&mut buf),
            too_small
        );
        assert_eq!(
            Predictor2::new(l, sw, bo).encode_in_place(&mut buf),
            too_small
        );
        assert_eq!(buf, keep);
        return;
    }

    let spp = match inp.spp % 8 {
        0 | 1 => 1,
        2 => 3,
        3 => 4,
        4 => 2,
        n => usize::from(n) + 1,
    };
    let l = Layout::new(
        usize::from(inp.width % 64),
        usize::from(inp.height % 5),
        spp,
    )
    .unwrap();
    let need = l.byte_len(sw);
    let len = match inp.len {
        Len::Exact => need,
        Len::OneShort => need.saturating_sub(1),
        Len::Oversized(n) => need + usize::from(n % 64),
    };
    let mut data: Vec<u8> = inp.bytes.iter().copied().cycle().take(len).collect();
    data.resize(len, 0x5A);

    let mut backing = vec![PAD; off + len + 16];
    backing[off..off + len].copy_from_slice(&data);

    if len < need {
        let keep = backing.clone();
        assert!(
            Predictor2::new(l, sw, bo)
                .encode_in_place(&mut backing[off..off + len])
                .is_err()
        );
        assert!(
            Predictor2::new(l, sw, bo)
                .decode_in_place(&mut backing[off..off + len])
                .is_err()
        );
        assert_eq!(backing, keep);
        return;
    }

    // Encode, independently of decode.
    let want_enc = reference(&data[..need], l, sw, bo, true);
    Predictor2::new(l, sw, bo)
        .encode_in_place(&mut backing[off..off + len])
        .unwrap();
    assert_eq!(&backing[off..off + need], &want_enc[..], "encode");
    assert_eq!(
        &backing[off + need..off + len],
        &data[need..],
        "encode touched tail"
    );

    // Decode of arbitrary bytes, independently of encode.
    let mut dec = backing.clone();
    dec[off..off + len].copy_from_slice(&data);
    let want_dec = reference(&data[..need], l, sw, bo, false);
    Predictor2::new(l, sw, bo)
        .decode_in_place(&mut dec[off..off + len])
        .unwrap();
    assert_eq!(&dec[off..off + need], &want_dec[..], "decode");
    assert_eq!(
        &dec[off + need..off + len],
        &data[need..],
        "decode touched tail"
    );
    for b in dec[..off].iter().chain(&dec[off + len..]) {
        assert_eq!(*b, PAD, "decode padding modified");
    }

    // Round trip.
    Predictor2::new(l, sw, bo)
        .decode_in_place(&mut backing[off..off + len])
        .unwrap();
    assert_eq!(&backing[off..off + len], &data[..], "round trip");

    for b in backing[..off].iter().chain(&backing[off + len..]) {
        assert_eq!(*b, PAD, "padding modified");
    }
});
