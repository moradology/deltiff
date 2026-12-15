//! Run with `cargo bench --bench chunky_into`. Single-band, little-endian tiles.
//! Both paths reuse the same buffers. The avoided copy reads and writes one tile
//! each time. This is logical traffic, not a measurement of DRAM transactions.
use deltiff::{ByteOrder, FloatWidth, Layout, predictor3};
use std::hint::black_box;
use std::time::Instant;

fn measure(side: usize, width: FloatWidth) {
    let layout = Layout::new(side, side, 1).unwrap();
    let order = ByteOrder::Little;
    let n = layout.float_byte_len(width);
    let mut state = 42_u32;
    let src: Vec<u8> = (0..n)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 24) as u8
        })
        .collect();
    let mut dst = vec![0; n];
    let mut scratch = vec![0; predictor3::scratch_len(layout, width)];
    let mut run = |fused: bool, dst: &mut [u8]| {
        if fused {
            predictor3::decode_chunky_into(
                black_box(&src),
                dst,
                layout,
                width,
                order,
                &mut scratch,
            )
            .unwrap();
        } else {
            dst.copy_from_slice(black_box(&src));
            predictor3::decode_chunky_in_place(dst, layout, width, order, &mut scratch).unwrap();
        }
        black_box(dst);
    };
    run(false, &mut dst);
    let expected = dst.clone();
    dst.fill(0);
    run(true, &mut dst);
    assert_eq!(expected, dst);

    const PAIRS: usize = 51;
    let batch = (8 << 20) / n;
    let mut times = [Vec::with_capacity(PAIRS), Vec::with_capacity(PAIRS)];
    for i in 0..PAIRS {
        for path in [i % 2, 1 - i % 2] {
            let start = Instant::now();
            for _ in 0..batch {
                run(path == 1, &mut dst);
            }
            times[path].push(start.elapsed().as_secs_f64() / batch as f64);
        }
    }
    let [copy, fused] = times.map(|mut samples| {
        samples.sort_unstable_by(f64::total_cmp);
        samples[PAIRS / 2]
    });
    let gib = n as f64 / (1u64 << 30) as f64;
    println!(
        "{side} {width:?}  {:.2} {:.2}  {:.2} {:.2}  {:.3}x  {}",
        copy * 1e6,
        gib / copy,
        fused * 1e6,
        gib / fused,
        copy / fused,
        2 * n / 1024
    );
}

fn main() {
    println!("side type  copy_us GiB/s  into_us GiB/s  speedup  avoided_KiB");
    for side in [256, 512] {
        for width in [FloatWidth::F32, FloatWidth::F64, FloatWidth::CF64] {
            measure(side, width);
        }
    }
}
