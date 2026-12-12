//! Single-band Predictor 3 with nodata. Run with cargo bench --bench f32_stats.
use deltiff::{F32Stats, Layout, predictor3, stats};
use std::{hint::black_box as bb, time::Instant};
fn main() {
    let layout = Layout::new(512, 512, 1).unwrap();
    let codec = predictor3::RowCodec::new(layout);
    let mut input = vec![0; 512 * 512 * 4];
    let row: Vec<_> = (0..512)
        .map(|i| {
            if i % 29 == 0 {
                -9999.
            } else {
                i as f32 * 0.051
            }
        })
        .collect();
    for bytes in input.as_chunks_mut::<2048>().0 {
        codec
            .encode_row_from_planar(&row, bytes, &mut [0; 2048])
            .unwrap()
    }
    let mut dst = vec![0.; 512 * 512];
    let mut raw = input.clone();
    let mut times = vec![];
    for _ in 0..151 {
        raw.copy_from_slice(&input);
        let mut stat = [F32Stats::EMPTY];
        let t = Instant::now();
        stats::decode_f32_predictor3_to_planar_with_stats(
            bb(&mut raw),
            layout,
            Some(-9999.),
            &mut [&mut dst],
            &mut stat,
        )
        .unwrap();
        bb((&dst, stat));
        times.push(t.elapsed().as_nanos());
    }
    times.sort();
    println!(
        "512x512 f32 P3 median={} ns p95={} ns",
        times[75], times[143]
    );
}
