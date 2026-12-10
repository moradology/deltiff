//! Release-mode benchmark comparing:
//! 1. L1-cache fused row-wise decode + pixel scan (nodata check & stats accumulation)
//!    against whole-tile two-pass decode + pixel scan across realistic tile sizes
//!    (256x256, 512x512, 1024x1024) and sample formats (u8, u16, u32, f32, f64, f16; 1-4 bands).
//! 2. Raw row-kernel throughput (GiB/s) for hoisted `RowCodec` decode/encode kernels.
//!
//! Verifies 0 heap allocations inside every timed hot loop via a counting global allocator.
//!
//! Run with: `cargo bench --bench row_fusion`

use std::alloc::{GlobalAlloc, Layout as AllocLayout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use tiff_predictor::{ByteOrder, FloatWidth, Layout, SampleWidth, predictor2, predictor3};

// ---------------------------------------------------------------------------
// Zero-allocation verifier
// ---------------------------------------------------------------------------

struct CountingAlloc;

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates directly to `System` while incrementing an atomic counter.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: AllocLayout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        // SAFETY: forwarded to `System::alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: AllocLayout) {
        // SAFETY: forwarded to `System::dealloc`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_zero_alloc<F: FnMut() -> u64>(
    rounds: usize,
    iters_per_round: usize,
    mut f: F,
) -> Duration {
    // Warmup
    let _ = black_box(f());

    let mut samples = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let before = ALLOC_COUNT.load(Ordering::Relaxed);
        let t0 = Instant::now();
        let mut acc = 0u64;
        for _ in 0..iters_per_round {
            acc = acc.wrapping_add(black_box(f()));
        }
        let dt = t0.elapsed();
        let after = ALLOC_COUNT.load(Ordering::Relaxed);
        black_box(acc);
        assert_eq!(
            after - before,
            0,
            "hot loop performed {} heap allocations (expected 0)",
            after - before
        );
        samples.push(dt / iters_per_round as u32);
    }
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn gib_per_sec(bytes: usize, dt: Duration) -> f64 {
    let secs = dt.as_secs_f64();
    if secs == 0.0 {
        return 0.0;
    }
    (bytes as f64) / (1024.0 * 1024.0 * 1024.0) / secs
}

// ---------------------------------------------------------------------------
// Deterministic synthetic data generators
// ---------------------------------------------------------------------------

fn gen_u8_tile(len: usize, seed: u64) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut out = Vec::with_capacity(len);
    let mut cur = 100u8;
    for _ in 0..len {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        cur = cur.wrapping_add(((x & 7) as u8).wrapping_sub(3));
        out.push(cur);
    }
    out
}

fn gen_f32_tile(len: usize, seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        if (x & 31) == 0 {
            out.push(-9999.0f32); // nodata
        } else {
            out.push((i as f32 * 0.01) + ((x & 0xFF) as f32 * 0.001));
        }
    }
    out
}

fn gen_f64_tile(len: usize, seed: u64) -> Vec<f64> {
    gen_f32_tile(len, seed).into_iter().map(f64::from).collect()
}

// ---------------------------------------------------------------------------
// Realistic pixel-scan consumers (nodata check + min/max/sum/count stats)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
struct ScanAcc {
    valid: u64,
    sum: u64,
    fsum: f64,
}

impl ScanAcc {
    fn new() -> Self {
        Self {
            valid: 0,
            sum: 0,
            fsum: 0.0,
        }
    }

    #[inline]
    fn fold_u8(&mut self, slice: &[u8], nodata: u8) {
        let mut valid = 0u64;
        let mut sum = 0u64;
        for chunk in slice.chunks(256) {
            let mut c_valid = 0u32;
            let mut c_sum = 0u32;
            for &b in chunk {
                let ok = b != nodata;
                c_valid += u32::from(ok);
                c_sum += if ok { u32::from(b) } else { 0 };
            }
            valid += u64::from(c_valid);
            sum += u64::from(c_sum);
        }
        self.valid += valid;
        self.sum = self.sum.wrapping_add(sum);
    }

    #[inline]
    fn fold_u16_le(&mut self, slice: &[u8], nodata: u16) {
        let mut valid = 0u64;
        let mut sum = 0u64;
        for chunk in slice.chunks(512) {
            let mut c_valid = 0u32;
            let mut c_sum = 0u32;
            for c in chunk.chunks_exact(2) {
                let v = u16::from_le_bytes([c[0], c[1]]);
                let ok = v != nodata;
                c_valid += u32::from(ok);
                c_sum += if ok { u32::from(v) } else { 0 };
            }
            valid += u64::from(c_valid);
            sum += u64::from(c_sum);
        }
        self.valid += valid;
        self.sum = self.sum.wrapping_add(sum);
    }

    #[inline]
    fn fold_f32(&mut self, slice: &[f32], nodata: f32) {
        let nd_bits = nodata.to_bits();
        let mut valid = [0u32; 8];
        let mut sums = [0.0f32; 8];
        let mut chunks = slice.chunks_exact(8);
        for c in &mut chunks {
            for k in 0..8 {
                let v = c[k];
                let bits = v.to_bits();
                let ok = ((bits & 0x7F80_0000) != 0x7F80_0000) & (bits != nd_bits);
                valid[k] += u32::from(ok);
                sums[k] += if ok { v } else { 0.0 };
            }
        }
        let mut v_tot: u64 = valid.iter().map(|&x| u64::from(x)).sum();
        let mut sm: f64 = sums.iter().map(|&x| f64::from(x)).sum();
        for &v in chunks.remainder() {
            let bits = v.to_bits();
            if (bits & 0x7F80_0000) != 0x7F80_0000 && bits != nd_bits {
                v_tot += 1;
                sm += f64::from(v);
            }
        }
        self.valid += v_tot;
        self.fsum += sm;
    }

    #[inline]
    fn fold_f64(&mut self, slice: &[f64], nodata: f64) {
        let nd_bits = nodata.to_bits();
        let mut valid = [0u64; 4];
        let mut sums = [0.0f64; 4];
        let mut chunks = slice.chunks_exact(4);
        for c in &mut chunks {
            for k in 0..4 {
                let v = c[k];
                let bits = v.to_bits();
                let ok =
                    ((bits & 0x7FF0_0000_0000_0000) != 0x7FF0_0000_0000_0000) & (bits != nd_bits);
                valid[k] += u64::from(ok);
                sums[k] += if ok { v } else { 0.0 };
            }
        }
        let mut v_tot: u64 = valid.iter().sum();
        let mut sm: f64 = sums.iter().sum();
        for &v in chunks.remainder() {
            let bits = v.to_bits();
            if (bits & 0x7FF0_0000_0000_0000) != 0x7FF0_0000_0000_0000 && bits != nd_bits {
                v_tot += 1;
                sm += v;
            }
        }
        self.valid += v_tot;
        self.fsum += sm;
    }

    fn digest(&self) -> u64 {
        self.valid ^ self.sum ^ self.fsum.to_bits()
    }
}

// ---------------------------------------------------------------------------
// Suite A: L1-fused row-wise vs whole-tile two-pass
// ---------------------------------------------------------------------------

fn bench_p2_fusion(label: &str, w: usize, h: usize, spp: usize, sw: SampleWidth) {
    let layout = Layout::new(w, h, spp).unwrap();
    let total_bytes = layout.byte_len(sw);
    let orig = gen_u8_tile(total_bytes, (w * 31 + h * 7 + spp) as u64);
    let mut encoded = orig.clone();
    predictor2::encode_in_place(&mut encoded, layout, sw, ByteOrder::Little).unwrap();

    // Verify exact parity first on a fresh copy
    let mut check_two = encoded.clone();
    predictor2::decode_in_place(&mut check_two, layout, sw, ByteOrder::Little).unwrap();
    let mut st_two = ScanAcc::new();
    match sw {
        SampleWidth::One => st_two.fold_u8(&check_two, 0),
        SampleWidth::Two => st_two.fold_u16_le(&check_two, 0),
        _ => unreachable!(),
    }

    let codec = predictor2::RowCodec::new(layout, sw, ByteOrder::Little);
    let mut check_fused = encoded.clone();
    let mut st_fused = ScanAcc::new();
    for row in check_fused.chunks_exact_mut(codec.row_bytes()) {
        codec.decode_row_in_place(row).unwrap();
        match sw {
            SampleWidth::One => st_fused.fold_u8(row, 0),
            SampleWidth::Two => st_fused.fold_u16_le(row, 0),
            _ => unreachable!(),
        }
    }
    assert_eq!(st_two.valid, st_fused.valid);
    assert_eq!(st_two.sum, st_fused.sum);

    let iters = (64 * 1024 * 1024 / total_bytes).clamp(4, 256);
    let mut buf = encoded.clone();

    // Whole-tile two-pass: decode whole tile, then scan whole tile
    let dt_two = measure_zero_alloc(7, iters, || {
        predictor2::decode_in_place(&mut buf, layout, sw, ByteOrder::Little).unwrap();
        let mut st = ScanAcc::new();
        match sw {
            SampleWidth::One => st.fold_u8(&buf, 0),
            SampleWidth::Two => st.fold_u16_le(&buf, 0),
            _ => unreachable!(),
        }
        st.digest()
    });

    // L1-fused row-wise: decode 1 row, immediately scan while hot in L1
    let dt_fused = measure_zero_alloc(7, iters, || {
        let mut st = ScanAcc::new();
        for row in buf.chunks_exact_mut(codec.row_bytes()) {
            codec.decode_row_in_place(row).unwrap();
            match sw {
                SampleWidth::One => st.fold_u8(row, 0),
                SampleWidth::Two => st.fold_u16_le(row, 0),
                _ => unreachable!(),
            }
        }
        st.digest()
    });

    let speedup = dt_two.as_secs_f64() / dt_fused.as_secs_f64();
    println!(
        "{label:<24} | {:>7.1} KiB | {:>7.1} KiB | {:>7.2} GiB/s | {:>7.2} GiB/s | {:>5.2}x",
        total_bytes as f64 / 1024.0,
        codec.row_bytes() as f64 / 1024.0,
        gib_per_sec(total_bytes, dt_two),
        gib_per_sec(total_bytes, dt_fused),
        speedup
    );
}

fn bench_p3_f32_fusion(label: &str, w: usize, h: usize, spp: usize) {
    let layout = Layout::new(w, h, spp).unwrap();
    let total_bytes = layout.byte_len(FloatWidth::F32.into());
    let pixels = gen_f32_tile(layout.sample_count(), (w * 19 + h * 11 + spp) as u64);
    let mut encoded = vec![0u8; total_bytes];
    let mut scratch = vec![0u8; predictor3::scratch_len(layout, FloatWidth::F32)];
    predictor3::encode_from_planar(&pixels, layout, &mut encoded, &mut scratch).unwrap();

    // Whole-tile buffer (spills L1/L2 on large tiles)
    let mut tile_dst = vec![0f32; layout.sample_count()];
    // Single-row buffer (always stays hot in L1!)
    let codec = predictor3::RowCodec::new(layout);
    let mut row_dst = vec![0f32; codec.samples_per_row()];

    // Verify exact parity
    predictor3::decode_to_planar(&encoded, layout, &mut tile_dst, &mut scratch).unwrap();
    let mut st_two = ScanAcc::new();
    st_two.fold_f32(&tile_dst, -9999.0);

    let mut st_fused = ScanAcc::new();
    for row in encoded.chunks_exact(codec.row_bytes(FloatWidth::F32)) {
        codec
            .decode_row_to_planar(row, &mut row_dst, &mut scratch)
            .unwrap();
        st_fused.fold_f32(&row_dst, -9999.0);
    }
    assert_eq!(st_two.valid, st_fused.valid);

    let iters = (64 * 1024 * 1024 / total_bytes).clamp(4, 256);

    let dt_two = measure_zero_alloc(7, iters, || {
        predictor3::decode_to_planar(&encoded, layout, &mut tile_dst, &mut scratch).unwrap();
        let mut st = ScanAcc::new();
        st.fold_f32(&tile_dst, -9999.0);
        st.digest()
    });

    let rb = codec.row_bytes(FloatWidth::F32);
    let dt_fused = measure_zero_alloc(7, iters, || {
        let mut st = ScanAcc::new();
        for row in encoded.chunks_exact(rb) {
            codec
                .decode_row_to_planar(row, &mut row_dst, &mut scratch)
                .unwrap();
            st.fold_f32(&row_dst, -9999.0);
        }
        st.digest()
    });

    let speedup = dt_two.as_secs_f64() / dt_fused.as_secs_f64();
    println!(
        "{label:<24} | {:>7.1} KiB | {:>7.1} KiB | {:>7.2} GiB/s | {:>7.2} GiB/s | {:>5.2}x",
        total_bytes as f64 / 1024.0,
        (codec.samples_per_row() * 4) as f64 / 1024.0,
        gib_per_sec(total_bytes, dt_two),
        gib_per_sec(total_bytes, dt_fused),
        speedup
    );
}

fn bench_p3_f64_fusion(label: &str, w: usize, h: usize, spp: usize) {
    let layout = Layout::new(w, h, spp).unwrap();
    let total_bytes = layout.byte_len(FloatWidth::F64.into());
    let pixels = gen_f64_tile(layout.sample_count(), (w * 23 + h * 13 + spp) as u64);
    let mut encoded = vec![0u8; total_bytes];
    let mut scratch = vec![0u8; predictor3::scratch_len(layout, FloatWidth::F64)];
    predictor3::encode_from_planar(&pixels, layout, &mut encoded, &mut scratch).unwrap();

    let mut tile_dst = vec![0f64; layout.sample_count()];
    let codec = predictor3::RowCodec::new(layout);
    let mut row_dst = vec![0f64; codec.samples_per_row()];

    predictor3::decode_to_planar(&encoded, layout, &mut tile_dst, &mut scratch).unwrap();
    let mut st_two = ScanAcc::new();
    st_two.fold_f64(&tile_dst, -9999.0);

    let mut st_fused = ScanAcc::new();
    for row in encoded.chunks_exact(codec.row_bytes(FloatWidth::F64)) {
        codec
            .decode_row_to_planar(row, &mut row_dst, &mut scratch)
            .unwrap();
        st_fused.fold_f64(&row_dst, -9999.0);
    }
    assert_eq!(st_two.valid, st_fused.valid);

    let iters = (64 * 1024 * 1024 / total_bytes).clamp(4, 256);

    let dt_two = measure_zero_alloc(7, iters, || {
        predictor3::decode_to_planar(&encoded, layout, &mut tile_dst, &mut scratch).unwrap();
        let mut st = ScanAcc::new();
        st.fold_f64(&tile_dst, -9999.0);
        st.digest()
    });

    let rb = codec.row_bytes(FloatWidth::F64);
    let dt_fused = measure_zero_alloc(7, iters, || {
        let mut st = ScanAcc::new();
        for row in encoded.chunks_exact(rb) {
            codec
                .decode_row_to_planar(row, &mut row_dst, &mut scratch)
                .unwrap();
            st.fold_f64(&row_dst, -9999.0);
        }
        st.digest()
    });

    let speedup = dt_two.as_secs_f64() / dt_fused.as_secs_f64();
    println!(
        "{label:<24} | {:>7.1} KiB | {:>7.1} KiB | {:>7.2} GiB/s | {:>7.2} GiB/s | {:>5.2}x",
        total_bytes as f64 / 1024.0,
        (codec.samples_per_row() * 8) as f64 / 1024.0,
        gib_per_sec(total_bytes, dt_two),
        gib_per_sec(total_bytes, dt_fused),
        speedup
    );
}

// ---------------------------------------------------------------------------
// Suite B: Raw row-kernel throughput (512-pixel scanline in L1)
// ---------------------------------------------------------------------------

fn bench_raw_row_kernels() {
    println!();
    println!("=== Raw Row-Kernel Throughput (512-pixel scanline, hoisted RowCodec, 0 allocs) ===");
    println!("{:<28} | {:>11} | {:>11}", "Kernel", "Decode", "Encode");
    println!("{:-<28}-+-{:-<11}-+-{:-<11}", "", "", "");

    // Predictor 2
    for (name, spp, sw) in [
        ("P2 u8  1-band (512 px)", 1, SampleWidth::One),
        ("P2 u8  3-band (512 px)", 3, SampleWidth::One),
        ("P2 u8  4-band (512 px)", 4, SampleWidth::One),
        ("P2 u16 1-band (512 px)", 1, SampleWidth::Two),
        ("P2 u32 1-band (512 px)", 1, SampleWidth::Four),
    ] {
        let layout = Layout::row(512, spp).unwrap();
        let codec = predictor2::RowCodec::new(layout, sw, ByteOrder::Little);
        let rb = codec.row_bytes();
        let mut row = gen_u8_tile(rb, 42);
        let dt_dec = measure_zero_alloc(7, 4096, || {
            codec.decode_row_in_place(&mut row).unwrap();
            u64::from(row[rb - 1])
        });
        let dt_enc = measure_zero_alloc(7, 4096, || {
            codec.encode_row_in_place(&mut row).unwrap();
            u64::from(row[rb - 1])
        });
        println!(
            "{name:<28} | {:>7.2} GiB/s | {:>7.2} GiB/s",
            gib_per_sec(rb, dt_dec),
            gib_per_sec(rb, dt_enc),
        );
    }

    // Predictor 3 f32 (1, 3, 4 bands)
    for (name, spp) in [
        ("P3 f32 1-band (512 px)", 1),
        ("P3 f32 3-band (512 px)", 3),
        ("P3 f32 4-band (512 px)", 4),
    ] {
        let layout = Layout::row(512, spp).unwrap();
        let codec = predictor3::RowCodec::new(layout);
        let rb = codec.row_bytes(FloatWidth::F32);
        let src_vals = gen_f32_tile(codec.samples_per_row(), 99);
        let mut enc_row = vec![0u8; rb];
        let mut scratch = vec![0u8; rb];
        let mut dec_vals = vec![0f32; codec.samples_per_row()];
        codec
            .encode_row_from_planar(&src_vals, &mut enc_row, &mut scratch)
            .unwrap();
        let dt_dec = measure_zero_alloc(7, 2048, || {
            codec
                .decode_row_to_planar(&enc_row, &mut dec_vals, &mut scratch)
                .unwrap();
            dec_vals[0].to_bits() as u64
        });
        let dt_enc = measure_zero_alloc(7, 2048, || {
            codec
                .encode_row_from_planar(&src_vals, &mut enc_row, &mut scratch)
                .unwrap();
            u64::from(enc_row[0])
        });
        println!(
            "{name:<28} | {:>7.2} GiB/s | {:>7.2} GiB/s",
            gib_per_sec(rb, dt_dec),
            gib_per_sec(rb, dt_enc),
        );
    }

    // Predictor 3 f64 & f16 (1 band)
    {
        let layout = Layout::row(512, 1).unwrap();
        let codec = predictor3::RowCodec::new(layout);
        let rb = codec.row_bytes(FloatWidth::F64);
        let src_vals = gen_f64_tile(512, 101);
        let mut enc_row = vec![0u8; rb];
        let mut scratch = vec![0u8; rb];
        let mut dec_vals = vec![0f64; 512];
        codec
            .encode_row_from_planar(&src_vals, &mut enc_row, &mut scratch)
            .unwrap();
        let dt_dec = measure_zero_alloc(7, 2048, || {
            codec
                .decode_row_to_planar(&enc_row, &mut dec_vals, &mut scratch)
                .unwrap();
            dec_vals[0].to_bits()
        });
        let dt_enc = measure_zero_alloc(7, 2048, || {
            codec
                .encode_row_from_planar(&src_vals, &mut enc_row, &mut scratch)
                .unwrap();
            u64::from(enc_row[0])
        });
        println!(
            "{:<28} | {:>7.2} GiB/s | {:>7.2} GiB/s",
            "P3 f64 1-band (512 px)",
            gib_per_sec(rb, dt_dec),
            gib_per_sec(rb, dt_enc),
        );
    }
    {
        let layout = Layout::row(512, 1).unwrap();
        let codec = predictor3::RowCodec::new(layout);
        let rb = codec.row_bytes(FloatWidth::F16);
        let src_vals: Vec<u16> = (0..512u16).map(|i| i.wrapping_mul(137)).collect();
        let mut enc_row = vec![0u8; rb];
        let mut scratch = vec![0u8; rb];
        let mut dec_vals = vec![0u16; 512];
        codec
            .encode_row_from_planar(&src_vals, &mut enc_row, &mut scratch)
            .unwrap();
        let dt_dec = measure_zero_alloc(7, 4096, || {
            codec
                .decode_row_to_planar(&enc_row, &mut dec_vals, &mut scratch)
                .unwrap();
            u64::from(dec_vals[0])
        });
        let dt_enc = measure_zero_alloc(7, 4096, || {
            codec
                .encode_row_from_planar(&src_vals, &mut enc_row, &mut scratch)
                .unwrap();
            u64::from(enc_row[0])
        });
        println!(
            "{:<28} | {:>7.2} GiB/s | {:>7.2} GiB/s",
            "P3 f16 1-band (512 px)",
            gib_per_sec(rb, dt_dec),
            gib_per_sec(rb, dt_enc),
        );
    }
}

fn main() {
    println!("=== L1-Cache Fused Row-Wise Decode+Scan vs Whole-Tile Two-Pass (0 heap allocs) ===");
    println!(
        "{:<24} | {:>11} | {:>11} | {:>13} | {:>13} | {:>6}",
        "Workload", "Tile Buf", "Row Buf", "Two-Pass", "L1-Fused", "Gain"
    );
    println!(
        "{:-<24}-+-{:-<11}-+-{:-<11}-+-{:-<13}-+-{:-<13}-+-{:-<6}",
        "", "", "", "", "", ""
    );

    bench_p2_fusion("P2 u8  1b 256x256", 256, 256, 1, SampleWidth::One);
    bench_p2_fusion("P2 u8  1b 512x512", 512, 512, 1, SampleWidth::One);
    bench_p2_fusion("P2 u8  1b 1024x1024", 1024, 1024, 1, SampleWidth::One);
    bench_p2_fusion("P2 u8  3b 512x512", 512, 512, 3, SampleWidth::One);
    bench_p2_fusion("P2 u8  4b 512x512", 512, 512, 4, SampleWidth::One);
    bench_p2_fusion("P2 u16 1b 512x512", 512, 512, 1, SampleWidth::Two);
    bench_p2_fusion("P2 u16 1b 1024x1024", 1024, 1024, 1, SampleWidth::Two);

    bench_p3_f32_fusion("P3 f32 1b 256x256", 256, 256, 1);
    bench_p3_f32_fusion("P3 f32 1b 512x512", 512, 512, 1);
    bench_p3_f32_fusion("P3 f32 1b 1024x1024", 1024, 1024, 1);
    bench_p3_f32_fusion("P3 f32 3b 512x512", 512, 512, 3);
    bench_p3_f32_fusion("P3 f32 4b 512x512", 512, 512, 4);
    bench_p3_f32_fusion("P3 f32 4b 1024x1024", 1024, 1024, 4);
    bench_p3_f64_fusion("P3 f64 1b 256x256", 256, 256, 1);
    bench_p3_f64_fusion("P3 f64 1b 512x512", 512, 512, 1);
    bench_p3_f64_fusion("P3 f64 1b 1024x1024", 1024, 1024, 1);

    bench_raw_row_kernels();
}
