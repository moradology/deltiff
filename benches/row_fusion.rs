//! Release-mode benchmark comparing:
//! 1. **Cold 48 MiB multi-tile stream**: L1-cache fused row-wise decode + pixel scan
//!    (nodata check & stats accumulation) vs whole-tile two-pass decode + pixel scan
//!    across realistic tile sizes (256x256, 512x512, 1024x1024) and formats
//!    (u8, u16, f32, f64; 1-4 bands). Input buffers are reset outside the timed region.
//! 2. **Zero-overhead parity check**: Raw whole-tile decode vs row-by-row `RowCodec` decode
//!    ratio on identical tiles (proving ~1.00x streaming overhead).
//! 3. **Raw L1 row-kernel throughput (GiB/s)**: Hoisted `RowCodec` decode & encode kernels.
//!
//! Verifies **0 heap allocations** inside every timed hot loop via a counting global allocator.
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

/// Run `rounds` timed executions with an optional un-timed `setup(&mut state)` before each round.
/// Asserts 0 heap allocations inside every timed execution and returns the median duration.
fn measure_with_setup<T, S: FnMut(&mut T), F: FnMut(&mut T) -> u64>(
    rounds: usize,
    state: &mut T,
    mut setup: S,
    mut f: F,
) -> Duration {
    // Warmup
    setup(state);
    let _ = black_box(f(state));

    let mut samples = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        setup(state);
        let before = ALLOC_COUNT.load(Ordering::Relaxed);
        let t0 = Instant::now();
        let acc = black_box(f(state));
        let dt = t0.elapsed();
        let after = ALLOC_COUNT.load(Ordering::Relaxed);
        black_box(acc);
        assert_eq!(
            after - before,
            0,
            "hot loop performed {} heap allocations (expected 0)",
            after - before
        );
        samples.push(dt);
    }
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn measure_zero_alloc<F: FnMut() -> u64>(rounds: usize, mut f: F) -> Duration {
    measure_with_setup(rounds, &mut (), |_| {}, |_| f())
}

fn gib_per_sec(bytes: usize, dt: Duration) -> f64 {
    let secs = dt.as_secs_f64();
    if secs == 0.0 {
        return 0.0;
    }
    (bytes as f64) / (1024.0 * 1024.0 * 1024.0) / secs
}

/// Target cold batch size (48 MiB — exceeds L1 and Apple Silicon 16 MiB L2).
/// Under `cargo test --all-targets` (`cfg(test)`), use a small smoke size so parity and
/// zero-allocation assertions complete quickly in debug builds.
#[cfg(not(test))]
const BATCH_TARGET_BYTES: usize = 48 * 1024 * 1024;
#[cfg(test)]
const BATCH_TARGET_BYTES: usize = 64 * 1024;

#[cfg(not(test))]
const BATCH_ROUNDS: usize = 5;
#[cfg(test)]
const BATCH_ROUNDS: usize = 1;

#[cfg(not(test))]
const KERNEL_ROUNDS: usize = 7;
#[cfg(test)]
const KERNEL_ROUNDS: usize = 1;

#[cfg(not(test))]
const BATCH_MIN_TILES: usize = 4;
#[cfg(test)]
const BATCH_MIN_TILES: usize = 1;

const fn bench_iters(n: usize) -> usize {
    if cfg!(test) { 1 } else { n }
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
            out.push(-9999.0f32);
        } else {
            out.push((i as f32 * 0.01) + ((x & 0xFF) as f32 * 0.001));
        }
    }
    out
}

fn gen_f64_tile(len: usize, seed: u64) -> Vec<f64> {
    gen_f32_tile(len, seed).into_iter().map(f64::from).collect()
}

/// Replicate a single encoded tile `n_tiles` times into a contiguous cold batch buffer.
fn make_batch(encoded_tile: &[u8], n_tiles: usize) -> Vec<u8> {
    let mut batch = Vec::with_capacity(encoded_tile.len() * n_tiles);
    for _ in 0..n_tiles {
        batch.extend_from_slice(encoded_tile);
    }
    batch
}

// ---------------------------------------------------------------------------
// Realistic pixel-scan consumers (nodata check + valid count + sum)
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
            for &c in chunk.as_chunks::<2>().0 {
                let v = u16::from_le_bytes(c);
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
        let (chunks, remainder) = slice.as_chunks::<8>();
        for c in chunks {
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
        for &v in remainder {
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
        let (chunks, remainder) = slice.as_chunks::<4>();
        for c in chunks {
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
        for &v in remainder {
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
// Suite A: Cold 48 MiB multi-tile stream — L1-fused vs whole-tile two-pass
// ---------------------------------------------------------------------------

fn bench_p2_cold_batch(label: &str, w: usize, h: usize, spp: usize, sw: SampleWidth) {
    let layout = Layout::new(w, h, spp).unwrap();
    let tile_bytes = layout.byte_len(sw);
    let n_tiles = (BATCH_TARGET_BYTES / tile_bytes).max(BATCH_MIN_TILES);
    let batch_bytes = tile_bytes * n_tiles;

    let mut encoded_tile = gen_u8_tile(tile_bytes, (w * 31 + h * 7 + spp) as u64);
    predictor2::encode_in_place(&mut encoded_tile, layout, sw, ByteOrder::Little).unwrap();

    // Parity verification on a single tile
    let codec = predictor2::RowCodec::new(layout, sw, ByteOrder::Little);
    {
        let mut a = encoded_tile.clone();
        predictor2::decode_in_place(&mut a, layout, sw, ByteOrder::Little).unwrap();
        let mut st_a = ScanAcc::new();
        match sw {
            SampleWidth::One => st_a.fold_u8(&a, 0),
            SampleWidth::Two => st_a.fold_u16_le(&a, 0),
            _ => unreachable!(),
        }
        let mut b = encoded_tile.clone();
        let mut st_b = ScanAcc::new();
        for row in b.chunks_exact_mut(codec.row_bytes()) {
            codec.decode_row_in_place(row).unwrap();
            match sw {
                SampleWidth::One => st_b.fold_u8(row, 0),
                SampleWidth::Two => st_b.fold_u16_le(row, 0),
                _ => unreachable!(),
            }
        }
        assert_eq!(st_a.valid, st_b.valid);
        assert_eq!(st_a.sum, st_b.sum);
    }

    let encoded_batch = make_batch(&encoded_tile, n_tiles);
    let mut work_batch = vec![0u8; batch_bytes];

    // Two-pass: decode whole tile, then scan whole tile (input reset outside timer)
    let dt_two = measure_with_setup(
        BATCH_ROUNDS,
        &mut work_batch,
        |wb| wb.copy_from_slice(&encoded_batch),
        |wb| {
            let mut st = ScanAcc::new();
            for tile in wb.chunks_exact_mut(tile_bytes) {
                predictor2::decode_in_place(tile, layout, sw, ByteOrder::Little).unwrap();
                match sw {
                    SampleWidth::One => st.fold_u8(tile, 0),
                    SampleWidth::Two => st.fold_u16_le(tile, 0),
                    _ => unreachable!(),
                }
            }
            st.digest()
        },
    );

    // L1-fused: decode 1 row, immediately scan while hot in L1 (input reset outside timer)
    let rb = codec.row_bytes();
    let dt_fused = measure_with_setup(
        BATCH_ROUNDS,
        &mut work_batch,
        |wb| wb.copy_from_slice(&encoded_batch),
        |wb| {
            let mut st = ScanAcc::new();
            for tile in wb.chunks_exact_mut(tile_bytes) {
                for row in tile.chunks_exact_mut(rb) {
                    codec.decode_row_in_place(row).unwrap();
                    match sw {
                        SampleWidth::One => st.fold_u8(row, 0),
                        SampleWidth::Two => st.fold_u16_le(row, 0),
                        _ => unreachable!(),
                    }
                }
            }
            st.digest()
        },
    );

    let speedup = dt_two.as_secs_f64() / dt_fused.as_secs_f64();
    println!(
        "{label:<24} | {:>7.1} KiB | {:>7.1} KiB | {:>7.2} GiB/s | {:>7.2} GiB/s | {:>5.2}x",
        tile_bytes as f64 / 1024.0,
        rb as f64 / 1024.0,
        gib_per_sec(batch_bytes, dt_two),
        gib_per_sec(batch_bytes, dt_fused),
        speedup
    );
}

fn bench_p3_f32_cold_batch(label: &str, w: usize, h: usize, spp: usize) {
    let layout = Layout::new(w, h, spp).unwrap();
    let tile_bytes = layout.float_byte_len(FloatWidth::F32);
    let n_tiles = (BATCH_TARGET_BYTES / tile_bytes).max(BATCH_MIN_TILES);
    let batch_bytes = tile_bytes * n_tiles;

    let pixels = gen_f32_tile(layout.sample_count(), (w * 19 + h * 11 + spp) as u64);
    let mut encoded_tile = vec![0u8; tile_bytes];
    let mut scratch = vec![0u8; predictor3::scratch_len(layout, FloatWidth::F32)];
    predictor3::encode_from_planar(&pixels, layout, &mut encoded_tile, &mut scratch).unwrap();

    let codec = predictor3::RowCodec::new(layout);
    let rb = codec.row_bytes(FloatWidth::F32);
    let mut tile_dst = vec![0f32; layout.sample_count()];
    let mut row_dst = vec![0f32; codec.samples_per_row()];

    // Parity verification
    {
        predictor3::decode_to_planar(&encoded_tile, layout, &mut tile_dst, &mut scratch).unwrap();
        let mut st_a = ScanAcc::new();
        st_a.fold_f32(&tile_dst, -9999.0);
        let mut st_b = ScanAcc::new();
        for row in encoded_tile.chunks_exact(rb) {
            codec
                .decode_row_to_planar(row, &mut row_dst, &mut scratch)
                .unwrap();
            st_b.fold_f32(&row_dst, -9999.0);
        }
        assert_eq!(st_a.valid, st_b.valid);
    }

    let encoded_batch = make_batch(&encoded_tile, n_tiles);

    // Two-pass: decode each tile into whole-tile `tile_dst`, then scan `tile_dst`
    let dt_two = measure_zero_alloc(BATCH_ROUNDS, || {
        let mut st = ScanAcc::new();
        for tile in encoded_batch.chunks_exact(tile_bytes) {
            predictor3::decode_to_planar(tile, layout, &mut tile_dst, &mut scratch).unwrap();
            st.fold_f32(&tile_dst, -9999.0);
        }
        st.digest()
    });

    // L1-fused: decode each scanline into L1 `row_dst`, scan immediately
    let dt_fused = measure_zero_alloc(BATCH_ROUNDS, || {
        let mut st = ScanAcc::new();
        for tile in encoded_batch.chunks_exact(tile_bytes) {
            for row in tile.chunks_exact(rb) {
                codec
                    .decode_row_to_planar(row, &mut row_dst, &mut scratch)
                    .unwrap();
                st.fold_f32(&row_dst, -9999.0);
            }
        }
        st.digest()
    });

    let speedup = dt_two.as_secs_f64() / dt_fused.as_secs_f64();
    println!(
        "{label:<24} | {:>7.1} KiB | {:>7.1} KiB | {:>7.2} GiB/s | {:>7.2} GiB/s | {:>5.2}x",
        tile_bytes as f64 / 1024.0,
        (codec.samples_per_row() * 4) as f64 / 1024.0,
        gib_per_sec(batch_bytes, dt_two),
        gib_per_sec(batch_bytes, dt_fused),
        speedup
    );
}

fn bench_p3_f64_cold_batch(label: &str, w: usize, h: usize, spp: usize) {
    let layout = Layout::new(w, h, spp).unwrap();
    let tile_bytes = layout.float_byte_len(FloatWidth::F64);
    let n_tiles = (BATCH_TARGET_BYTES / tile_bytes).max(BATCH_MIN_TILES);
    let batch_bytes = tile_bytes * n_tiles;

    let pixels = gen_f64_tile(layout.sample_count(), (w * 23 + h * 13 + spp) as u64);
    let mut encoded_tile = vec![0u8; tile_bytes];
    let mut scratch = vec![0u8; predictor3::scratch_len(layout, FloatWidth::F64)];
    predictor3::encode_from_planar(&pixels, layout, &mut encoded_tile, &mut scratch).unwrap();

    let codec = predictor3::RowCodec::new(layout);
    let rb = codec.row_bytes(FloatWidth::F64);
    let mut tile_dst = vec![0f64; layout.sample_count()];
    let mut row_dst = vec![0f64; codec.samples_per_row()];

    // Parity verification
    {
        predictor3::decode_to_planar(&encoded_tile, layout, &mut tile_dst, &mut scratch).unwrap();
        let mut st_a = ScanAcc::new();
        st_a.fold_f64(&tile_dst, -9999.0);
        let mut st_b = ScanAcc::new();
        for row in encoded_tile.chunks_exact(rb) {
            codec
                .decode_row_to_planar(row, &mut row_dst, &mut scratch)
                .unwrap();
            st_b.fold_f64(&row_dst, -9999.0);
        }
        assert_eq!(st_a.valid, st_b.valid);
    }

    let encoded_batch = make_batch(&encoded_tile, n_tiles);

    let dt_two = measure_zero_alloc(BATCH_ROUNDS, || {
        let mut st = ScanAcc::new();
        for tile in encoded_batch.chunks_exact(tile_bytes) {
            predictor3::decode_to_planar(tile, layout, &mut tile_dst, &mut scratch).unwrap();
            st.fold_f64(&tile_dst, -9999.0);
        }
        st.digest()
    });

    let dt_fused = measure_zero_alloc(BATCH_ROUNDS, || {
        let mut st = ScanAcc::new();
        for tile in encoded_batch.chunks_exact(tile_bytes) {
            for row in tile.chunks_exact(rb) {
                codec
                    .decode_row_to_planar(row, &mut row_dst, &mut scratch)
                    .unwrap();
                st.fold_f64(&row_dst, -9999.0);
            }
        }
        st.digest()
    });

    let speedup = dt_two.as_secs_f64() / dt_fused.as_secs_f64();
    println!(
        "{label:<24} | {:>7.1} KiB | {:>7.1} KiB | {:>7.2} GiB/s | {:>7.2} GiB/s | {:>5.2}x",
        tile_bytes as f64 / 1024.0,
        (codec.samples_per_row() * 8) as f64 / 1024.0,
        gib_per_sec(batch_bytes, dt_two),
        gib_per_sec(batch_bytes, dt_fused),
        speedup
    );
}

// ---------------------------------------------------------------------------
// Suite B: Direct raw whole-tile vs RowCodec overhead check (512x512 tiles)
// ---------------------------------------------------------------------------

fn bench_row_codec_vs_whole_tile() {
    println!();
    println!("=== Raw Decode Parity: Whole-Tile vs RowCodec Loop (512x512, 0 allocs) ===");
    println!(
        "{:<24} | {:>13} | {:>13} | {:>7}",
        "Workload", "Whole-Tile", "RowCodec", "Ratio"
    );
    println!("{:-<24}-+-{:-<13}-+-{:-<13}-+-{:-<7}", "", "", "", "");

    for (label, spp, sw) in [
        ("P2 u8  1b 512x512", 1, SampleWidth::One),
        ("P2 u8  3b 512x512", 3, SampleWidth::One),
        ("P2 u8  4b 512x512", 4, SampleWidth::One),
        ("P2 u16 1b 512x512", 1, SampleWidth::Two),
        ("P2 u32 1b 512x512", 1, SampleWidth::Four),
    ] {
        let layout = Layout::new(512, 512, spp).unwrap();
        let tile_bytes = layout.byte_len(sw);
        let n_tiles = (BATCH_TARGET_BYTES / 3 / tile_bytes).max(BATCH_MIN_TILES);
        let batch_bytes = tile_bytes * n_tiles;
        let mut enc_tile = gen_u8_tile(tile_bytes, 77);
        predictor2::encode_in_place(&mut enc_tile, layout, sw, ByteOrder::Little).unwrap();
        let enc_batch = make_batch(&enc_tile, n_tiles);
        let mut work = vec![0u8; batch_bytes];

        let dt_tile = measure_with_setup(
            BATCH_ROUNDS,
            &mut work,
            |w| w.copy_from_slice(&enc_batch),
            |w| {
                for tile in w.chunks_exact_mut(tile_bytes) {
                    predictor2::decode_in_place(tile, layout, sw, ByteOrder::Little).unwrap();
                }
                u64::from(w[batch_bytes - 1])
            },
        );
        let codec = predictor2::RowCodec::new(layout, sw, ByteOrder::Little);
        let rb = codec.row_bytes();
        let dt_row = measure_with_setup(
            BATCH_ROUNDS,
            &mut work,
            |w| w.copy_from_slice(&enc_batch),
            |w| {
                for tile in w.chunks_exact_mut(tile_bytes) {
                    for row in tile.chunks_exact_mut(rb) {
                        codec.decode_row_in_place(row).unwrap();
                    }
                }
                u64::from(w[batch_bytes - 1])
            },
        );
        let t_gib = gib_per_sec(batch_bytes, dt_tile);
        let r_gib = gib_per_sec(batch_bytes, dt_row);
        println!(
            "{label:<24} | {:>7.2} GiB/s | {:>7.2} GiB/s | {:>6.2}x",
            t_gib,
            r_gib,
            r_gib / t_gib
        );
    }

    // P3 f32 1b and f64 1b
    {
        let layout = Layout::new(512, 512, 1).unwrap();
        let tile_bytes = layout.float_byte_len(FloatWidth::F32);
        let pixels = gen_f32_tile(layout.sample_count(), 55);
        let mut enc = vec![0u8; tile_bytes];
        let mut scratch = vec![0u8; predictor3::scratch_len(layout, FloatWidth::F32)];
        predictor3::encode_from_planar(&pixels, layout, &mut enc, &mut scratch).unwrap();
        let mut tile_dst = vec![0f32; layout.sample_count()];
        let codec = predictor3::RowCodec::new(layout);
        let rb = codec.row_bytes(FloatWidth::F32);
        let spr = codec.samples_per_row();
        let iters = bench_iters(32);

        let dt_tile = measure_zero_alloc(KERNEL_ROUNDS, || {
            for _ in 0..iters {
                predictor3::decode_to_planar(&enc, layout, &mut tile_dst, &mut scratch).unwrap();
            }
            tile_dst[0].to_bits() as u64
        });
        let dt_row = measure_zero_alloc(KERNEL_ROUNDS, || {
            for _ in 0..iters {
                for (src_row, dst_row) in enc.chunks_exact(rb).zip(tile_dst.chunks_exact_mut(spr)) {
                    codec
                        .decode_row_to_planar(src_row, dst_row, &mut scratch)
                        .unwrap();
                }
            }
            tile_dst[0].to_bits() as u64
        });
        let t_gib = gib_per_sec(tile_bytes * iters, dt_tile);
        let r_gib = gib_per_sec(tile_bytes * iters, dt_row);
        println!(
            "{:<24} | {:>7.2} GiB/s | {:>7.2} GiB/s | {:>6.2}x",
            "P3 f32 1b 512x512",
            t_gib,
            r_gib,
            r_gib / t_gib
        );
    }
    {
        let layout = Layout::new(512, 512, 1).unwrap();
        let tile_bytes = layout.float_byte_len(FloatWidth::F64);
        let pixels = gen_f64_tile(layout.sample_count(), 66);
        let mut enc = vec![0u8; tile_bytes];
        let mut scratch = vec![0u8; predictor3::scratch_len(layout, FloatWidth::F64)];
        predictor3::encode_from_planar(&pixels, layout, &mut enc, &mut scratch).unwrap();
        let mut tile_dst = vec![0f64; layout.sample_count()];
        let codec = predictor3::RowCodec::new(layout);
        let rb = codec.row_bytes(FloatWidth::F64);
        let spr = codec.samples_per_row();
        let iters = bench_iters(16);

        let dt_tile = measure_zero_alloc(KERNEL_ROUNDS, || {
            for _ in 0..iters {
                predictor3::decode_to_planar(&enc, layout, &mut tile_dst, &mut scratch).unwrap();
            }
            tile_dst[0].to_bits()
        });
        let dt_row = measure_zero_alloc(KERNEL_ROUNDS, || {
            for _ in 0..iters {
                for (src_row, dst_row) in enc.chunks_exact(rb).zip(tile_dst.chunks_exact_mut(spr)) {
                    codec
                        .decode_row_to_planar(src_row, dst_row, &mut scratch)
                        .unwrap();
                }
            }
            tile_dst[0].to_bits()
        });
        let t_gib = gib_per_sec(tile_bytes * iters, dt_tile);
        let r_gib = gib_per_sec(tile_bytes * iters, dt_row);
        println!(
            "{:<24} | {:>7.2} GiB/s | {:>7.2} GiB/s | {:>6.2}x",
            "P3 f64 1b 512x512",
            t_gib,
            r_gib,
            r_gib / t_gib
        );
    }
}

// ---------------------------------------------------------------------------
// Suite C: Raw L1 row-kernel throughput (512-pixel scanline)
// ---------------------------------------------------------------------------

fn bench_raw_row_kernels() {
    println!();
    println!(
        "=== Raw L1 Row-Kernel Throughput (512-pixel scanline, hoisted RowCodec, 0 allocs) ==="
    );
    println!("{:<28} | {:>11} | {:>11}", "Kernel", "Decode", "Encode");
    println!("{:-<28}-+-{:-<11}-+-{:-<11}", "", "", "");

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
        let iters = bench_iters(4096);
        let dt_dec = measure_zero_alloc(KERNEL_ROUNDS, || {
            for _ in 0..iters {
                codec.decode_row_in_place(&mut row).unwrap();
            }
            u64::from(row[rb - 1])
        });
        let dt_enc = measure_zero_alloc(KERNEL_ROUNDS, || {
            for _ in 0..iters {
                codec.encode_row_in_place(&mut row).unwrap();
            }
            u64::from(row[rb - 1])
        });
        println!(
            "{name:<28} | {:>7.2} GiB/s | {:>7.2} GiB/s",
            gib_per_sec(rb * iters, dt_dec),
            gib_per_sec(rb * iters, dt_enc),
        );
    }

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
        let iters = bench_iters(2048);
        let dt_dec = measure_zero_alloc(KERNEL_ROUNDS, || {
            for _ in 0..iters {
                codec
                    .decode_row_to_planar(&enc_row, &mut dec_vals, &mut scratch)
                    .unwrap();
            }
            dec_vals[0].to_bits() as u64
        });
        let dt_enc = measure_zero_alloc(KERNEL_ROUNDS, || {
            for _ in 0..iters {
                codec
                    .encode_row_from_planar(&src_vals, &mut enc_row, &mut scratch)
                    .unwrap();
            }
            u64::from(enc_row[0])
        });
        println!(
            "{name:<28} | {:>7.2} GiB/s | {:>7.2} GiB/s",
            gib_per_sec(rb * iters, dt_dec),
            gib_per_sec(rb * iters, dt_enc),
        );
    }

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
        let iters = bench_iters(2048);
        let dt_dec = measure_zero_alloc(KERNEL_ROUNDS, || {
            for _ in 0..iters {
                codec
                    .decode_row_to_planar(&enc_row, &mut dec_vals, &mut scratch)
                    .unwrap();
            }
            dec_vals[0].to_bits()
        });
        let dt_enc = measure_zero_alloc(KERNEL_ROUNDS, || {
            for _ in 0..iters {
                codec
                    .encode_row_from_planar(&src_vals, &mut enc_row, &mut scratch)
                    .unwrap();
            }
            u64::from(enc_row[0])
        });
        println!(
            "{:<28} | {:>7.2} GiB/s | {:>7.2} GiB/s",
            "P3 f64 1-band (512 px)",
            gib_per_sec(rb * iters, dt_dec),
            gib_per_sec(rb * iters, dt_enc),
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
        let iters = bench_iters(4096);
        let dt_dec = measure_zero_alloc(KERNEL_ROUNDS, || {
            for _ in 0..iters {
                codec
                    .decode_row_to_planar(&enc_row, &mut dec_vals, &mut scratch)
                    .unwrap();
            }
            u64::from(dec_vals[0])
        });
        let dt_enc = measure_zero_alloc(KERNEL_ROUNDS, || {
            for _ in 0..iters {
                codec
                    .encode_row_from_planar(&src_vals, &mut enc_row, &mut scratch)
                    .unwrap();
            }
            u64::from(enc_row[0])
        });
        println!(
            "{:<28} | {:>7.2} GiB/s | {:>7.2} GiB/s",
            "P3 f16 1-band (512 px)",
            gib_per_sec(rb * iters, dt_dec),
            gib_per_sec(rb * iters, dt_enc),
        );
    }
}

fn main() {
    println!(
        "=== Cold 48 MiB Multi-Tile Stream: L1-Fused Decode+Scan vs Whole-Tile Two-Pass (0 allocs) ==="
    );
    println!(
        "{:<24} | {:>11} | {:>11} | {:>13} | {:>13} | {:>6}",
        "Workload", "Tile Buf", "Row Buf", "Two-Pass", "L1-Fused", "Gain"
    );
    println!(
        "{:-<24}-+-{:-<11}-+-{:-<11}-+-{:-<13}-+-{:-<13}-+-{:-<6}",
        "", "", "", "", "", ""
    );

    bench_p2_cold_batch("P2 u8  1b 256x256", 256, 256, 1, SampleWidth::One);
    bench_p2_cold_batch("P2 u8  1b 512x512", 512, 512, 1, SampleWidth::One);
    bench_p2_cold_batch("P2 u8  1b 1024x1024", 1024, 1024, 1, SampleWidth::One);
    bench_p2_cold_batch("P2 u8  3b 512x512", 512, 512, 3, SampleWidth::One);
    bench_p2_cold_batch("P2 u8  4b 512x512", 512, 512, 4, SampleWidth::One);
    bench_p2_cold_batch("P2 u16 1b 512x512", 512, 512, 1, SampleWidth::Two);
    bench_p2_cold_batch("P2 u16 1b 1024x1024", 1024, 1024, 1, SampleWidth::Two);

    bench_p3_f32_cold_batch("P3 f32 1b 256x256", 256, 256, 1);
    bench_p3_f32_cold_batch("P3 f32 1b 512x512", 512, 512, 1);
    bench_p3_f32_cold_batch("P3 f32 1b 1024x1024", 1024, 1024, 1);
    bench_p3_f32_cold_batch("P3 f32 3b 512x512", 512, 512, 3);
    bench_p3_f32_cold_batch("P3 f32 4b 512x512", 512, 512, 4);
    bench_p3_f32_cold_batch("P3 f32 4b 1024x1024", 1024, 1024, 4);
    bench_p3_f64_cold_batch("P3 f64 1b 256x256", 256, 256, 1);
    bench_p3_f64_cold_batch("P3 f64 1b 512x512", 512, 512, 1);
    bench_p3_f64_cold_batch("P3 f64 1b 1024x1024", 1024, 1024, 1);

    bench_row_codec_vs_whole_tile();
    bench_raw_row_kernels();
}
