//! Differential oracle against libtiff. See `oracle/README.md`.
//!
//! Skipped unless `DELTIFF_LIBTIFF_ORACLE` names the compiled `oracle/libtiff_oracle.c`
//! helper, so plain `cargo test` needs neither libtiff nor a C compiler. `oracle/run.sh` builds
//! the helper against the pinned libtiff and runs this test with the variable set (and
//! `DELTIFF_ORACLE_REQUIRED=1`, which turns a missing helper into a failure).

#![cfg(target_endian = "little")] // samples are compared as host-order bytes

use deltiff::predictor3::FloatSample;
use deltiff::{ByteOrder, FloatWidth, Layout, Predictor2, Predictor3, SampleWidth};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Clone, Copy, Debug)]
struct Case {
    w: usize,
    h: usize,
    spp: usize,
    bits: usize,
    float: bool,
    planar: bool,
    big: bool,
    pred: u8,
    rps: usize,
}

impl Case {
    fn strip_spp(&self) -> usize {
        if self.planar { 1 } else { self.spp }
    }

    /// Row count of every strip, in libtiff order (planes one after another).
    fn strips(&self) -> Vec<usize> {
        let per_plane: Vec<usize> = (0..self.h)
            .step_by(self.rps)
            .map(|r| self.rps.min(self.h - r))
            .collect();
        let planes = if self.planar { self.spp } else { 1 };
        (0..planes).flat_map(|_| per_plane.clone()).collect()
    }

    fn args(&self, mode: &str, native: &Path, pred: &Path) -> Vec<String> {
        let f = |b: bool| (b as u8).to_string();
        vec![
            mode.into(),
            self.w.to_string(),
            self.h.to_string(),
            self.spp.to_string(),
            self.bits.to_string(),
            f(self.float),
            f(self.planar),
            if self.big { "be" } else { "le" }.into(),
            self.pred.to_string(),
            self.rps.to_string(),
            native.display().to_string(),
            pred.display().to_string(),
        ]
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Native-endian sample bytes: a smooth ramp with noise, with a share of raw random words (which
/// are NaNs, infinities and subnormals when interpreted as floats) so wraparound is exercised.
fn native_strip(rng: &mut Rng, len: usize, bits: usize) -> Vec<u8> {
    let b = bits / 8;
    let mut out = Vec::with_capacity(len);
    let mut acc = rng.next();
    while out.len() < len {
        let r = rng.next();
        acc = if r & 7 == 0 {
            r
        } else {
            acc.wrapping_add(r % 7).wrapping_sub(3)
        };
        out.extend_from_slice(&acc.to_ne_bytes()[..b]);
    }
    out
}

/// Byte-swap each `b`-byte sample (native <-> big-endian file order on a little-endian host).
fn swapped(buf: &[u8], b: usize) -> Vec<u8> {
    buf.chunks_exact(b)
        .flat_map(|s| s.iter().rev().copied())
        .collect()
}

fn to_order(native: &[u8], c: &Case) -> Vec<u8> {
    if c.big {
        swapped(native, c.bits / 8)
    } else {
        native.to_vec()
    }
}

trait Elem: FloatSample {
    fn eq_bits(self, o: Self) -> bool;
    fn from_le(b: &[u8]) -> Self;
    fn put_le(self, out: &mut Vec<u8>);
    fn zero() -> Self;
}
macro_rules! elem {
    ($t:ty, $z:expr) => {
        impl Elem for $t {
            fn eq_bits(self, o: Self) -> bool {
                self.to_le_bytes() == o.to_le_bytes()
            }
            fn from_le(b: &[u8]) -> Self {
                <$t>::from_le_bytes(b.try_into().unwrap())
            }
            fn put_le(self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }
            fn zero() -> Self {
                $z
            }
        }
    };
}
elem!(u16, 0);
elem!(f32, 0.0);
elem!(f64, 0.0);

/// Predictor-3 decode of one strip into chunky little-endian bytes (via planar and chunky entry
/// points, including big-endian chunky decode).
fn p3_decode<T: Elem>(strip: &[u8], l: Layout, w: FloatWidth) -> Vec<u8> {
    let n = l.sample_count();
    let mut scratch = vec![0u8; Predictor3::new(l).scratch_len(w)];
    let mut planar = vec![T::zero(); n];
    Predictor3::new(l)
        .decode_to_planar(strip, &mut planar, &mut scratch)
        .unwrap();
    let mut in_place = strip.to_vec();
    let mut planar2 = vec![T::zero(); n];
    Predictor3::new(l)
        .decode_to_planar_in_place(&mut in_place, &mut planar2)
        .unwrap();
    let (pixels, spp) = (l.width() * l.height(), l.samples_per_pixel());
    let mut out = Vec::new();
    for i in 0..pixels {
        for b in 0..spp {
            assert!(planar[b * pixels + i].eq_bits(planar2[b * pixels + i]));
            planar[b * pixels + i].put_le(&mut out);
        }
    }
    let mut chunky_le = strip.to_vec();
    Predictor3::new(l)
        .decode_chunky_in_place(&mut chunky_le, w, ByteOrder::Little, &mut scratch)
        .unwrap();
    assert_eq!(chunky_le, out, "decode_chunky_in_place LE: {l:?}");
    let mut chunky_be = strip.to_vec();
    Predictor3::new(l)
        .decode_chunky_in_place(&mut chunky_be, w, ByteOrder::Big, &mut scratch)
        .unwrap();
    assert_eq!(
        chunky_be,
        swapped(&out, w.bytes()),
        "decode_chunky_in_place BE: {l:?}"
    );
    out
}

/// Predictor-3 encode of one chunky little-endian strip, via planar and chunky (LE + BE) entry
/// points.
fn p3_encode<T: Elem>(native: &[u8], l: Layout, w: FloatWidth) -> Vec<u8> {
    let mut scratch = vec![0u8; Predictor3::new(l).scratch_len(w)];
    let mut chunky = native.to_vec();
    Predictor3::new(l)
        .encode_chunky_in_place(&mut chunky, w, ByteOrder::Little, &mut scratch)
        .unwrap();

    let mut chunky_be = swapped(native, w.bytes());
    Predictor3::new(l)
        .encode_chunky_in_place(&mut chunky_be, w, ByteOrder::Big, &mut scratch)
        .unwrap();
    assert_eq!(chunky, chunky_be, "encode_chunky_in_place LE vs BE: {l:?}");

    let (pixels, spp) = (l.width() * l.height(), l.samples_per_pixel());
    let vals: Vec<T> = native.chunks_exact(w.bytes()).map(T::from_le).collect();
    let mut planar = vec![T::zero(); vals.len()];
    for i in 0..pixels {
        for b in 0..spp {
            planar[b * pixels + i] = vals[i * spp + b];
        }
    }
    let mut typed = vec![0u8; native.len()];
    Predictor3::new(l)
        .encode_from_planar(&planar, &mut typed, &mut scratch)
        .unwrap();
    assert_eq!(
        chunky, typed,
        "encode_chunky_in_place vs encode_from_planar: {l:?}"
    );
    chunky
}

fn dispatch_decode(c: &Case, strip: &[u8], l: Layout) -> Vec<u8> {
    match c.bits {
        16 => p3_decode::<u16>(strip, l, FloatWidth::F16),
        32 => p3_decode::<f32>(strip, l, FloatWidth::F32),
        _ => p3_decode::<f64>(strip, l, FloatWidth::F64),
    }
}

fn dispatch_encode(c: &Case, native: &[u8], l: Layout) -> Vec<u8> {
    match c.bits {
        16 => p3_encode::<u16>(native, l, FloatWidth::F16),
        32 => p3_encode::<f32>(native, l, FloatWidth::F32),
        _ => p3_encode::<f64>(native, l, FloatWidth::F64),
    }
}

fn run_oracle(exe: &Path, args: &[String]) -> Result<(), String> {
    let out = Command::new(exe)
        .args(args)
        .output()
        .expect("spawn oracle helper");
    if out.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).into_owned())
    }
}

/// Run one case in both directions. Returns a description of the first disagreement.
fn check(exe: &Path, dir: &Path, c: &Case, seed: u64) -> Result<(), String> {
    let b = c.bits / 8;
    let sw = SampleWidth::from_bytes(b).unwrap();
    let order = if c.big {
        ByteOrder::Big
    } else {
        ByteOrder::Little
    };
    let mut rng = Rng(seed | 1);
    let strips: Vec<(usize, Vec<u8>)> = c
        .strips()
        .into_iter()
        .map(|rows| {
            (
                rows,
                native_strip(&mut rng, rows * c.w * c.strip_spp() * b, c.bits),
            )
        })
        .collect();
    let native: Vec<u8> = strips.iter().flat_map(|(_, s)| s.clone()).collect();
    let (native_path, pred_path) = (dir.join("native.bin"), dir.join("pred.bin"));
    let layout = |rows| Layout::new(c.w, rows, c.strip_spp()).unwrap();

    // Decode direction: libtiff writes, we undo the predictor on the inflated strips.
    std::fs::write(&native_path, &native).unwrap();
    run_oracle(exe, &c.args("decode", &native_path, &pred_path))
        .map_err(|e| format!("libtiff write: {e}"))?;
    let pred = std::fs::read(&pred_path).unwrap();
    let mut off = 0;
    for (i, (rows, nat)) in strips.iter().enumerate() {
        let strip = &pred[off..off + nat.len()];
        off += nat.len();
        let got = if c.pred == 2 {
            let mut buf = strip.to_vec();
            Predictor2::new(layout(*rows), sw, order)
                .decode_in_place(&mut buf)
                .unwrap();
            if c.big { swapped(&buf, b) } else { buf }
        } else {
            dispatch_decode(c, strip, layout(*rows))
        };
        if got != *nat {
            return Err(format!(
                "decode: strip {i} differs from libtiff's decoded samples"
            ));
        }
    }

    // Encode direction: we write predictor bytes, libtiff reads the TIFF.
    let mut enc = Vec::new();
    for (rows, nat) in &strips {
        if c.pred == 2 {
            let mut buf = to_order(nat, c);
            Predictor2::new(layout(*rows), sw, order)
                .encode_in_place(&mut buf)
                .unwrap();
            enc.extend(buf);
        } else {
            enc.extend(dispatch_encode(c, nat, layout(*rows)));
        }
    }
    std::fs::write(&pred_path, &enc).unwrap();
    run_oracle(exe, &c.args("encode", &native_path, &pred_path))
        .map_err(|e| format!("encode: {e}"))?;
    // The two directions must also agree byte-for-byte on the predictor stream itself.
    if enc != pred {
        return Err("encode: deltiff stream differs from libtiff's own encoder".into());
    }
    Ok(())
}

fn helper() -> Option<PathBuf> {
    match std::env::var_os("DELTIFF_LIBTIFF_ORACLE") {
        Some(p) => {
            let p = PathBuf::from(p);
            assert!(p.exists(), "oracle helper {} does not exist", p.display());
            Some(p)
        }
        None => {
            assert!(
                std::env::var_os("DELTIFF_ORACLE_REQUIRED").is_none(),
                "DELTIFF_ORACLE_REQUIRED is set but DELTIFF_LIBTIFF_ORACLE is not"
            );
            eprintln!(
                "skipping libtiff oracle: DELTIFF_LIBTIFF_ORACLE not set (see oracle/run.sh)"
            );
            None
        }
    }
}

fn run_matrix(pred: u8, bit_depths: &[usize]) {
    let Some(exe) = helper() else { return };
    let dir = std::env::temp_dir().join(format!("deltiff-oracle-{pred}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (mut ran, mut failures) = (0, Vec::new());
    for &bits in bit_depths {
        for big in [false, true] {
            for planar in [false, true] {
                for spp in [1, 2, 3, 4] {
                    if planar && spp == 1 {
                        continue; // identical to chunky
                    }
                    for (w, h, rps) in [
                        (1, 3, 3),
                        (7, 5, 5),
                        (33, 7, 3),
                        (64, 4, 4),
                        (131, 9, 4),
                        (300, 3, 3),
                    ] {
                        let c = Case {
                            w,
                            h,
                            spp,
                            bits,
                            float: pred == 3,
                            planar,
                            big,
                            pred,
                            rps,
                        };
                        let seed = (ran as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                        if let Err(e) = check(&exe, &dir, &c, seed) {
                            failures.push(format!("{c:?}: {e}"));
                        }
                        ran += 1;
                    }
                }
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    eprintln!(
        "libtiff oracle predictor {pred}: {ran} cases, {} failures",
        failures.len()
    );
    assert!(
        failures.is_empty(),
        "{} of {ran} cases disagree with libtiff:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn predictor2_matches_libtiff() {
    run_matrix(2, &[8, 16, 32, 64]);
}

#[test]
fn predictor3_matches_libtiff() {
    run_matrix(3, &[16, 32, 64]);
}
