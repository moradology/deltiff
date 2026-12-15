# Differential oracle: libtiff

Checks `deltiff` against **libtiff 4.7.2** (pinned in `LIBTIFF_VERSION`) in both directions:

* **Decode** – libtiff writes a Deflate + predictor TIFF; the raw strips are read back and inflated
  with zlib only; `deltiff` undoes the predictor and must reproduce the samples libtiff itself
  returns from `TIFFReadEncodedStrip` (which in turn must equal the input).
* **Encode** – `deltiff` produces the predictor bytes, they are deflated and stored with
  `TIFFWriteRawStrip`, and libtiff must decode them to the original samples. The predictor stream must
  also be byte-identical to libtiff's own encoder output.

Matrix: predictor 2 (8/16/32/64-bit) and 3 (binary16/32/64), `II`/`MM`, chunky and planar, 1-4 samples,
several widths (SIMD-sized and odd), multi-strip images with a short last strip, and random bit
patterns (NaNs, infinities, subnormals, wraparound).

`oracle/run.sh` requires a C compiler, `pkg-config`, and development files for the pinned
libtiff and zlib. The script uses `pkg-config --cflags --libs libtiff-4 zlib` to build the helper.

```sh
# Ubuntu/Debian
sudo apt-get install libtiff-dev zlib1g-dev pkg-config

# macOS (Homebrew)
brew install libtiff zlib pkgconf
export PKG_CONFIG_PATH="$(brew --prefix zlib)/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
```

Homebrew's `pkgconf` provides `pkg-config`. If the packaged libtiff version differs from the
pin, build the pinned version from source and set `LIBTIFF_PREFIX` to its install directory.

```sh
oracle/run.sh                              # system libtiff, must be exactly the pinned version
LIBTIFF_PREFIX=/opt/libtiff oracle/run.sh  # libtiff built from source
```

`cargo test` skips `tests/libtiff_oracle.rs` unless `DELTIFF_LIBTIFF_ORACLE` points at the
compiled `libtiff_oracle.c` helper, so the normal suite needs no libtiff or C compiler. CI
(`.github/workflows/oracle.yml`) builds the pinned libtiff from source and runs this as a gate.
