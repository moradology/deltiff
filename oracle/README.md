# Differential oracle: libtiff

Checks `tiff-predictor` against **libtiff 4.7.2** (pinned in `LIBTIFF_VERSION`) in both directions:

* **Decode** – libtiff writes a Deflate + predictor TIFF; the raw strips are read back and inflated
  with zlib only; `tiff-predictor` undoes the predictor and must reproduce the samples libtiff itself
  returns from `TIFFReadEncodedStrip` (which in turn must equal the input).
* **Encode** – `tiff-predictor` produces the predictor bytes, they are deflated and stored with
  `TIFFWriteRawStrip`, and libtiff must decode them to the original samples. The predictor stream must
  also be byte-identical to libtiff's own encoder output.

Matrix: predictor 2 (8/16/32/64-bit) and 3 (binary16/32/64), `II`/`MM`, chunky and planar, 1-4 samples,
several widths (SIMD-sized and odd), multi-strip images with a short last strip, and random bit
patterns (NaNs, infinities, subnormals, wraparound).

```sh
oracle/run.sh                              # system libtiff, must be exactly the pinned version
LIBTIFF_PREFIX=/opt/libtiff oracle/run.sh  # libtiff built from source
```

`cargo test` skips `tests/libtiff_oracle.rs` unless `TIFF_PREDICTOR_LIBTIFF_ORACLE` points at the
compiled `libtiff_oracle.c` helper, so the normal suite needs no libtiff or C compiler. CI
(`.github/workflows/oracle.yml`) builds the pinned libtiff from source and runs this as a gate.
