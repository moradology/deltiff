/*
 * libtiff side of the tiff-predictor differential oracle (see oracle/README.md).
 *
 *   libtiff_oracle version
 *   libtiff_oracle decode W H SPP BITS FLOAT PLANAR ORDER PRED RPS native.bin pred.bin
 *   libtiff_oracle encode W H SPP BITS FLOAT PLANAR ORDER PRED RPS native.bin pred.bin
 *
 * Every strip of the image is described by the same (W, H, SPP, RPS, PLANAR) geometry, and
 * native.bin / pred.bin are the concatenation of all strips in libtiff strip order.
 *
 *   decode: libtiff *writes* a Deflate+predictor TIFF from native.bin (host-endian samples as
 *           libtiff's caller sees them), then the raw strips are read back, inflated with zlib
 *           only, and concatenated into pred.bin. libtiff's own TIFFReadEncodedStrip must also
 *           reproduce native.bin, which proves the oracle itself is self-consistent.
 *   encode: pred.bin (predictor bytes produced by tiff-predictor) is deflated here, stored with
 *           TIFFWriteRawStrip, and libtiff must decode it (TIFFReadEncodedStrip) to native.bin.
 *
 * Exit status 0 on agreement; otherwise a diagnostic on stderr and status 1 (2 for usage).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <tiffio.h>
#include <zlib.h>

struct params {
    uint32_t w, h, spp, bits, rps;
    int is_float, planar, big, pred;
};

static int fail(const char *msg, uint32_t strip) {
    fprintf(stderr, "oracle: %s (strip %u)\n", msg, strip);
    return 1;
}

static uint8_t *slurp(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(2); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = malloc(n ? (size_t)n : 1);
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) { perror(path); exit(2); }
    fclose(f);
    *len = (size_t)n;
    return buf;
}

static void spit(const char *path, const uint8_t *buf, size_t len) {
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(buf, 1, len, f) != len) { perror(path); exit(2); }
    fclose(f);
}

static int host_is_big(void) {
    const uint16_t one = 1;
    return *(const uint8_t *)&one == 0;
}

static void set_fields(TIFF *tif, const struct params *p) {
    TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, p->w);
    TIFFSetField(tif, TIFFTAG_IMAGELENGTH, p->h);
    TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, p->spp);
    TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, p->bits);
    TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, p->is_float ? SAMPLEFORMAT_IEEEFP : SAMPLEFORMAT_UINT);
    TIFFSetField(tif, TIFFTAG_PLANARCONFIG, p->planar ? PLANARCONFIG_SEPARATE : PLANARCONFIG_CONTIG);
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
    if (p->spp > 1) {
        uint16_t extra[16] = {0};
        TIFFSetField(tif, TIFFTAG_EXTRASAMPLES, (uint16_t)(p->spp - 1), extra);
    }
    TIFFSetField(tif, TIFFTAG_COMPRESSION, COMPRESSION_ADOBE_DEFLATE);
    TIFFSetField(tif, TIFFTAG_PREDICTOR, (uint16_t)p->pred);
    TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, p->rps);
}

/* Bytes in strip number `s` (planes are laid out one after another). */
static size_t strip_bytes(const struct params *p, uint32_t s) {
    uint32_t per_plane = (p->h + p->rps - 1) / p->rps;
    uint32_t k = s % per_plane;
    uint32_t rows = p->rps;
    if ((k + 1) * p->rps > p->h) rows = p->h - k * p->rps;
    uint32_t chans = p->planar ? 1 : p->spp;
    return (size_t)rows * p->w * chans * (p->bits / 8);
}

static uint32_t num_strips(const struct params *p) {
    return ((p->h + p->rps - 1) / p->rps) * (p->planar ? p->spp : 1);
}

/* Read every strip back through libtiff's normal decode path and compare with `native`. */
static int verify_read(const char *path, const struct params *p, const uint8_t *native) {
    TIFF *tif = TIFFOpen(path, "r");
    if (!tif) return fail("cannot reopen file", 0);
    if (TIFFIsByteSwapped(tif) != (p->big != host_is_big())) return fail("byte order mismatch", 0);
    uint16_t pred = 0;
    TIFFGetField(tif, TIFFTAG_PREDICTOR, &pred);
    if (pred != p->pred) return fail("predictor tag mismatch", 0);
    int rc = 0;
    size_t off = 0;
    uint32_t n = num_strips(p);
    for (uint32_t s = 0; s < n && !rc; s++) {
        size_t len = strip_bytes(p, s);
        uint8_t *buf = malloc(len);
        tmsize_t got = TIFFReadEncodedStrip(tif, s, buf, (tmsize_t)len);
        if (got != (tmsize_t)len) rc = fail("TIFFReadEncodedStrip failed", s);
        else if (memcmp(buf, native + off, len) != 0) rc = fail("libtiff decode differs from expected", s);
        free(buf);
        off += len;
    }
    TIFFClose(tif);
    return rc;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "version")) {
        puts(TIFFGetVersion());
        return 0;
    }
    if (argc != 13) { fprintf(stderr, "usage: see source header\n"); return 2; }
    int encode = !strcmp(argv[1], "encode");
    if (!encode && strcmp(argv[1], "decode")) return 2;
    struct params p = {
        .w = atoi(argv[2]), .h = atoi(argv[3]), .spp = atoi(argv[4]), .bits = atoi(argv[5]),
        .is_float = atoi(argv[6]), .planar = atoi(argv[7]), .big = !strcmp(argv[8], "be"),
        .pred = atoi(argv[9]), .rps = atoi(argv[10]),
    };
    const char *native_path = argv[11], *pred_path = argv[12];
    char tmp[] = "/tmp/tiff-predictor-oracle-XXXXXX";
    int fd = mkstemp(tmp);
    if (fd < 0) { perror("mkstemp"); return 2; }
    close(fd);

    size_t nlen, plen = 0, total = 0;
    uint8_t *native = slurp(native_path, &nlen);
    uint32_t n = num_strips(&p);
    for (uint32_t s = 0; s < n; s++) total += strip_bytes(&p, s);
    if (total != nlen) { remove(tmp); return fail("native.bin has the wrong size", 0); }

    TIFF *tif = TIFFOpen(tmp, p.big ? "wb" : "wl");
    if (!tif) { remove(tmp); return fail("cannot create file", 0); }
    set_fields(tif, &p);
    int rc = 0;

    if (!encode) {
        size_t off = 0;
        for (uint32_t s = 0; s < n && !rc; s++) {
            size_t len = strip_bytes(&p, s);
            if (TIFFWriteEncodedStrip(tif, s, native + off, (tmsize_t)len) < 0) rc = fail("TIFFWriteEncodedStrip failed", s);
            off += len;
        }
        TIFFClose(tif);
        if (!rc) rc = verify_read(tmp, &p, native);
        if (!rc) {
            /* Raw strips -> inflate only the Deflate layer. */
            tif = TIFFOpen(tmp, "r");
            uint8_t *out = malloc(total ? total : 1);
            off = 0;
            for (uint32_t s = 0; s < n && !rc; s++) {
                size_t len = strip_bytes(&p, s);
                tmsize_t raw_len = TIFFRawStripSize(tif, s);
                uint8_t *raw = malloc(raw_len);
                if (TIFFReadRawStrip(tif, s, raw, raw_len) != raw_len) rc = fail("TIFFReadRawStrip failed", s);
                uLongf dlen = (uLongf)len;
                if (!rc && (uncompress(out + off, &dlen, raw, (uLong)raw_len) != Z_OK || dlen != len))
                    rc = fail("inflate failed", s);
                free(raw);
                off += len;
            }
            TIFFClose(tif);
            if (!rc) { spit(pred_path, out, total); plen = total; }
            free(out);
        }
    } else {
        size_t pl;
        uint8_t *pred = slurp(pred_path, &pl);
        if (pl != total) rc = fail("pred.bin has the wrong size", 0);
        size_t off = 0;
        for (uint32_t s = 0; s < n && !rc; s++) {
            size_t len = strip_bytes(&p, s);
            uLongf clen = compressBound((uLong)len);
            uint8_t *c = malloc(clen);
            if (compress(c, &clen, pred + off, (uLong)len) != Z_OK) rc = fail("deflate failed", s);
            else if (TIFFWriteRawStrip(tif, s, c, (tmsize_t)clen) < 0) rc = fail("TIFFWriteRawStrip failed", s);
            free(c);
            off += len;
        }
        TIFFClose(tif);
        free(pred);
        if (!rc) rc = verify_read(tmp, &p, native);
    }
    (void)plen;
    free(native);
    remove(tmp);
    return rc;
}
