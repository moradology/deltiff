#!/usr/bin/env bash
# Differential oracle: deltiff vs libtiff, both directions. See oracle/README.md.
#
#   oracle/run.sh                  # use the libtiff found by pkg-config
#   LIBTIFF_PREFIX=/opt/libtiff oracle/run.sh
#
# Fails unless the libtiff in use is exactly the version pinned in oracle/LIBTIFF_VERSION.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -n "${LIBTIFF_PREFIX:-}" ]]; then
  [[ -d "$LIBTIFF_PREFIX" ]] || { echo "oracle: LIBTIFF_PREFIX=$LIBTIFF_PREFIX does not exist" >&2; exit 1; }
  export PKG_CONFIG_PATH="$LIBTIFF_PREFIX/lib/pkgconfig:$LIBTIFF_PREFIX/lib64/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
  export LD_LIBRARY_PATH="$LIBTIFF_PREFIX/lib:$LIBTIFF_PREFIX/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

want="$(tr -d '[:space:]' < oracle/LIBTIFF_VERSION)"
have="$(pkg-config --modversion libtiff-4)"
if [[ "$have" != "$want" ]]; then
  echo "oracle: libtiff $have found, but $want is pinned (oracle/LIBTIFF_VERSION)" >&2
  exit 1
fi

out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT
# shellcheck disable=SC2046
${CC:-cc} -Wall -Wextra -O1 -o "$out/libtiff_oracle" oracle/libtiff_oracle.c \
  $(pkg-config --cflags --libs libtiff-4 zlib)
banner="$("$out/libtiff_oracle" version | sed -n '1p')"
runtime="${banner#LIBTIFF, Version }"
if [[ "$runtime" == "$banner" || "$runtime" != "$want" ]]; then
  echo "oracle: runtime TIFFGetVersion() reported '$banner', expected 'LIBTIFF, Version $want' (oracle/LIBTIFF_VERSION)" >&2
  exit 1
fi
echo "oracle: $banner"

DELTIFF_LIBTIFF_ORACLE="$out/libtiff_oracle" DELTIFF_ORACLE_REQUIRED=1 \
  cargo test --test libtiff_oracle -- --nocapture
