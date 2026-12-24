#!/usr/bin/env sh
# Install LGPL-only FFmpeg >= 8.1.3 (mitigates CVE-2026-107697 HLS demuxer bypass).
# Downloads the official FFmpeg release tarball or BtbN LGPL static archive,
# verifies optional SHA-256 checksum, and validates the installed version.
set -eu

FFMPEG_MIN_VERSION="${FFMPEG_MIN_VERSION:-8.1.3}"
FFMPEG_ARCH="$(uname -m)"
FFMPEG_VARIANT="${FFMPEG_VARIANT:-btbn}" # btbn | source
FFMPEG_SHA256="${FFMPEG_SHA256:-}"

version_ge() {
  # Returns 0 if $1 >= $2 (numeric dot-separated)
  python3 -c '
import sys
def parse(v):
    out = []
    for part in v.lstrip("n").split("-")[0].split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)
a, b = parse(sys.argv[1]), parse(sys.argv[2])
sys.exit(0 if a >= b else 1)
' "$1" "$2"
}

check_installed_ffmpeg() {
  if ! command -v ffmpeg >/dev/null 2>&1; then
    return 1
  fi
  detected="$(ffmpeg -version 2>/dev/null | head -n1 | awk '{print $3}')"
  if [ -z "$detected" ]; then
    return 1
  fi
  echo "Detected FFmpeg version: ${detected}"
  version_ge "$detected" "$FFMPEG_MIN_VERSION"
}

if [ "${FFMPEG_USE_SYSTEM_IF_PATCHED:-1}" = "1" ] && check_installed_ffmpeg; then
  echo "System FFmpeg already meets >= ${FFMPEG_MIN_VERSION}"
  exit 0
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

if [ "$FFMPEG_VARIANT" = "source" ]; then
  URL="${FFMPEG_SOURCE_URL:-https://ffmpeg.org/releases/ffmpeg-${FFMPEG_MIN_VERSION}.tar.xz}"
  ARCHIVE="${TMP_DIR}/ffmpeg.tar.xz"
  echo "Downloading FFmpeg source >= ${FFMPEG_MIN_VERSION} from ${URL}"
  curl -fsSL "$URL" -o "$ARCHIVE"
  if [ -n "$FFMPEG_SHA256" ]; then
    echo "${FFMPEG_SHA256}  ${ARCHIVE}" | sha256sum -c -
  fi
  tar -xf "$ARCHIVE" -C "$TMP_DIR"
  SRC_DIR="$(find "$TMP_DIR" -maxdepth 1 -type d -name 'ffmpeg-*' | head -n1)"
  cd "$SRC_DIR"
  # Strict LGPL configuration (no --enable-gpl, no GPL external libs)
  ./configure \
    --prefix=/usr/local \
    --disable-gpl \
    --disable-nonfree \
    --disable-doc \
    --disable-debug \
    --enable-shared \
    --enable-libass \
    --enable-libfreetype \
    --enable-libharfbuzz \
    --enable-libfontconfig \
    --enable-libmp3lame \
    --enable-libopus \
    --enable-libvorbis
  make -j"$(nproc)"
  make install
  ldconfig
else
  case "$FFMPEG_ARCH" in
    x86_64|amd64)
      BTBN_ARCH="linux64"
      ;;
    aarch64|arm64)
      BTBN_ARCH="linuxarm64"
      ;;
    *)
      echo "Unsupported architecture for BtbN prebuilt LGPL FFmpeg: ${FFMPEG_ARCH}" >&2
      exit 1
      ;;
  esac
  URL="${FFMPEG_BTBN_URL:-https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-n8.1-latest-${BTBN_ARCH}-lgpl-8.1.tar.xz}"
  ARCHIVE="${TMP_DIR}/ffmpeg-lgpl.tar.xz"
  echo "Downloading LGPL FFmpeg build from ${URL}"
  curl -fsSL "$URL" -o "$ARCHIVE"
  if [ -n "$FFMPEG_SHA256" ]; then
    echo "${FFMPEG_SHA256}  ${ARCHIVE}" | sha256sum -c -
  fi
  tar -xf "$ARCHIVE" -C "$TMP_DIR"
  BIN_DIR="$(find "$TMP_DIR" -type d -name bin | head -n1)"
  install -m 0755 "${BIN_DIR}/ffmpeg" /usr/local/bin/ffmpeg
  install -m 0755 "${BIN_DIR}/ffprobe" /usr/local/bin/ffprobe
fi

if ! check_installed_ffmpeg; then
  echo "ERROR: Installed FFmpeg does not meet minimum patched version >= ${FFMPEG_MIN_VERSION} (CVE-2026-107697)" >&2
  ffmpeg -version | head -n2 >&2 || true
  exit 1
fi
echo "FFmpeg LGPL >= ${FFMPEG_MIN_VERSION} installed and verified."
