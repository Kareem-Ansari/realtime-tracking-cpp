#!/usr/bin/env bash
# Downloads the official ONNX Runtime C++ release for this machine into
# third_party/onnxruntime. Free, about 10 to 30 MB, not committed to git.
# Run from the repo root:  bash scripts/get_onnxruntime.sh
set -euo pipefail

VERSION="${ORT_VERSION:-1.29.0}"
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64)  NAME="onnxruntime-osx-arm64-$VERSION" ;;
  Linux-aarch64) NAME="onnxruntime-linux-aarch64-$VERSION" ;;
  Linux-x86_64)  NAME="onnxruntime-linux-x64-$VERSION" ;;
  *) echo "No download set up for $(uname -s) $(uname -m)"; exit 1 ;;
esac

DEST="third_party/onnxruntime"
if [ -f "$DEST/include/onnxruntime_cxx_api.h" ]; then
  echo "ONNX Runtime already present in $DEST"
  exit 0
fi
URL="https://github.com/microsoft/onnxruntime/releases/download/v$VERSION/$NAME.tgz"
TMP="$(mktemp -d)"
echo "Downloading $URL"
curl -fL --retry 3 -o "$TMP/onnxruntime.tgz" "$URL"
# The archive holds one top folder. Unpack it, then find that folder by the
# header inside it, so this works however the archive names its paths.
tar -xzf "$TMP/onnxruntime.tgz" -C "$TMP"
HEADER="$(find "$TMP" -name onnxruntime_cxx_api.h | head -1)"
if [ -z "$HEADER" ]; then
  echo "The download did not contain onnxruntime_cxx_api.h"; exit 1
fi
rm -rf "$DEST"
mkdir -p "$(dirname "$DEST")"
mv "$(dirname "$(dirname "$HEADER")")" "$DEST"
rm -rf "$TMP"
echo "ONNX Runtime $VERSION is in $DEST"
