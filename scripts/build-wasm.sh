#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="web"
PROFILE="release"
OUT_DIR=""
RUN_OPT=1

usage() {
  cat <<'USAGE'
Build FashionCraft WebAssembly bindings and JS/TS package.

Usage:
  scripts/build-wasm.sh [--target web|nodejs|bundler] [--profile release|dev] [--out-dir DIR] [--no-opt]

Examples:
  scripts/build-wasm.sh                                  # Build web/pkg for browser demo
  scripts/build-wasm.sh --target nodejs --out-dir web/pkg-node
  scripts/build-wasm.sh --profile dev                    # Fast debug build
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target)
      TARGET="${2:?missing value for --target}"
      shift 2
      ;;
    --profile)
      PROFILE="${2:?missing value for --profile}"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="${2:?missing value for --out-dir}"
      shift 2
      ;;
    --no-opt)
      RUN_OPT=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "$TARGET" in
  web|nodejs|bundler) ;;
  *)
    echo "Unsupported --target '$TARGET' (expected: web, nodejs, or bundler)" >&2
    exit 2
    ;;
esac

if [[ -z "$OUT_DIR" ]]; then
  if [[ "$TARGET" == "nodejs" ]]; then
    OUT_DIR="$ROOT_DIR/web/pkg-node"
  else
    OUT_DIR="$ROOT_DIR/web/pkg"
  fi
fi

# Ensure ~/.local/bin and ~/.cargo/bin are searched for wasm-bindgen.
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

if command -v rustup >/dev/null 2>&1; then
  if ! rustup target list --installed | grep -qx "wasm32-unknown-unknown"; then
    echo "Missing Rust target wasm32-unknown-unknown." >&2
    echo "Install it with: rustup target add wasm32-unknown-unknown" >&2
    exit 1
  fi
fi

if ! command -v wasm-bindgen >/dev/null 2>&1; then
  echo "Missing wasm-bindgen CLI." >&2
  echo "Install the matching version with: cargo install wasm-bindgen-cli --version 0.2.130 --locked" >&2
  exit 1
fi

CARGO_FLAGS=(--manifest-path "$ROOT_DIR/wasm/Cargo.toml" --locked --target wasm32-unknown-unknown)
PROFILE_DIR="debug"
if [[ "$PROFILE" == "release" ]]; then
  CARGO_FLAGS+=(--release)
  PROFILE_DIR="release"
elif [[ "$PROFILE" != "dev" ]]; then
  echo "Unsupported --profile '$PROFILE' (expected: release or dev)" >&2
  exit 2
fi

echo "==> Building fashioncraft-wasm ($PROFILE, wasm32-unknown-unknown)"
cargo build "${CARGO_FLAGS[@]}"

WASM_IN="$ROOT_DIR/wasm/target/wasm32-unknown-unknown/$PROFILE_DIR/fashioncraft_wasm.wasm"
mkdir -p "$OUT_DIR"

echo "==> Generating JS/TS bindings ($TARGET -> $OUT_DIR)"
wasm-bindgen \
  --target "$TARGET" \
  --out-dir "$OUT_DIR" \
  --out-name fashioncraft_wasm \
  "$WASM_IN"

WASM_OUT="$OUT_DIR/fashioncraft_wasm_bg.wasm"
if [[ "$RUN_OPT" -eq 1 && "$PROFILE" == "release" ]] && command -v wasm-opt >/dev/null 2>&1; then
  echo "==> Optimizing WASM binary with wasm-opt -Os"
  wasm-opt -Os "$WASM_OUT" -o "$WASM_OUT"
fi

SIZE_BYTES="$(wc -c < "$WASM_OUT" | tr -d ' ')"
echo "==> Done: $WASM_OUT (${SIZE_BYTES} bytes)"
if [[ "$TARGET" == "web" ]]; then
  echo "Serve the browser studio with: python3 -m http.server 8080 -d web"
fi
