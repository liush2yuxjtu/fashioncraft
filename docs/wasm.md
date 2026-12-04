# WebAssembly (WASM) support

FashionCraft's pattern drafting, sewing, geometry interchange and CPU VBD+OGC cloth solver compile
directly to `wasm32-unknown-unknown` with no extra `RUSTFLAGS`, and ship with ergonomic
JavaScript/TypeScript bindings (`wasm/`) and an offline-ready WebGL2 browser studio (`web/`).

## Architecture

1. **Core library (`src/platform.rs`, `Cargo.toml`)**:
   - Native-only concurrency (`rayon`) and OS entropy (`getrandom`) are target-gated under
     `[target.'cfg(not(target_arch = "wasm32"))'.dependencies]`.
   - `src/platform.rs` provides a zero-overhead `std::time` + `rayon` wrapper on native targets
     and non-panicking sequential + optional host-clock fallbacks on `wasm32`.
   - `cargo check --locked --no-default-features --lib --target wasm32-unknown-unknown` compiles the
     headless `fashioncraft` crate directly without modifying root `Cargo.lock` or desktop builds.
2. **JavaScript/TypeScript package (`wasm/`)**:
   - Standalone `fashioncraft-wasm` crate (`cdylib` + `rlib`) using `wasm-bindgen`.
   - Registers `Date.now` and `performance.now` callbacks at startup so simulation timings and DXF
     timestamps reflect real wall-clock time.
   - Separates pure-Rust session logic (`wasm/src/session.rs`) from thin `wasm-bindgen` glue
     (`wasm/src/lib.rs`) so core behavior is testable both natively (`cargo test`) and in Node.js.
3. **Browser Atelier (`web/`)**:
   - Dedicated Web Worker (`web/sim-worker.js`) runs CPU VBD+OGC steps off the UI thread and
     streams typed-array vertex/normal buffers via Transferables so camera orbit and controls stay
     responsive at 60 FPS.
   - Integrates **FreeSewing.js** (`@freesewing/teagan`, `@freesewing/aaron`, `@freesewing/sven`,
     MIT, pre-bundled offline in `web/vendor/freesewing.bundle.mjs`) via `web/freesewing-bridge.js`,
     preserving exact cubic Bézier seamlines into FashionCraft `GarmentTemplate` v2 for 3D sewing
     and draping alongside FashionCraft `GarmentSpec` presets and `.json`/`.dxf` imports.

## Prerequisites

- Rust stable with the `wasm32-unknown-unknown` target:
  ```sh
  rustup target add wasm32-unknown-unknown
  ```
- Matching `wasm-bindgen` CLI (`0.2.130`, matching `wasm/Cargo.toml`):
  ```sh
  cargo install wasm-bindgen-cli --version 0.2.130 --locked
  ```
- Optional: `wasm-opt` (from Binaryen) is invoked automatically on release builds if present in
  `PATH`.

## Quick start (Browser Studio)

macOS / Linux:

```sh
./scripts/build-wasm.sh
python3 -m http.server 8080 -d web
```

Windows (PowerShell):

```powershell
.\scripts\build-wasm.ps1
python -m http.server 8080 -d web
```

Then open `http://localhost:8080` in any WebGL2-capable browser.

Build script options:

- `--target web|nodejs|bundler` (default `web`)
- `--profile release|dev` (default `release`; `dev` builds faster for local iteration)
- `--out-dir <DIR>` (defaults to `web/pkg` for `web`/`bundler` and `web/pkg-node` for `nodejs`)
- `--no-opt` (skip `wasm-opt` even if installed)

## Node.js usage and end-to-end smoke test

```sh
./scripts/build-wasm.sh --target nodejs
node web/smoke-node.mjs
```

`web/smoke-node.mjs` loads the generated `.wasm` binary in Node.js, compiles a jersey T-shirt
`GarmentSpec` onto the embedded MakeHuman mannequin, runs 8 CPU VBD+OGC steps, verifies seam gap
convergence and mesh buffers, and checks SVG, OBJ, binary glTF 2.0 (`.glb`) and DXF-AAMA
roundtrip export/import.

## JavaScript / TypeScript API

The generated `fashioncraft_wasm.d.ts` exports:

### Stateless helpers

- `version(): string`
- `specSchemaJson(): string` — `GarmentSpec` JSON schema properties
- `listPresetsJson(): string` — built-in garment spec presets
- `validateTemplateJson(templateJson: string): string`
- `compileSpecToTemplateJson(specJson: string, bodyJson?: string): string`
- `templateToSvg(templateJson: string): string`
- `templateToPrintSvg(templateJson: string): string`
- `templateToDxf(templateJson: string): string`
- `importDxfToTemplateJson(dxfText: string): string`

### Interactive `DrapeSession`

```js
import init, { DrapeSession } from "./pkg/fashioncraft_wasm.js";

await init();

const spec = JSON.stringify({
  kind: "top",
  silhouette: "shift",
  straps: "short_sleeves",
  fabric: "jersey",
  color_rgb: [226, 232, 240],
});

const body = JSON.stringify({
  mode: "mannequin", // or "none" for free-hanging cloth
  gender: 0.0,
  height_cm: 168,
  weight: 0.5,
});

const session = DrapeSession.fromSpec(spec, body, null);
const report = JSON.parse(session.step(10));

const positions = session.clothPositions(); // Float32Array [x,y,z,...] (metres, Y-up)
const normals = session.clothNormals();     // Float32Array
const colors = session.clothColors();       // Float32Array [r,g,b,...] in [0,1]
const indices = session.clothIndices();     // Uint32Array
const svg = session.patternSvg();           // 2D SVG string
const glbBytes = session.exportGlb(true);   // Uint8Array (.glb binary)

session.free();
```

Additional `DrapeSession` methods:

- `DrapeSession.fromTemplate(templateJson, bodyJson?, simOptionsJson?)`
- `reset()`
- `clothUvs()`, `avatarPositions()`, `avatarNormals()`, `avatarIndices()`
- `templateJson()`, `printPatternSvg()`, `exportDxf()`, `exportObj()`
- `summaryJson()`, `checkGarmentJson()`, `comfortJson()`

## Units, invariants and current limitations

- **Units**: SI throughout (`m`, `kg`, `s`, `N`, `Pa`), matching `docs/architecture.md`.
- **Single-threaded CPU simulation**: `wasm32-unknown-unknown` runs the CPU VBD+OGC solver
  sequentially (no `rayon` threads and no WebGPU compute shader backend yet). For interactive
  browser apps, keep per-frame step counts low or run `DrapeSession` inside a Web Worker.
- **Bundle size**: The release `.wasm` is ~13.5 MiB uncompressed because `src/avatar_maker.rs`
  embeds the CC0 MakeHuman mannequin and macro-targets directly so parametric bodies work offline
  without external fetches. Serving with gzip/brotli reduces transfer size substantially.
- **Desktop studio UI**: The `eframe`/`wgpu` desktop application (`feature = "desktop"`) remains
  native-only; `wasm/` targets headless and custom web UI integrations.

## Verification commands

```sh
cargo check --locked --no-default-features --lib --target wasm32-unknown-unknown
cargo fmt --manifest-path wasm/Cargo.toml --all -- --check
cargo clippy --manifest-path wasm/Cargo.toml --locked --target wasm32-unknown-unknown -- -D warnings
cargo test --manifest-path wasm/Cargo.toml --locked
./scripts/build-wasm.sh --target nodejs
node web/smoke-node.mjs
```

## GitHub Actions CI template

Add the following workflow as `.github/workflows/wasm.yml` to verify `wasm32-unknown-unknown` builds and the Node.js end-to-end smoke test on pull requests:

```yaml
name: WebAssembly
on:
  push:
    branches: [main]
  pull_request:
  workflow_dispatch:

concurrency:
  group: ${{ github.workflow }}-${{ github.event_name }}-${{ github.event.pull_request.number || github.run_id }}
  cancel-in-progress: ${{ github.event_name == 'pull_request' }}

permissions:
  contents: read

jobs:
  wasm:
    runs-on: ubuntu-24.04
    env:
      RAYON_NUM_THREADS: 2
      WASM_BINDGEN_VERSION: 0.2.130
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-node@v4
        with:
          node-version: '22'
      - name: Classify exact PR changes
        id: scope
        run: node scripts/ci-change-scope.mjs
      - uses: dtolnay/rust-toolchain@stable
        if: steps.scope.outputs.mode != 'metadata'
        with:
          targets: wasm32-unknown-unknown
          components: rustfmt, clippy
      - name: Restore Rust dependency cache
        if: steps.scope.outputs.mode != 'metadata'
        uses: Swatinem/rust-cache@d1527c8f67ef9af357290475d4af4b0fab8f12e0
        with:
          prefix-key: clothcraft-wasm-deps-v1
          key: wasm-${{ runner.os }}-${{ runner.arch }}-${{ hashFiles('Cargo.lock', 'wasm/Cargo.lock') }}
          workspaces: |
            . -> target
            wasm -> wasm/target
          cache-bin: "false"
          cache-workspace-crates: "false"
          cache-on-failure: "false"
          save-if: ${{ github.event_name == 'push' && github.ref == 'refs/heads/main' }}
      - name: Check core library for wasm32-unknown-unknown
        if: steps.scope.outputs.mode != 'metadata'
        run: cargo check --locked --no-default-features --lib --target wasm32-unknown-unknown -j 2
      - name: Check wasm crate formatting
        if: steps.scope.outputs.mode != 'metadata'
        run: cargo fmt --manifest-path wasm/Cargo.toml --all -- --check
      - name: Lint wasm crate for wasm32-unknown-unknown
        if: steps.scope.outputs.mode != 'metadata'
        run: cargo clippy --manifest-path wasm/Cargo.toml --locked --target wasm32-unknown-unknown -j 2 -- -D warnings
      - name: Run wasm crate native unit tests
        if: steps.scope.outputs.mode != 'metadata'
        run: cargo test --manifest-path wasm/Cargo.toml --locked -j 2 -- --test-threads=2
      - name: Install wasm-bindgen CLI
        if: steps.scope.outputs.mode != 'metadata'
        run: |
          mkdir -p "$HOME/.local/bin"
          curl -sSfL "https://github.com/wasm-bindgen/wasm-bindgen/releases/download/${WASM_BINDGEN_VERSION}/wasm-bindgen-${WASM_BINDGEN_VERSION}-x86_64-unknown-linux-musl.tar.gz" \
            | tar -xz --strip-components=1 -C "$HOME/.local/bin" --wildcards "*/wasm-bindgen"
          echo "$HOME/.local/bin" >> "$GITHUB_PATH"
          "$HOME/.local/bin/wasm-bindgen" --version
      - name: Build Node.js WASM package and run end-to-end smoke test
        if: steps.scope.outputs.mode != 'metadata'
        run: |
          ./scripts/build-wasm.sh --target nodejs --no-opt
          node web/smoke-node.mjs
```
