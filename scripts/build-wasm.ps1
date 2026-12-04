param(
    [ValidateSet("web", "nodejs", "bundler")]
    [string]$Target = "web",
    [ValidateSet("release", "dev")]
    [string]$Profile = "release",
    [string]$OutDir = "",
    [switch]$NoOpt
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot

if (-not $OutDir) {
    if ($Target -eq "nodejs") {
        $OutDir = Join-Path $RootDir "web\pkg-node"
    } else {
        $OutDir = Join-Path $RootDir "web\pkg"
    }
}

if (Get-Command rustup -ErrorAction SilentlyContinue) {
    $installed = rustup target list --installed
    if (-not ($installed -contains "wasm32-unknown-unknown")) {
        throw "Missing Rust target wasm32-unknown-unknown. Install with: rustup target add wasm32-unknown-unknown"
    }
}

if (-not (Get-Command wasm-bindgen -ErrorAction SilentlyContinue)) {
    throw "Missing wasm-bindgen CLI. Install with: cargo install wasm-bindgen-cli --version 0.2.130 --locked"
}

$CargoArgs = @(
    "build",
    "--manifest-path", (Join-Path $RootDir "wasm\Cargo.toml"),
    "--locked",
    "--target", "wasm32-unknown-unknown"
)
$ProfileDir = "debug"
if ($Profile -eq "release") {
    $CargoArgs += "--release"
    $ProfileDir = "release"
}

Write-Host "==> Building fashioncraft-wasm ($Profile, wasm32-unknown-unknown)"
& cargo @CargoArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$WasmIn = Join-Path $RootDir "wasm\target\wasm32-unknown-unknown\$ProfileDir\fashioncraft_wasm.wasm"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

Write-Host "==> Generating JS/TS bindings ($Target -> $OutDir)"
& wasm-bindgen --target $Target --out-dir $OutDir --out-name fashioncraft_wasm $WasmIn
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$WasmOut = Join-Path $OutDir "fashioncraft_wasm_bg.wasm"
if ((-not $NoOpt) -and ($Profile -eq "release") -and (Get-Command wasm-opt -ErrorAction SilentlyContinue)) {
    Write-Host "==> Optimizing WASM binary with wasm-opt -Os"
    & wasm-opt -Os $WasmOut -o $WasmOut
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$Size = (Get-Item $WasmOut).Length
Write-Host "==> Done: $WasmOut ($Size bytes)"
if ($Target -eq "web") {
    Write-Host "Serve the browser studio with: python -m http.server 8080 -d web"
}
