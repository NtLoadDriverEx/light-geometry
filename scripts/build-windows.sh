#!/bin/bash
# Cross-compiles the Windows x86_64 release build of uni from macOS:
#
#     scripts/build-windows.sh          ->  target/x86_64-pc-windows-gnu/release/uni.exe
#
# GPUI's Direct3D 11 renderer needs its HLSL shaders compiled to bytecode at build time by
# Microsoft's fxc.exe (see vendor/gpui/build.rs). There is no native fxc for macOS, so this script
# installs, under target/windows-tools/ and only when missing:
#
#   * a portable x86_64 Wine (runs through Rosetta 2 on Apple Silicon), and
#   * fxc.exe + d3dcompiler_47.dll (x64) taken from the Windows 11 SDK installer packages,
#
# and points GPUI_FXC_PATH at scripts/fxc-wine. Every download is pinned by SHA-256.
#
# Prerequisites that are NOT installed by this script:
#   * rustup with a stable toolchain (the x86_64-pc-windows-gnu target is added if missing)
#   * mingw-w64 (`brew install mingw-w64`): linker, windres, ar, objdump
#   * Rosetta 2 on Apple Silicon (`softwareupdate --install-rosetta`)
set -euo pipefail

TARGET=x86_64-pc-windows-gnu
MINGW=x86_64-w64-mingw32

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS="$ROOT/target/windows-tools"
WINE_BIN="$TOOLS/Wine Devel.app/Contents/Resources/wine/bin"
FXC_DIR="$TOOLS/fxc"
FXC_WRAPPER="$ROOT/scripts/fxc-wine"
EXE="$ROOT/target/$TARGET/release/uni.exe"

# Wine 11.23 (devel), macOS x86_64 build from https://github.com/Gcenx/macOS_Wine_builds
WINE_URL="https://github.com/Gcenx/macOS_Wine_builds/releases/download/11.23/wine-devel-11.23-macos-x64.tar.xz"
WINE_SHA256="65b8b5c9a3efce2c9048e3f1210d2e16800266fd641b4ed608a74332fad23a40"

# Windows 11 SDK 10.0.26100 (servicing build 10.0.26100.9457) as shipped by the Visual Studio 2022
# installer. The URLs and hashes are the payloads of package `Win11SDK_10.0.26100` (10.0.26100.18)
# in the Visual Studio manifest: https://aka.ms/vs/17/release/channel -> channelItems[id =
# "Microsoft.VisualStudio.Manifests.VisualStudio"].payloads[0].url. To move to a newer SDK, take
# "Installers/Windows SDK for Windows Store Apps Tools-x86_en-us.msi" from that package plus every
# .cab the MSI names, and update the FXC_*/D3DCOMPILER_* values below.
SDK_BASE_URL="https://download.visualstudio.microsoft.com/download/pr/8d9439fc-b60d-44e9-88b6-bae33b111f88/Win11Sdk/Sept2026Servicing26100/WindowsSDK261009457/Installers"
SDK_MSI="Windows%20SDK%20for%20Windows%20Store%20Apps%20Tools-x86_en-us.msi"
SDK_MSI_SHA256="25f42ec2e3bc1d10e877faf0cb12909d6cf1b18946959c67974f471ead63d412"
# "<sha256> <file>": every cabinet the MSI references; msiexec needs all of them.
SDK_CABS="
bd707835fa70eabae13900f7ee3b21e20b27c10528a8b439ccb8fdbd112078a0 2630bae9681db6a9f6722366f47d055c.cab
24df5f17fa48abba739ee2984f7216b123cd48b37f39aec5ba67185491ff5fed 26ea25236f12b23db661acf268a70cfa.cab
cb6d0ab0c344a95ace89e8b63dd21a118b7526b20cd82bce901496b1ba632c21 2a30b5d1115d515c6ddd8cd6b5173835.cab
6ef3e512e5cab49a3f5f0dff57408fb81d29ea591a194f6e5978f87750af21c2 61d57a7a82309cd161a854a6f4619e52.cab
3b9bdca641ab04eaa9895409bf4e7c0ac3aa9660f764e41c8f209c700ed0b511 68de71e3e2fb9941ee5b7c77500c0508.cab
c473b6d1082d882e48b988312980f9220e1e622101e5bfe724eb3ab1d875b0f8 69661e20556b3ca9456b946c2c881ddd.cab
64693fc4c21a0533ed03b24d05bebdb0889896c93fde75f578e8d358307e9cb2 b82881a61b7477bd4eb5de2cd5037fe2.cab
e909f5e2bddf16565e31f97efd919b69c073b369d7cc08f02ebb35f864e9f1f0 dcfb1aa345e349091a44e86ce1766566.cab
e199dbfd7d577dd389fce8d397ac3d5b4a1593be7a455fc76742fd4ad3245766 e3d1b35aecfccda1b4af6fe5988ac4be.cab
"
SDK_BIN_DIR="Windows Kits/10/bin/10.0.26100.0/x64"
FXC_SHA256="3c1d8f3aa0d1c970732f14d61d3a4b5dfa8ca4b7c81d567643f39f6cef412010"
D3DCOMPILER_SHA256="8d48f0096f75c46d9c2180ed0fb12c1cb8124b3f3cc6e1262538819cbb23404c"

# Same environment as scripts/fxc-wine, so both use one Wine prefix.
export WINEPREFIX="$TOOLS/wineprefix"
export WINEDEBUG=-all
export WINEDLLOVERRIDES="mscoree,mshtml="
export MVK_CONFIG_LOG_LEVEL=0

step() { printf '\n==> %s\n' "$*"; }
die() { printf 'build-windows: %s\n' "$*" >&2; exit 1; }

sha256_of() { shasum -a 256 "$1" | cut -d' ' -f1; }

has_sha256() { # <file> <sha256>
    [[ -f $1 && $(sha256_of "$1") == "$2" ]]
}

fetch() { # <url> <sha256> <destination>
    has_sha256 "$3" "$2" && return
    echo "downloading $1"
    curl --fail --location --silent --show-error --retry 3 --output "$3.part" "$1"
    has_sha256 "$3.part" "$2" || die "checksum mismatch for $1 (expected $2, got $(sha256_of "$3.part"))"
    mv "$3.part" "$3"
}

check_prerequisites() {
    local tool
    for tool in cargo rustup curl shasum tar file; do
        command -v "$tool" >/dev/null || die "missing required tool: $tool"
    done
    for tool in gcc windres ar objdump; do
        command -v "$MINGW-$tool" >/dev/null || die "missing $MINGW-$tool (brew install mingw-w64)"
    done
    if ! rustup target list --installed | grep -qx "$TARGET"; then
        step "Adding the $TARGET rustup target"
        rustup target add "$TARGET"
    fi
}

install_wine() {
    [[ -x $WINE_BIN/wine && -x $WINE_BIN/wineserver ]] && return
    step "Installing Wine into $TOOLS"
    fetch "$WINE_URL" "$WINE_SHA256" "$TOOLS/wine.tar.xz"
    rm -rf "$TOOLS/Wine Devel.app"
    tar -xJf "$TOOLS/wine.tar.xz" -C "$TOOLS"
    [[ -x $WINE_BIN/wine ]] || die "the Wine archive did not contain $WINE_BIN/wine"
}

init_wine_prefix() {
    "$WINE_BIN/wine" --version >/dev/null 2>&1 \
        || die "cannot run $WINE_BIN/wine (x86_64; on Apple Silicon it needs Rosetta 2: softwareupdate --install-rosetta)"
    [[ -f $WINEPREFIX/system.reg ]] && return
    step "Creating the Wine prefix $WINEPREFIX"
    "$WINE_BIN/wineboot" --init >/dev/null 2>&1 || die "wineboot failed"
    "$WINE_BIN/wineserver" --wait
    [[ -f $WINEPREFIX/system.reg ]] || die "wineboot did not create $WINEPREFIX"
}

# Extracts fxc.exe and the d3dcompiler_47.dll that ships next to it from the Windows SDK MSI with
# an administrative install (`msiexec /a`: unpack only, nothing is registered). It works on the
# prefix's C: drive so that no host path has to survive msiexec's command-line parsing.
install_fxc() {
    has_sha256 "$FXC_DIR/fxc.exe" "$FXC_SHA256" \
        && has_sha256 "$FXC_DIR/d3dcompiler_47.dll" "$D3DCOMPILER_SHA256" && return
    step "Installing fxc.exe from the Windows SDK into $FXC_DIR"
    local work="$WINEPREFIX/drive_c/uni-sdk" sha cab
    rm -rf "$work"
    mkdir -p "$work/msi"
    fetch "$SDK_BASE_URL/$SDK_MSI" "$SDK_MSI_SHA256" "$work/msi/tools.msi"
    while read -r sha cab; do
        [[ -n $sha ]] || continue
        fetch "$SDK_BASE_URL/$cab" "$sha" "$work/msi/$cab"
    done <<<"$SDK_CABS"

    "$WINE_BIN/wine" msiexec /a 'C:\uni-sdk\msi\tools.msi' /qn 'TARGETDIR=C:\uni-sdk\out' >/dev/null 2>&1 \
        || die "msiexec could not unpack the Windows SDK tools MSI"
    "$WINE_BIN/wineserver" --wait

    local bin="$work/out/$SDK_BIN_DIR"
    has_sha256 "$bin/fxc.exe" "$FXC_SHA256" || die "unexpected or missing $bin/fxc.exe"
    has_sha256 "$bin/d3dcompiler_47.dll" "$D3DCOMPILER_SHA256" || die "unexpected or missing $bin/d3dcompiler_47.dll"
    mkdir -p "$FXC_DIR"
    cp "$bin/fxc.exe" "$bin/d3dcompiler_47.dll" "$FXC_DIR/"
    rm -rf "$work"
}

# Compiles a one-line shader through the wrapper and checks that the DLL doing the work is the
# native d3dcompiler_47.dll next to fxc.exe, not Wine's builtin reimplementation.
check_fxc() {
    step "Checking fxc.exe through Wine"
    local tmp
    tmp="$(mktemp -d)"
    printf 'float4 main() : SV_Position { return float4(0, 0, 0, 1); }\n' >"$tmp/probe.hlsl"
    if ! WINEDEBUG=+loaddll "$FXC_WRAPPER" /T vs_4_1 /E main /Fh "$tmp/probe.h" /Vn PROBE "$tmp/probe.hlsl" 2>"$tmp/log"; then
        cat "$tmp/log" >&2
        die "fxc.exe failed to compile a trivial shader"
    fi
    grep -i 'd3dcompiler_47\.dll' "$tmp/log" || true
    grep -iq 'Loaded L"Z:.*\\\\fxc\\\\d3dcompiler_47\.dll" at [0-9a-f]*: native' "$tmp/log" \
        || die "fxc.exe did not load the native d3dcompiler_47.dll from $FXC_DIR"
    if grep -i 'd3dcompiler_47\.dll' "$tmp/log" | grep -q builtin; then
        die "Wine's builtin d3dcompiler_47.dll was loaded"
    fi
    grep -q 'Generated by Microsoft (R) HLSL Shader Compiler' "$tmp/probe.h" \
        || die "fxc.exe did not produce the expected header"
    grep -m1 'Generated by' "$tmp/probe.h"
    rm -rf "$tmp"
}

build() {
    step "cargo build --release --target $TARGET"
    cd "$ROOT"
    # RUSTFLAGS would take precedence over the per-target flags below and silently drop them.
    unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
    export GPUI_FXC_PATH="$FXC_WRAPPER"
    export CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER="$MINGW-gcc"
    # -mwindows: GUI subsystem, so launching uni.exe does not open a console window.
    # --no-insert-timestamp: the link time in the PE header is the only thing that differs between
    #   two builds of the same sources; without it rebuilding gives a bit-identical uni.exe.
    # No -static: the Rust target already links libgcc and winpthreads statically (check_exe below
    #   fails if a MinGW runtime DLL ever shows up among the imports).
    # --remap-path-prefix keeps the build machine's home directory out of panic messages.
    export CARGO_TARGET_X86_64_PC_WINDOWS_GNU_RUSTFLAGS="-C link-arg=-mwindows -C link-arg=-Wl,--no-insert-timestamp -C strip=symbols --remap-path-prefix=$HOME=~"
    cargo build --release --locked --target "$TARGET"
}

# Fails unless the executable is something that can be shipped as is.
check_exe() {
    step "Checking $EXE"
    [[ -f $EXE ]] || die "cargo did not produce $EXE"
    local headers imports
    headers="$("$MINGW-objdump" -p "$EXE")"

    file "$EXE"
    grep -q 'file format pei-x86-64' <<<"$headers" || die "not a PE32+ x86-64 executable"
    grep -Eq '^Subsystem[[:space:]]+00000002' <<<"$headers" || die "subsystem is not Windows GUI"

    imports="$(sed -n 's/^[[:space:]]*DLL Name: //p' <<<"$headers" | sort -fu)"
    echo "imported DLLs:"
    sed 's/^/  /' <<<"$imports"
    if grep -Eiq '^(lib|msys|cyg)' <<<"$imports"; then
        die "the executable imports MinGW runtime DLLs"
    fi

    # The manifest (per-monitor DPI awareness, common controls v6) from vendor/gpui/resources/windows.
    # Resource type 0x18 is RT_MANIFEST.
    grep -Eq '^[0-9a-f]+[[:space:]]+Entry: ID: 0x000018,' <<<"$headers" || die "no RT_MANIFEST resource"
    grep -aq '<dpiAwareness xmlns="http://schemas.microsoft.com/SMI/2016/WindowsSettings">PerMonitorV2</dpiAwareness>' "$EXE" \
        || die "the application manifest is not embedded"
    echo "manifest: embedded"

    echo "size:   $(wc -c <"$EXE" | tr -d ' ') bytes"
    echo "sha256: $(sha256_of "$EXE")"
}

mkdir -p "$TOOLS"
check_prerequisites
install_wine
init_wine_prefix
install_fxc
check_fxc
build
check_exe
