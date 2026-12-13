#!/bin/bash
# Builds the universal (Apple Silicon + Intel) macOS app and zips it:
#
#     scripts/package-macos.sh    ->  target/dist/LightGeometry-<version>-macos.zip
#
# The app is ad-hoc signed, not notarized: on first launch, right-click it and choose Open.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)"
APP="target/dist/Light Geometry.app"
ZIP="target/dist/LightGeometry-$VERSION-macos.zip"

# RUSTFLAGS would take precedence over the per-target flags below.
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
# --remap-path-prefix keeps the build machine's home directory out of panic messages.
FLAGS="-C strip=symbols --remap-path-prefix=$HOME=~"
export CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS="$FLAGS"
export CARGO_TARGET_X86_64_APPLE_DARWIN_RUSTFLAGS="$FLAGS"
for target in aarch64-apple-darwin x86_64-apple-darwin; do
    rustup target add "$target" >/dev/null
    cargo build --release --locked --target "$target"
done

rm -rf "$APP" "$ZIP"
mkdir -p "$APP/Contents/MacOS"
lipo -create -output "$APP/Contents/MacOS/uni" \
    target/aarch64-apple-darwin/release/uni target/x86_64-apple-darwin/release/uni
cat > "$APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key><string>Light Geometry</string>
    <key>CFBundleDisplayName</key><string>Light Geometry</string>
    <key>CFBundleIdentifier</key><string>org.light-geometry.app</string>
    <key>CFBundleExecutable</key><string>uni</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleShortVersionString</key><string>$VERSION</string>
    <key>CFBundleVersion</key><string>$VERSION</string>
    <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
EOF
codesign --force --sign - "$APP"
ditto -c -k --norsrc --noextattr --keepParent "$APP" "$ZIP"
echo "$ZIP"
