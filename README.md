# Light Geometry

Periodic table of Hopf volumes on S³: number fields n = 1–118 (n = Z), lifted along Hopf fibers
and stereographically projected into R³. A desktop app built on GPUI and wgpu.

Web version: https://ntloaddriverex.github.io/light-geometry-web/
([source](https://github.com/NtLoadDriverEx/light-geometry-web))

It is a model visualization of doi:10.5281/zenodo.24616012, not atomic spectra.

## Download

Test builds for macOS (Apple Silicon and Intel) and Windows x64 are on the
[releases page](https://github.com/NtLoadDriverEx/light-geometry/releases). They are not signed
by a registered developer:

- macOS: unzip, then right-click the app and choose Open (or allow it under System Settings →
  Privacy & Security).
- Windows: unzip and run; on the SmartScreen prompt choose More info → Run anyway.

## Run

```sh
cargo run --release
```

Developed on macOS, where frames go to the window without a copy (IOSurface). Other platforms
read frames back from the GPU.

## Examples and tests

```sh
cargo run --release --example sheet    # the 16 hydrogen views next to the author's panels
cargo run --release --example table    # the periodic table as a PNG
cargo run --release --example bench    # frame cost and error of the baked tables
cargo run --release --example pace     # frame pacing
cargo test
```

## Windows build

Cross-compiled from macOS:

```sh
brew install mingw-w64
scripts/build-windows.sh    # -> target/x86_64-pc-windows-gnu/release/uni.exe
```

GPUI's Direct3D renderer needs its shaders compiled by Microsoft's `fxc.exe`, so the script
downloads a portable Wine and the Windows SDK tools into `target/windows-tools/` (pinned by
SHA-256) and runs fxc through Wine. The resulting build has not been tested on Windows yet.

`scripts/package-macos.sh` builds the universal macOS app and zips it into `target/dist/`.

## Layout

- `src/field.rs`: the number field F_n
- `src/symmetry.rs`: binary icosahedral group and its fundamental domain
- `src/scene.rs`: camera, view and shader uniforms
- `src/gpu.rs`, `src/shaders/`: wgpu renderer
- `src/pacing.rs`: resolution against frame rate
- `src/main.rs`: the app
- `vendor/gpui`: GPUI 0.2.2 (Apache-2.0) with BGRA pixel-buffer surfaces on macOS and a build
  script that can target Windows from another host

## Credits

- Inter typeface: SIL Open Font License (`assets/fonts/LICENSE.txt`).
- `assets/hydrogen-views.jpg`: the paper author's hydrogen panels, used for comparison
  (https://x.com/WhatMathMeans/status/2131797854528188898).
