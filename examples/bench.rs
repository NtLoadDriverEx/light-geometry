//! Frame cost of the baked-table (LUT) and analytic paths, and the LUT's error against an
//! analytic reference.  cargo run --release --example bench
use std::time::Instant;
use uni::{
    elements,
    field::Number,
    gpu::Renderer,
    scene::{Base, Frame, Mode, Render, View, number_blocks},
    symmetry::Domain,
};

struct Bench {
    renderer: Renderer,
    domain: Domain,
}

impl Bench {
    /// Mean milliseconds per frame (after one warm-up frame).
    fn time(&mut self, view: &View, mode: Mode, frame: Frame, cells: &[[f32; 4]], detail: Option<(u32, u32)>) -> f64 {
        let uniforms = view.uniforms(mode, &self.domain, frame);
        self.renderer.render(frame.width, frame.height, &uniforms, cells, detail);
        let started = Instant::now();
        for _ in 0..5 {
            self.renderer.render(frame.width, frame.height, &uniforms, cells, detail);
        }
        started.elapsed().as_secs_f64() * 1e3 / 5.
    }

    /// Final display after `samples` accumulated frames.
    fn image(&mut self, view: &View, mode: Mode, frame: Frame, samples: u32, cells: &[[f32; 4]], detail: Option<(u32, u32)>) -> Vec<u8> {
        let mut bgra = Vec::new();
        for sample in 0..samples {
            bgra = self.renderer.render(frame.width, frame.height, &view.uniforms(mode, &self.domain, Frame { sample, ..frame }), cells, detail);
        }
        bgra
    }
}

/// (mean |Δ|, max |Δ|, PSNR dB) over 8-bit color channels.
fn error(a: &[u8], b: &[u8]) -> (f64, u8, f64) {
    let (mut sum, mut sq, mut max, mut count) = (0f64, 0f64, 0u8, 0f64);
    for (pa, pb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        for c in 0..3 {
            let d = pa[c].abs_diff(pb[c]);
            sum += d as f64;
            sq += (d as f64).powi(2);
            max = max.max(d);
            count += 1.;
        }
    }
    let mse = sq / count;
    (sum / count, max, if mse == 0. { f64::INFINITY } else { 10. * (255f64.powi(2) / mse).log10() })
}

fn main() {
    let numbers: Vec<Number> = (1..=elements::COUNT).map(Number::new).collect();
    let domain = Domain::new();
    let renderer = Renderer::new(&number_blocks(&numbers), &domain);
    let mut bench = Bench { renderer, domain };
    let frame = |width, height, steps, analytic| Frame { width, height, steps, sample: 0, analytic, background: [0.; 3] };
    let cover = View { camera: [20., 35.], ..View::default() };
    let quotient = View { base: Base::Quotient, ..cover.clone() };
    let iron = Mode::Single { a: 26, b: 26, morph: 0., offset: [0.; 2] };
    let detail = Some((26, 26));

    println!("frame cost (ms)");
    for (w, h) in [(1480, 940), (2960, 1880)] {
        for (name, view) in [("cover", &cover), ("S³/I*", &quotient)] {
            let lut = bench.time(view, iron, frame(w, h, 64, false), &[], detail);
            let analytic = bench.time(view, iron, frame(w, h, 64, true), &[], detail);
            println!("  {w}×{h} {name:<6} 64 steps   LUT {lut:7.2}   analytic {analytic:7.2}   ×{:.1}", analytic / lut);
        }
        let portrait = View { render: Render::Portrait, ..cover.clone() };
        println!("  {w}×{h} portrait          {:7.2}", bench.time(&portrait, iron, frame(w, h, 1, false), &[], detail));
    }
    let pitch = 100.;
    let cells: Vec<[f32; 4]> = (1..=elements::COUNT)
        .map(|z| {
            let (c, r) = elements::position(z);
            [c * pitch, r * pitch, 96., z as f32]
        })
        .collect();
    let table = Mode::Table { cells: cells.len() as u32, half_height: 2.1 };
    for steps in [32, 40] {
        let lut = bench.time(&cover, table, frame(1800, 945, steps, false), &cells, None);
        let analytic = bench.time(&cover, table, frame(1800, 945, steps, true), &cells, None);
        println!("  table 1800×945 {steps} steps   LUT {lut:7.2}   analytic {analytic:7.2}   ×{:.1}", analytic / lut);
    }

    // Presentation: CPU readback (copy + map) vs zero-copy IOSurface, sustained frame rate.
    #[cfg(target_os = "macos")]
    for (w, h) in [(1480, 940), (2960, 1880)] {
        let f = frame(w, h, 64, false);
        let uniforms = cover.uniforms(iron, &bench.domain, f);
        let frames = 30;
        bench.renderer.render(w, h, &uniforms, &[], detail);
        let started = Instant::now();
        for _ in 0..frames {
            bench.renderer.render(w, h, &uniforms, &[], detail);
        }
        let readback = started.elapsed().as_secs_f64() * 1e3 / frames as f64;
        bench.renderer.render_surface(w, h, &uniforms, &[], detail);
        let started = Instant::now();
        for _ in 0..frames {
            bench.renderer.render_surface(w, h, &uniforms, &[], detail);
        }
        while bench.renderer.surface_pending() {
            bench.renderer.latest_surface();
        }
        let surface = started.elapsed().as_secs_f64() * 1e3 / frames as f64;
        println!("  present {w}×{h} cover 64 steps   readback {readback:6.2} ms/frame   IOSurface {surface:6.2} ms/frame   ×{:.2}", readback / surface);
    }

    println!("\nerror vs analytic reference (512 steps × 8 samples), 640×400, 8-bit");
    for (name, view) in [("cover", &cover), ("S³/I*", &quotient)] {
        let reference = bench.image(view, iron, frame(640, 400, 512, true), 8, &[], detail);
        for (label, steps, analytic) in [("LUT 64 × 8", 64, false), ("analytic 64 × 8", 64, true), ("LUT 64 × 1", 64, false)] {
            let samples = if label.ends_with("× 1") { 1 } else { 8 };
            let image = bench.image(view, iron, frame(640, 400, steps, analytic), samples, &[], detail);
            let (mean, max, psnr) = error(&reference, &image);
            println!("  {name:<6} {label:<16} mean {mean:5.2}   max {max:3}   PSNR {psnr:5.1} dB");
        }
    }
}
