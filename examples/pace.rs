//! Frame pacing of the app's surface path (main.rs `redraw`) at a display cadence.
//! cargo run --release --example pace -- [width] [height] [hz] [display|60|sharp|queue]
//! `queue` submits every refresh without waiting for the GPU (the old behavior).
use std::time::{Duration, Instant};
use uni::{field::Number, gpu::Renderer, pacing::{Pace, Pacer}, scene::{Frame, Mode, View, number_blocks}, symmetry::Domain};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |i: usize, d: f32| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let (full_w, full_h, hz) = (arg(1, 2960.), arg(2, 1880.), arg(3, 120.));
    let name = args.get(4).map_or("60", String::as_str);
    let queue = name == "queue";
    let pace = match name {
        "display" => Pace::Display,
        "60" => Pace::Sixty,
        _ => Pace::Sharp,
    };
    let numbers: Vec<Number> = (1..=26).map(Number::new).collect();
    let domain = Domain::new();
    let mut renderer = Renderer::new(&number_blocks(&numbers), &domain);
    let mode = Mode::Single { a: 26, b: 26, morph: 0., offset: [0.; 2] };
    let period = Duration::from_secs_f32(1. / hz);

    let mut pacer = Pacer::default();
    let mut size = (0, 0);
    let (mut intervals, mut calls, mut resizes, mut quality) = (Vec::new(), Vec::new(), 0, 1.);
    let start = Instant::now();
    let mut last = start;
    let mut tick = 0u32;
    let mut frame = 0;
    let mut refreshes = 0;
    let mut last_refresh = start;
    while frame < 600 {
        // Wait for the next display refresh after the previous frame finished.
        tick = ((start.elapsed().as_secs_f32() / period.as_secs_f32()) as u32).max(tick) + 1;
        let due = start + period * tick;
        while Instant::now() < due {
            std::hint::spin_loop();
        }
        let now = Instant::now();
        pacer.refresh(now.duration_since(last_refresh).as_secs_f32() * 1e3);
        last_refresh = now;
        refreshes += 1;
        renderer.latest_surface();
        if !queue && renderer.surface_pending() {
            continue;
        }
        let dt = now.duration_since(last).as_secs_f32();
        last = now;
        quality = pacer.quality(pace, renderer.surface_ms().filter(|_| frame > 0));
        let (w, h) = (((full_w * quality) as u32).max(1), ((full_h * quality) as u32).max(1));
        let view = View { camera: [20. + frame as f32 * 0.3, 35.], ..View::default() };
        let uniforms = view.uniforms(mode, &domain, Frame { width: w, height: h, steps: 64, sample: 0, analytic: false, background: [0.; 3] });
        let called = Instant::now();
        renderer.render_surface(w, h, &uniforms, &[], Some((26, 26)));
        let call = called.elapsed().as_secs_f32() * 1e3;
        if frame >= 120 {
            intervals.push(dt * 1e3);
            calls.push(call);
            resizes += ((w, h) != size) as u32;
        }
        size = (w, h);
        frame += 1;
    }
    let stats = |v: &mut Vec<f32>| {
        if v.is_empty() {
            return "—".to_string();
        }
        v.sort_by(f32::total_cmp);
        let at = |p: f32| v[((v.len() - 1) as f32 * p) as usize];
        format!("p50 {:5.2}  p90 {:5.2}  p99 {:5.2}  max {:5.2}", at(0.5), at(0.9), at(0.99), at(1.))
    };
    let mean = intervals.iter().sum::<f32>() / intervals.len() as f32;
    let buckets = |lo: f32, hi: f32| intervals.iter().filter(|&&i| i >= lo * period.as_secs_f32() * 1e3 && i < hi * period.as_secs_f32() * 1e3).count();
    println!("{full_w}×{full_h} @ {hz} Hz, {name}: last 480 frames of 600 ({refreshes} refreshes)");
    println!("  mean {:.1} fps, resolution ×{quality:.2} ({}×{}), {resizes} size changes, frames at 1/2/3/4+ refreshes: {}/{}/{}/{}", 1e3 / mean, size.0, size.1, buckets(0., 1.5), buckets(1.5, 2.5), buckets(2.5, 3.5), buckets(3.5, 1e9));
    println!("  frame interval ms      {}", stats(&mut intervals));
    println!("  render_surface ms      {}", stats(&mut calls));
}
