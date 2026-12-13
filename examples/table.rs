//! Renders the periodic table of fields (volume or portrait) to a PNG, headless.
//! cargo run --release --example table -- [volume|portrait] [out.png] [cell px]
use uni::{
    elements,
    field::Number,
    gpu::Renderer,
    scene::{Frame, Mode, Render, View, number_blocks},
    symmetry::Domain,
};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |i: usize, default: &str| args.get(i).cloned().unwrap_or(default.into());
    let view = View {
        render: if arg(0, "volume") == "portrait" { Render::Portrait } else { Render::Volume },
        camera: [0., 45.],
        ..Default::default()
    };
    let cell: f32 = arg(2, "96").parse().unwrap();
    let numbers: Vec<Number> = (1..=elements::COUNT).map(Number::new).collect();
    let domain = Domain::new();
    let mut renderer = Renderer::new(&number_blocks(&numbers), &domain);
    let pitch = cell + 4.;
    let (width, height) = ((18. * pitch) as u32, (elements::ROWS * pitch) as u32);
    let cells: Vec<[f32; 4]> = (1..=elements::COUNT)
        .map(|z| {
            let (c, r) = elements::position(z);
            [c * pitch, r * pitch, cell, z as f32]
        })
        .collect();
    let mode = Mode::Table { cells: cells.len() as u32, half_height: 2.6 };
    let background = [0x16 as f32 / 255., 0x16 as f32 / 255., 0x1d as f32 / 255.];
    let started = std::time::Instant::now();
    let mut bgra = Vec::new();
    for sample in 0..8 {
        let frame = Frame { width, height, steps: 40, sample, analytic: false, background };
        bgra = renderer.render(width, height, &view.uniforms(mode, &domain, frame), &cells, None);
    }
    eprintln!("{width}×{height}, 8 samples, in {:.1} ms", started.elapsed().as_secs_f64() * 1e3);
    let image = image::RgbImage::from_fn(width, height, |x, y| {
        let i = ((y * width + x) * 4) as usize;
        image::Rgb([bgra[i + 2], bgra[i + 1], bgra[i]])
    });
    let out = arg(1, "table.png");
    image.save(&out).unwrap();
    println!("{out}");
}
