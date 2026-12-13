//! Renders the 16 labeled hydrogen views next to the author's panels.
//! cargo run --release --example sheet -- [camera|sphere] [quotient|cover] [n] [out.png] [exposure] [planck|flat]
use uni::{field::Number, gpu::Renderer, scene::{Base, Frame, Labels, Mode, View, number_blocks}, symmetry::Domain};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |i: usize, default: &str| args.get(i).cloned().unwrap_or(default.into());
    let mut view = View {
        labels: if arg(0, "camera") == "sphere" { Labels::Sphere } else { Labels::Camera },
        base: if arg(1, "cover") == "quotient" { Base::Quotient } else { Base::Cover },
        exposure: arg(4, "0.35").parse().unwrap(),
        planck: arg(5, "flat") == "planck",
        ..Default::default()
    };
    let n: u32 = arg(2, "1").parse().unwrap();
    let numbers: Vec<Number> = (1..=n).map(Number::new).collect();
    let domain = Domain::new();
    let reference = image::load_from_memory(include_bytes!("../assets/hydrogen-views.jpg")).unwrap().into_rgb8();
    let mut renderer = Renderer::new(&number_blocks(&numbers), &domain);
    const S: u32 = 288;
    let mut sheet = image::RgbImage::new(8 * S, 4 * S);
    for i in 0..16 {
        view.preset(i);
        let mode = Mode::Single { a: n, b: n, morph: 0., offset: [0.; 2] };
        let mut bgra = Vec::new();
        for sample in 0..4 {
            let frame = Frame { width: S, height: S, steps: 64, sample, analytic: false, background: [0.; 3] };
            bgra = renderer.render(S, S, &view.uniforms(mode, &domain, frame), &[], Some((n, n)));
        }
        let (x, y) = ((i % 4) as u32 * 2 * S, (i / 4) as u32 * S);
        for (p, px) in bgra.chunks_exact(4).enumerate() {
            sheet.put_pixel(x + S + p as u32 % S, y + p as u32 / S, image::Rgb([px[2], px[1], px[0]]));
        }
        let panel = uni::scene::reference_crop(&reference, i);
        image::imageops::replace(&mut sheet, &panel, x as i64, y as i64);
    }
    let out = arg(3, "sheet.png");
    sheet.save(&out).unwrap();
    println!("{out}");
}
