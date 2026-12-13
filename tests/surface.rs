//! The zero-copy path must show exactly what the readback path computes.
#![cfg(target_os = "macos")]

use core_video::pixel_buffer::kCVPixelBufferLock_ReadOnly;
use uni::{field::Number, gpu::Renderer, scene::{Frame, Mode, View, number_blocks}, symmetry::Domain};

#[test]
fn surface_frame_matches_readback() {
    let numbers: Vec<Number> = (1..=26).map(Number::new).collect();
    let domain = Domain::new();
    let view = View { camera: [20., 35.], ..View::default() };
    let (width, height) = (300, 200);
    let frame = Frame { width, height, steps: 32, sample: 0, analytic: false, background: [0.1, 0.1, 0.12] };
    let uniforms = view.uniforms(Mode::Single { a: 26, b: 26, morph: 0., offset: [0.; 2] }, &domain, frame);

    let expected = Renderer::new(&number_blocks(&numbers), &domain).render(width, height, &uniforms, &[], Some((26, 26)));

    let mut renderer = Renderer::new(&number_blocks(&numbers), &domain);
    renderer.render_surface(width, height, &uniforms, &[], Some((26, 26)));
    while renderer.surface_pending() {
        std::thread::yield_now();
        renderer.latest_surface();
    }
    let buffer = renderer.latest_surface().expect("completed surface frame");
    assert_eq!((buffer.get_width(), buffer.get_height()), (width as usize, height as usize));
    assert_eq!(buffer.lock_base_address(kCVPixelBufferLock_ReadOnly), 0);
    let row = buffer.get_bytes_per_row();
    let mut actual = Vec::with_capacity(expected.len());
    // SAFETY: locked for reading; rows are `row` bytes apart, each ≥ width·4.
    unsafe {
        let base = buffer.get_base_address() as *const u8;
        for y in 0..height as usize {
            actual.extend_from_slice(std::slice::from_raw_parts(base.add(y * row), width as usize * 4));
        }
    }
    buffer.unlock_base_address(kCVPixelBufferLock_ReadOnly);
    assert!(expected.iter().any(|&b| b > 60), "frame is not blank");
    assert_eq!(actual, expected);
}
