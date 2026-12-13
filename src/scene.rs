use crate::{field::Number, symmetry::{Domain, Quat, mul}};

/// Angles printed under the author's 16 hydrogen panels (first, second), in degrees.
pub fn label(i: usize) -> [f32; 2] {
    if i < 8 { [0., i as f32 * 45.] } else { [if i < 12 { 45. } else { -45. }, (i % 4) as f32 * 90.] }
}

#[derive(Clone, Copy, PartialEq)]
pub enum Base {
    /// I*-invariant: η from the fundamental domain. A field on S³/I*.
    Quotient,
    /// η = stereographic image of the base point; zero outside the square. A field on S³ only.
    Cover,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Labels {
    /// Panel angles = 3D camera (pitch, yaw).
    Camera,
    /// Panel angles = S³ rotation λ ↦ exp(i·second/2)·exp(j·first/2)·λ before projection.
    Sphere,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Render {
    /// Emission volume of the Hopf lift, stereographically projected into R³.
    Volume,
    /// The η-square itself: thermal color of q plus Hamiltonian contours (paper p. 18–19).
    Portrait,
}

/// What a frame draws.
#[derive(Clone, Copy)]
pub enum Mode {
    /// One field over the whole frame; q crossfades n = a → b by `morph`. The view center sits
    /// `offset` pixels from the frame center (to center it in the area panels leave visible).
    Single { a: u32, b: u32, morph: f32, offset: [f32; 2] },
    /// One cell per entry of the renderer's cell list, all sharing the camera; `half_height`
    /// is each cell's view size.
    Table { cells: u32, half_height: f32 },
}

#[derive(Clone)]
pub struct View {
    pub render: Render,
    pub base: Base,
    pub labels: Labels,
    /// Camera (pitch, yaw), degrees.
    pub camera: [f32; 2],
    /// S³ rotation angles (j, i), degrees.
    pub sphere: [f32; 2],
    /// Half of the visible height, in R³ units (volume) or η units ×1.1 (portrait).
    pub half_height: f32,
    pub target: [f32; 3],
    pub exposure: f32,
    /// Weight each wavelength by B_λ(T) (paper p. 19); otherwise equal spectral power.
    pub planck: bool,
    /// 0: pure emission. Above 0, samples also absorb in proportion to their brightness.
    pub opacity: f32,
}

impl Default for View {
    fn default() -> Self {
        Self {
            render: Render::Volume,
            base: Base::Cover,
            labels: Labels::Camera,
            camera: [0., 0.],
            sphere: [0., 0.],
            half_height: 2.2,
            target: [0.; 3],
            exposure: 0.35,
            planck: false,
            opacity: 0.,
        }
    }
}

pub const UNIFORM_VEC4S: usize = 133;

/// Per-frame render settings.
#[derive(Clone, Copy)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    /// Ray samples per pixel (uniform in S³ arc length).
    pub steps: u32,
    /// Index of this frame in a still-view accumulation run; 0 starts a new mean.
    pub sample: u32,
    /// Evaluate φ_n, the fundamental domain and the spectrum per sample instead of baked tables.
    pub analytic: bool,
    /// sRGB in [0,1].
    pub background: [f32; 3],
}
/// Upper bound on table cells per frame.
pub const MAX_CELLS: usize = 128;

impl View {
    /// (camera, sphere) angles for panel `i` under the current label reading.
    pub fn preset_pose(&self, i: usize) -> ([f32; 2], [f32; 2]) {
        let [a, b] = label(i);
        match self.labels {
            Labels::Camera => ([a, b], [0., 0.]),
            Labels::Sphere => ([0., 0.], [a, b]),
        }
    }

    pub fn preset(&mut self, i: usize) {
        (self.camera, self.sphere) = self.preset_pose(i);
    }

    /// Camera basis (right, up, forward).
    pub fn basis(&self) -> [[f32; 3]; 3] {
        let (sp, cp) = self.camera[0].clamp(-89.9, 89.9).to_radians().sin_cos();
        let (sy, cy) = self.camera[1].to_radians().sin_cos();
        let forward = [-cp * sy, -sp, -cp * cy];
        let right = [cy, 0., -sy];
        let up = [
            right[1] * forward[2] - right[2] * forward[1],
            right[2] * forward[0] - right[0] * forward[2],
            right[0] * forward[1] - right[1] * forward[0],
        ];
        [right, up, forward]
    }

    pub fn sphere_rotation(&self) -> Quat {
        let half = |deg: f32| (deg as f64).to_radians() / 2.;
        let (sj, cj) = half(self.sphere[0]).sin_cos();
        let (si, ci) = half(self.sphere[1]).sin_cos();
        mul([ci, si, 0., 0.], [cj, 0., sj, 0.])
    }

    /// Uniform block for `shaders/render.wgsl`; layout documented there.
    pub fn uniforms(&self, mode: Mode, domain: &Domain, frame: Frame) -> Vec<f32> {
        let Frame { width, height, steps, sample, analytic, background } = frame;
        let [right, up, forward] = self.basis();
        let f = |v: [f64; 3]| v.map(|x| x as f32);
        let mut u = Vec::with_capacity(UNIFORM_VEC4S * 4);
        let mut push = |v: [f32; 3], w: f32| u.extend([v[0], v[1], v[2], w]);
        push(right, self.half_height);
        push(up, width as f32 / height as f32);
        push(forward, steps as f32);
        push(self.target, self.exposure);
        let l = self.sphere_rotation().map(|x| x as f32);
        push([l[0], l[1], l[2]], l[3]);
        push([(self.base == Base::Quotient) as u32 as f32, self.planck as u32 as f32, width as f32], height as f32);
        push(f(domain.center), domain.scale as f32);
        let (a, b, morph, table, cells, cell_half_height, offset) = match mode {
            Mode::Single { a, b, morph, offset } => (a, b, morph, 0., 0, 0., offset),
            Mode::Table { cells, half_height } => (1, 1, 0., 1., cells, half_height, [0.; 2]),
        };
        push(f(domain.e1), morph);
        push(f(domain.e2), self.opacity);
        push([a as f32, b as f32, table], (self.render == Render::Portrait) as u32 as f32);
        push([cells as f32, cell_half_height, offset[0]], offset[1]);
        push(background, sample as f32);
        push([analytic as u32 as f32, 0., 0.], 0.);
        for c in &domain.centers {
            push(f(*c), 0.);
        }
        for q in &domain.rotations {
            let q = q.map(|x| x as f32);
            push([q[0], q[1], q[2]], q[3]);
        }
        assert_eq!(u.len(), UNIFORM_VEC4S * 4);
        u
    }
}

/// Concatenated `Number::block`s for n = 1…numbers.len(), in order.
pub fn number_blocks(numbers: &[Number]) -> Vec<f32> {
    numbers.iter().enumerate().flat_map(|(i, number)| {
        assert_eq!(number.n as usize, i + 1);
        number.block()
    }).collect()
}

/// Display color of wavelength λ (nm) at equal spectral power, sRGB 8-bit; mirrors `spectral`
/// in `render.wgsl`, normalized so the brightest channel is 1.
pub fn wavelength_srgb(lambda: f32) -> [u8; 3] {
    let lobe = |x: f32, mu: f32, lo: f32, hi: f32| {
        let t = (x - mu) / if x < mu { lo } else { hi };
        (-0.5 * t * t).exp()
    };
    let x = 1.056 * lobe(lambda, 599.8, 37.9, 31.0) + 0.362 * lobe(lambda, 442.0, 16.0, 26.7) - 0.065 * lobe(lambda, 501.1, 20.4, 26.2);
    let y = 0.821 * lobe(lambda, 568.8, 46.9, 40.5) + 0.286 * lobe(lambda, 530.9, 16.3, 31.1);
    let z = 1.217 * lobe(lambda, 437.0, 11.8, 36.0) + 0.681 * lobe(lambda, 459.0, 26.0, 13.8);
    let rgb = [
        3.2406 * x - 1.5372 * y - 0.4986 * z,
        -0.9689 * x + 1.8758 * y + 0.0415 * z,
        0.0557 * x - 0.2040 * y + 1.0570 * z,
    ]
    .map(|c: f32| c.max(0.));
    let peak = rgb.iter().fold(1e-6f32, |a, &c| a.max(c));
    rgb.map(|c| {
        let c = c / peak;
        let s = if c <= 0.0031308 { 12.92 * c } else { 1.055 * c.powf(1. / 2.4) - 0.055 };
        (s * 255.).round() as u8
    })
}

/// Panel `i` (288×288) of the author's contact sheet (1280×1384, 4×4 tiles of 320×346):
/// https://pbs.twimg.com/media/HZWqJbrXkAAsgS2.jpg from
/// https://x.com/WhatMathMeans/status/2131797854528188898
pub fn reference_crop(sheet: &image::RgbImage, i: usize) -> image::RgbImage {
    image::imageops::crop_imm(sheet, 320 * (i as u32 % 4) + 16, 346 * (i as u32 / 4) + 16, 288, 288).to_image()
}
