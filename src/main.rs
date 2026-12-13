use gpui::{prelude::*, *};
use std::{cell::{Cell, RefCell}, collections::HashMap, rc::Rc, sync::Arc, time::{Duration, Instant}};
use uni::{
    elements::{self, factorization},
    field::Number,
    gpu::Renderer,
    pacing::{Pace, Pacer},
    scene::{Base, Frame, Labels, Mode, Render as Draw, View, label, number_blocks, reference_crop, wavelength_srgb},
    symmetry::Domain,
};

// Swiss palette: one ground, white type at fixed opacities, hairlines. Color comes only from renders.
const GROUND: u32 = 0x16161d;
const GROUND_RGB: [f32; 3] = [0x16 as f32 / 255., 0x16 as f32 / 255., 0x1d as f32 / 255.];
const WHITE: u32 = 0xf5f5f7;
const SECONDARY: u32 = 0xffffff99;
const TERTIARY: u32 = 0xffffff66;
const QUIET: u32 = 0xffffff40;
const RULE: u32 = 0xffffff1f;
const VEIL: u32 = 0x16161da8;
const TRANSPORT: f32 = 50.;
const FONT: &str = "Inter";

const MAX_N: u32 = 250;
// Ray samples per pixel (uniform in S³ arc length). A still view accumulates SAMPLES frames,
// so its effective count is SAMPLES × the still steps.
const STEPS_MOVING: u32 = 64;
const STEPS_STILL: u32 = 64;
const TABLE_STEPS_MOVING: u32 = 32;
const TABLE_STEPS_STILL: u32 = 40;
const SAMPLES: u32 = 8;
const TABLE_HALF_HEIGHT: f32 = 2.1;
const TOUR_DWELL: f32 = 4.5;
/// Frame-rate setting: what moving frames hold (still frames always refine at full resolution).
const PACES: [(&str, Pace); 3] = [("Display", Pace::Display), ("60", Pace::Sixty), ("Full res", Pace::Sharp)];
const SIDEBAR: f32 = 320.;
/// Press-to-release travel (px) beyond which a press is a drag, not a click.
const CLICK_SLOP: f32 = 4.;

#[derive(Clone, Copy, PartialEq)]
enum Page {
    Table,
    Detail,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Slider {
    Exposure,
    Opacity,
    Speed,
}

#[derive(Clone, Copy, PartialEq)]
enum Anim {
    Spin,
    Flow,
    Tour,
    Sweep,
}

#[derive(Clone, Copy, PartialEq)]
enum Action {
    Open(u32),
    Back,
    Step(i32),
    Render(Draw),
    Base(Base),
    Labels(Labels),
    Planck(bool),
    Pace(Pace),
    Toggle(Anim),
    Play,
    Reference,
    HideUi,
    Reset,
    Preset(usize),
}

#[derive(Clone, Copy)]
struct Goal {
    camera: [f32; 2],
    sphere: [f32; 2],
    half_height: f32,
    target: [f32; 3],
}

impl Goal {
    fn of(view: &View) -> Self {
        Self { camera: view.camera, sphere: view.sphere, half_height: view.half_height, target: view.target }
    }
}

/// Periodic-table geometry inside the table area, in logical pixels.
#[derive(Clone, Copy)]
struct Grid {
    left: f32,
    top: f32,
    pitch: f32,
    cell: f32,
}

impl Grid {
    const GUTTER_LEFT: f32 = 20.;
    const GUTTER_TOP: f32 = 18.;

    fn fit(area: Size<Pixels>) -> Self {
        let (w, h) = (f32::from(area.width), f32::from(area.height));
        let pitch = ((w - Self::GUTTER_LEFT) / 18.).min((h - Self::GUTTER_TOP) / elements::ROWS).max(8.);
        Self { left: Self::GUTTER_LEFT, top: Self::GUTTER_TOP, pitch, cell: pitch - (pitch * 0.045).max(2.) }
    }

    fn at(&self, col: f32, row: f32) -> (f32, f32) {
        (self.left + col * self.pitch, self.top + row * self.pitch)
    }

    fn cell(&self, z: u32) -> (f32, f32) {
        let (c, r) = elements::position(z);
        self.at(c, r)
    }
}

/// The frame GPUI paints: the IOSurface the GPU rendered into (macOS, zero-copy), or pixels
/// read back to the CPU elsewhere.
#[derive(Clone)]
enum Presented {
    #[cfg(target_os = "macos")]
    Surface(core_video::pixel_buffer::CVPixelBuffer),
    #[cfg(not(target_os = "macos"))]
    Image(Arc<RenderImage>),
}

impl Presented {
    fn paint(self, bounds: Bounds<Pixels>, window: &mut Window) {
        match self {
            #[cfg(target_os = "macos")]
            Presented::Surface(buffer) => window.paint_surface(bounds, buffer),
            #[cfg(not(target_os = "macos"))]
            Presented::Image(image) => window.paint_image(bounds, Corners::default(), image, 0, false).unwrap(),
        }
    }
}

struct Explorer {
    renderer: Renderer,
    domain: Domain,
    numbers: Vec<Number>,
    page: Page,
    opened: u32,
    z: u32,
    next: u32,
    morph: f32,
    view: View,
    goal: Goal,
    playing: bool,
    spin: bool,
    flow: bool,
    tour: bool,
    sweep: bool,
    speed: f32,
    flow_clock: f32,
    tour_clock: f32,
    hovered: Option<u32>,
    preset: Option<usize>,
    reference: usize,
    references: Vec<Arc<RenderImage>>,
    spectrum: Arc<RenderImage>,
    show_reference: bool,
    show_ui: bool,
    frame: Option<Presented>,
    frame_size: (u32, u32),
    /// The accumulation run for the current still view is complete.
    frame_final: bool,
    /// Index of the last frame in the current accumulation run.
    sample: u32,
    last_moving: bool,
    /// When the last frame was submitted to the GPU.
    last_frame: Instant,
    /// Evaluate the formulas per sample instead of the baked tables (reference).
    analytic: bool,
    dirty: bool,
    canvas: Rc<Cell<Size<Pixels>>>,
    rendered: Option<(Page, Size<Pixels>)>,
    pace: Pace,
    pacer: Pacer,
    /// GPU time of the frame submitted last (ms).
    gpu_ms: Option<f32>,
    fps: f32,
    last_tick: Instant,
    drag: Option<Point<Pixels>>,
    drag_travel: f32,
    slider_drag: Option<Slider>,
    slider_bounds: Rc<RefCell<HashMap<Slider, Bounds<Pixels>>>>,
    focus: FocusHandle,
}

fn bgra_image(rgb: &image::RgbImage) -> Arc<RenderImage> {
    let bgra = image::RgbaImage::from_fn(rgb.width(), rgb.height(), |x, y| {
        let [r, g, b] = rgb.get_pixel(x, y).0;
        image::Rgba([b, g, r, 255])
    });
    Arc::new(RenderImage::new(vec![image::Frame::new(bgra)]))
}

impl Explorer {
    fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let numbers: Vec<Number> = std::thread::scope(|s| {
            let workers: Vec<_> = (0..8u32)
                .map(|w| s.spawn(move || (1..=MAX_N).filter(|n| n % 8 == w).map(Number::new).collect::<Vec<_>>()))
                .collect();
            let mut all: Vec<Number> = workers.into_iter().flat_map(|h| h.join().unwrap()).collect();
            all.sort_by_key(|number| number.n);
            all
        });
        let sheet = image::load_from_memory(include_bytes!("../assets/hydrogen-views.jpg")).unwrap().into_rgb8();
        let references = (0..16).map(|i| bgra_image(&reference_crop(&sheet, i))).collect();
        // 700 → 380 nm, left to right.
        let spectrum = bgra_image(&image::RgbImage::from_fn(320, 8, |x, _| image::Rgb(wavelength_srgb(700. - 320. * x as f32 / 319.))));
        let mut view = View::default();
        view.preset(1);
        let domain = Domain::new();
        let focus = cx.focus_handle();
        window.focus(&focus);
        #[cfg(not(target_os = "macos"))]
        cx.on_release(|this, cx| {
            if let Some(Presented::Image(image)) = this.frame.take() {
                cx.drop_image(image, None);
            }
        })
        .detach();
        Self {
            renderer: Renderer::new(&number_blocks(&numbers), &domain),
            domain,
            numbers,
            page: Page::Table,
            opened: 0,
            z: 1,
            next: 2,
            morph: 0.,
            goal: Goal::of(&view),
            view,
            playing: true,
            spin: true,
            flow: false,
            tour: false,
            sweep: false,
            speed: 1.,
            flow_clock: 0.,
            tour_clock: 0.,
            hovered: None,
            preset: None,
            reference: 0,
            references,
            spectrum,
            show_reference: true,
            show_ui: true,
            frame: None,
            frame_size: (0, 0),
            frame_final: false,
            sample: 0,
            last_moving: false,
            last_frame: Instant::now(),
            analytic: false,
            dirty: true,
            canvas: Rc::new(Cell::new(size(px(1.), px(1.)))),
            rendered: None,
            pace: Pace::Sixty,
            pacer: Pacer::default(),
            gpu_ms: None,
            fps: 0.,
            last_tick: Instant::now(),
            drag: None,
            drag_travel: 0.,
            slider_drag: None,
            slider_bounds: Default::default(),
            focus,
        }
    }

    fn number(&self, n: u32) -> &Number {
        &self.numbers[n as usize - 1]
    }

    fn select(&mut self, z: u32) {
        self.z = z;
        self.next = z % MAX_N + 1;
        self.morph = 0.;
    }

    fn go_to_preset(&mut self, i: usize) {
        (self.goal.camera, self.goal.sphere) = self.view.preset_pose(i);
        self.preset = Some(i);
        self.reference = i;
    }

    fn act(&mut self, action: Action, cx: &mut Context<Self>) {
        match action {
            Action::Open(z) => {
                self.select(z);
                self.page = Page::Detail;
                self.opened += 1;
                self.goal.half_height = View::default().half_height;
                self.goal.target = [0.; 3];
            }
            Action::Back => {
                self.page = Page::Table;
                self.tour = false;
                self.sweep = false;
                self.opened += 1;
            }
            Action::Step(d) => self.select((self.z as i32 - 1 + d).rem_euclid(MAX_N as i32) as u32 + 1),
            Action::Render(render) => self.view.render = render,
            Action::Base(base) => self.view.base = base,
            Action::Labels(labels) => {
                self.view.labels = labels;
                self.go_to_preset(self.reference);
            }
            Action::Planck(on) => self.view.planck = on,
            Action::Pace(pace) => self.pace = pace,
            Action::Toggle(anim) => {
                let flag = match anim {
                    Anim::Spin => &mut self.spin,
                    Anim::Flow => &mut self.flow,
                    Anim::Tour => &mut self.tour,
                    Anim::Sweep => &mut self.sweep,
                };
                *flag = !*flag;
                if *flag {
                    self.playing = true;
                }
                if anim == Anim::Tour && self.tour {
                    self.tour_clock = TOUR_DWELL;
                }
            }
            Action::Play => self.playing = !self.playing,
            Action::Reference => self.show_reference = !self.show_reference,
            Action::HideUi => self.show_ui = !self.show_ui,
            Action::Reset => {
                let defaults = View::default();
                self.goal = Goal { half_height: defaults.half_height, target: defaults.target, ..self.goal };
                self.view.exposure = defaults.exposure;
                self.view.opacity = defaults.opacity;
                self.go_to_preset(1);
                self.preset = None;
            }
            Action::Preset(i) => {
                self.tour = false;
                self.go_to_preset(i);
            }
        }
        self.dirty = true;
        cx.notify();
    }

    fn slider_value(&self, slider: Slider) -> (f32, String) {
        let unlerp = |v: f32, lo: f32, hi: f32| (v.ln() - lo.ln()) / (hi.ln() - lo.ln());
        match slider {
            Slider::Exposure => (unlerp(self.view.exposure, 0.05, 4.), format!("{:.2}", self.view.exposure)),
            Slider::Opacity => (self.view.opacity, format!("{:.2}", self.view.opacity)),
            Slider::Speed => (unlerp(self.speed, 0.1, 4.), format!("{:.1}×", self.speed)),
        }
    }

    fn slide(&mut self, position: Point<Pixels>, cx: &mut Context<Self>) {
        let Some(slider) = self.slider_drag else { return };
        let Some(bounds) = self.slider_bounds.borrow().get(&slider).copied() else { return };
        let t = (f32::from(position.x - bounds.origin.x) / f32::from(bounds.size.width)).clamp(0., 1.);
        let lerp = |lo: f32, hi: f32| (lo.ln() + t * (hi.ln() - lo.ln())).exp();
        match slider {
            Slider::Exposure => self.view.exposure = lerp(0.05, 4.),
            Slider::Opacity => self.view.opacity = t,
            Slider::Speed => self.speed = lerp(0.1, 4.),
        }
        self.dirty = true;
        cx.notify();
    }

    fn mouse_moved(&mut self, e: &MouseMoveEvent, cx: &mut Context<Self>) {
        // A release can go unseen (outside the window, or consumed by an element): the button
        // state of the move itself decides whether a drag is still on.
        if e.pressed_button != Some(MouseButton::Left) {
            self.mouse_released(cx);
            return;
        }
        if self.slider_drag.is_some() {
            self.slide(e.position, cx);
            return;
        }
        let Some(last) = self.drag.replace(e.position) else { return };
        let (dx, dy) = (f32::from(e.position.x - last.x), f32::from(e.position.y - last.y));
        self.drag_travel += dx.abs() + dy.abs();
        if self.drag_travel < CLICK_SLOP {
            return;
        }
        if e.modifiers.shift && self.page == Page::Detail {
            let unit = 2. * self.view.half_height / f32::from(self.canvas.get().height);
            if self.view.render == Draw::Portrait {
                let scale = self.view.half_height / 2.2 * 1.1 * 2. / f32::from(self.canvas.get().height);
                self.view.target[0] -= dx * scale;
                self.view.target[1] += dy * scale;
            } else {
                let [right, up, _] = self.view.basis();
                for k in 0..3 {
                    self.view.target[k] -= (right[k] * dx - up[k] * dy) * unit;
                }
            }
            self.goal.target = self.view.target;
        } else if e.modifiers.alt {
            self.view.sphere[0] += dy * 0.4;
            self.view.sphere[1] += dx * 0.4;
            self.goal.sphere = self.view.sphere;
            self.preset = None;
        } else {
            self.view.camera[0] = (self.view.camera[0] + dy * 0.4).clamp(-89.9, 89.9);
            self.view.camera[1] -= dx * 0.4;
            self.goal.camera = self.view.camera;
            self.preset = None;
        }
        cx.notify();
    }

    fn mouse_released(&mut self, cx: &mut Context<Self>) {
        if self.drag.take().is_some() || self.slider_drag.take().is_some() {
            cx.notify();
        }
    }

    fn press(&mut self, position: Point<Pixels>, window: &mut Window) {
        self.drag = Some(position);
        self.drag_travel = 0.;
        window.focus(&self.focus);
    }

    /// Advances animations and easing by `dt` seconds; true while anything moves.
    fn tick(&mut self, dt: f32) -> bool {
        let mut moving = self.slider_drag.is_some() || (self.drag.is_some() && self.drag_travel >= CLICK_SLOP);
        let detail = self.page == Page::Detail;
        if self.playing {
            let s = self.speed;
            if self.spin {
                let d = 18. * s * dt;
                self.view.camera[1] += d;
                self.goal.camera[1] += d;
                moving = true;
            }
            if self.flow {
                // Left isoclinic motion of S³: carries Hopf fibers to fibers.
                let c0 = self.flow_clock;
                self.flow_clock += s * dt;
                let dj = 30. * ((self.flow_clock * 0.37).sin() - (c0 * 0.37).sin());
                let di = 14. * s * dt;
                for pose in [&mut self.view.sphere, &mut self.goal.sphere] {
                    pose[0] += dj;
                    pose[1] += di;
                }
                self.preset = None;
                moving = true;
            }
            if self.tour && detail {
                self.tour_clock += s * dt;
                if self.tour_clock >= TOUR_DWELL {
                    self.tour_clock = 0.;
                    self.go_to_preset((self.reference + 1) % 16);
                }
                moving = true;
            }
            if self.sweep && detail {
                self.morph += 0.22 * s * dt;
                if self.morph >= 1. {
                    self.select(self.next);
                }
                moving = true;
            }
        }
        // Exponential approach to the goal; yaw and S³ angles take the short way round.
        let k = 1. - (-7. * dt).exp();
        let wrap = |d: f32| (d + 180.).rem_euclid(360.) - 180.;
        let mut settle = |current: &mut f32, goal: f32, wrapped: bool, eps: f32| {
            let d = if wrapped { wrap(goal - *current) } else { goal - *current };
            if d.abs() < eps {
                *current += d;
            } else {
                *current += d * k;
                moving = true;
            }
        };
        settle(&mut self.view.camera[0], self.goal.camera[0], false, 0.01);
        settle(&mut self.view.camera[1], self.goal.camera[1], true, 0.01);
        settle(&mut self.view.sphere[0], self.goal.sphere[0], true, 0.01);
        settle(&mut self.view.sphere[1], self.goal.sphere[1], true, 0.01);
        for i in 0..3 {
            settle(&mut self.view.target[i], self.goal.target[i], false, 1e-4);
        }
        let mut zoom = self.view.half_height.ln();
        settle(&mut zoom, self.goal.half_height.ln(), false, 1e-4);
        self.view.half_height = zoom.exp();
        moving
    }

    fn redraw(&mut self, moving: bool, window: &mut Window, cx: &mut Context<Self>) {
        let logical = self.canvas.get();
        let current = Some((self.page, logical));
        let unchanged = !moving && !self.dirty && self.rendered == current;
        if unchanged && self.frame_final {
            // The last submitted frame shows once the GPU finishes it.
            #[cfg(target_os = "macos")]
            if self.renderer.surface_pending() {
                window.request_animation_frame();
            } else if let Some(buffer) = self.renderer.latest_surface() {
                self.frame = Some(Presented::Surface(buffer));
            }
            return;
        }
        // One frame in flight at most: submitting faster than the GPU renders only queues
        // frames until a refresh stalls on the backlog. Skip this refresh instead.
        #[cfg(target_os = "macos")]
        {
            let latest = self.renderer.latest_surface();
            if self.renderer.surface_pending() {
                if let Some(buffer) = latest {
                    self.frame = Some(Presented::Surface(buffer));
                }
                window.request_animation_frame();
                return;
            }
        }
        let now = Instant::now();
        let mut quality = 1.;
        if moving {
            if self.last_moving {
                let dt = now.duration_since(self.last_frame).as_secs_f32();
                if dt > 0. {
                    self.fps += (1. / dt - self.fps) * 0.1;
                }
            }
            // The previous frame's GPU time counts only if it was a moving frame too.
            quality = self.pacer.quality(self.pace, self.gpu_ms.filter(|_| self.last_moving));
        }
        self.last_frame = now;
        let scale = window.scale_factor() * quality;
        let width = ((f32::from(logical.width) * scale) as u32).max(1);
        let height = ((f32::from(logical.height) * scale) as u32).max(1);
        // Continue the running mean only over identical, still frames.
        self.sample = if unchanged && !self.last_moving && (width, height) == self.frame_size { self.sample + 1 } else { 0 };
        let (mode, steps, cells) = match self.page {
            Page::Detail => (
                Mode::Single {
                    a: self.z,
                    b: self.next,
                    morph: if self.sweep { self.morph } else { 0. },
                    offset: if self.show_ui { [SIDEBAR * 0.5 * scale, -TRANSPORT * 0.5 * scale] } else { [0., -TRANSPORT * 0.5 * scale] },
                },
                if moving { STEPS_MOVING } else { STEPS_STILL },
                Vec::new(),
            ),
            Page::Table => {
                let grid = Grid::fit(logical);
                let cells: Vec<[f32; 4]> = (1..=elements::COUNT)
                    .map(|z| {
                        let (x, y) = grid.cell(z);
                        [(x * scale).round(), (y * scale).round(), (grid.cell * scale).round(), z as f32]
                    })
                    .collect();
                let mode = Mode::Table { cells: cells.len() as u32, half_height: TABLE_HALF_HEIGHT };
                (mode, if moving { TABLE_STEPS_MOVING } else { TABLE_STEPS_STILL }, cells)
            }
        };
        let frame = Frame { width, height, steps, sample: self.sample, analytic: self.analytic, background: GROUND_RGB };
        let uniforms = self.view.uniforms(mode, &self.domain, frame);
        let detail = matches!(mode, Mode::Single { .. }).then_some((self.z, self.next));
        #[cfg(target_os = "macos")]
        {
            let _ = cx;
            // Nothing is in flight here, so this is the frame submitted last.
            self.gpu_ms = self.renderer.surface_ms();
            self.frame = Some(Presented::Surface(self.renderer.render_surface(width, height, &uniforms, &cells, detail)));
        }
        #[cfg(not(target_os = "macos"))]
        {
            let bgra = self.renderer.render(width, height, &uniforms, &cells, detail);
            self.gpu_ms = Some(now.elapsed().as_secs_f32() * 1e3);
            let image = image::RgbaImage::from_raw(width, height, bgra).unwrap();
            if let Some(Presented::Image(old)) = self.frame.replace(Presented::Image(Arc::new(RenderImage::new(vec![image::Frame::new(image)])))) {
                cx.drop_image(old, Some(window));
            }
        }
        self.frame_size = (width, height);
        self.frame_final = !moving && self.sample + 1 >= SAMPLES;
        self.last_moving = moving;
        self.dirty = false;
        self.rendered = current;
        #[cfg(target_os = "macos")]
        let pending = self.renderer.surface_pending();
        #[cfg(not(target_os = "macos"))]
        let pending = false;
        if !self.frame_final || pending {
            window.request_animation_frame();
        }
    }

    /// Frame status: size, then fps while moving or the accumulation progress while refining.
    fn frame_status(&self) -> String {
        let (w, h) = self.frame_size;
        let mode = if self.analytic { "ANALYTIC" } else { "LUT" };
        if self.last_moving {
            format!("{w}×{h} · {:.0} FPS · {mode}", self.fps)
        } else {
            format!("{w}×{h} · {}/{SAMPLES} · {mode}", self.sample + 1)
        }
    }

    fn key(&mut self, e: &KeyDownEvent, cx: &mut Context<Self>) {
        let detail = self.page == Page::Detail;
        let action = match e.keystroke.key.as_str() {
            "escape" if detail => Action::Back,
            "left" if detail => Action::Step(-1),
            "right" if detail => Action::Step(1),
            "space" => Action::Play,
            "p" => Action::Render(if self.view.render == Draw::Volume { Draw::Portrait } else { Draw::Volume }),
            "l" => {
                self.analytic = !self.analytic;
                self.dirty = true;
                cx.notify();
                return;
            }
            "r" => Action::Reset,
            "h" if detail => Action::HideUi,
            "c" if detail => Action::Reference,
            "s" => Action::Toggle(Anim::Spin),
            "f" => Action::Toggle(Anim::Flow),
            "t" if detail => Action::Toggle(Anim::Tour),
            "n" if detail => Action::Toggle(Anim::Sweep),
            _ => return,
        };
        self.act(action, cx);
    }

    // Typography and controls.

    fn caps(text: impl Into<SharedString>) -> Div {
        div().text_size(px(9.5)).font_weight(FontWeight::MEDIUM).text_color(rgba(TERTIARY)).child(text.into())
    }

    fn choice<T: Copy + PartialEq + 'static>(&self, id: &'static str, options: &[(&'static str, T)], current: T, wrap: fn(T) -> Action, cx: &Context<Self>) -> Div {
        div().flex().gap(px(14.)).children(options.iter().map(|&(name, value)| {
            let active = value == current;
            div()
                .id(SharedString::from(format!("{id}-{name}")))
                .pb(px(2.))
                .border_b_1()
                .border_color(if active { rgb(WHITE).into() } else { rgba(0x00000000) })
                .text_size(px(12.))
                .cursor_pointer()
                .text_color(if active { rgb(WHITE).into() } else { rgba(QUIET) })
                .when(!active, |s| s.hover(|s| s.text_color(rgba(SECONDARY))))
                .child(name)
                .on_click(cx.listener(move |this, _, _, cx| this.act(wrap(value), cx)))
        }))
    }

    fn toggle(&self, id: &'static str, name: &'static str, on: bool, action: Action, cx: &Context<Self>) -> Stateful<Div> {
        div()
            .id(id)
            .pb(px(2.))
            .border_b_1()
            .border_color(if on { rgb(WHITE).into() } else { rgba(0x00000000) })
            .text_size(px(12.))
            .cursor_pointer()
            .text_color(if on { rgb(WHITE).into() } else { rgba(QUIET) })
            .when(!on, |s| s.hover(|s| s.text_color(rgba(SECONDARY))))
            .child(name)
            .on_click(cx.listener(move |this, _, _, cx| this.act(action, cx)))
    }

    fn slider(&self, slider: Slider, id: &'static str, cx: &Context<Self>) -> Stateful<Div> {
        let (t, _) = self.slider_value(slider);
        let bounds = self.slider_bounds.clone();
        div()
            .id(id)
            .relative()
            .h(px(14.))
            .flex_1()
            .cursor_pointer()
            .on_mouse_down(MouseButton::Left, cx.listener(move |this, e: &MouseDownEvent, _, cx| {
                this.slider_drag = Some(slider);
                this.slide(e.position, cx);
            }))
            .child(div().absolute().top(px(7.)).left_0().right_0().h(px(1.)).bg(rgba(RULE)))
            .child(div().absolute().top(px(7.)).left_0().w(relative(t)).h(px(1.)).bg(rgb(WHITE)))
            .child(div().absolute().top(px(1.)).left(relative(t)).ml(px(-1.)).w(px(2.)).h(px(12.)).bg(rgb(WHITE)))
            .child(canvas(move |b, _, _| bounds.borrow_mut().insert(slider, b), |_, _, _, _| ()).absolute().size_full())
    }

    /// Key/value row with a hairline beneath.
    fn row(key: &'static str, value: impl IntoElement) -> Div {
        div().flex().justify_between().items_center().py(px(8.)).border_b_1().border_color(rgba(RULE))
            .child(div().text_size(px(12.)).text_color(rgba(SECONDARY)).child(key))
            .child(value)
    }

    fn value(text: impl Into<SharedString>) -> Div {
        div().text_size(px(12.)).text_color(rgb(WHITE)).child(text.into())
    }

    fn rule() -> Div {
        div().h(px(1.)).w_full().bg(rgba(RULE))
    }

    fn vrule() -> Div {
        div().w(px(1.)).h(px(28.)).bg(rgba(RULE))
    }

    fn group(label: &'static str, control: impl IntoElement) -> Div {
        div().flex().flex_col().gap(px(6.)).child(Self::caps(label)).child(control)
    }

    // Table page.

    fn header(&self, cx: &Context<Self>) -> impl IntoElement {
        let (_, exposure) = self.slider_value(Slider::Exposure);
        div().flex().flex_col().gap(px(14.))
            .child(
                div().flex().justify_between().items_end()
                    .child(
                        div().flex().flex_col().gap(px(4.))
                            .child(div().text_size(px(26.)).font_weight(FontWeight::SEMIBOLD).text_color(rgb(WHITE)).child("Light Geometry"))
                            .child(div().text_size(px(12.)).text_color(rgba(SECONDARY)).child("Periodic table of Hopf volumes on S³  —  number fields n = 1–118, n = Z")),
                    )
                    .child(
                        div().flex().items_end().gap(px(22.))
                            .child(Self::group("RENDER", self.choice("render", &[("Volume", Draw::Volume), ("Portrait", Draw::Portrait)], self.view.render, Action::Render, cx)))
                            .child(Self::vrule())
                            .child(Self::group("GEOMETRY", self.choice("base", &[("Cover", Base::Cover), ("S³/I*", Base::Quotient)], self.view.base, Action::Base, cx)))
                            .child(Self::vrule())
                            .child(Self::group("COLOR", self.choice("color", &[("Hue", false), ("Planck", true)], self.view.planck, Action::Planck, cx)))
                            .child(Self::vrule())
                            .child(Self::group("FRAME RATE", self.choice("pace", &PACES, self.pace, Action::Pace, cx)))
                            .child(Self::vrule())
                            .child(Self::group("MOTION", div().flex().gap(px(14.))
                                .child(self.toggle("play", if self.playing { "Pause" } else { "Play" }, false, Action::Play, cx))
                                .child(self.toggle("spin", "Spin", self.spin, Action::Toggle(Anim::Spin), cx))
                                .child(self.toggle("flow", "S³ flow", self.flow, Action::Toggle(Anim::Flow), cx))))
                            .child(Self::vrule())
                            .child(Self::group("EXPOSURE", div().w(px(130.)).flex().items_center().gap(px(10.))
                                .child(self.slider(Slider::Exposure, "exposure", cx))
                                .child(div().w(px(30.)).text_size(px(11.)).text_color(rgba(SECONDARY)).child(exposure)))),
                    ),
            )
            .child(Self::rule())
    }

    fn readout(&self, z: u32) -> impl IntoElement {
        let number = self.number(z);
        div().flex().flex_col()
            .child(div().text_size(px(13.)).text_color(rgba(SECONDARY)).child(z.to_string()))
            .child(div().text_size(px(46.)).font_weight(FontWeight::BOLD).text_color(rgb(WHITE)).child(elements::symbol(z)))
            .child(div().text_size(px(15.)).text_color(rgb(WHITE)).child(elements::name(z)))
            .child(div().mt(px(6.)).flex().gap(px(22.)).text_size(px(11.))
                .children([
                    ("FACTORS", factorization(&number.factors)),
                    ("FIBERS", number.states.to_string()),
                    ("μ₀", number.mu.to_string()),
                    ("‖F‖∞", format!("{:.3}", number.norm)),
                ].map(|(k, v)| div().flex().flex_col().gap(px(3.)).child(Self::caps(k)).child(div().text_color(rgb(WHITE)).child(v)))))
    }

    fn legend(&self) -> impl IntoElement {
        div().flex().flex_col().gap(px(7.))
            .child(Self::caps("THERMAL CALIBRATION"))
            .child(div().text_size(px(11.)).text_color(rgba(SECONDARY)).child("T = T_CMB + q (T₃₈₀ − T_CMB)     λ = hc / (τ_γ k T)"))
            .child(div().mt(px(4.)).w(px(260.)).flex().flex_col().gap(px(4.))
                .child(img(self.spectrum.clone()).w(px(260.)).h(px(8.)))
                .child(div().flex().justify_between().text_size(px(9.5)).text_color(rgba(TERTIARY))
                    .child("700 nm").child("540 nm").child("380 nm")))
            .child(div().mt(px(4.)).flex().flex_col().gap(px(2.)).text_size(px(10.5)).text_color(rgba(TERTIARY))
                .child("Ground: λ outside 380–700 nm (q < 0.543)")
                .child(if self.view.render == Draw::Portrait { "Gray: Hamiltonian levels L = log(1 + H), ΔL = 1/6" } else { "Orthographic, common camera, scale and exposure" }))
    }

    fn table(&self, frame: Presented, cx: &Context<Self>) -> impl IntoElement {
        let area = self.canvas.get();
        let grid = Grid::fit(area);
        let canvas_size = self.canvas.clone();
        let rendered = self.rendered;
        let entity = cx.entity();
        let pitch = grid.pitch;
        let place = |el: Div, col: f32, row: f32| {
            let (x, y) = grid.at(col, row);
            el.absolute().left(px(x)).top(px(y))
        };
        div()
            .id("table")
            .flex_1()
            .relative()
            .cursor(if self.drag.is_some() && self.drag_travel >= CLICK_SLOP { CursorStyle::ClosedHand } else { CursorStyle::Arrow })
            .on_mouse_down(MouseButton::Left, cx.listener(|this, e: &MouseDownEvent, window, _| this.press(e.position, window)))
            .child(self.viewport_canvas(frame, canvas_size, rendered, Page::Table, entity))
            // Group and period indices.
            .children((0..18).map(|g| {
                let (x, _) = grid.at(g as f32, 0.);
                div().absolute().left(px(x)).top_0().text_size(px(9.)).text_color(rgba(QUIET)).child((g + 1).to_string())
            }))
            .children((0..7).map(|p| {
                let (_, y) = grid.at(0., p as f32);
                div().absolute().left_0().top(px(y + 2.)).text_size(px(9.)).text_color(rgba(QUIET)).child((p + 1).to_string())
            }))
            .child(place(div().text_size(px(10.)).text_color(rgba(TERTIARY)).p(px(5.)).child("57–71"), 2., 5.))
            .child(place(div().text_size(px(10.)).text_color(rgba(TERTIARY)).p(px(5.)).child("89–103"), 2., 6.))
            .child(place(div().w(px(pitch * 5.)).child(self.legend()), 2.3, 0.1))
            .child(place(div().w(px(pitch * 4.5)).child(self.readout(self.hovered.unwrap_or(self.z))), 7.6, 0.1))
            .children((1..=elements::COUNT).map(|z| {
                let (x, y) = grid.cell(z);
                let hot = self.hovered == Some(z);
                let number = self.number(z);
                div()
                    .id(("cell", z))
                    .absolute()
                    .left(px(x))
                    .top(px(y))
                    .size(px(grid.cell))
                    .border_1()
                    .border_color(if hot { rgba(0xffffffd0) } else { rgba(0xffffff12) })
                    .cursor_pointer()
                    .on_hover(cx.listener(move |this, hovered: &bool, _, cx| {
                        if *hovered {
                            this.hovered = Some(z);
                        } else if this.hovered == Some(z) {
                            this.hovered = None;
                        }
                        cx.notify();
                    }))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if this.drag_travel < CLICK_SLOP {
                            this.act(Action::Open(z), cx);
                        }
                    }))
                    .child(div().absolute().top(px(3.)).left(px(4.)).flex().flex_col()
                        .child(div().text_size(px(8.5)).text_color(rgba(SECONDARY)).child(z.to_string()))
                        .child(div().text_size(px(11.5)).font_weight(FontWeight::SEMIBOLD).text_color(rgb(WHITE)).child(elements::symbol(z))))
                    .child(div().absolute().top(px(3.)).right(px(4.)).text_size(px(8.)).text_color(rgba(TERTIARY)).child(factorization(&number.factors)))
            }))
    }

    fn footer(&self) -> impl IntoElement {
        div().flex().flex_col().gap(px(8.))
            .child(Self::rule())
            .child(div().flex().justify_between().text_size(px(10.)).text_color(rgba(TERTIARY))
                .child(div().flex().flex_col().gap(px(2.))
                    .child("Fields F_n(u, v) on the η-square, lifted along Hopf fibers λe^{kt} and stereographically projected from S³.")
                    .child("Model visualization of doi:10.5281/zenodo.24616012, not atomic spectra.  Drag to orbit · ⌥-drag rotates S³ · click a cell to open · l toggles baked tables / analytic."))
                .child(div().flex().flex_col().items_end().gap(px(2.))
                    .child(format!("camera {:+.0}° {:.0}°   S³ {:.0}° {:.0}°", self.view.camera[0], self.view.camera[1].rem_euclid(360.), self.view.sphere[0].rem_euclid(360.), self.view.sphere[1].rem_euclid(360.)))
                    .child(self.frame_status())))
    }

    // Detail page.

    fn sidebar(&self, cx: &Context<Self>) -> impl IntoElement {
        let z = self.z;
        let number = self.number(z);
        let element = (z <= elements::COUNT).then(|| (elements::symbol(z), elements::name(z)));
        let (_, exposure) = self.slider_value(Slider::Exposure);
        let (_, opacity) = self.slider_value(Slider::Opacity);
        let neighbor = |d: i32| {
            let n = (z as i32 - 1 + d).rem_euclid(MAX_N as i32) as u32 + 1;
            let label = if n <= elements::COUNT { format!("{n} {}", elements::symbol(n)) } else { n.to_string() };
            if d < 0 { format!("‹  {label}") } else { format!("{label}  ›") }
        };
        let morph_note = (self.sweep && self.morph > 0.).then(|| format!("→ {}  {:.0}%", self.next, self.morph * 100.));
        div()
            .id("sidebar")
            .occlude()
            .absolute()
            .top_0()
            .left_0()
            .bottom_0()
            .w(px(SIDEBAR))
            .bg(rgba(VEIL))
            .border_r_1()
            .border_color(rgba(RULE))
            .px(px(26.))
            .py(px(22.))
            .flex()
            .flex_col()
            .overflow_y_scroll()
            .child(div().flex().justify_between().text_size(px(12.))
                .child(div().id("back").cursor_pointer().text_color(rgba(SECONDARY)).hover(|s| s.text_color(rgb(WHITE))).child("←  Periodic table")
                    .on_click(cx.listener(|this, _, _, cx| this.act(Action::Back, cx))))
                .child(div().text_color(rgba(QUIET)).child("esc")))
            .child(div().mt(px(30.)).text_size(px(14.)).text_color(rgba(SECONDARY)).child(format!("{z}")))
            .child(div().text_size(px(76.)).font_weight(FontWeight::BOLD).text_color(rgb(WHITE)).child(element.map_or("n".into(), |e| e.0.to_string())))
            .child(div().text_size(px(19.)).text_color(rgb(WHITE)).child(element.map_or(SharedString::from("Number state"), |e| e.1.into())))
            .child(div().mt(px(4.)).h(px(16.)).text_size(px(11.)).text_color(rgba(TERTIARY)).children(morph_note))
            .child(div().mt(px(14.)).child(Self::rule()))
            .child(Self::row("Factorization", Self::value(factorization(&number.factors))))
            .child(Self::row("Ω(n) · ω(n)", Self::value(format!("{} · {}", number.big_omega, number.factors.len()))))
            .child(Self::row("Fiber states m_n", Self::value(number.states.to_string())))
            .child(Self::row("Phase μ₀", Self::value(number.mu.to_string())))
            .child(Self::row("‖F_n‖∞", Self::value(format!("{:.4}", number.norm))))
            .child(div().mt(px(26.)).flex().flex_col().gap(px(14.))
                .child(Self::group("RENDER", self.choice("render", &[("Volume", Draw::Volume), ("Portrait", Draw::Portrait)], self.view.render, Action::Render, cx)))
                .child(Self::group("GEOMETRY", self.choice("base", &[("Cover", Base::Cover), ("S³/I*", Base::Quotient)], self.view.base, Action::Base, cx)))
                .child(Self::group("COLOR", self.choice("color", &[("Hue", false), ("Planck", true)], self.view.planck, Action::Planck, cx)))
                .child(Self::group("FRAME RATE", self.choice("pace", &PACES, self.pace, Action::Pace, cx)))
                .child(Self::group("EXPOSURE", div().flex().items_center().gap(px(12.)).child(self.slider(Slider::Exposure, "exposure", cx))
                    .child(div().w(px(32.)).text_size(px(11.)).text_color(rgba(SECONDARY)).child(exposure))))
                .child(Self::group("OPACITY", div().flex().items_center().gap(px(12.)).child(self.slider(Slider::Opacity, "opacity", cx))
                    .child(div().w(px(32.)).text_size(px(11.)).text_color(rgba(SECONDARY)).child(opacity)))))
            .when(z == 1, |s| {
                s.child(div().mt(px(26.)).flex().flex_col().gap(px(12.))
                    .child(Self::group("PANEL ANGLES", self.choice("labels", &[("Camera", Labels::Camera), ("S³ rotation", Labels::Sphere)], self.view.labels, Action::Labels, cx)))
                    .child(div().flex().justify_between().items_center()
                        .child(Self::caps("AUTHOR'S VIEWS"))
                        .child(self.toggle("compare", "Compare", self.show_reference, Action::Reference, cx)))
                    .child(div().flex().flex_wrap().gap(px(4.)).children((0..16).map(|i| {
                        let active = self.preset == Some(i);
                        div()
                            .id(("view", i))
                            .size(px(64.))
                            .border_1()
                            .border_color(if active { rgb(WHITE).into() } else { rgba(RULE) })
                            .cursor_pointer()
                            .hover(|s| s.border_color(rgba(SECONDARY)))
                            .child(img(self.references[i].clone()).size_full())
                            .on_click(cx.listener(move |this, _, _, cx| this.act(Action::Preset(i), cx)))
                    }))))
            })
            .child(div().flex_1().min_h(px(24.)))
            .child(Self::rule())
            .child(div().pt(px(10.)).flex().justify_between().text_size(px(12.))
                .child(div().id("prev").cursor_pointer().text_color(rgba(SECONDARY)).hover(|s| s.text_color(rgb(WHITE))).child(neighbor(-1))
                    .on_click(cx.listener(|this, _, _, cx| this.act(Action::Step(-1), cx))))
                .child(div().id("next").cursor_pointer().text_color(rgba(SECONDARY)).hover(|s| s.text_color(rgb(WHITE))).child(neighbor(1))
                    .on_click(cx.listener(|this, _, _, cx| this.act(Action::Step(1), cx)))))
    }

    fn transport(&self, cx: &Context<Self>) -> impl IntoElement {
        let (_, speed) = self.slider_value(Slider::Speed);
        let v = &self.view;
        div()
            .id("transport")
            .occlude()
            .absolute()
            .left(px(if self.show_ui { SIDEBAR } else { 0. }))
            .right_0()
            .bottom_0()
            .h(px(TRANSPORT))
            .bg(rgba(VEIL))
            .border_t_1()
            .border_color(rgba(RULE))
            .px(px(22.))
            .flex()
            .items_center()
            .gap(px(20.))
            .child(div().id("play").w(px(44.)).cursor_pointer().text_size(px(12.)).font_weight(FontWeight::SEMIBOLD).text_color(rgb(WHITE))
                .child(if self.playing { "PAUSE" } else { "PLAY" })
                .on_click(cx.listener(|this, _, _, cx| this.act(Action::Play, cx))))
            .child(Self::vrule())
            .child(self.toggle("spin", "Spin", self.spin, Action::Toggle(Anim::Spin), cx))
            .child(self.toggle("flow", "S³ flow", self.flow, Action::Toggle(Anim::Flow), cx))
            .when(self.z == 1, |s| s.child(self.toggle("tour", "Tour views", self.tour, Action::Toggle(Anim::Tour), cx)))
            .child(self.toggle("sweep", "Sweep n", self.sweep, Action::Toggle(Anim::Sweep), cx))
            .child(Self::vrule())
            .child(div().flex().items_center().gap(px(10.)).w(px(190.))
                .child(Self::caps("SPEED"))
                .child(self.slider(Slider::Speed, "speed", cx))
                .child(div().w(px(30.)).text_size(px(11.)).text_color(rgba(SECONDARY)).child(speed)))
            .child(div().flex_1())
            .child(div().flex().gap(px(18.)).text_size(px(10.5)).text_color(rgba(TERTIARY))
                .child(format!("CAM {:+.0}° {:.0}°", v.camera[0], v.camera[1].rem_euclid(360.)))
                .child(format!("S³ {:.0}° {:.0}°", v.sphere[0].rem_euclid(360.), v.sphere[1].rem_euclid(360.)))
                .child(format!("{:.2}×", 2.2 / v.half_height))
                .child(self.frame_status()))
    }

    fn reference_card(&self) -> impl IntoElement {
        let i = self.reference;
        let [a, b] = label(i);
        div()
            .absolute()
            .top(px(22.))
            .right(px(22.))
            .w(px(200.))
            .bg(rgba(VEIL))
            .border_1()
            .border_color(rgba(RULE))
            .flex()
            .flex_col()
            .child(img(self.references[i].clone()).size(px(198.)))
            .child(div().px(px(10.)).py(px(8.)).border_t_1().border_color(rgba(RULE)).flex().justify_between().text_size(px(10.5))
                .child(div().text_color(rgba(SECONDARY)).child(format!("Author  {:02}", i + 1)))
                .child(div().text_color(rgba(TERTIARY)).child(format!("{a:.0}°, {b:.0}°"))))
    }

    fn viewport_canvas(&self, frame: Presented, canvas_size: Rc<Cell<Size<Pixels>>>, rendered: Option<(Page, Size<Pixels>)>, page: Page, entity: Entity<Self>) -> impl IntoElement {
        canvas(
            |_, _, _| (),
            move |bounds, _, window, cx| {
                if rendered != Some((page, bounds.size)) {
                    canvas_size.set(bounds.size);
                    entity.update(cx, |_, cx| cx.notify());
                }
                frame.paint(bounds, window);
                // Drags continue outside the viewport and over panels.
                let moved = entity.clone();
                window.on_mouse_event(move |e: &MouseMoveEvent, phase, _, cx| {
                    if phase == DispatchPhase::Bubble {
                        moved.update(cx, |this, cx| this.mouse_moved(e, cx));
                    }
                });
                let released = entity.clone();
                window.on_mouse_event(move |_: &MouseUpEvent, phase, _, cx| {
                    if phase == DispatchPhase::Bubble {
                        released.update(cx, |this, cx| this.mouse_released(cx));
                    }
                });
            },
        )
        .absolute()
        .size_full()
    }
}

impl Render for Explorer {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let now = Instant::now();
        let dt = now.duration_since(self.last_tick).as_secs_f32().min(0.05);
        self.last_tick = now;
        let moving = self.tick(dt);
        if moving {
            window.request_animation_frame();
            self.pacer.refresh(dt * 1e3);
        }
        self.redraw(moving, window, cx);
        let frame = self.frame.clone().unwrap();
        let fade = Animation::new(Duration::from_millis(320)).with_easing(ease_out_quint());
        let root = div()
            .size_full()
            .relative()
            .bg(rgb(GROUND))
            .font_family(FONT)
            .text_color(rgb(WHITE))
            .track_focus(&self.focus)
            .on_key_down(cx.listener(|this, e: &KeyDownEvent, _, cx| this.key(e, cx)));
        match self.page {
            Page::Table => root.child(
                div().size_full().px(px(34.)).pt(px(26.)).pb(px(18.)).flex().flex_col().gap(px(14.))
                    .child(self.header(cx))
                    .child(self.table(frame, cx))
                    .child(self.footer())
                    .with_animation(("page", self.opened), fade, |el, t| el.opacity(t)),
            ),
            Page::Detail => {
                let canvas_size = self.canvas.clone();
                let rendered = self.rendered;
                let entity = cx.entity();
                root.child(
                    div()
                        .id("viewport")
                        .absolute()
                        .size_full()
                        .cursor(if self.drag.is_some() && self.drag_travel >= CLICK_SLOP { CursorStyle::ClosedHand } else { CursorStyle::OpenHand })
                        .on_mouse_down(MouseButton::Left, cx.listener(|this, e: &MouseDownEvent, window, _| this.press(e.position, window)))
                        .on_scroll_wheel(cx.listener(|this, e: &ScrollWheelEvent, _, cx| {
                            let dy = f32::from(e.delta.pixel_delta(px(20.)).y);
                            this.goal.half_height = (this.goal.half_height * (-dy * 0.004).exp()).clamp(0.01, 40.);
                            cx.notify();
                        }))
                        .child(self.viewport_canvas(frame, canvas_size, rendered, Page::Detail, entity)),
                )
                .child(
                    div().absolute().size_full()
                        .when(self.show_ui, |s| s.child(self.sidebar(cx)))
                        .when(self.show_ui && self.z == 1 && self.show_reference, |s| s.child(self.reference_card()))
                        .child(self.transport(cx))
                        .with_animation(("page", self.opened), fade, |el, t| el.opacity(t)),
                )
            }
        }
    }
}

fn main() {
    Application::new().run(|cx| {
        cx.text_system()
            .add_fonts(vec![
                include_bytes!("../assets/fonts/Inter-Light.ttf").as_slice().into(),
                include_bytes!("../assets/fonts/Inter-Regular.ttf").as_slice().into(),
                include_bytes!("../assets/fonts/Inter-Medium.ttf").as_slice().into(),
                include_bytes!("../assets/fonts/Inter-SemiBold.ttf").as_slice().into(),
                include_bytes!("../assets/fonts/Inter-Bold.ttf").as_slice().into(),
            ])
            .unwrap();
        let bounds = Bounds::centered(None, size(px(1480.), px(940.)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                window_min_size: Some(size(px(1160.), px(720.))),
                titlebar: Some(TitlebarOptions { title: Some("Light Geometry".into()), ..Default::default() }),
                ..Default::default()
            },
            |window, cx| cx.new(|cx| Explorer::new(window, cx)),
        )
        .unwrap();
        cx.on_window_closed(|cx| cx.quit()).detach();
        cx.activate(true);
    });
}
