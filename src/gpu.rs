use wgpu::*;

/// |φ_n| table texel sizes (polar: angle × radius). Angles need ≳8 texels per period of
/// cos(pθ) for the largest prime p in range; radii vary slowly.
pub const DETAIL_FIELD: (u32, u32) = (2048, 512);
pub const TABLE_FIELD: (u32, u32) = (1024, 128);
const DOMAIN_INDEX: u32 = 2048;
const SPECTRUM: (u32, u32) = (256, 2);
const TABLE_LAYERS: u32 = crate::elements::COUNT;

/// wgpu renderer for `shaders/render.wgsl`: bakes the lookup tables once, keeps a running mean
/// of linear radiance across frames, and reads each displayed frame back as BGRA8 (sRGB).
pub struct Renderer {
    device: Device,
    queue: Queue,
    pipeline: RenderPipeline,
    uniforms: Buffer,
    cells: Buffer,
    numbers: Buffer,
    table_field: TextureView,
    detail_field: Texture,
    detail_view: TextureView,
    domain_index: TextureView,
    spectrum: TextureView,
    sampler: Sampler,
    bake_field: RenderPipeline,
    detail_bake: BindGroup,
    /// (a, b) baked into detail layers 0 and 1.
    detail_pair: Option<(u32, u32)>,
    target: Option<Target>,
    #[cfg(target_os = "macos")]
    surfaces: surface::Ring,
}

/// Per-size frame state: the running-mean history (ping-pong) and, for `render`, a CPU
/// readback target.
struct Target {
    width: u32,
    height: u32,
    history: [TextureView; 2],
    /// bind_groups[i] reads history[i] (and writes history[1 − i]).
    bind_groups: [BindGroup; 2],
    current: usize,
    readback: Option<(Texture, Buffer)>,
}

const ROW_ALIGN: u32 = COPY_BYTES_PER_ROW_ALIGNMENT;

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

fn layer_view(texture: &Texture, layer: u32) -> TextureView {
    texture.create_view(&TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2),
        base_array_layer: layer,
        array_layer_count: Some(1),
        ..Default::default()
    })
}

impl Renderer {
    /// `numbers`: `scene::number_blocks` for n = 1…N; frames may reference any of them, the
    /// table any of the first 118.
    pub fn new(numbers: &[f32], domain: &crate::symmetry::Domain) -> Self {
        let count = (numbers.len() / 24) as u32;
        let instance = Instance::new(InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .expect("no GPU adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor::default())).expect("no GPU device");
        let common = include_str!("shaders/common.wgsl");
        let module = |label: &str, body: &str| {
            device.create_shader_module(ShaderModuleDescriptor { label: Some(label), source: ShaderSource::Wgsl(format!("{common}\n{body}").into()) })
        };
        let render_module = module("render.wgsl", include_str!("shaders/render.wgsl"));
        let bake_module = module("bake.wgsl", include_str!("shaders/bake.wgsl"));
        let pipeline_for = |module: &ShaderModule, fragment: &str, formats: &[TextureFormat]| {
            let targets: Vec<_> = formats.iter().map(|&format| Some(ColorTargetState { format, blend: None, write_mask: ColorWrites::ALL })).collect();
            device.create_render_pipeline(&RenderPipelineDescriptor {
                label: Some(fragment),
                layout: None,
                vertex: VertexState { module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(FragmentState { module, entry_point: Some(fragment), compilation_options: Default::default(), targets: &targets }),
                multiview_mask: None,
                cache: None,
            })
        };
        let pipeline = pipeline_for(&render_module, "fs", &[TextureFormat::Rgba16Float, TextureFormat::Bgra8Unorm]);
        let bake_field = pipeline_for(&bake_module, "fs_field", &[TextureFormat::R16Float]);
        let bake_domain = pipeline_for(&bake_module, "fs_domain", &[TextureFormat::R8Uint]);
        let bake_spectrum = pipeline_for(&bake_module, "fs_spectrum", &[TextureFormat::Rgba16Float]);

        let buffer = |size: usize, usage: BufferUsages| device.create_buffer(&BufferDescriptor { label: None, size: size as u64, usage: usage | BufferUsages::COPY_DST, mapped_at_creation: false });
        let uniforms = buffer(crate::scene::UNIFORM_VEC4S * 16, BufferUsages::UNIFORM);
        let cells = buffer(crate::scene::MAX_CELLS * 16, BufferUsages::STORAGE);
        let number_buffer = buffer(numbers.len() * 4, BufferUsages::STORAGE);
        queue.write_buffer(&number_buffer, 0, &bytes(numbers));
        // Bake parameters: target size, then the 60 domain centers.
        let bake_params = |(w, h): (u32, u32)| {
            let mut v = vec![w as f32, h as f32, 0., 0.];
            v.extend(domain.centers.iter().flat_map(|c| [c[0] as f32, c[1] as f32, c[2] as f32, 0.]));
            let b = buffer(v.len() * 4, BufferUsages::UNIFORM);
            queue.write_buffer(&b, 0, &bytes(&v));
            b
        };
        let bind = |pipeline: &RenderPipeline, params: &Buffer, with_numbers: bool| {
            let mut entries = vec![BindGroupEntry { binding: 0, resource: params.as_entire_binding() }];
            if with_numbers {
                entries.push(BindGroupEntry { binding: 1, resource: number_buffer.as_entire_binding() });
            }
            device.create_bind_group(&BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(0), entries: &entries })
        };
        let texture = |(w, h): (u32, u32), layers: u32, format: TextureFormat| {
            device.create_texture(&TextureDescriptor {
                label: None,
                size: Extent3d { width: w, height: h, depth_or_array_layers: layers },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format,
                usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let table_layers = TABLE_LAYERS.min(count);
        let table_texture = texture(TABLE_FIELD, table_layers, TextureFormat::R16Float);
        let detail_field = texture(DETAIL_FIELD, 2, TextureFormat::R16Float);
        let domain_texture = texture((DOMAIN_INDEX, DOMAIN_INDEX), 1, TextureFormat::R8Uint);
        let spectrum_texture = texture(SPECTRUM, 1, TextureFormat::Rgba16Float);

        let mut encoder = device.create_command_encoder(&Default::default());
        let table_bake = bind(&bake_field, &bake_params(TABLE_FIELD), true);
        for z in 1..=table_layers {
            Self::bake(&mut encoder, &bake_field, &table_bake, &layer_view(&table_texture, z - 1), z);
        }
        Self::bake(&mut encoder, &bake_domain, &bind(&bake_domain, &bake_params((DOMAIN_INDEX, DOMAIN_INDEX)), false), &layer_view(&domain_texture, 0), 0);
        Self::bake(&mut encoder, &bake_spectrum, &bind(&bake_spectrum, &bake_params(SPECTRUM), false), &layer_view(&spectrum_texture, 0), 0);
        queue.submit([encoder.finish()]);

        let array_view = |t: &Texture| t.create_view(&TextureViewDescriptor { dimension: Some(TextureViewDimension::D2Array), ..Default::default() });
        let sampler = device.create_sampler(&SamplerDescriptor {
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });
        Self {
            detail_bake: bind(&bake_field, &bake_params(DETAIL_FIELD), true),
            table_field: array_view(&table_texture),
            detail_view: array_view(&detail_field),
            detail_field,
            domain_index: domain_texture.create_view(&Default::default()),
            spectrum: spectrum_texture.create_view(&Default::default()),
            sampler,
            bake_field,
            detail_pair: None,
            device,
            queue,
            pipeline,
            uniforms,
            cells,
            numbers: number_buffer,
            target: None,
            #[cfg(target_os = "macos")]
            surfaces: surface::Ring::default(),
        }
    }

    fn bake(encoder: &mut CommandEncoder, pipeline: &RenderPipeline, bind_group: &BindGroup, view: &TextureView, n: u32) {
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            color_attachments: &[Some(RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations { load: LoadOp::Clear(Color::TRANSPARENT), store: StoreOp::Store },
            })],
            ..Default::default()
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.draw(0..3, n..n + 1);
    }

    fn resize(&mut self, width: u32, height: u32, encoder: &mut CommandEncoder) {
        let texture = |format: TextureFormat, usage: TextureUsages| {
            self.device.create_texture(&TextureDescriptor {
                label: None,
                size: Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let history = [0, 1].map(|_| texture(TextureFormat::Rgba16Float, TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING).create_view(&Default::default()));
        // The first frame weights history by 0, but 0 · NaN is NaN: start from zeros.
        for view in &history {
            encoder.begin_render_pass(&RenderPassDescriptor {
                color_attachments: &[Some(RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations { load: LoadOp::Clear(Color::TRANSPARENT), store: StoreOp::Store },
                })],
                ..Default::default()
            });
        }
        let layout = self.pipeline.get_bind_group_layout(0);
        let bind_groups = [0, 1].map(|i| {
            self.device.create_bind_group(&BindGroupDescriptor {
                label: None,
                layout: &layout,
                entries: &[
                    BindGroupEntry { binding: 0, resource: self.uniforms.as_entire_binding() },
                    BindGroupEntry { binding: 1, resource: self.numbers.as_entire_binding() },
                    BindGroupEntry { binding: 2, resource: self.cells.as_entire_binding() },
                    BindGroupEntry { binding: 3, resource: BindingResource::TextureView(&self.table_field) },
                    BindGroupEntry { binding: 4, resource: BindingResource::TextureView(&self.detail_view) },
                    BindGroupEntry { binding: 5, resource: BindingResource::TextureView(&self.domain_index) },
                    BindGroupEntry { binding: 6, resource: BindingResource::TextureView(&self.spectrum) },
                    BindGroupEntry { binding: 7, resource: BindingResource::TextureView(&history[i]) },
                    BindGroupEntry { binding: 8, resource: BindingResource::Sampler(&self.sampler) },
                ],
            })
        });
        self.target = Some(Target { width, height, history, bind_groups, current: 0, readback: None });
    }

    /// Records one frame into `display` (BGRA8 render target of the frame's size), updating the
    /// running mean. `cells`: (x, y, size, n) in whole, non-overlapping output pixels for
    /// `Mode::Table` frames (only they are shaded); `detail`: the (a, b) numbers of a
    /// `Mode::Single` frame.
    fn encode(&mut self, encoder: &mut CommandEncoder, uniforms: &[f32], cells: &[[f32; 4]], detail: Option<(u32, u32)>, display: &TextureView) {
        assert!(cells.len() <= crate::scene::MAX_CELLS);
        if let Some((a, b)) = detail.filter(|&pair| self.detail_pair != Some(pair)) {
            for (layer, n) in [(0, a), (1, b)] {
                Self::bake(encoder, &self.bake_field, &self.detail_bake, &layer_view(&self.detail_field, layer), n);
            }
            self.detail_pair = Some((a, b));
        }
        if !cells.is_empty() {
            self.queue.write_buffer(&self.cells, 0, &bytes(cells.as_flattened()));
        }
        self.queue.write_buffer(&self.uniforms, 0, &bytes(uniforms));
        let target = self.target.as_mut().unwrap();
        let read = target.current;
        {
            let attachment = |view, clear| Some(RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations { load: LoadOp::Clear(clear), store: StoreOp::Store },
            });
            // Unshaded pixels: no radiance, and the background on display (shader `fs`).
            let [r, g, b] = [44, 45, 46].map(|i| uniforms[i] as f64);
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                color_attachments: &[attachment(&target.history[1 - read], Color::TRANSPARENT), attachment(display, Color { r, g, b, a: 1. })],
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &target.bind_groups[read], &[]);
            if cells.is_empty() {
                pass.draw(0..3, 0..1);
            } else {
                pass.draw(0..6, 0..cells.len() as u32);
            }
        }
        target.current = 1 - read;
    }

    /// Ensures frame state for `width` × `height`; returns a fresh encoder (with any history
    /// clears recorded).
    fn begin(&mut self, width: u32, height: u32) -> CommandEncoder {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        if !self.target.as_ref().is_some_and(|t| t.width == width && t.height == height) {
            self.resize(width, height, &mut encoder);
        }
        encoder
    }

    /// Renders one frame and reads it back as tightly packed BGRA8 (headless use).
    pub fn render(&mut self, width: u32, height: u32, uniforms: &[f32], cells: &[[f32; 4]], detail: Option<(u32, u32)>) -> Vec<u8> {
        let mut encoder = self.begin(width, height);
        let row = (width * 4).div_ceil(ROW_ALIGN) * ROW_ALIGN;
        let (display, readback) = self.target.as_mut().unwrap().readback.get_or_insert_with(|| {
            let display = self.device.create_texture(&TextureDescriptor {
                label: None,
                size: Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Bgra8Unorm,
                usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let buffer = self.device.create_buffer(&BufferDescriptor {
                label: None,
                size: (row * height) as u64,
                usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            (display, buffer)
        }).clone();
        self.encode(&mut encoder, uniforms, cells, detail, &display.create_view(&Default::default()));
        encoder.copy_texture_to_buffer(
            display.as_image_copy(),
            TexelCopyBufferInfo { buffer: &readback, layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(height) } },
            Extent3d { width, height, depth_or_array_layers: 1 },
        );
        self.queue.submit([encoder.finish()]);
        readback.map_async(MapMode::Read, .., |result| result.expect("readback map failed"));
        self.device.poll(PollType::Wait { submission_index: None, timeout: None }).expect("GPU poll failed");
        let mut pixels = Vec::with_capacity((width * height * 4) as usize);
        {
            let mapped = readback.get_mapped_range(..).expect("readback not mapped");
            for y in 0..height as usize {
                let start = y * row as usize;
                pixels.extend_from_slice(&mapped[start..start + width as usize * 4]);
            }
        }
        readback.unmap();
        pixels
    }

    /// Renders one frame straight into an IOSurface for GPUI to composite, without waiting for
    /// the GPU. Returns the newest *completed* frame (usually the previous one), so CPU and GPU
    /// overlap; `surface_pending` reports whether a newer one is still in flight.
    #[cfg(target_os = "macos")]
    pub fn render_surface(&mut self, width: u32, height: u32, uniforms: &[f32], cells: &[[f32; 4]], detail: Option<(u32, u32)>) -> core_video::pixel_buffer::CVPixelBuffer {
        let mut encoder = self.begin(width, height);
        let slot = self.surfaces.acquire(&self.device, width, height);
        let view = self.surfaces.view(slot);
        self.encode(&mut encoder, uniforms, cells, detail, &view);
        let index = self.queue.submit([encoder.finish()]);
        self.surfaces.submitted(slot, index, &self.device, &self.queue);
        self.surfaces.newest(&self.device)
    }

    /// GPU time (submission to completion, ms) of the last completed surface frame.
    #[cfg(target_os = "macos")]
    pub fn surface_ms(&self) -> Option<f32> {
        self.surfaces.gpu_ms()
    }

    /// Whether the newest submitted surface frame has not completed (and so is not yet what
    /// `latest_surface` returns).
    #[cfg(target_os = "macos")]
    pub fn surface_pending(&self) -> bool {
        self.surfaces.pending()
    }

    /// The newest completed surface frame, if any.
    #[cfg(target_os = "macos")]
    pub fn latest_surface(&mut self) -> Option<core_video::pixel_buffer::CVPixelBuffer> {
        let _ = self.device.poll(PollType::Poll);
        self.surfaces.newest_done()
    }
}

/// IOSurface-backed BGRA8 render targets shared with GPUI as CVPixelBuffers.
#[cfg(target_os = "macos")]
mod surface {
    use core_foundation::{base::{CFType, TCFType}, boolean::CFBoolean, dictionary::CFDictionary, string::CFString};
    use core_video::{
        pixel_buffer::{CVPixelBuffer, CVPixelBufferKeys, kCVPixelFormatType_32BGRA},
        pixel_buffer_io_surface::CVPixelBufferGetIOSurface,
    };
    use objc2_metal::{MTLDevice, MTLPixelFormat, MTLTextureDescriptor, MTLTextureType, MTLTextureUsage};
    use std::{
        sync::{Arc, atomic::{AtomicBool, AtomicU32, Ordering}, mpsc},
        time::Instant,
    };
    use wgpu::*;

    /// Frames in flight: GPUI may still be compositing one while we render the next.
    const SLOTS: usize = 3;

    struct Slot {
        buffer: CVPixelBuffer,
        texture: Texture,
        done: Arc<AtomicBool>,
        submission: Option<SubmissionIndex>,
        /// Submission order; the newest completed slot is presented.
        serial: u64,
    }

    #[derive(Default)]
    pub struct Ring {
        slots: Vec<Slot>,
        size: (u32, u32),
        next: usize,
        serial: u64,
        /// GPU time of the last completed frame in µs; 0 before the first.
        gpu_micros: Arc<AtomicU32>,
        /// Submissions for the watcher thread, which waits on each so completion is seen (and
        /// timed) when it happens rather than at the next poll.
        watch: Option<mpsc::Sender<SubmissionIndex>>,
    }

    impl Ring {
        /// Next slot to render into, (re)allocated for the size and idle on the GPU.
        pub fn acquire(&mut self, device: &Device, width: u32, height: u32) -> usize {
            if self.size != (width, height) {
                let _ = device.poll(PollType::Wait { submission_index: None, timeout: None });
                self.slots = (0..SLOTS).map(|_| Self::allocate(device, width, height)).collect();
                self.size = (width, height);
                self.next = 0;
            }
            let slot = self.next;
            self.next = (slot + 1) % SLOTS;
            if let Some(index) = self.slots[slot].submission.clone().filter(|_| !self.slots[slot].done.load(Ordering::Acquire)) {
                device.poll(PollType::Wait { submission_index: Some(index), timeout: None }).expect("GPU poll failed");
            }
            slot
        }

        pub fn view(&self, slot: usize) -> TextureView {
            self.slots[slot].texture.create_view(&Default::default())
        }

        pub fn submitted(&mut self, slot: usize, index: SubmissionIndex, device: &Device, queue: &Queue) {
            self.serial += 1;
            let entry = &mut self.slots[slot];
            entry.serial = self.serial;
            entry.submission = Some(index.clone());
            entry.done.store(false, Ordering::Release);
            let done = entry.done.clone();
            let micros = self.gpu_micros.clone();
            let started = Instant::now();
            queue.on_submitted_work_done(move || {
                micros.store(started.elapsed().as_micros().max(1) as u32, Ordering::Release);
                done.store(true, Ordering::Release);
            });
            let watch = self.watch.get_or_insert_with(|| {
                let (sender, receiver) = mpsc::channel::<SubmissionIndex>();
                let device = device.clone();
                std::thread::spawn(move || {
                    for index in receiver {
                        let _ = device.poll(PollType::Wait { submission_index: Some(index), timeout: None });
                    }
                });
                sender
            });
            let _ = watch.send(index);
        }

        pub fn gpu_ms(&self) -> Option<f32> {
            let micros = self.gpu_micros.load(Ordering::Acquire);
            (micros > 0).then(|| micros as f32 / 1e3)
        }

        /// Newest completed frame; waits for the newest submission if none has completed.
        pub fn newest(&mut self, device: &Device) -> CVPixelBuffer {
            let _ = device.poll(PollType::Poll);
            if let Some(buffer) = self.newest_done() {
                return buffer;
            }
            let _ = device.poll(PollType::Wait { submission_index: None, timeout: None });
            // Every submission has completed, but the watcher thread may still be running the
            // callback that sets `done`: go by submission order, not the flag.
            self.slots.iter().filter(|s| s.submission.is_some()).max_by_key(|s| s.serial).expect("a frame was submitted").buffer.clone()
        }

        pub fn newest_done(&self) -> Option<CVPixelBuffer> {
            self.slots
                .iter()
                .filter(|s| s.submission.is_some() && s.done.load(Ordering::Acquire))
                .max_by_key(|s| s.serial)
                .map(|s| s.buffer.clone())
        }

        pub fn pending(&self) -> bool {
            self.slots.iter().max_by_key(|s| s.serial).is_some_and(|s| s.submission.is_some() && !s.done.load(Ordering::Acquire))
        }

        fn allocate(device: &Device, width: u32, height: u32) -> Slot {
            let options: CFDictionary<CFString, CFType> = CFDictionary::from_CFType_pairs(&[
                (CFString::from(CVPixelBufferKeys::IOSurfaceProperties), CFDictionary::<CFString, CFType>::from_CFType_pairs(&[]).as_CFType()),
                (CFString::from(CVPixelBufferKeys::MetalCompatibility), CFBoolean::true_value().as_CFType()),
            ]);
            let buffer = CVPixelBuffer::new(kCVPixelFormatType_32BGRA, width as usize, height as usize, Some(&options)).expect("CVPixelBufferCreate failed");
            // SAFETY: the IOSurface is owned by `buffer`, which the slot keeps alive with the
            // texture; the cast only bridges two crates' opaque IOSurfaceRef types.
            let raw = unsafe {
                let surface = CVPixelBufferGetIOSurface(buffer.as_concrete_TypeRef());
                let surface = &*(surface as *const objc2_io_surface::IOSurfaceRef);
                let descriptor = MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(MTLPixelFormat::BGRA8Unorm, width as usize, height as usize, false);
                descriptor.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
                let hal_device = device.as_hal::<hal::api::Metal>().expect("Metal backend");
                hal_device.raw_device().newTextureWithDescriptor_iosurface_plane(&descriptor, surface, 0).expect("IOSurface texture")
            };
            let size = Extent3d { width, height, depth_or_array_layers: 1 };
            // SAFETY: `raw` is a 2D BGRA8 render target of `size`, matching the descriptor.
            let texture = unsafe {
                let hal_texture = hal::metal::Device::texture_from_raw(raw, TextureFormat::Bgra8Unorm, MTLTextureType::Type2D, 1, 1, hal::CopyExtent { width, height, depth: 1 }, None);
                device.create_texture_from_hal::<hal::api::Metal>(
                    hal_texture,
                    &TextureDescriptor {
                        label: Some("surface"),
                        size,
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: TextureDimension::D2,
                        format: TextureFormat::Bgra8Unorm,
                        usage: TextureUsages::RENDER_ATTACHMENT,
                        view_formats: &[],
                    },
                    TextureUses::UNINITIALIZED,
                )
            };
            Slot { buffer, texture, done: Arc::new(AtomicBool::new(false)), submission: None, serial: 0 }
        }
    }
}
