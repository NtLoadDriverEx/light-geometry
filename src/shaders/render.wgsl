// S³ light geometry: emission volumes of the Hopf lift (stereographically projected into R³)
// and η-plane portraits, for one field or a table of cells. Frames accumulate: each writes the
// running mean of linear radiance (`history`) and its tonemapped display.
//
// Uniform layout (vec4 index):
//   0 right.xyz, half_height    1 up.xyz, aspect      2 forward.xyz, steps
//   3 target.xyz, exposure      4 S³ rotation quaternion (w,x,y,z)
//   5 quotient?, Planck?, width, height
//   6 domain center.xyz, scale  7 e1.xyz, morph       8 e2.xyz, opacity
//   9 n_a, n_b, table?, portrait?
//   10 cell count, cell half_height, view center offset (px)
//   11 background sRGB, sample index
//   12 analytic?
//   13..73 g⁻¹·center           73..133 rotations g (w,x,y,z)
struct Uniforms { v: array<vec4<f32>, 133> }
@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(2) var<storage, read> cells: array<vec4<f32>>;
// |φ_n| over η in polar layout (common.wgsl `polar_uv`): table layer n−1; detail layers a, b.
@group(0) @binding(3) var table_field: texture_2d_array<f32>;
@group(0) @binding(4) var detail_field: texture_2d_array<f32>;
// Index of the rotation taking a base point into the fundamental domain, octahedral layout.
@group(0) @binding(5) var domain_index: texture_2d<u32>;
// q → linear color; row 0 equal power, row 1 Planck-weighted.
@group(0) @binding(6) var spectrum: texture_2d<f32>;
@group(0) @binding(7) var history: texture_2d<f32>;
@group(0) @binding(8) var tables: sampler;

/// Excluded disc around η = 0 in portraits (as in the reference table).
const CORE: f32 = 0.1;

struct Output {
    @location(0) history: vec4<f32>,
    @location(1) display: vec4<f32>,
}

struct Vertex {
    @builtin(position) position: vec4<f32>,
    /// Table frames: the cell (x, y, size, n) this fragment belongs to.
    @location(0) @interpolate(flat) cell: vec4<f32>,
}

// Single frames: one screen-covering triangle (3 vertices). Table frames: one quad
// (6 vertices) per cell instance; pixels outside every cell keep the cleared targets.
@vertex
fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) instance: u32) -> Vertex {
    if u.v[9].z > 0.5 {
        let cell = cells[instance];
        var order = array<u32, 6>(0u, 1u, 2u, 2u, 1u, 3u);
        let k = order[i];
        let p = (cell.xy + vec2<f32>(f32(k & 1u), f32(k >> 1u)) * cell.z) / u.v[5].zw;
        return Vertex(vec4<f32>(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0), cell);
    }
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return Vertex(vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0), vec4<f32>(0.0));
}

fn analytic() -> bool {
    return u.v[12].x > 0.5;
}

/// Field source for a ray sample: the table layer of n, or detail layer 0/1.
struct Source {
    table: bool,
    layer: i32,
    n: i32,
}

fn q_lookup(e: vec2<f32>, s: Source) -> f32 {
    if analytic() { return min(abs(phi(e, s.n)), 1.0); }
    let uv = polar_uv(e);
    if s.table { return textureSampleLevel(table_field, tables, uv, s.layer, 0.0).r; }
    return textureSampleLevel(detail_field, tables, uv, s.layer, 0.0).r;
}

fn color(q: f32) -> vec3<f32> {
    let planck = u.v[5].y > 0.5;
    if analytic() { return spectral(q, planck); }
    return textureSampleLevel(spectrum, tables, vec2<f32>((q * 255.0 + 0.5) / 256.0, select(0.25, 0.75, planck)), 0.0).rgb;
}

// Field-table coordinates (common.wgsl `polar_uv`) of the Hopf base point of the unit
// quaternion λ = (w,x,y,z); z = 0 marks points with no field (outside the square).
//
// The base point λkλ̄ = (2(xz+wy), 2(yz−wx), 1−2(x²+y²)) is constant along the fibers λe^{kt}.
// With N = x+iy, D = z+iw and m = N·D̄ it is (2m, 2|D|²−1), and its stereographic coordinate
// is η = N/D = m/|D|²: neither needs the base point itself.
fn eta_of(lambda: vec4<f32>, quotient: bool) -> vec3<f32> {
    let m = vec2<f32>(lambda.y * lambda.w + lambda.z * lambda.x, lambda.z * lambda.w - lambda.y * lambda.x);
    let dd = lambda.w * lambda.w + lambda.x * lambda.x;
    if quotient {
        var b = vec3<f32>(2.0 * m, 2.0 * dd - 1.0);
        var index = 0;
        if analytic() {
            var best = -2.0;
            for (var i = 0; i < 60; i++) {
                let d = dot(b, u.v[13 + i].xyz);
                if d > best { best = d; index = i; }
            }
        } else {
            let size = vec2<f32>(textureDimensions(domain_index));
            let texel = min(vec2<i32>(oct_encode(b) * size), vec2<i32>(size) - 1);
            index = i32(textureLoad(domain_index, texel, 0).r);
        }
        b = qrot(u.v[73 + index], b);
        let e = vec2<f32>(dot(b, u.v[7].xyz), dot(b, u.v[8].xyz)) * (u.v[6].w / (1.0 + dot(b, u.v[6].xyz)));
        return vec3<f32>(e, 1.0);
    }
    if !(max(abs(m.x), abs(m.y)) <= dd) || dd <= 0.0 { return vec3<f32>(0.0); }
    return vec3<f32>(m / dd, 1.0);
}

// Emission density on S³ at λ.
fn emission(lambda: vec4<f32>, quotient: bool, a: Source, b: Source, morph: f32) -> vec3<f32> {
    let e = eta_of(lambda, quotient);
    if e.z == 0.0 { return vec3<f32>(0.0); }
    var q = q_lookup(e.xy, a);
    if morph > 0.0 { q = mix(q, q_lookup(e.xy, b), morph); }
    return color(q);
}

// Interleaved gradient noise (Jimenez 2014): low-discrepancy per-pixel ray offsets.
fn ray_offset(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

// Orthographic ray through ndc ∈ [-1,1]² (y down); returns exposed radiance.
//
// The ray's preimage is a circle on S³. With d its distance from the origin and k = √(1+d²),
// t = t_c + k·tan θ makes θ ∈ (−π/2, π/2) uniform in S³ arc length, and the R³ emission
// element  e_S³(p)·(2/(1+r²))³ dt  becomes  e_S³(p)·8cos⁴θ/k⁵ dθ  (1 + r² = k²/cos²θ).
//
// With φ = 2θ and c the closest point, inverse stereographic projection (from λ = −1; the
// origin is λ = 1) of the ray is the circle  λ(φ) = A + B cos φ + C sin φ,
//   A = (1/k² − 1, c/k²),  B = (1/k², c/k²),  C = (0, forward/k),
// and cos⁴θ = ((1 + cos φ)/2)². The S³ rotation is linear, so it is applied to A, B, C once
// per ray, and (cos φ, sin φ) advances by a fixed rotation per step.
fn volume(ndc: vec2<f32>, aspect: f32, half_height: f32, a: Source, b: Source, morph: f32, jitter: f32) -> vec3<f32> {
    let forward = u.v[2].xyz;
    let origin = u.v[3].xyz + u.v[0].xyz * (ndc.x * half_height * aspect) - u.v[1].xyz * (ndc.y * half_height);
    let t_closest = -dot(origin, forward);
    let closest = origin + forward * t_closest;
    let k = sqrt(1.0 + dot(closest, closest));
    let steps = u.v[2].w;
    let d_theta = PI / steps;
    // 8cos⁴θ = 2(1 + cos φ)².
    let scale = 2.0 / (k * k * k * k * k) * d_theta * u.v[3].w;
    let opacity = u.v[8].w;
    let quotient = u.v[5].x > 0.5;
    let inv_k2 = 1.0 / (k * k);
    let rotation = u.v[4];
    let circle_b = qmul(rotation, vec4<f32>(inv_k2, closest * inv_k2));
    let circle_a = circle_b - rotation;
    let circle_c = qmul(rotation, vec4<f32>(0.0, forward / k));
    let phi_0 = (2.0 * jitter - steps) * d_theta;
    var cs = vec2<f32>(cos(phi_0), sin(phi_0));
    let step_c = cos(2.0 * d_theta);
    let step_s = sin(2.0 * d_theta);
    var radiance = vec3<f32>(0.0);
    var transmittance = 1.0;
    for (var i = 0.0; i < steps; i += 1.0) {
        let lambda = circle_a + circle_b * cs.x + circle_c * cs.y;
        let weight = 1.0 + cs.x;
        let e = emission(lambda, quotient, a, b, morph) * (scale * weight * weight);
        radiance += transmittance * e;
        if opacity > 0.0 {
            transmittance *= exp(-opacity * 6.0 * dot(e, vec3<f32>(0.2126, 0.7152, 0.0722)));
            if transmittance < 0.01 { break; }
        }
        cs = vec2<f32>(cs.x * step_c - cs.y * step_s, cs.y * step_c + cs.x * step_s);
    }
    return radiance;
}

fn hamiltonian_level(e: vec2<f32>, n: i32, d: f32) -> f32 {
    // H = ½|∇φ|² + V(φ), V = ¼(φ² − 1)²; displayed as L = log(1 + H) (paper p. 18).
    let f = phi(e, n);
    let g = vec2<f32>(phi(e + vec2<f32>(d, 0.0), n) - f, phi(e + vec2<f32>(0.0, d), n) - f) / d;
    let v = 0.25 * (f * f - 1.0) * (f * f - 1.0);
    return log(1.0 + 0.5 * dot(g, g) + v);
}

// Thermal portrait of φ_n over η, with L-contours; px = η per pixel. Returns (radiance, line).
fn portrait(e: vec2<f32>, n: i32, px: f32) -> vec4<f32> {
    if length(e) < CORE || max(abs(e.x), abs(e.y)) > 1.0 { return vec4<f32>(0.0); }
    let q = min(abs(phi(e, n)), 1.0);
    let radiance = spectral(q, u.v[5].y > 0.5) * (1.1 * u.v[3].w / 0.35);
    // Contours at ΔL = 1/6, antialiased with the pixel-scale change of L.
    let level = hamiltonian_level(e, n, px) * 6.0;
    let dx = hamiltonian_level(e + vec2<f32>(px, 0.0), n, px) * 6.0 - level;
    let dy = hamiltonian_level(e + vec2<f32>(0.0, px), n, px) * 6.0 - level;
    let width = max(abs(dx), abs(dy)) + 1e-4;
    let distance = min(fract(level), 1.0 - fract(level));
    let line = (1.0 - smoothstep(0.5 * width, 1.5 * width, distance)) * clamp(1.5 - width * 4.0, 0.0, 1.0);
    return vec4<f32>(radiance, line);
}

fn aces(x: vec3<f32>) -> vec3<f32> {
    return clamp(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn encode(c: vec3<f32>) -> vec3<f32> {
    return select(1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055, 12.92 * c, c <= vec3<f32>(0.0031308));
}

/// Linear radiance (rgb) and contour coverage (a) at pixel position `pos` (of cell `c` in
/// table frames).
fn shade(pos: vec2<f32>, jitter: f32, c: vec4<f32>) -> vec4<f32> {
    let portrait_mode = u.v[9].w > 0.5;
    if u.v[9].z > 0.5 {
        let local = (pos - c.xy) / c.z * 2.0 - 1.0;
        let n = i32(c.w);
        if portrait_mode { return portrait(vec2<f32>(local.x, -local.y), n, 2.0 / c.z); }
        let source = Source(true, n - 1, n);
        return vec4<f32>(volume(local, 1.0, u.v[10].y, source, source, 0.0, jitter), 0.0);
    }
    let size = u.v[5].zw;
    let ndc = (pos - u.v[10].zw) / size * 2.0 - 1.0;
    let aspect = u.v[1].w;
    let half_height = u.v[0].w;
    let a = i32(u.v[9].x);
    if portrait_mode {
        let scale = half_height / 2.2 * 1.1;
        let e = vec2<f32>(ndc.x * aspect, -ndc.y) * scale + u.v[3].xy;
        return portrait(e, a, 2.0 * scale / size.y);
    }
    let b = i32(u.v[9].y);
    return vec4<f32>(volume(ndc, aspect, half_height, Source(false, 0, a), Source(false, 1, b), u.v[7].w, jitter), 0.0);
}

@fragment
fn fs(vertex: Vertex) -> Output {
    let frag = vertex.position;
    let sample_index = u.v[11].w;
    // Later samples move the pixel footprint (R2 sequence) and the ray phase (golden ratio).
    let sub = select(vec2<f32>(0.0), fract(vec2<f32>(0.7548777, 0.5698403) * sample_index) - 0.5, sample_index > 0.0);
    let jitter = fract(ray_offset(frag.xy) + 0.618034 * sample_index);
    let current = shade(frag.xy + sub, jitter, vertex.cell);
    let mean = mix(textureLoad(history, vec2<i32>(frag.xy), 0), current, 1.0 / (sample_index + 1.0));
    var display = encode(aces(mean.rgb));
    display = mix(display, vec3<f32>(0.62), mean.a * 0.45);
    // Screen over the background so empty space is the page color.
    let background = u.v[11].xyz;
    return Output(mean, vec4<f32>(display + background - display * background, 1.0));
}
