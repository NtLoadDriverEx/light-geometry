// One-time tables: |φ_n| over η (polar), the I* fundamental-domain index over S² (octahedral),
// and the q → color lookup. Each pass draws a fullscreen triangle into one texture layer;
// the instance index carries n.
struct Bake {
    size: vec4<f32>,
    centers: array<vec4<f32>, 60>,
}
@group(0) @binding(0) var<uniform> bake: Bake;

struct Varyings {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) n: u32,
}

@vertex
fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) n: u32) -> Varyings {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return Varyings(vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0), n);
}

@fragment
fn fs_field(v: Varyings) -> @location(0) vec4<f32> {
    let e = polar_eta(v.position.xy / bake.size.xy);
    return vec4<f32>(min(abs(phi(e, i32(v.n))), 1.0), 0.0, 0.0, 1.0);
}

@fragment
fn fs_domain(v: Varyings) -> @location(0) vec4<u32> {
    let b = oct_decode(v.position.xy / bake.size.xy);
    var best = -2.0;
    var index = 0u;
    for (var i = 0u; i < 60u; i++) {
        let d = dot(b, bake.centers[i].xyz);
        if d > best { best = d; index = i; }
    }
    return vec4<u32>(index, 0u, 0u, 0u);
}

@fragment
fn fs_spectrum(v: Varyings) -> @location(0) vec4<f32> {
    let q = (v.position.x - 0.5) / (bake.size.x - 1.0);
    return vec4<f32>(spectral(q, v.position.y > 1.0), 1.0);
}
