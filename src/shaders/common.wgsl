// Shared by render.wgsl and bake.wgsl (concatenated in gpu.rs).
// numbers: 6 vec4 per n (field.rs `Number::block`).
@group(0) @binding(1) var<storage, read> numbers: array<vec4<f32>>;

const PI: f32 = 3.14159265;
const SQRT2: f32 = 1.41421356;

fn qmul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        a.x * b.x - dot(a.yzw, b.yzw),
        a.x * b.yzw + b.x * a.yzw + cross(a.yzw, b.yzw),
    );
}

fn qrot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.yzw, v);
    return v + q.x * t + cross(q.yzw, t);
}

// φ_n(η) = F_n(η)/‖F_n‖∞; mirrors field.rs `Number::value`.
fn phi(e: vec2<f32>, n_index: i32) -> f32 {
    let o = (n_index - 1) * 6;
    let head = numbers[o];
    let n = head.x;
    let states = i32(head.y);
    let big_omega = head.z;
    let count = head.w;
    let r2 = dot(e, e);
    let r = sqrt(r2);
    let theta = atan2(e.y, e.x);
    let gaussian = exp(-r2);
    let odd = (u32(n) & 1u) == 1u;
    var total = 0.0;
    for (var i = 0; i < states; i++) {
        let mu = numbers[o + 1].y + f32(i);
        let offset = f32(i) - 0.5 * f32(states - 1);
        let rho2 = e.x * e.x + (e.y - offset) * (e.y - offset);
        if odd {
            total += e.x * exp(-rho2) + sin(theta + mu) * exp(-(r - 1.0) * (r - 1.0));
        } else {
            let rho = sqrt(rho2);
            total += exp(-rho2) + exp(-(rho - 1.0) * (rho - 1.0));
        }
        total += cos(log(n) + mu) * gaussian;
        for (var k = 0; k < 4; k++) {
            let f = numbers[o + 2 + k];
            if f.y == 0.0 { break; }
            let center = f32(k + 1) / count;
            total += f.y / (big_omega + 1.0) * cos(f.x * theta - mu) * exp(-(r - center) * (r - center));
            total += gaussian / count * cos((f.y + 1.0) * PI * r + f.x);
        }
    }
    return total / numbers[o + 1].x;
}

fn lobe(x: f32, mu: f32, lo: f32, hi: f32) -> f32 {
    let t = (x - mu) / select(hi, lo, x < mu);
    return exp(-0.5 * t * t);
}

// q ↦ T = T_CMB + q(T₃₈₀ − T_CMB) ↦ λ = hc/(τ_γ k T) ↦ B_λ(T) (paper p. 19).
// hc/(λkT) = τ_γ is fixed, so B_λ(T)/B_380(T₃₈₀) = (T/T₃₈₀)⁵; without the weight, every λ
// emits equal spectral power. Color of λ: CIE 1931 (Wyman–Sloan–Shirley fit) → linear sRGB,
// negative lobes clipped.
fn spectral(q: f32, planck: bool) -> vec3<f32> {
    let t380 = 14017.050689;
    let t = 2.726655515 + q * (t380 - 2.726655515);
    let lambda = 380.0 * t380 / t;
    let x = 1.056 * lobe(lambda, 599.8, 37.9, 31.0) + 0.362 * lobe(lambda, 442.0, 16.0, 26.7)
          - 0.065 * lobe(lambda, 501.1, 20.4, 26.2);
    let y = 0.821 * lobe(lambda, 568.8, 46.9, 40.5) + 0.286 * lobe(lambda, 530.9, 16.3, 31.1);
    let z = 1.217 * lobe(lambda, 437.0, 11.8, 36.0) + 0.681 * lobe(lambda, 459.0, 26.0, 13.8);
    let rgb = vec3<f32>(
        3.2406 * x - 1.5372 * y - 0.4986 * z,
        -0.9689 * x + 1.8758 * y + 0.0415 * z,
        0.0557 * x - 0.2040 * y + 1.0570 * z,
    );
    let ratio = select(1.0, t / t380, planck);
    return max(rgb, vec3<f32>(0.0)) * ratio * ratio * ratio * ratio * ratio;
}

// Octahedral parametrization of S² ↔ [0,1]².
fn sign_nonzero(v: vec2<f32>) -> vec2<f32> {
    return select(vec2<f32>(-1.0), vec2<f32>(1.0), v >= vec2<f32>(0.0));
}

fn oct_encode(n: vec3<f32>) -> vec2<f32> {
    var p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    if n.z < 0.0 { p = (1.0 - abs(p.yx)) * sign_nonzero(p); }
    return p * 0.5 + 0.5;
}

fn oct_decode(uv: vec2<f32>) -> vec3<f32> {
    let p = uv * 2.0 - 1.0;
    var n = vec3<f32>(p, 1.0 - abs(p.x) - abs(p.y));
    if n.z < 0.0 { n = vec3<f32>((1.0 - abs(n.yx)) * sign_nonzero(n.xy), n.z); }
    return normalize(n);
}

// Polar texel layout of the η field tables: u = θ/2π + ½ (wraps), v = r/√2.
fn polar_uv(e: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(atan2(e.y, e.x) / (2.0 * PI) + 0.5, length(e) / SQRT2);
}

fn polar_eta(uv: vec2<f32>) -> vec2<f32> {
    let theta = (uv.x - 0.5) * 2.0 * PI;
    return uv.y * SQRT2 * vec2<f32>(cos(theta), sin(theta));
}
