//! Binary icosahedral group I* ⊂ SU(2) and a fundamental domain for its action on the
//! base S² of the Hopf fibration λ ↦ λkλ̄. Quaternions are [w, x, y, z].

pub type Quat = [f64; 4];

pub fn mul(a: Quat, b: Quat) -> Quat {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

fn conj(q: Quat) -> Quat {
    [q[0], -q[1], -q[2], -q[3]]
}

pub fn rotate(q: Quat, v: [f64; 3]) -> [f64; 3] {
    let r = mul(mul(q, [0., v[0], v[1], v[2]]), conj(q));
    [r[1], r[2], r[3]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn normalize(v: [f64; 3]) -> [f64; 3] {
    let l = dot(v, v).sqrt();
    v.map(|x| x / l)
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

const PHI: f64 = 1.618_033_988_749_895;

/// All 120 elements, by closure of two generators.
pub fn binary_icosahedral() -> Vec<Quat> {
    let generators = [[0.5; 4], [PHI / 2., 0.5 / PHI, 0.5, 0.]];
    let mut group = vec![[1., 0., 0., 0.]];
    let mut frontier = group.clone();
    while let Some(g) = frontier.pop() {
        for s in generators {
            let h = mul(g, s);
            if !group.iter().any(|e| (0..4).all(|i| (e[i] - h[i]).abs() < 1e-9)) {
                group.push(h);
                frontier.push(h);
            }
        }
    }
    assert_eq!(group.len(), 120);
    group
}

/// The 60 rotations of S² induced by I*, and a Dirichlet domain centered at `center`, the
/// centroid of the (2,3,5) triangle with vertices: icosahedron vertex (0,1,φ), center of the face
/// (0,±1,φ),(φ,0,1), midpoint of edge (0,±1,φ). Points of the domain map into the unit disc of the
/// η-plane by stereographic projection from −center, scaled by `scale`.
pub struct Domain {
    pub rotations: Vec<Quat>,
    /// g⁻¹·center for each rotation g: argmaxᵢ ⟨b, centersᵢ⟩ picks g with g·b in the domain.
    pub centers: Vec<[f64; 3]>,
    pub center: [f64; 3],
    pub e1: [f64; 3],
    pub e2: [f64; 3],
    pub scale: f64,
}

impl Domain {
    pub fn new() -> Self {
        let rotations: Vec<_> = binary_icosahedral().into_iter().filter(|q| {
            // One representative of ±q: first nonzero coordinate positive.
            q.iter().find(|x| x.abs() > 1e-9).is_some_and(|&x| x > 0.)
        }).collect();
        assert_eq!(rotations.len(), 60);
        let vertex = normalize([0., 1., PHI]);
        let face = normalize([PHI, 0., 1. + 2. * PHI]);
        let edge = [0., 0., 1.];
        let center = normalize([0, 1, 2].map(|i| vertex[i] + face[i] + edge[i]));
        let e1 = normalize(cross(center, [1., 0., 0.]));
        let e2 = cross(center, e1);
        let centers = rotations.iter().map(|&g| rotate(conj(g), center)).collect();
        let mut domain = Self { rotations, centers, center, e1, e2, scale: 1. };
        // Fill the unit disc: largest projected radius over a dense sample of S².
        const SAMPLES: usize = 40_000;
        let radius = (0..SAMPLES).map(|i| {
            let z = 1. - 2. * (i as f64 + 0.5) / SAMPLES as f64;
            let a = i as f64 * std::f64::consts::PI * (3. - 5f64.sqrt());
            let s = (1. - z * z).sqrt();
            let [u, v] = domain.eta([s * a.cos(), s * a.sin(), z]);
            u.hypot(v)
        }).fold(0., f64::max);
        domain.scale = 1. / radius;
        domain
    }

    /// I*-invariant η coordinate of a base point b ∈ S².
    pub fn eta(&self, b: [f64; 3]) -> [f64; 2] {
        let best = (0..60).max_by(|&i, &j| dot(b, self.centers[i]).total_cmp(&dot(b, self.centers[j]))).unwrap();
        let b = rotate(self.rotations[best], b);
        let w = self.scale / (1. + dot(b, self.center));
        [dot(b, self.e1) * w, dot(b, self.e2) * w]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vertex_orbit_is_the_icosahedron() {
        let domain = Domain::new();
        let vertex = normalize([0., 1., PHI]);
        let mut orbit: Vec<[f64; 3]> = Vec::new();
        for &g in &domain.rotations {
            let v = rotate(g, vertex);
            let on_icosahedron = (0..3).any(|s| v[s].abs() < 1e-9
                && (v[(s + 1) % 3].abs() - vertex[1]).abs() < 1e-9
                && (v[(s + 2) % 3].abs() - vertex[2]).abs() < 1e-9);
            assert!(on_icosahedron, "{v:?}");
            if !orbit.iter().any(|o| dot(*o, v) > 1. - 1e-9) {
                orbit.push(v);
            }
        }
        assert_eq!(orbit.len(), 12);
    }

    #[test]
    fn eta_is_invariant_under_the_group() {
        let domain = Domain::new();
        for i in 0..200 {
            let t = i as f64 * 0.731;
            let b = normalize([t.sin(), (1.7 * t).cos(), (0.3 * t).sin() + 0.2]);
            let eta = domain.eta(b);
            assert!(eta[0].hypot(eta[1]) <= 1. + 1e-9);
            for &g in &domain.rotations {
                let other = domain.eta(rotate(g, b));
                assert!((eta[0] - other[0]).abs() + (eta[1] - other[1]).abs() < 1e-6);
            }
        }
    }
}
