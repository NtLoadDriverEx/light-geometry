//! Number-n field F_n(u,v) on D* = [-1,1]² \ {0}.
//! Anonymous, "The Intrinsic Geometry of Electromagnetism is the Poincaré Homology Sphere",
//! doi:10.5281/zenodo.24616012, pp. 17–18. Mirrored in `render.wgsl` (`field`).

pub struct Number {
    pub n: u32,
    /// (p_k, a_k), ascending primes.
    pub factors: Vec<(u32, u32)>,
    /// Ω(n) = Σ a_k.
    pub big_omega: u32,
    /// m_n = |F_n|: two fiber states when n = 2^d − 1.
    pub states: u32,
    /// μ for the first fiber state: n + d_n − 1, d_n = ⌈log₂(n+1)⌉.
    pub mu: u32,
    /// ‖F_n‖∞ over D*, sampled.
    pub norm: f32,
}

impl Number {
    pub fn new(n: u32) -> Self {
        assert!(n >= 1);
        let mut factors = Vec::new();
        let mut rest = n;
        let mut p = 2;
        while rest > 1 {
            let mut a = 0;
            while rest % p == 0 {
                a += 1;
                rest /= p;
            }
            if a > 0 {
                factors.push((p, a));
            }
            p += 1;
        }
        let mut number = Self {
            n,
            big_omega: factors.iter().map(|f| f.1).sum(),
            factors,
            states: if (n + 1).is_power_of_two() { 2 } else { 1 },
            mu: n + n.ilog2(),
            norm: 1.,
        };
        const N: usize = 401;
        let coord = |i: usize| (i as f32 / (N - 1) as f32) * 2. - 1.;
        number.norm = (0..N * N)
            .filter(|&i| i != N * N / 2)
            .map(|i| number.value(coord(i % N), coord(i / N)).abs())
            .fold(0., f32::max);
        number
    }

    /// Storage block read by `render.wgsl` (`numbers`, 6 vec4 per n):
    /// [n, m_n, Ω(n), ω(n)+1], [‖F_n‖∞, μ₀, 0, 0], 4 × [p_k, a_k, 0, 0].
    pub fn block(&self) -> [f32; 24] {
        let mut b = [0.; 24];
        b[..4].copy_from_slice(&[self.n as f32, self.states as f32, self.big_omega as f32, (self.factors.len() + 1) as f32]);
        b[4] = self.norm;
        b[5] = self.mu as f32;
        for (k, &(p, a)) in self.factors.iter().take(4).enumerate() {
            b[8 + 4 * k] = p as f32;
            b[9 + 4 * k] = a as f32;
        }
        b
    }

    /// F_n(η), η = u + iv.
    pub fn value(&self, u: f32, v: f32) -> f32 {
        let r2 = u * u + v * v;
        let r = r2.sqrt();
        let theta = v.atan2(u);
        let gaussian = (-r2).exp();
        let count = (self.factors.len() + 1) as f32;
        let mut total = 0.;
        for i in 0..self.states {
            let mu = (self.mu + i) as f32;
            let offset = i as f32 - (self.states - 1) as f32 * 0.5;
            let rho2 = u * u + (v - offset).powi(2);
            total += if self.n % 2 == 0 {
                (-rho2).exp() + (-(rho2.sqrt() - 1.).powi(2)).exp()
            } else {
                u * (-rho2).exp() + (theta + mu).sin() * (-(r - 1.).powi(2)).exp()
            };
            total += ((self.n as f32).ln() + mu).cos() * gaussian;
            for (k, &(p, a)) in self.factors.iter().enumerate() {
                let center = (k + 1) as f32 / count;
                total += a as f32 / (self.big_omega + 1) as f32
                    * (p as f32 * theta - mu).cos()
                    * (-(r - center).powi(2)).exp();
                total += gaussian / count * ((a + 1) as f32 * std::f32::consts::PI * r + p as f32).cos();
            }
        }
        total
    }
}
