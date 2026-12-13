//! Resolution of moving frames: how much detail to trade for frame rate.

/// What moving frames hold when the GPU cannot render full resolution at the display rate.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Pace {
    /// Every display refresh (120 fps on a 120 Hz display), at whatever resolution allows it.
    Display,
    /// 60 fps (or the display rate, if lower), at whatever resolution allows it.
    Sixty,
    /// Full resolution, at whatever steady rate the GPU reaches.
    Sharp,
}

/// Share of the frame interval the GPU may use; the rest absorbs frame-to-frame variation so
/// frames do not straddle a refresh.
const BUDGET: f32 = 0.8;
/// GPU times within this band of the interval leave the resolution alone (resizing is costly
/// and visible).
const BAND: (f32, f32) = (0.62, 0.92);
const MIN_QUALITY: f32 = 0.35;

/// Picks the linear resolution scale of moving frames from measured GPU frame times.
pub struct Pacer {
    quality: f32,
    /// Smoothed GPU time of frames at `quality` (ms); 0 before the first.
    gpu_ms: f32,
    /// Estimated display refresh period (ms).
    refresh_ms: f32,
    /// Frames left whose GPU time is ignored: the first ones at a new size also pay for
    /// touching freshly allocated targets.
    settling: u8,
}

impl Default for Pacer {
    fn default() -> Self {
        Self { quality: 1., gpu_ms: 0., refresh_ms: 1e3 / 60., settling: 0 }
    }
}

impl Pacer {
    /// Feeds the interval between two consecutive display callbacks.
    pub fn refresh(&mut self, dt_ms: f32) {
        if dt_ms < 1e3 / 240. {
            return;
        }
        // Callbacks never come faster than the display; skipped ones only make dt longer.
        self.refresh_ms = if dt_ms < self.refresh_ms { dt_ms } else { self.refresh_ms + (dt_ms - self.refresh_ms) * 0.02 };
    }

    /// Frame interval `pace` aims for (a whole number of refreshes), if it has one.
    pub fn target_ms(&self, pace: Pace) -> Option<f32> {
        match pace {
            Pace::Display => Some(self.refresh_ms),
            Pace::Sixty => Some(self.refresh_ms * (1e3 / 60. / self.refresh_ms).round().max(1.)),
            Pace::Sharp => None,
        }
    }

    /// Resolution scale for the next moving frame. `gpu_ms`: GPU time of the previous frame,
    /// if that frame was rendered at the scale this returned last.
    pub fn quality(&mut self, pace: Pace, gpu_ms: Option<f32>) -> f32 {
        let Some(target) = self.target_ms(pace) else {
            self.quality = 1.;
            self.gpu_ms = 0.;
            return 1.;
        };
        if self.settling > 0 {
            self.settling -= 1;
        } else if let Some(ms) = gpu_ms {
            self.gpu_ms = if self.gpu_ms == 0. { ms } else { self.gpu_ms + (ms - self.gpu_ms) * 0.25 };
        }
        if self.gpu_ms == 0. {
            return self.quality;
        }
        let load = self.gpu_ms / target;
        if load > BAND.1 || (load < BAND.0 && self.quality < 1.) {
            // GPU time scales with the pixel count, the square of the linear scale.
            let quality = (self.quality * (BUDGET / load).sqrt()).clamp(MIN_QUALITY, 1.);
            self.gpu_ms *= (quality / self.quality).powi(2);
            self.settling = if quality == self.quality { 0 } else { 3 };
            self.quality = quality;
        }
        self.quality
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A GPU that takes `full_ms` at full resolution, plus 1 ms regardless of size.
    fn settle(pace: Pace, full_ms: f32, refresh_ms: f32) -> (f32, usize) {
        let mut pacer = Pacer::default();
        pacer.refresh(refresh_ms);
        let (mut quality, mut changes, mut gpu) = (1., 0, None);
        for _ in 0..200 {
            let next = pacer.quality(pace, gpu);
            changes += (next != quality) as usize;
            quality = next;
            gpu = Some(1. + full_ms * quality * quality);
        }
        (quality, changes)
    }

    #[test]
    fn holds_the_display_rate_without_hunting() {
        let (quality, changes) = settle(Pace::Display, 14., 1e3 / 120.);
        let gpu = 1. + 14. * quality * quality;
        assert!(gpu < 1e3 / 120. * BAND.1 && gpu > 1e3 / 120. * BAND.0, "gpu {gpu} ms at quality {quality}");
        assert!(changes <= 4, "{changes} resolution changes");
    }

    #[test]
    fn keeps_full_resolution_when_it_fits() {
        assert_eq!(settle(Pace::Display, 4., 1e3 / 120.), (1., 0));
        assert_eq!(settle(Pace::Sixty, 13., 1e3 / 120.), (1., 0));
        assert_eq!(settle(Pace::Sharp, 40., 1e3 / 120.), (1., 0));
    }

    #[test]
    fn sixty_is_two_refreshes_at_120_hz() {
        let mut pacer = Pacer::default();
        pacer.refresh(1e3 / 120.);
        assert!((pacer.target_ms(Pace::Sixty).unwrap() - 1e3 / 60.).abs() < 1e-3);
        assert!((pacer.target_ms(Pace::Display).unwrap() - 1e3 / 120.).abs() < 1e-3);
    }
}
