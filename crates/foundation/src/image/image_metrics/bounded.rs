//! Diagnostics from the existing 8-bit JXL comparison. None authorizes delivery.

use crate::candidate_trace::Scores;
use crate::numeric_cast::{i64_to_f64, u64_to_f64, usize_to_f64};
use image::GrayImage;

const TILE: usize = 16;
const MAX_COLOR_SAMPLES: usize = 4096;

pub(in crate::image) struct ColorEvidence {
    width: usize,
    tiles: Vec<[u16; 2]>,
    peak_fraction: f64,
    delta: [usize; 256],
    bias: [i64; 3],
    step: usize,
    next: usize,
    samples: usize,
    distance: f64,
}

impl ColorEvidence {
    pub(in crate::image) fn new(width: u32, pixels: usize) -> Option<Self> {
        let width = usize::try_from(width).ok()?;
        if width == 0 || pixels == 0 {
            return None;
        }
        Some(Self {
            width,
            tiles: vec![[0; 2]; width.div_ceil(TILE)],
            peak_fraction: 0.0,
            delta: [0; 256],
            bias: [0; 3],
            step: pixels.div_ceil(MAX_COLOR_SAMPLES),
            next: 0,
            samples: 0,
            distance: 0.0,
        })
    }

    fn finish_tiles(&mut self) {
        for [changed, visible] in &mut self.tiles {
            if *visible > 0 {
                self.peak_fraction = self
                    .peak_fraction
                    .max(f64::from(*changed) / f64::from(*visible));
                *visible = 0;
                *changed = 0;
            }
        }
    }

    pub(in crate::image) fn observe(&mut self, i: usize, src: &[u8], dst: &[u8], hidden: bool) {
        let x = i % self.width;
        if x == 0 && i > 0 && (i / self.width).is_multiple_of(TILE) {
            self.finish_tiles();
        }
        let sample = i == self.next;
        if sample {
            // Stagger the sample within each stratum to avoid repeating the same column.
            let block = i / self.step + 1;
            self.next = block * self.step + (block * (block + 1) / 2) % self.step;
        }
        if hidden {
            return;
        }
        let rgb = |p: &[u8]| {
            if p.len() < 3 {
                [p[0]; 3]
            } else {
                [p[0], p[1], p[2]]
            }
        };
        let before = rgb(src);
        let after = rgb(dst);
        let mut peak = 0;
        for ((a, b), sum) in before.into_iter().zip(after).zip(&mut self.bias) {
            peak = peak.max(a.abs_diff(b));
            *sum += i64::from(b) - i64::from(a);
        }
        self.delta[usize::from(peak)] += 1;
        let [changed, visible] = &mut self.tiles[x / TILE];
        *changed += u16::from(peak > 0);
        *visible += 1;
        if sample {
            self.samples += 1;
            if peak > 0 {
                let [l1, a1, b1] = lab(before);
                let [l2, a2, b2] = lab(after);
                self.distance += (l1 - l2).hypot(a1 - a2).hypot(b1 - b2);
            }
        }
    }

    pub(in crate::image) fn finish(mut self, scores: &mut Scores) {
        self.finish_tiles();
        let total = self.delta.iter().sum::<usize>();
        if total > 0 {
            [scores.bias_r, scores.bias_g, scores.bias_b] = self
                .bias
                .map(|sum| Some(i64_to_f64(sum) / usize_to_f64(total)));
            let mut seen = 0;
            scores.delta_p95 = self
                .delta
                .iter()
                .position(|n| {
                    seen += n;
                    seen >= total - total / 20
                })
                .map(usize_to_f64);
            scores.local_change = Some(self.peak_fraction);
        }
        if self.samples > 0 {
            scores.color_samples = Some(usize_to_f64(self.samples));
            scores.delta_e76 = Some(self.distance / usize_to_f64(self.samples));
        }
    }
}

// CIELAB relative to D65, assuming sRGB. This estimate never interprets an embedded profile.
fn lab(rgb: [u8; 3]) -> [f64; 3] {
    let [red, green, blue] = rgb.map(|channel| {
        let v = f64::from(channel) / 255.0;
        if v <= 0.040_45 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    });
    let f = |t: f64| {
        if t > 216.0 / 24_389.0_f64 {
            t.cbrt()
        } else {
            (24_389.0_f64 / 27.0).mul_add(t, 16.0) / 116.0
        }
    };
    let x = f(red.mul_add(0.412_456_4, green.mul_add(0.357_576_1, 0.180_437_5 * blue)) / 0.950_47);
    let y = f(red.mul_add(0.212_672_9, green.mul_add(0.715_152_2, 0.072_174_9 * blue)));
    let z = f(red.mul_add(0.019_333_9, green.mul_add(0.119_192, 0.950_304_1 * blue)) / 1.088_83);
    [
        116.0_f64.mul_add(y, -16.0),
        500.0 * (x - y),
        200.0 * (y - z),
    ]
}

// Report loss independently of new detail. Extra contrast elsewhere cannot cancel a lost edge.
pub(super) fn luma_gradients(a: &GrayImage, b: &GrayImage, width: usize, scores: &mut Scores) {
    let (a, b) = (a.as_raw(), b.as_raw());
    let mut source = 0_u64;
    let mut lost = 0_u64;
    let mut breaks = 0_usize;
    let mut pair = |i: usize, stride: usize, shoulders: bool| {
        let j = i + stride;
        let before = a[i].abs_diff(a[j]);
        let after = b[i].abs_diff(b[j]);
        source += u64::from(before);
        lost += u64::from(before.saturating_sub(after));
        // A two-level (or larger) jump between plateaus in a source varying by at most one level.
        if after >= 2
            && before <= 1
            && shoulders
            && b[i - stride] == b[i]
            && b[j] == b[j + stride]
            && a[i - stride].abs_diff(a[i]) <= 1
            && a[j].abs_diff(a[j + stride]) <= 1
        {
            breaks += 1;
        }
    };
    let height = a.len() / width;
    for y in 0..height {
        for x in 0..width {
            let i = y * width + x;
            if x + 1 < width {
                pair(i, 1, x > 0 && x + 2 < width);
            }
            if y + 1 < height {
                pair(i, width, y > 0 && y + 2 < height);
            }
        }
    }
    if source > 0 {
        scores.edge_loss = Some(u64_to_f64(lost) / u64_to_f64(source));
    }
    if width.max(height) >= 4 {
        scores.ramp_breaks = Some(usize_to_f64(breaks));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{DynamicImage, Luma};

    #[test]
    fn local_color_cast_does_not_disappear_into_the_global_average() {
        let mut audit = ColorEvidence::new(128, 128 * 128).unwrap();
        for i in 0..128 * 128 {
            let src = [100; 3];
            let out = if i / 128 >= 112 && i % 128 >= 112 {
                [101, 100, 99]
            } else {
                src
            };
            audit.observe(i, &src, &out, false);
        }
        let mut scores = Scores::default();
        audit.finish(&mut scores);
        assert_eq!(scores.bias_r, Some(1.0 / 64.0));
        assert_eq!(scores.bias_b, Some(-1.0 / 64.0));
        assert_eq!(scores.bias_g, Some(0.0));
        assert_eq!(scores.delta_p95, Some(0.0));
        assert_eq!(scores.local_change, Some(1.0));
        assert_eq!(scores.color_samples, Some(4096.0));
        assert!(scores.delta_e76.is_some_and(|v| v > 0.0));
    }

    #[test]
    fn neutral_and_transparent_colors() {
        let mut audit = ColorEvidence::new(2, 2).unwrap();
        audit.observe(0, &[0, 0], &[255, 0], true);
        audit.observe(1, &[0, 255], &[255, 255], false);
        let mut scores = Scores::default();
        audit.finish(&mut scores);
        assert_eq!(scores.color_samples, Some(1.0));
        assert!((scores.delta_e76.unwrap() - 100.0).abs() < 1e-5);
        assert_eq!(scores.bias_b, Some(255.0));
        assert_eq!(scores.delta_p95, Some(255.0));
    }

    #[test]
    fn new_steps_are_local_and_lost_edges_do_not_cancel() {
        let reference = DynamicImage::ImageLuma8(GrayImage::from_fn(64, 64, |x, _| {
            Luma([u8::try_from(x).unwrap()])
        }));
        let steps = DynamicImage::ImageLuma8(GrayImage::from_fn(64, 64, |x, _| {
            Luma([u8::try_from(x / 2 * 2).unwrap()])
        }));
        let measure = |a: &DynamicImage, b: &DynamicImage| {
            let mut scores = Scores::default();
            super::super::candidate_luma_ssim(a, b, &mut scores).unwrap();
            scores
        };
        let added = measure(&reference, &steps);
        assert_eq!(added.ramp_breaks, Some(31.0 * 64.0));
        assert!(added.edge_loss.is_some_and(|v| v > 0.5));
        assert!(added.ms_ssim.is_some_and(|v| v > 0.9 && v < 1.0));
        let retained = measure(&steps, &steps);
        assert_eq!(retained.ramp_breaks, Some(0.0));
        assert_eq!(retained.edge_loss, Some(0.0));
        assert!((retained.ms_ssim.unwrap() - 1.0).abs() < 1e-12);
        let flat = DynamicImage::new_luma8(64, 64);
        assert_eq!(measure(&steps, &flat).edge_loss, Some(1.0));
        assert_eq!(measure(&flat, &flat).edge_loss, None);
    }
}
