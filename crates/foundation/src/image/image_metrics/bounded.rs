//! Local vetoes supplement the per-channel 8-bit JXL limit.

use crate::candidate_trace::Scores;
use crate::numeric_cast::{i64_to_f64, usize_to_f64};

use super::TILE;
const MAX_COLOR_SAMPLES: usize = 4096;

// These patterns can occur even with errors of only one code value.
// Do not infer a veto from a single pixel, a sampled color estimate or SSIM.
pub(in crate::image) fn rejection(scores: &Scores) -> Option<&'static str> {
    if scores
        .tile_steps
        .is_some_and(|n| n >= scores.steps_limit.unwrap_or(16.0))
    {
        Some("ramp_steps")
    } else if scores
        .tile_bias
        .is_some_and(|v| v >= scores.bias_limit.unwrap_or(0.75))
    {
        Some("color_shift")
    } else if scores
        .tile_loss
        .is_some_and(|v| v >= scores.loss_limit.unwrap_or(0.5))
    {
        Some("detail_loss")
    } else {
        None
    }
}

#[derive(Clone, Default)]
struct ColorTile {
    changed: u16,
    visible: u16,
    shift: [i32; 3],
}

pub(in crate::image) struct ColorEvidence {
    width: usize,
    tiles: Vec<ColorTile>,
    peak_bias: Option<f64>,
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
            tiles: vec![ColorTile::default(); width.div_ceil(TILE)],
            peak_bias: None,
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
        for tile in &mut self.tiles {
            let ColorTile {
                changed,
                visible,
                shift,
            } = std::mem::take(tile);
            if visible > 0 {
                self.peak_fraction = self
                    .peak_fraction
                    .max(f64::from(changed) / f64::from(visible));
            }
            // Require a quarter tile of visible pixels. Translucent changes count proportionally.
            if visible >= 64 {
                let peak = shift
                    .into_iter()
                    .map(i32::unsigned_abs)
                    .max()
                    .unwrap_or_default();
                let mean = f64::from(peak) / (255.0 * f64::from(visible));
                self.peak_bias = Some(mean.max(self.peak_bias.unwrap_or_default()));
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
        let tile = &mut self.tiles[x / TILE];
        let opacity = match src {
            [_, a] | [_, _, _, a] => *a,
            _ => 255,
        };
        for c in 0..3 {
            peak = peak.max(before[c].abs_diff(after[c]));
            let change = i32::from(after[c]) - i32::from(before[c]);
            self.bias[c] += i64::from(change);
            tile.shift[c] += change * i32::from(opacity);
        }
        self.delta[usize::from(peak)] += 1;
        tile.changed += u16::from(peak > 0);
        tile.visible += 1;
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
        scores.tile_bias = self.peak_bias;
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

#[cfg(test)]
mod tests {
    use super::super::luma_gradients;
    use super::*;
    use image::{DynamicImage, GrayImage, Luma};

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
        assert_eq!(scores.tile_bias, Some(1.0));
        assert_eq!(rejection(&scores), Some("color_shift"));
        assert_eq!(scores.color_samples, Some(4096.0));
        assert!(scores.delta_e76.is_some_and(|v| v > 0.0));
    }

    #[test]
    fn a_sustained_visible_cast_is_required() {
        for (changed, opacity, expected) in [
            (192, 255, Some("color_shift")),
            (191, 255, None),
            (256, 12, None),
            (1, 255, None),
        ] {
            let mut audit = ColorEvidence::new(16, 256).unwrap();
            for i in 0..256 {
                let src = [51, 52, 53, opacity];
                let dst = [51 + u8::from(i < changed), 52, 53, opacity];
                audit.observe(i, &src, &dst, false);
            }
            let mut scores = Scores::default();
            audit.finish(&mut scores);
            assert_eq!(rejection(&scores), expected);
        }
    }

    #[test]
    fn visible_texture_can_disappear_in_one_tile_within_the_one_level_budget() {
        let a = GrayImage::from_fn(128, 128, |x, y| {
            Luma([80 + u8::from(x < 16 && y < 16 && x % 2 == 1)])
        });
        let flat = GrayImage::from_pixel(128, 128, Luma([80]));
        let mut scores = Scores::default();
        luma_gradients(&a, &flat, 128, false, &mut scores);
        assert_eq!(rejection(&scores), Some("detail_loss"));
        let noise = GrayImage::from_fn(128, 128, |x, y| Luma([80 + u8::from((x + y) % 2 == 1)]));
        let mut control = Scores::default();
        luma_gradients(&a, &noise, 128, false, &mut control);
        assert_eq!(rejection(&control), None);
    }

    #[test]
    fn scattered_and_opposing_jumps_do_not_form_a_contour() {
        let a = GrayImage::from_pixel(16, 16, Luma([100]));
        let b = GrayImage::from_fn(16, 16, |x, y| {
            Luma([if (x / 2 + y) % 2 == 0 { 99 } else { 101 }])
        });
        let mut scores = Scores::default();
        luma_gradients(&a, &b, 16, false, &mut scores);
        assert!(scores.ramp_breaks.is_some_and(|n| n > 16.0));
        assert_eq!(scores.tile_steps, Some(0.0));
        assert_eq!(rejection(&scores), None);
    }

    #[test]
    fn neutral_and_transparent_colors() {
        let mut audit = ColorEvidence::new(2, 2).unwrap();
        audit.observe(0, &[0, 0], &[255, 0], true);
        audit.observe(1, &[0, 255], &[255, 255], false);
        let mut scores = Scores::default();
        audit.finish(&mut scores);
        assert_eq!(scores.color_samples, Some(1.0));
        assert_eq!(rejection(&scores), None);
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
        assert_eq!(rejection(&added), Some("ramp_steps"));
        assert!(added.edge_loss.is_some_and(|v| v > 0.5));
        assert!(added.ms_ssim.is_some_and(|v| v > 0.9 && v < 1.0));
        let retained = measure(&steps, &steps);
        assert_eq!(retained.ramp_breaks, Some(0.0));
        assert_eq!(rejection(&retained), None);
        assert_eq!(retained.edge_loss, Some(0.0));
        assert!((retained.ms_ssim.unwrap() - 1.0).abs() < 1e-12);
        let flat = DynamicImage::new_luma8(64, 64);
        assert_eq!(measure(&steps, &flat).edge_loss, Some(1.0));
        assert_eq!(measure(&flat, &flat).edge_loss, None);
    }
}
