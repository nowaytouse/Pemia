//! Image Quality Metrics Module
//!
//! Provides precise PSNR and SSIM calculations between images.
//! Uses standard algorithms:
//! - PSNR: Peak Signal-to-Noise Ratio with parallel MSE calculation
//! - SSIM: Structural Similarity Index with 11x11 Gaussian window (Wang et al.
//!   2004)

use crate::Rational;
use crate::types::ssim::Ssim;
use image::{DynamicImage, GenericImageView, GrayImage};
use rayon::prelude::*;

pub(super) mod bounded;
const TILE: usize = 16;

// Count each position once, including overlapping runs of four adjacent scanlines.
const fn aligned_steps(mask: u16) -> u32 {
    let runs = mask & (mask >> 1) & (mask >> 2) & (mask >> 3);
    (runs | (runs << 1) | (runs << 2) | (runs << 3)).count_ones()
}

/// Only the reference sets these limits. Flat areas get stricter color and
/// contour checks, while detailed pictures get stricter texture protection.
/// Bound the adjustment to one eighth of the existing rejection limit.
pub(crate) fn spatial_limits(
    scores: &mut crate::candidate_trace::Scores,
    energy: u64,
    pairs: usize,
    video: bool,
) {
    if pairs == 0 {
        return;
    }
    let mean = crate::numeric_cast::u64_to_f64(energy) / crate::numeric_cast::usize_to_f64(pairs);
    // One level is the largest adjacent change considered smooth by the contour test.
    let smooth = 1.0 / (1.0 + mean);
    let bias = if video { 2.0 } else { 0.75 };
    let steps = if video { 32.0 } else { 16.0 };
    scores.bias_limit = Some(bias * (1.0 - smooth / 8.0));
    scores.steps_limit = Some((steps * (1.0 - smooth / 8.0)).round());
    scores.loss_limit = Some(0.5 * (1.0 - (1.0 - smooth) / 8.0));
}

struct GradientRow {
    original: u32,
    candidate: u32,
    edges: u32,
    lost: u32,
    steps: u16,
    flat: u16,
}

// Reduce a full row in parallel lanes. Only potential plateau edges need
// the neighboring samples and directional masks below.
#[inline]
fn gradient_row(a: &[u8], b: &[u8], stride: usize, len: usize) -> GradientRow {
    // Each sum is bounded by 16 * 255. No per-pixel overflow branches are needed.
    assert!(len <= TILE);
    let (src, next_src) = (&a[..len], &a[stride..stride + len]);
    let (dst, next_dst) = (&b[..len], &b[stride..stride + len]);
    let (mut original, mut candidate, mut edges, mut lost, mut steps) =
        (0u32, 0u32, 0u32, 0u32, 0u16);
    let mut flat = 0u16;
    let mut accumulate = |x: usize| {
        let before = src[x].abs_diff(next_src[x]);
        let after = dst[x].abs_diff(next_dst[x]);
        original = original.wrapping_add(u32::from(before));
        candidate = candidate.wrapping_add(u32::from(after));
        edges = edges.wrapping_add(u32::from(before > 0));
        lost = lost.wrapping_add(u32::from(before.saturating_sub(after)));
        flat |= u16::from(after == 0) << x;
        steps |= (u16::from(after >= 2) & u16::from(before <= 1)) << x;
    };
    // Keep the fixed-width loop and borrowed accumulator visible to the vectorizer.
    if len == TILE {
        (0..TILE).for_each(&mut accumulate);
    } else {
        (0..len).for_each(&mut accumulate);
    }
    GradientRow {
        original,
        candidate,
        edges,
        lost,
        steps,
        flat,
    }
}

// A wide plateau puts only one edge in each tile. Count both edges only if
// the original rises or falls smoothly through the whole quantized interval.
fn wide_stair(src: &[u8], dst: &[u8], from: usize, stride: usize, remaining: usize) -> bool {
    let level = dst[from + stride];
    let rising = level > dst[from];
    if remaining < TILE + 2 || level.abs_diff(dst[from]) < 3 {
        return false;
    }
    for i in 1..remaining.min(2 * TILE + 2) {
        let pos = from + i * stride;
        let (a, b) = (src[pos - stride], src[pos]);
        if a.abs_diff(b) > 1 || (b != a && (b > a) != rising) {
            return false;
        }
        if dst[pos] != level {
            return i > TILE
                && (dst[pos] > level) == rising
                && dst[pos].abs_diff(level) >= 3
                && dst[pos + stride] == dst[pos]
                && src[pos + stride].abs_diff(b) <= 1
                && b.abs_diff(src[from]) >= 3;
        }
    }
    false
}

// An edge split across two tiles may fall below the per-tile floor on
// both sides. Only extend through consecutive, same-polarity wide stairs
// at the exact same position. Neither gradient totals nor votes are repeated.
fn crossing_steps(
    a: &[u8],
    b: &[u8],
    from: usize,
    stride: usize,
    remaining: usize,
    width: usize,
) -> u32 {
    let (line, step, lines) = if stride == 1 && width > 1 {
        (from / width, width, a.len() / width)
    } else {
        (from % width, 1, width)
    };
    if line == 0 {
        return 0;
    }
    let rising = b[from] < b[from + stride];
    let same_edge = |i: usize| {
        (b[i] < b[i + stride]) == rising
            && has_shoulders(a, b, i, stride)
            && wide_stair(a, b, i, stride, remaining)
    };
    let mut run = 1;
    while run < TILE && run <= line && same_edge(from - run * step) {
        run += 1;
    }
    if run == 1 {
        return 0;
    }
    for d in 1..(lines - line).min(TILE) {
        if run == TILE || !same_edge(from + d * step) {
            break;
        }
        run += 1;
    }
    if run < 4 {
        0
    } else {
        2 * u32::try_from(run).unwrap_or(u16::BITS)
    }
}

#[inline]
const fn has_shoulders(a: &[u8], b: &[u8], from: usize, stride: usize) -> bool {
    let to = from + stride;
    b[from - stride] == b[from]
        && b[to] == b[to + stride]
        && a[from - stride].abs_diff(a[from]) <= 1
        && a[to].abs_diff(a[to + stride]) <= 1
}

/// Compare paired 8-bit planes. Return total attenuation for the temporal summary.
pub(crate) fn luma_gradients(
    a: &[u8],
    b: &[u8],
    width: usize,
    video: bool,
    scores: &mut crate::candidate_trace::Scores,
) -> u64 {
    let height = a.len() / width;
    let min_energy = if video { 512 } else { 0 };
    let mut source = 0_u64;
    let mut lost = 0_u64;
    let mut breaks = 0_usize;
    let mut peak_steps = 0;
    for top in (0..height).step_by(TILE) {
        for left in (0..width).step_by(TILE) {
            let (mut original, mut candidate, mut edges) = (0u32, 0u32, 0u32);
            let mut masks = [0u16; 4 * TILE];
            let mut wide = [0u16; 4];
            let mut diagonal = [[0u16; 2 * (2 * TILE - 1)]; 2];
            let previous = breaks;
            let mut row = |start: usize, stride: usize, len: usize| {
                let delta = gradient_row(&a[start..], &b[start..], stride, len);
                original += delta.original;
                candidate += delta.candidate;
                edges += delta.edges;
                lost += u64::from(delta.lost);
                delta
            };
            let mut mark = |start: usize, stride: usize, y: usize, mut pending: u16| {
                while pending != 0 {
                    let x = pending.trailing_zeros() as usize;
                    pending &= pending - 1;
                    let from = start + x;
                    let to = from + stride;
                    let (slot, line, shoulders) = if stride == 1 && width > 1 {
                        (x, y - top, left + x > 0 && left + x + 2 < width)
                    } else {
                        (TILE + y - top, x, y > 0 && y + 2 < height)
                    };
                    if shoulders && has_shoulders(a, b, from, stride) {
                        breaks += 1;
                        let polarity = usize::from(b[from] > b[to]);
                        masks[slot + polarity * 2 * TILE] |= 1 << line;
                        // Two edges per scanline cannot raise a peak already this high.
                        if video && peak_steps < 2 * u16::BITS {
                            let remaining = if slot < TILE {
                                width - left - x - 1
                            } else {
                                height - y - 1
                            };
                            if wide_stair(a, b, from, stride, remaining) {
                                wide[slot / TILE + 2 * polarity] |= 1 << line;
                                if line == 0 {
                                    peak_steps = peak_steps
                                        .max(crossing_steps(a, b, from, stride, remaining, width));
                                }
                            }
                        }
                        if slot < TILE {
                            let offset = polarity * (2 * TILE - 1);
                            diagonal[0][offset + slot + line] |= 1 << line;
                            diagonal[1][offset + slot + TILE - 1 - line] |= 1 << line;
                        }
                    }
                }
            };
            // A step needs flat neighbors on both sides. Leave tile boundaries
            // to the exact checks in mark, including the last pending row.
            let mut above = u16::MAX;
            let mut pending = 0;
            let end = (top + TILE).min(height);
            for y in top..end {
                let i = y * width + left;
                let side = row(i, 1, (width - left - 1).min(TILE));
                let steps = side.steps & ((side.flat << 1) | 1) & ((side.flat >> 1) | 0x8000);
                if steps != 0 {
                    mark(i, 1, y, steps);
                }
                if y + 1 < height {
                    let down = row(i, width, (width - left).min(TILE));
                    if pending & down.flat != 0 {
                        mark(i - width, width, y - 1, pending & down.flat);
                    }
                    pending = down.steps & above;
                    above = down.flat;
                }
            }
            if pending != 0 && end + 1 < height {
                mark((end - 1) * width + left, width, end - 1, pending);
            }
            source += u64::from(original);
            // The tile veto measures net flattening. Random gradient changes can
            // have high gross loss while retaining the same local contrast.
            if edges >= 32 && original >= min_energy {
                let drop = f64::from(original.saturating_sub(candidate)) / f64::from(original);
                scores.tile_loss = Some(drop.max(scores.tile_loss.unwrap_or_default()));
            }
            // Each step contributes at most once per orientation. Only a higher peak matters.
            if wide != [0; 4] {
                for lines in wide {
                    peak_steps = peak_steps.max(2 * aligned_steps(lines));
                }
            }
            if breaks - previous > peak_steps.max(3) as usize {
                peak_steps = peak_steps.max(masks.into_iter().map(aligned_steps).sum::<u32>());
                for direction in diagonal {
                    peak_steps = peak_steps.max(direction.into_iter().map(aligned_steps).sum());
                }
            }
        }
    }
    spatial_limits(scores, source, 2 * a.len() - width - height, video);
    if source > 0 {
        scores.edge_loss =
            Some(crate::numeric_cast::u64_to_f64(lost) / crate::numeric_cast::u64_to_f64(source));
    }
    if width.max(height) >= 4 {
        scores.ramp_breaks = Some(crate::numeric_cast::usize_to_f64(breaks));
        scores.tile_steps = Some(f64::from(peak_steps));
    }
    lost
}

#[cfg(test)]
mod diagonal_tests {
    use super::luma_gradients;
    use crate::candidate_trace::Scores;

    #[test]
    fn one_column_wide_stair_has_no_neighboring_column() {
        let src: Vec<_> = (0..37u8).map(|y| 100 - y / 2).collect();
        let mut dst = [84; 37];
        dst[..2].fill(100);
        dst[2..18].fill(92);
        let mut scores = Scores::default();
        luma_gradients(&src, &dst, 1, true, &mut scores);
        assert_eq!(scores.tile_steps, Some(0.0));
    }

    #[test]
    fn full_and_partial_rows_keep_cross_tile_edges_and_attenuation() {
        for stride in [1, 19] {
            let src = [24; 35];
            let mut dst = src;
            dst[15 + stride] = 32;
            for len in 0..=16 {
                let row = super::gradient_row(&src, &dst, stride, len);
                assert_eq!(row.original + row.edges + row.lost, 0);
                assert_eq!(row.steps, if len == 16 { 1 << 15 } else { 0 });
                assert_eq!(row.candidate, if len == 16 { 8 } else { 0 });
            }
            let row = super::gradient_row(&dst, &src, stride, 16);
            assert_eq!((row.edges, row.lost, row.steps), (1, 8, 0));
        }
    }

    #[test]
    fn flat_neighbors_across_tile_edges_and_partial_rows() {
        for (width, height) in [(1, 37), (37, 1), (37, 35), (32, 32)] {
            for vertical in [true, false] {
                let (len, lines) = if vertical {
                    (height, width)
                } else {
                    (width, height)
                };
                for edge in [1, 2, 15, 16, 17, 31, 32, 33, len - 1] {
                    let src = vec![100; width * height];
                    let dst: Vec<_> = (0..src.len())
                        .map(|i| {
                            let pos = if vertical { i / width } else { i % width };
                            if pos < edge { 100 } else { 102 }
                        })
                        .collect();
                    let mut scores = Scores::default();
                    luma_gradients(&src, &dst, width, true, &mut scores);
                    let expected = if edge >= 2 && edge + 1 < len {
                        lines
                    } else {
                        0
                    };
                    assert_eq!(
                        scores.ramp_breaks,
                        Some(crate::numeric_cast::usize_to_f64(expected))
                    );
                }
            }
        }
    }

    #[test]
    fn source_texture_tightens_without_weakening_either_profile() {
        for video in [false, true] {
            let mut flat = Scores::default();
            let mut rich = Scores::default();
            super::spatial_limits(&mut flat, 0, 100, video);
            super::spatial_limits(&mut rich, 1800, 100, video);
            assert!(flat.steps_limit < rich.steps_limit && flat.bias_limit < rich.bias_limit);
            assert!(rich.loss_limit < flat.loss_limit);
            for s in [flat, rich] {
                assert!(s.loss_limit.unwrap() <= 0.5);
                assert!(s.bias_limit.unwrap() <= if video { 2.0 } else { 0.75 });
                assert!(s.steps_limit.unwrap() <= if video { 32.0 } else { 16.0 });
            }
        }
    }

    #[test]
    fn diagonal_contours_require_new_sustained_steps() {
        for reverse in [false, true] {
            let source: Vec<u8> = (0..64)
                .flat_map(|y| {
                    (0..64).map(move |x| u8::midpoint(if reverse { 63 - x } else { x }, y))
                })
                .collect();
            let quantized: Vec<u8> = source.iter().map(|v| v / 4 * 4).collect();
            let mut scores = Scores::default();
            luma_gradients(&source, &quantized, 64, false, &mut scores);
            assert!(scores.tile_steps.is_some_and(|steps| steps >= 16.0));
            let mut unchanged = Scores::default();
            luma_gradients(&quantized, &quantized, 64, false, &mut unchanged);
            assert_eq!(unchanged.tile_steps, Some(0.0));
            let mut sparse = source.clone();
            for y in 0..64 {
                if y % 16 < 3 {
                    sparse[y * 64..(y + 1) * 64].copy_from_slice(&quantized[y * 64..(y + 1) * 64]);
                }
            }
            let mut noise = Scores::default();
            luma_gradients(&source, &sparse, 64, false, &mut noise);
            assert_eq!(noise.tile_steps, Some(0.0));
        }
    }
}

const SCALE_WEIGHTS: [f64; 5] = [0.044_8, 0.285_6, 0.300_1, 0.236_3, 0.133_3];

const K1: f64 = crate::constants::SSIM_K1;
const K2: f64 = crate::constants::SSIM_K2;
const L: f64 = crate::constants::MAX_8BIT_VALUE_F64;
/// Wang et al. SSIM stability constants: (`k_i` * L)^2 to avoid
/// division-by-zero in low-contrast regions.
const C1: f64 = (K1 * L) * (K1 * L);
const C2: f64 = (K2 * L) * (K2 * L);

const WINDOW_SIZE: usize = crate::constants::SSIM_WINDOW_SIZE;

fn get_gaussian_window() -> [[f64; WINDOW_SIZE]; WINDOW_SIZE] {
    let sigma = crate::constants::SSIM_GAUSSIAN_SIGMA;
    let mut window = [[0.0f64; WINDOW_SIZE]; WINDOW_SIZE];
    let center = crate::numeric_cast::usize_to_f64(WINDOW_SIZE / 2);
    let mut sum = 0.0_f64;

    for (i, row) in window.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            let x = crate::numeric_cast::usize_to_f64(i) - center;
            let y = crate::numeric_cast::usize_to_f64(j) - center;
            let g = (-(y.mul_add(y, x * x) / (2.0 * sigma * sigma))).exp();
            *cell = g;
            sum += g;
        }
    }
    for row in &mut window {
        for cell in row.iter_mut() {
            *cell /= sum;
        }
    }
    window
}

#[must_use]
/// # Panics
///
/// Panics if the MSE calculation encounters an invalid state (NaN/Inf) during
/// rounding.
pub fn calculate_psnr(original: &DynamicImage, converted: &DynamicImage) -> Option<f64> {
    let (w1, h1) = original.dimensions();
    let (w2, h2) = converted.dimensions();

    if w1 != w2 || h1 != h2 {
        return None;
    }

    let orig_rgb = original.to_rgb8();
    let conv_rgb = converted.to_rgb8();

    let orig_pixels: Vec<_> = orig_rgb.pixels().iter().collect();
    let conv_pixels: Vec<_> = conv_rgb.pixels().iter().collect();

    let mse_sum: f64 = orig_pixels
        .par_iter()
        .zip(conv_pixels.par_iter())
        .map(|(p1, p2)| {
            let r_diff = f64::from(p1[0]) - f64::from(p2[0]);
            let g_diff = f64::from(p1[1]) - f64::from(p2[1]);
            let b_diff = f64::from(p1[2]) - f64::from(p2[2]);
            b_diff.mul_add(b_diff, r_diff.mul_add(r_diff, g_diff * g_diff))
        })
        .sum();

    // Calculate MSE with high precision when available
    let pixel_count = crate::numeric_cast::usize_to_f64(orig_pixels.len());
    let mse = if cfg!(feature = "high-precision") && !cfg!(feature = "ci-static-build") {
        #[cfg(feature = "high-precision")]
        {
            use rug::Integer;
            // mse_sum is a sum of squared differences (f64).
            // Convert to Integer only after summing to avoid heap allocs in loop.
            let mse_sum_u64 =
                match crate::numeric_cast::f64_to_u64_strict(mse_sum.round(), "mse_sum") {
                    Some(v) => v,
                    None => unreachable!(
                        "CRITICAL: MSE sum overflow/NaN in calculate_psnr (mse_sum={})",
                        mse_sum
                    ),
                };
            let mse_sum_int = Integer::from(mse_sum_u64);
            let pixel_count_int = Integer::from(orig_pixels.len());
            let three_int = Integer::from(3);
            let denominator = Rational::from(three_int) * Rational::from(pixel_count_int);
            (Rational::from(mse_sum_int) / denominator).to_f64()
        }
        #[cfg(not(feature = "high-precision"))]
        {
            mse_sum / (3.0 * pixel_count)
        }
    } else {
        mse_sum / (3.0 * pixel_count)
    };

    if crate::numeric_cast::is_effectively_zero(
        mse,
        crate::numeric_cast::FloatContext::Accumulation,
    ) {
        return Some(f64::INFINITY);
    }

    let psnr = 10.0_f64 * (L * L / mse).log10();
    Some(psnr)
}

#[must_use]
/// # Panics
///
/// Panics if the coordinate mapping or pixel accumulation results in a
/// non-finite rational value.
pub fn calculate_ssim(original: &DynamicImage, converted: &DynamicImage) -> Option<f64> {
    let (w1, h1) = original.dimensions();
    let (w2, h2) = converted.dimensions();

    if w1 != w2 || h1 != h2 {
        return None;
    }

    let orig_gray = original.to_luma8();
    let conv_gray = converted.to_luma8();

    let width = crate::numeric_cast::u32_to_usize_strict(w1, "w1")?;
    let height = crate::numeric_cast::u32_to_usize_strict(h1, "h1")?;

    if width < WINDOW_SIZE || height < WINDOW_SIZE {
        return calculate_ssim_simple(&orig_gray, &conv_gray);
    }

    let window = get_gaussian_window();

    let valid_width = width - WINDOW_SIZE + 1;
    let valid_height = height - WINDOW_SIZE + 1;

    let positions: Vec<(usize, usize)> = (0..valid_height)
        .flat_map(|y| (0..valid_width).map(move |x| (x, y)))
        .collect();

    let ssim_sum: f64 = positions
        .par_iter()
        .map(|&(x, y)| calculate_window_ssim(&orig_gray, &conv_gray, x, y, &window).0)
        .sum();

    if positions.is_empty() {
        return None;
    }
    let count = crate::numeric_cast::usize_to_f64(positions.len());
    let count_r = match Rational::from_f64(count) {
        Some(v) => v,
        None => unreachable!(
            "CRITICAL: positions.len() is non-finite in calculate_ssim (count={})",
            count
        ),
    };
    let ssim_sum_r = Rational::from_f64(ssim_sum)?;
    Some((ssim_sum_r / count_r).to_f64())
}

fn calculate_window_ssim(
    orig: &GrayImage,
    conv: &GrayImage,
    x: usize,
    y: usize,
    window: &[[f64; WINDOW_SIZE]; WINDOW_SIZE],
) -> (f64, f64) {
    // Single read of the window to avoid repeated get_pixel (cache-friendly).
    let mut buf_x = [[0.0f64; WINDOW_SIZE]; WINDOW_SIZE];
    let mut buf_y = [[0.0f64; WINDOW_SIZE]; WINDOW_SIZE];
    for (i, row) in window.iter().enumerate() {
        for (j, _) in row.iter().enumerate() {
            let px = x + j;
            let py = y + i;
            // px and py are guaranteed to be within image bounds by the
            // valid_width/valid_height calculation
            let pixel_x = match crate::numeric_cast::usize_to_u32_strict(px, "px") {
                Some(v) => v,
                None => unreachable!(
                    "CRITICAL: px overflow in calculate_window_ssim (px={}, x={}, j={})",
                    px, x, j
                ),
            };
            let pixel_y = match crate::numeric_cast::usize_to_u32_strict(py, "py") {
                Some(v) => v,
                None => unreachable!(
                    "CRITICAL: py overflow in calculate_window_ssim (py={}, y={}, i={})",
                    py, y, i
                ),
            };
            if let Some(r) = buf_x.get_mut(i)
                && let Some(c) = r.get_mut(j)
            {
                *c = f64::from(orig.get_pixel(pixel_x, pixel_y)[0]);
            }
            if let Some(r) = buf_y.get_mut(i)
                && let Some(c) = r.get_mut(j)
            {
                *c = f64::from(conv.get_pixel(pixel_x, pixel_y)[0]);
            }
        }
    }

    let mut mean_x = 0.0_f64;
    let mut mean_y = 0.0_f64;
    for (i, row) in window.iter().enumerate() {
        for (j, &w) in row.iter().enumerate() {
            // Bounds guaranteed: buf_x/buf_y are [WINDOW_SIZE][WINDOW_SIZE],
            // i and j iterate over the same window dimensions.
            mean_x = w.mul_add(buf_x[i][j], mean_x);
            mean_y = w.mul_add(buf_y[i][j], mean_y);
        }
    }

    let mut var_x = 0.0_f64;
    let mut var_y = 0.0_f64;
    let mut cov_xy = 0.0_f64;
    for (i, row) in window.iter().enumerate() {
        for (j, &w) in row.iter().enumerate() {
            let dx = buf_x[i][j] - mean_x;
            let dy = buf_y[i][j] - mean_y;
            var_x = (w * dx).mul_add(dx, var_x);
            var_y = (w * dy).mul_add(dy, var_y);
            cov_xy = (w * dx).mul_add(dy, cov_xy);
        }
    }

    let numerator = (2.0 * mean_x).mul_add(mean_y, C1) * 2.0f64.mul_add(cov_xy, C2);
    let denominator = (mean_x.mul_add(mean_x, mean_y * mean_y) + C1) * (var_x + var_y + C2);

    (
        numerator / denominator,
        2.0f64.mul_add(cov_xy, C2) / (var_x + var_y + C2),
    )
}

/// Diagnostic for the two already decoded 8-bit rasters in the bounded JXL audit.
/// Cover the entire image with Gaussian windows, overlapping at the edges only.
/// The independent per-channel proof still decides acceptance.
pub(super) fn candidate_luma_ssim(
    original: &DynamicImage,
    converted: &DynamicImage,
    scores: &mut crate::candidate_trace::Scores,
) -> Option<(f64, f64)> {
    if original.dimensions() != converted.dimensions()
        || original.color() != converted.color()
        || original.color().bytes_per_pixel() != original.color().channel_count()
    {
        return None;
    }
    let visible = |image: &DynamicImage| {
        let mut gray = image.to_luma8();
        if image.color().has_alpha() {
            let channels = usize::from(image.color().channel_count());
            for (y, pixel) in gray
                .as_mut()
                .iter_mut()
                .zip(image.as_bytes().chunks_exact(channels))
            {
                let alpha = u16::from(pixel[channels - 1]);
                *y = u8::try_from((u16::from(*y) * alpha + 127) / 255).unwrap_or(u8::MAX);
            }
        }
        gray
    };
    let mut a = visible(original);
    let mut b = visible(converted);
    let mut width = usize::try_from(a.width()).ok()?;
    let mut height = usize::try_from(a.height()).ok()?;
    if width == 0 || height == 0 {
        return None;
    }
    luma_gradients(&a, &b, width, false, scores);
    if width < WINDOW_SIZE || height < WINDOW_SIZE {
        return calculate_ssim_simple(&a, &b).map(|s| (s, s));
    }
    let window = get_gaussian_window();
    let starts = |length: usize| {
        (0..length)
            .step_by(WINDOW_SIZE)
            .map(move |i| i.min(length - WINDOW_SIZE))
    };
    let mut full_resolution = None;
    let mut product = 1.0_f64;
    let mut weight_sum = 0.0_f64;
    for (scale, weight) in SCALE_WEIGHTS.into_iter().enumerate() {
        let (mut sum, mut structure, mut min) = (0.0, 0.0, f64::INFINITY);
        for y in starts(height) {
            for x in starts(width) {
                let (score, cs) = calculate_window_ssim(&a, &b, x, y, &window);
                sum += score;
                structure += cs;
                min = min.min(score);
            }
        }
        let count = crate::numeric_cast::usize_to_f64(
            width.div_ceil(WINDOW_SIZE) * height.div_ceil(WINDOW_SIZE),
        );
        if scale == 0 {
            full_resolution = Some((sum / count, min));
        }
        // Pool contrast and structure at every scale, luminance only at the coarsest.
        let last = scale + 1 == SCALE_WEIGHTS.len() || width.min(height) / 2 < WINDOW_SIZE;
        let score = if last { sum } else { structure };
        product *= (score / count).clamp(0.0, 1.0).powf(weight);
        weight_sum += weight;
        if last {
            if scale != 0 {
                scores.ms_ssim = Some(product.powf(1.0 / weight_sum));
            }
            break;
        }
        let half = |g: &GrayImage| image::imageops::thumbnail(g, g.width() / 2, g.height() / 2);
        a = half(&a);
        b = half(&b);
        width /= 2;
        height /= 2;
    }
    full_resolution
}

fn calculate_ssim_simple(orig_gray: &GrayImage, conv_gray: &GrayImage) -> Option<f64> {
    let n_u64 = u64::from(orig_gray.width()) * u64::from(orig_gray.height());
    if n_u64 < 2 {
        return None;
    }

    // Single-pass: compute sum_x, total_sum_y, sum_xx, sum_yy, products_sum_xy (no
    // Vec allocation).
    let mut sum_x: u64 = 0;
    let mut total_sum_y: u64 = 0;
    let mut sum_xx: u64 = 0;
    let mut sum_yy: u64 = 0;
    let mut products_sum_xy: u64 = 0;

    for (p_orig, p_conv) in orig_gray.pixels().iter().zip(conv_gray.pixels()) {
        let x = u64::from(p_orig[0]);
        let y = u64::from(p_conv[0]);
        sum_x += x;
        total_sum_y += y;
        sum_xx += x * x;
        sum_yy += y * y;
        products_sum_xy += x * y;
    }

    #[cfg(not(feature = "high-precision"))]
    let pixel_count_f64 = crate::numeric_cast::u64_to_f64(n_u64);
    #[cfg(not(feature = "high-precision"))]
    let n1_f64 = crate::numeric_cast::u64_to_f64(n_u64 - 1);

    #[cfg(feature = "high-precision")]
    {
        use rug::Integer;
        let n = Rational::from(Integer::from(n_u64));
        let x_total_rational = Rational::from(Integer::from(sum_x));
        let y_accumulated_rat = Rational::from(Integer::from(total_sum_y));
        let xx_sq_sum = Rational::from(Integer::from(sum_xx));
        let yy_sq_sum = Rational::from(Integer::from(sum_yy));
        let xy_cross_sum = Rational::from(Integer::from(products_sum_xy));

        let mean_x = x_total_rational / n.clone();
        let mean_y = y_accumulated_rat / n.clone();
        let n1 = n.clone() - Rational::from(1);

        let var_x = (xx_sq_sum - (n.clone() * mean_x.clone() * mean_x.clone())) / n1.clone();
        let var_y = (yy_sq_sum - (n.clone() * mean_y.clone() * mean_y.clone())) / n1.clone();
        let cov_xy = (xy_cross_sum - (n * mean_x.clone() * mean_y.clone())) / n1;

        let c1_rat = match Rational::from_f64(C1) {
            Some(v) => v,
            None => unreachable!("CRITICAL: C1 stability constant is non-finite (C1={})", C1),
        };
        let c2_rat = match Rational::from_f64(C2) {
            Some(v) => v,
            None => unreachable!("CRITICAL: C2 stability constant is non-finite (C2={})", C2),
        };

        let numerator = (Rational::from(2) * mean_x.clone() * mean_y.clone() + c1_rat.clone())
            * (Rational::from(2) * cov_xy + c2_rat.clone());
        let denominator =
            (mean_x.clone() * mean_x + mean_y.clone() * mean_y + c1_rat) * (var_x + var_y + c2_rat);

        if denominator == 0 {
            return Some(crate::constants::SSIM_DEGENERATE_MATCH_VALUE);
        }
        Some((numerator / denominator).to_f64())
    }

    #[cfg(not(feature = "high-precision"))]
    {
        let mean_x = crate::numeric_cast::u64_to_f64(sum_x) / pixel_count_f64;
        let mean_y = crate::numeric_cast::u64_to_f64(total_sum_y) / pixel_count_f64;

        let x_sq_total_f64 = crate::numeric_cast::u64_to_f64(sum_xx);
        let y_sq_total_f64 = crate::numeric_cast::u64_to_f64(sum_yy);
        let xy_prod_total_f64 = crate::numeric_cast::u64_to_f64(products_sum_xy);

        let var_x = (pixel_count_f64 * mean_x).mul_add(-mean_x, x_sq_total_f64) / n1_f64;
        let var_y = (pixel_count_f64 * mean_y).mul_add(-mean_y, y_sq_total_f64) / n1_f64;
        let cov_xy = (pixel_count_f64 * mean_x).mul_add(-mean_y, xy_prod_total_f64) / n1_f64;

        let numerator = (2.0 * mean_x).mul_add(mean_y, C1) * 2.0f64.mul_add(cov_xy, C2);
        let denominator =
            (mean_x.mul_add(mean_x, mean_y.mul_add(mean_y, C1))) * (var_x + var_y + C2);

        if crate::numeric_cast::is_effectively_zero(
            denominator,
            crate::numeric_cast::FloatContext::Accumulation,
        ) {
            return Some(crate::constants::SSIM_DEGENERATE_MATCH_VALUE);
        }
        Some(numerator / denominator)
    }
}

#[must_use]
/// # Panics
///
/// Panics if internal image resizing fails or if the SSIM calculation
/// encounters an invalid numeric state.
pub fn calculate_ms_ssim(original: &DynamicImage, converted: &DynamicImage) -> Option<f64> {
    let weights = SCALE_WEIGHTS;
    let scales = weights.len();

    let mut orig = original.clone();
    let mut conv = converted.clone();
    let mut ms_ssim = 1.0_f64;
    let mut used_weight_sum = 0.0_f64;

    for (i, &weight) in weights.iter().enumerate().take(scales) {
        let (w, h) = orig.dimensions();
        // WINDOW_SIZE = 11, always fits u32; saturating cast is equivalent.
        let window_u32 = match crate::numeric_cast::usize_to_u32_strict(WINDOW_SIZE, "window_size")
        {
            Some(v) => v,
            None => unreachable!(
                "CRITICAL: WINDOW_SIZE constant overflow in calculate_ms_ssim (WINDOW_SIZE={})",
                WINDOW_SIZE
            ),
        };
        if w < window_u32 || h < window_u32 {
            break;
        }

        if let Some(ssim) = calculate_ssim(&orig, &conv) {
            used_weight_sum += weight;
            ms_ssim *= ssim.powf(weight);
        } else {
            crate::media_conversion_gate::delivery_runtime_batch_audit(
                "delivery_runtime",
                format!("MS-SSIM scale {i} calculation failed (dim: {w}x{h}); metric invalidated"),
            );
            return None; // Honestly invalidate the entire MS-SSIM if a scale fails numerically
        }

        if i < scales - 1 {
            orig = image::DynamicImage::ImageRgba8(image::imageops::resize(
                &orig.to_rgba8(),
                w / 2,
                h / 2,
                image::imageops::FilterType::Lanczos3,
            ));
            conv = image::DynamicImage::ImageRgba8(image::imageops::resize(
                &conv.to_rgba8(),
                w / 2,
                h / 2,
                image::imageops::FilterType::Lanczos3,
            ));
        }
    }

    // Normalize by actual weight sum so result stays in [0, 1] when only a subset
    // of scales run.
    if used_weight_sum < 1e-10_f64 {
        return None;
    }
    Some(ms_ssim.powf(1.0 / used_weight_sum))
}

#[must_use]
pub fn psnr_quality_description(psnr: f64) -> &'static str {
    if psnr.is_infinite() {
        "Identical (lossless)"
    } else if psnr > 50.0 {
        "Excellent - virtually lossless"
    } else if psnr > 40.0 {
        "Very good - minimal visible difference"
    } else if psnr > 35.0 {
        "Good - acceptable quality"
    } else if psnr > 30.0 {
        "Fair - noticeable degradation"
    } else {
        "Poor - significant quality loss"
    }
}

#[must_use]
pub fn ssim_quality_description(ssim: f64) -> &'static str {
    Ssim::clamped(ssim).quality_description()
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::RgbImage;

    #[test]
    fn candidate_ssim_covers_partial_windows_and_respects_visibility() {
        let candidate_luma_ssim = |a: &DynamicImage, b: &DynamicImage| {
            super::candidate_luma_ssim(a, b, &mut crate::candidate_trace::Scores::default())
        };
        let image = |alpha: u8, last: u8| {
            DynamicImage::ImageRgba8(image::RgbaImage::from_fn(23, 15, |x, y| {
                let v = if x >= 20 && y >= 12 { last } else { 80 };
                image::Rgba([v, v, v, alpha])
            }))
        };
        let visible = candidate_luma_ssim(&image(255, 80), &image(255, 81));
        assert!(visible.is_some_and(|(s, min)| s > 0.9 && s < 1.0 && min < s));
        let hidden = candidate_luma_ssim(&image(0, 80), &image(0, 81));
        assert!(
            hidden.is_some_and(|(s, min)| (s - 1.0).abs() < 1e-12 && (min - 1.0).abs() < 1e-12)
        );
        let small = DynamicImage::new_luma8(2, 1);
        assert_eq!(
            candidate_luma_ssim(&small, &small),
            calculate_ssim(&small, &small).map(|s| (s, s))
        );
        assert!(candidate_luma_ssim(&small, &image(255, 80)).is_none());
        let high = DynamicImage::new_rgba16(2, 1);
        assert!(candidate_luma_ssim(&high, &high).is_none());
        let black = DynamicImage::new_rgb8(11, 11);
        let faint_blue =
            DynamicImage::ImageRgb8(RgbImage::from_pixel(11, 11, image::Rgb([0, 0, 1])));
        assert_ne!(black.as_bytes(), faint_blue.as_bytes());
        assert_eq!(
            candidate_luma_ssim(&black, &faint_blue),
            candidate_luma_ssim(&black, &black)
        );
        let white = DynamicImage::ImageRgb8(RgbImage::from_pixel(11, 11, image::Rgb([255; 3])));
        assert_eq!(
            candidate_luma_ssim(&black, &white),
            calculate_ssim(&black, &white).map(|s| (s, s))
        );
    }

    #[test]
    fn test_ssim_quality_description() {
        assert_eq!(ssim_quality_description(1.0), "Identical");
        assert_eq!(ssim_quality_description(0.999), "Identical");
        assert_eq!(
            ssim_quality_description(0.98),
            "Excellent - virtually lossless"
        );
        assert_eq!(
            ssim_quality_description(0.93),
            "Very good - minimal visible difference"
        );
        assert_eq!(ssim_quality_description(0.89), "Good - acceptable quality");
        assert_eq!(
            ssim_quality_description(0.82),
            "Fair - noticeable degradation"
        );
        assert_eq!(
            ssim_quality_description(0.5),
            "Poor - significant quality loss"
        );
    }

    #[test]
    fn test_identical_images() {
        let img1 = DynamicImage::ImageRgb8(RgbImage::from_fn(100, 100, |x, y| {
            image::Rgb([
                crate::numeric_cast::u32_to_u8_strict(x % 256, "pixel_x").unwrap_or_else(|| {
                    unreachable!(
                        "CRITICAL: x % 256 overflow in test_identical_images (x={})",
                        x
                    )
                }),
                crate::numeric_cast::u32_to_u8_strict(y % 256, "pixel_y").unwrap_or_else(|| {
                    unreachable!(
                        "CRITICAL: y % 256 overflow in test_identical_images (y={})",
                        y
                    )
                }),
                128,
            ])
        }));
        let img2 = img1.clone();

        let psnr = calculate_psnr(&img1, &img2);
        assert!(
            psnr.unwrap_or_else(|| {
                unreachable!("CRITICAL: missing metric value (psnr) in test_identical_images")
            })
            .is_infinite()
        );

        let ssim = calculate_ssim(&img1, &img2);
        assert!(
            (ssim.unwrap_or_else(|| {
                unreachable!("CRITICAL: missing metric value (ssim) in test_identical_images")
            }) - 1.0)
                .abs()
                < 0.01_f64
        );
    }

    #[test]
    fn test_gaussian_window() {
        let window = get_gaussian_window();
        let sum: f64 = window.iter().flat_map(|row| row.iter()).sum();
        assert!((sum - 1.0).abs() < 1e-10_f64);
    }

    #[test]
    fn test_different_images() {
        let img1 = DynamicImage::ImageRgb8(RgbImage::from_fn(100, 100, |_, _| {
            image::Rgb([255, 255, 255])
        }));
        let img2 =
            DynamicImage::ImageRgb8(RgbImage::from_fn(100, 100, |_, _| image::Rgb([0, 0, 0])));

        let psnr = calculate_psnr(&img1, &img2);
        assert!(psnr.is_some());
        assert!(
            psnr.unwrap_or_else(|| {
                unreachable!("CRITICAL: missing metric value (psnr) in test_different_images")
            }) < 10.0_f64
        );

        let ssim = calculate_ssim(&img1, &img2);
        assert!(ssim.is_some());
        assert!(
            ssim.unwrap_or_else(|| {
                unreachable!("CRITICAL: missing metric value (ssim) in test_different_images")
            }) < 0.1_f64
        );
    }

    #[test]
    fn test_ssim_different_dimensions_returns_none() {
        let img1 = DynamicImage::ImageRgb8(RgbImage::from_fn(50, 50, |_, _| {
            image::Rgb([128, 128, 128])
        }));
        let img2 = DynamicImage::ImageRgb8(RgbImage::from_fn(60, 60, |_, _| {
            image::Rgb([128, 128, 128])
        }));
        assert!(calculate_ssim(&img1, &img2).is_none());
        assert!(calculate_psnr(&img1, &img2).is_none());
    }

    #[test]
    fn test_ssim_small_image_uses_simple_path() {
        // < 11x11 hits calculate_ssim_simple (unbiased variance path).
        let img1 =
            DynamicImage::ImageRgb8(RgbImage::from_fn(8, 8, |_, _| image::Rgb([100, 100, 100])));
        let img2 =
            DynamicImage::ImageRgb8(RgbImage::from_fn(8, 8, |_, _| image::Rgb([100, 100, 100])));
        let ssim = calculate_ssim(&img1, &img2);
        assert!(ssim.is_some());
        assert!(
            (ssim.unwrap_or_else(|| {
                unreachable!(
                    "CRITICAL: missing metric value (ssim) in \
                     test_ssim_small_image_uses_simple_path"
                )
            }) - 1.0)
                .abs()
                < 0.01_f64,
            "identical 8x8 should give SSIM ≈ 1, got {ssim:?}"
        );
    }

    #[test]
    fn test_ssim_constant_image_equals_one() {
        let img = DynamicImage::ImageRgb8(RgbImage::from_fn(20, 20, |_, _| {
            image::Rgb([255, 255, 255])
        }));
        let ssim = calculate_ssim(&img, &img);
        assert!(ssim.is_some());
        assert!(
            (ssim.unwrap_or_else(|| {
                unreachable!(
                    "CRITICAL: missing metric value (ssim) in test_ssim_constant_image_equals_one"
                )
            }) - 1.0)
                .abs()
                < 1e-6_f64
        );
    }

    #[test]
    fn test_ms_ssim_identical() {
        let img = DynamicImage::ImageRgb8(RgbImage::from_fn(64, 64, |x, y| {
            image::Rgb([
                crate::numeric_cast::u32_to_u8_strict(x.wrapping_add(y) % 256, "pixel_sum")
                    .unwrap_or_else(|| {
                        unreachable!(
                            "CRITICAL: sum % 256 overflow in test_ms_ssim_identical (x={}, y={})",
                            x, y
                        )
                    }),
                128,
                200,
            ])
        }));
        let result = calculate_ms_ssim(&img, &img);
        assert!(result.is_some());
        assert!(
            result.unwrap_or_else(|| {
                unreachable!("CRITICAL: missing metric value (ms_ssim) in test_ms_ssim_identical")
            }) >= 0.99_f64
                && result.unwrap_or_else(|| {
                    unreachable!(
                        "CRITICAL: missing metric value (ms_ssim) in test_ms_ssim_identical"
                    )
                }) <= 1.01_f64
        );
    }

    #[test]
    fn test_ms_ssim_small_image_returns_none() {
        // No scale has size >= 11; used_weight_sum == 0 -> None.
        let img = DynamicImage::ImageRgb8(RgbImage::from_fn(10, 10, |_, _| image::Rgb([0, 0, 0])));
        let result = calculate_ms_ssim(&img, &img);
        assert!(result.is_none());
    }
}
