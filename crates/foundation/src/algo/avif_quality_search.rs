//! AVIF quality-boundary search without encoder, metadata or filesystem ownership.

use crate::exploration_policy::SizePolicy;
use std::collections::BTreeSet;

const COARSE_QUALITY_STEP: u8 = 10;
const MIN_QUALITY: u8 = 0;
pub const AVIF_QUALITY_BINARY_PROBE_BUDGET: usize = 7;
pub const AVIF_HANDOFF_QUALITY_FLOOR: u8 = 75;

/// Find the highest fitting measured quality in a fixed encoder domain.
/// Failed probes are not size evidence. No integer quality is requested twice.
pub fn search_highest_fitting_avif_quality_with<Probe>(
    input_size: u64,
    size_policy: Option<SizePolicy>,
    mut probe: Probe,
) -> (Option<u8>, usize)
where
    Probe: FnMut(u8) -> std::result::Result<u64, String>,
{
    let Some(policy) = size_policy else {
        return (probe(100).is_ok_and(|size| size > 0).then_some(100), 1);
    };
    let mut tested = BTreeSet::new();
    let mut measure = |quality: u8, tested: &mut BTreeSet<u8>| {
        if !tested.insert(quality) {
            return None;
        }
        probe(quality).ok().filter(|&size| size > 0)
    };

    let mut quality = AVIF_HANDOFF_QUALITY_FLOOR;
    let mut upper = 101; // Exclusive sentinel, never passed to avifenc.
    let mut closest_miss = None;
    let mut best = loop {
        match measure(quality, &mut tested) {
            Some(size) if policy.fits(size, input_size) => break Some(quality),
            Some(size) => {
                upper = quality;
                if closest_miss.is_none_or(|miss| (size, quality) < miss) {
                    closest_miss = Some((size, quality));
                }
            }
            None if quality == AVIF_HANDOFF_QUALITY_FLOOR => {
                quality = 100;
                continue;
            }
            None => {}
        }
        if quality == MIN_QUALITY {
            break None;
        }
        quality = quality.saturating_sub(COARSE_QUALITY_STEP);
    };

    if let Some(mut lower) = best {
        for _ in 0..AVIF_QUALITY_BINARY_PROBE_BUDGET {
            let midpoint = lower.midpoint(upper);
            let Some(candidate) = (lower + 1..upper)
                .filter(|q| !tested.contains(q))
                .min_by_key(|q| (q.abs_diff(midpoint), std::cmp::Reverse(*q)))
            else {
                break;
            };
            match measure(candidate, &mut tested) {
                Some(size) if policy.fits(size, input_size) => lower = candidate,
                Some(_) => upper = candidate,
                None => {}
            }
        }
        best = Some(lower);
    }

    // An oversize quantizer can be followed by a smaller stream. Check one
    // full coarse step above the fit, or around the closest miss if none fit.
    let (first, last) = if let Some(q) = best {
        (q + 1, q + COARSE_QUALITY_STEP)
    } else if let Some((_, q)) = closest_miss {
        let first = q.saturating_sub(COARSE_QUALITY_STEP / 2);
        (first, first + COARSE_QUALITY_STEP)
    } else {
        return (None, tested.len());
    };
    for candidate in (first..=last.min(100)).rev() {
        if measure(candidate, &mut tested).is_some_and(|size| policy.fits(size, input_size)) {
            best = Some(candidate);
            break;
        }
    }
    (best, tested.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_finds_boundary_for_monotonic_sizes() {
        let mut probes = Vec::new();
        let (quality, probe_count) = search_highest_fitting_avif_quality_with(
            1_000,
            Some(SizePolicy::StrictlySmaller),
            |quality| {
                probes.push(quality);
                Ok(if quality <= 89 { 900 } else { 1_100 })
            },
        );
        assert_eq!(quality, Some(89));
        assert_eq!(probe_count, probes.len());
        assert_eq!(probes.len(), probes.iter().collect::<BTreeSet<_>>().len());
        assert!((89..=99).all(|q| probes.contains(&q)));
    }

    #[test]
    fn non_monotonic_sizes_recover_a_higher_fitting_quality() {
        let mut probes = Vec::new();
        let (quality, _) = search_highest_fitting_avif_quality_with(
            1_000,
            Some(SizePolicy::StrictlySmaller),
            |quality| {
                probes.push(quality);
                Ok(if quality <= 89 || quality == 95 {
                    900
                } else {
                    1_100
                })
            },
        );
        assert_eq!(quality, Some(95));
        assert_eq!(probes.last(), Some(&95));
    }

    #[test]
    fn agrees_with_exhaustive_search_for_local_inversions_and_failed_probes() {
        for boundary in 0u8..=100 {
            for gain in 0..=COARSE_QUALITY_STEP {
                let spike = boundary.saturating_add(gain).min(100);
                let size = |q| match q {
                    q if q == spike || q <= boundary => Ok(999),
                    q if q == boundary + 1 => Err("no measurement".to_string()),
                    _ => Ok(1_000),
                };
                let expected = (0..=100).rev().find(|&q| size(q).is_ok_and(|s| s < 1_000));
                let mut tested = BTreeSet::new();
                let (quality, count) = search_highest_fitting_avif_quality_with(
                    1_000,
                    Some(SizePolicy::SEARCH_TARGET),
                    |q| {
                        assert!(tested.insert(q));
                        size(q)
                    },
                );
                assert_eq!(quality, expected, "boundary={boundary}, spike={spike}");
                assert_eq!(count, tested.len());
                assert!(
                    count
                        <= 12 + AVIF_QUALITY_BINARY_PROBE_BUDGET + usize::from(COARSE_QUALITY_STEP)
                );
            }
        }
    }

    #[test]
    fn no_coarse_fit_still_checks_the_neighborhood_of_the_closest_miss() {
        let (quality, _) =
            search_highest_fitting_avif_quality_with(1_000, Some(SizePolicy::SEARCH_TARGET), |q| {
                Ok(match q {
                    75 => 1_000,
                    78 => 999,
                    _ => 1_100,
                })
            });
        assert_eq!(quality, Some(78));
    }

    #[test]
    fn failed_probe_does_not_become_an_oversize_boundary() {
        let (quality, _) = search_highest_fitting_avif_quality_with(
            1_000,
            Some(SizePolicy::StrictlySmaller),
            |quality| {
                if quality == 90 {
                    Err("temporary encoder failure".to_string())
                } else {
                    Ok(if quality <= 89 { 900 } else { 1_100 })
                }
            },
        );
        assert_eq!(quality, Some(89));
    }

    #[test]
    fn failed_q75_pivot_falls_back_to_full_avif_search() {
        let mut probes = Vec::new();
        let (quality, _) = search_highest_fitting_avif_quality_with(
            1_000,
            Some(SizePolicy::StrictlySmaller),
            |quality| {
                probes.push(quality);
                if quality == AVIF_HANDOFF_QUALITY_FLOOR {
                    Err("q75 probe failed".to_string())
                } else {
                    Ok(if quality <= 89 { 900 } else { 1_100 })
                }
            },
        );
        assert_eq!(quality, Some(89));
        assert_eq!(&probes[..3], &[75, 100, 90]);
    }

    #[test]
    fn search_exhausts_before_preserving_source() {
        assert_eq!(MIN_QUALITY, 0);
        let (quality, probe_count) = search_highest_fitting_avif_quality_with(
            1_000,
            Some(SizePolicy::StrictlySmaller),
            |_quality| Ok(1_000),
        );
        assert_eq!(quality, None);
        assert_eq!(probe_count, 18);
    }

    #[test]
    fn search_uses_verified_q0_as_emergency_final_fallback() {
        let mut probes = Vec::new();
        let (quality, probe_count) = search_highest_fitting_avif_quality_with(
            1_000,
            Some(SizePolicy::StrictlySmaller),
            |quality| {
                probes.push(quality);
                Ok(if quality == 0 { 900 } else { 1_100 })
            },
        );
        assert_eq!(quality, Some(0));
        assert_eq!(probe_count, probes.len());
        assert!((0..=10).all(|q| probes.contains(&q)));
    }

    #[test]
    fn required_delivery_accepts_verified_oversized_q100_avif() {
        let mut probes = Vec::new();
        let (quality, probe_count) =
            search_highest_fitting_avif_quality_with(1_000, None, |quality| {
                probes.push(quality);
                Ok(1_100)
            });
        assert_eq!(quality, Some(100));
        assert_eq!(probe_count, 1);
        assert_eq!(probes, vec![100]);
    }
}
