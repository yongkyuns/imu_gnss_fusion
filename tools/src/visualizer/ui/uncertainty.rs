//! Marginal uncertainty bands for coordinates with a matching modeled covariance.
//!
//! Sigma series are produced in the coordinate and units of the displayed state.
//! Reference errors, vector magnitudes, and derived motion have no implicit band.

use std::ops::RangeInclusive;
use std::sync::Arc;

use eframe::egui::{self, Color32, Shape};
use egui_plot::{PlotBounds, PlotGeometry, PlotItem, PlotItemBase, PlotPoint, PlotTransform};

use crate::visualizer::model::{PlotData, Trace, trace_time_gap_limit};

use super::state::display_filter_trace_name;
use super::trace_query::{circular_range, wrap_degrees};

const SIGMA_MULTIPLIER: f64 = 3.0;

#[derive(Clone, Copy, Debug, PartialEq)]
struct BandSample {
    t_s: f64,
    lower: f64,
    upper: f64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct BandCacheKey {
    data_revision: u64,
    mean_identity: (usize, usize),
    sigma_identity: (usize, usize),
    visible: [u64; 2],
    max_points: usize,
}

#[derive(Clone)]
struct CachedBand {
    key: BandCacheKey,
    segments: Arc<Vec<Vec<BandSample>>>,
}

/// One mesh per series, rather than convex polygons for a non-convex envelope.
pub(super) struct UncertaintyBand {
    base: PlotItemBase,
    display_name: String,
    segments: Arc<Vec<Vec<BandSample>>>,
    fill: Color32,
}

impl UncertaintyBand {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn for_trace(
        context: &egui::Context,
        trace: &Trace,
        data: &PlotData,
        visible: [f64; 2],
        max_points: usize,
        data_revision: u64,
        display_name: String,
        fill: Color32,
    ) -> Option<Self> {
        let (sigma_name, angular_range) = sigma_channel(&trace.name)?;
        let sigma = data.trace_by_name(sigma_name)?;
        let cache_id = egui::Id::new(("uncertainty-band", &trace.name));
        let key = BandCacheKey {
            data_revision,
            mean_identity: (trace.points.as_ptr() as usize, trace.points.len()),
            sigma_identity: (sigma.points.as_ptr() as usize, sigma.points.len()),
            visible: visible.map(f64::to_bits),
            max_points,
        };
        let cached = context.data(|data| data.get_temp::<CachedBand>(cache_id));
        let segments = if let Some(cached) = cached.filter(|cached| cached.key == key) {
            cached.segments
        } else {
            // A new applied result always changes data_revision, including a
            // same-size rerun that happens to reuse the old Vec allocation.
            let segments = Arc::new(band_segments(
                trace,
                sigma,
                angular_range,
                visible,
                max_points,
            ));
            context.data_mut(|data| {
                data.insert_temp(
                    cache_id,
                    CachedBand {
                        key,
                        segments: Arc::clone(&segments),
                    },
                );
            });
            segments
        };
        (!segments.is_empty()).then(|| Self {
            base: PlotItemBase::new(display_filter_trace_name(&trace.name)),
            display_name,
            segments,
            fill,
        })
    }
}

impl PlotItem for UncertaintyBand {
    fn name(&self) -> &str {
        &self.display_name
    }

    fn shapes(&self, _ui: &egui::Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        let mut mesh = egui::Mesh::default();
        for segment in self.segments.iter() {
            let mut previous = None;
            for sample in segment {
                let lower =
                    transform.position_from_point(&PlotPoint::new(sample.t_s, sample.lower));
                let upper =
                    transform.position_from_point(&PlotPoint::new(sample.t_s, sample.upper));
                // Extreme zoom can overflow screen coordinates even when data
                // coordinates are finite. Never emit or bridge those vertices.
                if !lower.is_finite() || !upper.is_finite() {
                    previous = None;
                    continue;
                }
                let index = mesh.vertices.len() as u32;
                mesh.colored_vertex(lower, self.fill);
                mesh.colored_vertex(upper, self.fill);
                if let Some(prev) = previous {
                    mesh.add_triangle(prev, prev + 1, index);
                    mesh.add_triangle(prev + 1, index + 1, index);
                }
                previous = Some(index);
            }
        }
        if !mesh.indices.is_empty() {
            shapes.push(Shape::mesh(mesh));
        }
    }

    fn initialize(&mut self, _x_range: RangeInclusive<f64>) {}

    fn color(&self) -> Color32 {
        self.fill
    }

    fn allow_hover(&self) -> bool {
        false
    }

    fn geometry(&self) -> PlotGeometry<'_> {
        PlotGeometry::None
    }

    fn bounds(&self) -> PlotBounds {
        let mut bounds = PlotBounds::NOTHING;
        for sample in self.segments.iter().flatten() {
            bounds.extend_with(&PlotPoint::new(sample.t_s, sample.lower));
            bounds.extend_with(&PlotPoint::new(sample.t_s, sample.upper));
        }
        bounds
    }

    fn base(&self) -> &PlotItemBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut PlotItemBase {
        &mut self.base
    }
}

// Deliberately exact associations: a tangent-axis sigma is not an Euler sigma,
// and the covariance of an estimate is not the covariance of its reference error.
pub(super) fn sigma_channel(name: &str) -> Option<(&'static str, Option<[f64; 2]>)> {
    Some(match name {
        "Navigation posN [m]" => ("Navigation position N sigma [m]", None),
        "Navigation posE [m]" => ("Navigation position E sigma [m]", None),
        "Navigation posD [m]" => ("Navigation position D sigma [m]", None),
        "Navigation velN [m/s]" | "Navigation vN [m/s]" => {
            ("Navigation velocity N sigma [m/s]", None)
        }
        "Navigation velE [m/s]" | "Navigation vE [m/s]" => {
            ("Navigation velocity E sigma [m/s]", None)
        }
        "Navigation velD [m/s]" | "Navigation vD [m/s]" => {
            ("Navigation velocity D sigma [m/s]", None)
        }
        "Navigation roll [deg]" => (
            "Navigation car attitude roll sigma [deg]",
            circular_range(name),
        ),
        "Navigation pitch [deg]" => (
            "Navigation car attitude pitch sigma [deg]",
            Some([-90.0, 90.0]),
        ),
        "Navigation yaw [deg]" => (
            "Navigation car attitude yaw sigma [deg]",
            circular_range(name),
        ),
        "Navigation mount roll [deg]" => {
            ("Navigation mount roll sigma [deg]", circular_range(name))
        }
        "Navigation mount pitch [deg]" => {
            ("Navigation mount pitch sigma [deg]", Some([-90.0, 90.0]))
        }
        "Navigation mount yaw [deg]" => ("Navigation mount yaw sigma [deg]", circular_range(name)),
        "Navigation gyro correction X [deg/s]" => {
            ("Navigation gyro correction sigma X [deg/s]", None)
        }
        "Navigation gyro correction Y [deg/s]" => {
            ("Navigation gyro correction sigma Y [deg/s]", None)
        }
        "Navigation gyro correction Z [deg/s]" => {
            ("Navigation gyro correction sigma Z [deg/s]", None)
        }
        "Navigation accelerometer correction X [m/s^2]" => {
            ("Navigation accelerometer correction sigma X [m/s^2]", None)
        }
        "Navigation accelerometer correction Y [m/s^2]" => {
            ("Navigation accelerometer correction sigma Y [m/s^2]", None)
        }
        "Navigation accelerometer correction Z [m/s^2]" => {
            ("Navigation accelerometer correction sigma Z [m/s^2]", None)
        }
        "Navigation GNSS/IMU delay [s]" => ("Navigation GNSS/IMU delay sigma [s]", None),
        "Navigation antenna height [m]" => ("Navigation antenna height sigma [m]", None),
        "Navigation rear-axle distance [m]" => ("Navigation rear-axle distance sigma [m]", None),
        _ => return None,
    })
}

/// Break invalid values and non-increasing time before interpolation or reduction.
fn valid_segments(points: &[[f64; 2]], sigma: bool) -> Vec<&[[f64; 2]]> {
    let mut segments = Vec::new();
    let mut start = 0;
    for (i, point) in points.iter().enumerate() {
        let valid = point[0].is_finite() && point[1].is_finite() && (!sigma || point[1] >= 0.0);
        if !valid || (i > start && point[0] <= points[i - 1][0]) {
            if start < i {
                segments.push(&points[start..i]);
            }
            start = if valid { i } else { i + 1 };
        }
    }
    if start < points.len() {
        segments.push(&points[start..]);
    }
    segments
}

fn bounded_sigma(segments: &[&[[f64; 2]]], t_s: f64, gap_limit: f64) -> Option<(f64, usize)> {
    let segment_id = segments.partition_point(|segment| segment.last().unwrap()[0] < t_s);
    let segment = *segments.get(segment_id)?;
    if t_s < segment.first()?[0] {
        return None;
    }
    let index = segment.partition_point(|point| point[0] < t_s);
    let next = *segment.get(index)?;
    if next[0] == t_s {
        return Some((next[1], segment_id));
    }
    let prev = *segment.get(index.checked_sub(1)?)?;
    if next[0] - prev[0] > gap_limit {
        return None;
    }
    // Independently decimated mean/sigma streams can have different timestamps.
    // Use the larger bracketing sigma rather than invent a narrower local band.
    Some((prev[1].max(next[1]), segment_id))
}

fn bounded_mean(
    segment: &[[f64; 2]],
    t_s: f64,
    gap_limit: f64,
    circular: Option<[f64; 2]>,
) -> Option<f64> {
    let normalize = |value: f64| {
        circular.map_or(value, |[low, high]| {
            low + (value - low).rem_euclid(high - low)
        })
    };
    let index = segment.partition_point(|point| point[0] < t_s);
    let next = *segment.get(index)?;
    if next[0] == t_s {
        return Some(normalize(next[1]));
    }
    let prev = *segment.get(index.checked_sub(1)?)?;
    let dt = next[0] - prev[0];
    if dt > gap_limit {
        return None;
    }
    let delta = if circular.is_some() {
        wrap_degrees(next[1] - prev[1])
    } else {
        next[1] - prev[1]
    };
    if circular.is_some() && delta.abs() >= 180.0 {
        return None;
    }
    Some(normalize(prev[1] + delta * ((t_s - prev[0]) / dt)))
}

fn band_segments(
    mean: &Trace,
    sigma: &Trace,
    angular_range: Option<[f64; 2]>,
    visible: [f64; 2],
    max_points: usize,
) -> Vec<Vec<BandSample>> {
    if max_points < 2 || visible[0] > visible[1] {
        return Vec::new();
    }
    let mean_segments = valid_segments(&mean.points, false);
    let circular = angular_range.filter(|[low, high]| high - low == 360.0);
    let sigma_segments = valid_segments(&sigma.points, true);
    // A timestamp reset makes binary-search matching ambiguous. Suppress a band
    // rather than associating one pass through time with a different pass.
    if [&mean_segments, &sigma_segments].iter().any(|segments| {
        segments
            .windows(2)
            .any(|pair| pair[0].last().unwrap()[0] >= pair[1][0][0])
    }) {
        return Vec::new();
    }
    let mean_gap = trace_time_gap_limit(&mean.points);
    let sigma_gap = trace_time_gap_limit(&sigma.points);
    let mut result = Vec::new();
    for segment in mean_segments {
        let start = segment
            .partition_point(|p| p[0] < visible[0])
            .saturating_sub(1);
        let end = (segment.partition_point(|p| p[0] <= visible[1]) + 1).min(segment.len());
        let visible_mean = &segment[start..end];
        let Some(first) = visible_mean.first() else {
            continue;
        };
        let last = visible_mean.last().unwrap();
        // Independent transport reduction can retain a covariance maximum at
        // a time absent from the mean series. Merge their already ordered
        // visible grids linearly instead of sorting the entire union.
        let mut mean_times = visible_mean.iter().map(|p| p[0]).peekable();
        let mut sigma_times = sigma_segments
            .iter()
            .flat_map(|sigma_segment| {
                let a = sigma_segment.partition_point(|p| p[0] < first[0]);
                let b = sigma_segment.partition_point(|p| p[0] <= last[0]);
                sigma_segment[a..b].iter().map(|p| p[0])
            })
            .peekable();
        let times = std::iter::from_fn(move || {
            match (mean_times.peek().copied(), sigma_times.peek().copied()) {
                (Some(a), Some(b)) if a == b => {
                    sigma_times.next();
                    mean_times.next()
                }
                (Some(a), Some(b)) if a < b => mean_times.next(),
                (Some(_), Some(_)) | (None, Some(_)) => sigma_times.next(),
                (Some(_), None) => mean_times.next(),
                (None, None) => None,
            }
        });
        let mut band = Vec::new();
        let mut previous: Option<([f64; 2], usize)> = None;
        for t_s in times {
            let mean = bounded_mean(segment, t_s, mean_gap, circular);
            let point = [t_s, mean.unwrap_or(f64::NAN)];
            let sample = mean.and_then(|_| bounded_sigma(&sigma_segments, t_s, sigma_gap));
            let valid = sample.filter(|(sigma, _)| {
                let radius = SIGMA_MULTIPLIER * sigma;
                radius.is_finite()
                    && (point[1] - radius).is_finite()
                    && (point[1] + radius).is_finite()
                    && (circular.is_some()
                        || angular_range.is_none_or(|[low, high]| {
                            point[1] - radius > low && point[1] + radius < high
                        }))
            });
            let contiguous = valid.is_some_and(|(_, sigma_id)| {
                previous.is_none_or(|(prev, prev_sigma_id)| {
                    point[0] - prev[0] <= mean_gap
                        && prev_sigma_id == sigma_id
                        && (circular.is_none() || wrap_degrees(point[1] - prev[1]).abs() < 180.0)
                })
            });
            if !contiguous {
                if band.len() >= 2 {
                    result.push(std::mem::take(&mut band));
                } else {
                    band.clear();
                }
            }
            if let Some((sigma, sigma_id)) = valid {
                let radius = if circular.is_some() {
                    (SIGMA_MULTIPLIER * sigma).min(180.0)
                } else {
                    SIGMA_MULTIPLIER * sigma
                };
                band.push(BandSample {
                    t_s: point[0],
                    lower: point[1] - radius,
                    upper: point[1] + radius,
                });
                previous = Some((point, sigma_id));
            } else {
                previous = None;
            }
        }
        if band.len() >= 2 {
            result.push(band);
        }
    }
    // Bound mesh size independently of recording length. Segments remain separate.
    let mut remaining_points: usize = result.iter().map(Vec::len).sum();
    let mut remaining_budget = max_points;
    let reduced: Vec<_> = result
        .into_iter()
        .filter_map(|segment| {
            let len = segment.len();
            let budget = ((len as f64 / remaining_points.max(1) as f64) * remaining_budget as f64)
                .floor() as usize;
            remaining_points -= len;
            let budget = budget.max(2).min(remaining_budget);
            if budget < 2 {
                return None;
            }
            let reduced = reduce_segment(segment, budget);
            remaining_budget -= reduced.len();
            Some(reduced)
        })
        .collect();
    match circular {
        Some(range) => wrap_band_segments(reduced, range),
        None => reduced,
    }
}

/// Clip a periodic ribbon into its displayed angular domain before caching it.
/// The resulting strips use the same mesh path as every other uncertainty band.
fn wrap_band_segments(
    segments: Vec<Vec<BandSample>>,
    [low, high]: [f64; 2],
) -> Vec<Vec<BandSample>> {
    let period = high - low;
    let mut result: Vec<Vec<BandSample>> = Vec::new();
    for segment in segments {
        if segment.iter().all(|sample| sample.lower == sample.upper) {
            continue;
        }
        if segment
            .iter()
            .all(|sample| sample.lower >= low && sample.upper <= high)
            && segment.windows(2).all(|pair| {
                let a_mean = (pair[0].lower + pair[0].upper) * 0.5;
                let b_mean = (pair[1].lower + pair[1].upper) * 0.5;
                (b_mean - a_mean).abs() < period * 0.5
            })
        {
            result.push(segment);
            continue;
        }
        // A half-period radius and shortest-arc step touch at most three strips.
        // Only strips from the preceding pair can continue at this timestamp.
        let mut previous: [Option<usize>; 3] = [None; 3];
        for pair in segment.windows(2) {
            let a = pair[0];
            let mut b = pair[1];
            let a_mean = (a.lower + a.upper) * 0.5;
            let b_mean = (b.lower + b.upper) * 0.5;
            // Shift by an exact whole period, without cancellation residue.
            let shift = -((b_mean - a_mean + period * 0.5) / period).floor() * period;
            b.lower += shift;
            b.upper += shift;
            let first_strip = ((a.lower.min(b.lower) - low) / period).floor() as i32;
            let last_strip = ((a.upper.max(b.upper) - low) / period).floor() as i32;
            let mut next = [None; 3];
            let mut next_count = 0;
            for strip in first_strip..=last_strip {
                let offset = f64::from(strip) * period;
                let (bottom, top) = (low + offset, high + offset);
                let mut from: f64 = 0.0;
                let mut to: f64 = 1.0;
                // Intersect times where upper >= bottom and lower <= top.
                for [v0, v1] in [
                    [a.upper - bottom, b.upper - bottom],
                    [top - a.lower, top - b.lower],
                ] {
                    if v0 < 0.0 && v1 < 0.0 {
                        from = 1.0;
                        to = 0.0;
                        break;
                    }
                    if v0 < 0.0 {
                        from = from.max(-v0 / (v1 - v0));
                    }
                    if v1 < 0.0 {
                        to = to.min(-v0 / (v1 - v0));
                    }
                }
                if from >= to {
                    continue;
                }
                let mut times = [from, to, 0.0, 0.0];
                let mut time_count = 2;
                // Clamped lower/upper edges change slope at these crossings.
                for [v0, v1, boundary] in [[a.lower, b.lower, bottom], [a.upper, b.upper, top]] {
                    if v0 != v1 {
                        let t = (boundary - v0) / (v1 - v0);
                        if t > from && t < to {
                            times[time_count] = t;
                            time_count += 1;
                        }
                    }
                }
                times[..time_count].sort_unstable_by(f64::total_cmp);
                let mut points = [a; 4];
                let mut point_count = 0;
                for (index, &t) in times[..time_count].iter().enumerate() {
                    if index > 0 && t == times[index - 1] {
                        continue;
                    }
                    // Clip original endpoints so adjacent pairs produce exactly
                    // the same boundary sample even when their strip ids change.
                    let (sample, sample_offset) = if t == 0.0 {
                        (a, offset)
                    } else if t == 1.0 {
                        (pair[1], offset - shift)
                    } else {
                        (
                            BandSample {
                                t_s: a.t_s + (b.t_s - a.t_s) * t,
                                lower: a.lower + (b.lower - a.lower) * t,
                                upper: a.upper + (b.upper - a.upper) * t,
                            },
                            offset,
                        )
                    };
                    points[point_count] = BandSample {
                        t_s: sample.t_s,
                        lower: sample
                            .lower
                            .clamp(low + sample_offset, high + sample_offset)
                            - sample_offset,
                        upper: sample
                            .upper
                            .clamp(low + sample_offset, high + sample_offset)
                            - sample_offset,
                    };
                    point_count += 1;
                }
                let points = &points[..point_count];
                if points.iter().all(|sample| sample.lower == sample.upper) {
                    continue;
                }
                let index = if let Some(index) = previous
                    .into_iter()
                    .flatten()
                    .find(|&index| result[index].last() == points.first())
                {
                    result[index].extend_from_slice(&points[1..]);
                    index
                } else {
                    result.push(points.to_vec());
                    result.len() - 1
                };
                next[next_count] = Some(index);
                next_count += 1;
            }
            previous = next;
        }
    }
    result
}

fn reduce_segment(points: Vec<BandSample>, budget: usize) -> Vec<BandSample> {
    if points.len() <= budget {
        return points;
    }
    if budget < 4 {
        return vec![points[0], *points.last().unwrap()];
    }
    let buckets = (budget / 4).max(1);
    let mut reduced = Vec::with_capacity(budget);
    for bucket in 0..buckets {
        let start = bucket * points.len() / buckets;
        let end = (bucket + 1) * points.len() / buckets;
        let indices = start..end;
        let min = indices
            .clone()
            .min_by(|&a, &b| points[a].lower.total_cmp(&points[b].lower))
            .unwrap();
        let max = indices
            .max_by(|&a, &b| points[a].upper.total_cmp(&points[b].upper))
            .unwrap();
        let mut selected = [start, min, max, end - 1];
        selected.sort_unstable();
        for (i, index) in selected.into_iter().enumerate() {
            if i == 0 || selected[i - 1] != index {
                reduced.push(points[index]);
            }
        }
    }
    reduced
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trace(points: &[[f64; 2]]) -> Trace {
        Trace {
            name: String::new(),
            points: points.to_vec(),
        }
    }

    fn position_data(count: usize, dt_s: f64) -> PlotData {
        PlotData {
            navigation_cmp_pos: vec![Trace {
                name: "Navigation posN [m]".to_owned(),
                points: (0..count)
                    .map(|i| [i as f64 * dt_s, i as f64 * 0.01])
                    .collect(),
            }],
            navigation_cov_nonbias: vec![Trace {
                name: "Navigation position N sigma [m]".to_owned(),
                points: (0..count).map(|i| [i as f64 * dt_s, 1.0]).collect(),
            }],
            ..PlotData::default()
        }
    }

    fn cached_position_band(
        context: &egui::Context,
        data: &PlotData,
        revision: u64,
        visible: [f64; 2],
        max_points: usize,
    ) -> UncertaintyBand {
        UncertaintyBand::for_trace(
            context,
            &data.navigation_cmp_pos[0],
            data,
            visible,
            max_points,
            revision,
            "Navigation N".to_owned(),
            Color32::WHITE,
        )
        .unwrap()
    }

    #[test]
    fn unchanged_band_reuses_geometry_but_same_allocation_rerun_invalidates_it() {
        let context = egui::Context::default();
        let mut data = position_data(11, 1.0);
        let first = cached_position_band(&context, &data, 0, [0.0, 10.0], 100);
        let reused = cached_position_band(&context, &data, 0, [0.0, 10.0], 100);
        assert!(Arc::ptr_eq(&first.segments, &reused.segments));

        let allocation = data.navigation_cmp_pos[0].points.as_ptr();
        data.navigation_cmp_pos[0].points[5][1] = 20.0;
        assert_eq!(allocation, data.navigation_cmp_pos[0].points.as_ptr());
        let rerun = cached_position_band(&context, &data, 1, [0.0, 10.0], 100);
        assert!(!Arc::ptr_eq(&first.segments, &rerun.segments));
        let changed = rerun
            .segments
            .iter()
            .flatten()
            .find(|p| p.t_s == 5.0)
            .unwrap();
        assert_eq!((changed.lower, changed.upper), (17.0, 23.0));
    }

    #[test]
    fn zoom_and_point_budget_cannot_reuse_a_different_band_geometry() {
        let context = egui::Context::default();
        let data = position_data(101, 1.0);
        let full = cached_position_band(&context, &data, 0, [0.0, 100.0], 100);
        let zoom = cached_position_band(&context, &data, 0, [40.0, 60.0], 100);
        assert!(!Arc::ptr_eq(&full.segments, &zoom.segments));
        assert_eq!(zoom.segments[0].first().unwrap().t_s, 39.0);
        assert_eq!(zoom.segments[0].last().unwrap().t_s, 61.0);
        let reduced = cached_position_band(&context, &data, 0, [40.0, 60.0], 8);
        assert!(!Arc::ptr_eq(&zoom.segments, &reduced.segments));
        assert!(reduced.segments.iter().map(Vec::len).sum::<usize>() <= 8);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[ignore = "opt-in one-hour 100 Hz band cache timing; run with --release --nocapture"]
    fn uncertainty_cache_one_hour_100hz_timing() {
        use std::hint::black_box;
        use std::time::Instant;

        let context = egui::Context::default();
        let data = position_data(360_000, 0.01);
        let start = Instant::now();
        let first = cached_position_band(&context, &data, 0, [0.0, 3600.0], 2500);
        let cold_ms = start.elapsed().as_secs_f64() * 1000.0;
        let start = Instant::now();
        for _ in 0..100 {
            let band = cached_position_band(&context, &data, 0, [0.0, 3600.0], 2500);
            assert!(Arc::ptr_eq(&first.segments, &band.segments));
            black_box(band);
        }
        let cached_ms = start.elapsed().as_secs_f64() * 10.0;
        let start = Instant::now();
        black_box(cached_position_band(
            &context,
            &data,
            0,
            [1800.0, 1830.0],
            2500,
        ));
        let zoom_ms = start.elapsed().as_secs_f64() * 1000.0;
        println!(
            "360000 samples: cold={cold_ms:.3} ms, cached={cached_ms:.6} ms/call, 30s zoom={zoom_ms:.3} ms"
        );
    }

    #[test]
    fn bands_are_mean_plus_minus_three_sigma_in_matching_units() {
        let mean = trace(&[[0.0, 10.0], [0.5, 11.0], [1.0, 12.0]]);
        let sigma = trace(&[[0.0, 2.0], [0.5, 3.0], [1.0, 4.0]]);
        let bands = band_segments(&mean, &sigma, None, [0.0, 1.0], 100);
        assert_eq!(bands.len(), 1);
        assert_eq!((bands[0][1].lower, bands[0][1].upper), (2.0, 20.0));
        assert_eq!(
            sigma_channel("Navigation gyro correction X [deg/s]")
                .unwrap()
                .0,
            "Navigation gyro correction sigma X [deg/s]"
        );
        assert!(sigma_channel("Navigation vehicle speed [m/s]").is_none());
        assert!(sigma_channel("Navigation roll error [deg]").is_none());
        assert!(sigma_channel("Reference roll [deg]").is_none());
    }

    #[test]
    fn euler_bands_require_the_projected_covariance_of_the_matching_rotation() {
        let named = |name: &str, value| Trace {
            name: name.to_owned(),
            points: vec![[0.0, value], [1.0, value]],
        };
        let context = egui::Context::default();
        let car = named("Navigation roll [deg]", 30.0);
        let mount = named("Navigation mount pitch [deg]", -5.0);
        let mut data = PlotData {
            navigation_cov_nonbias: vec![named("Navigation attitude N sigma [deg]", 40.0)],
            navigation_mount_sigma: vec![named("Navigation mount psi_c Y sigma [deg]", 50.0)],
            ..PlotData::default()
        };
        let band = |mean: &Trace, data: &PlotData, revision| {
            UncertaintyBand::for_trace(
                &context,
                mean,
                data,
                [0.0, 1.0],
                100,
                revision,
                mean.name.clone(),
                Color32::WHITE,
            )
        };
        // The 21-state tangent marginals cannot stand in for Euler uncertainty,
        // even if the component names appear to describe the same axis.
        assert!(band(&car, &data, 0).is_none());
        assert!(band(&mount, &data, 0).is_none());
        data.navigation_cov_nonbias
            .push(named("Navigation car attitude roll sigma [deg]", 0.25));
        data.navigation_mount_sigma
            .push(named("Navigation mount pitch sigma [deg]", 0.5));
        let car_band = band(&car, &data, 1).unwrap();
        let mount_band = band(&mount, &data, 1).unwrap();
        let car_sample = car_band.segments[0][0];
        let mount_sample = mount_band.segments[0][0];
        assert_eq!((car_sample.lower, car_sample.upper), (29.25, 30.75));
        assert_eq!((mount_sample.lower, mount_sample.upper), (-6.5, -3.5));
    }

    #[test]
    fn timing_geometry_and_corrections_use_distinct_channels_in_physical_units() {
        let cases = [
            (
                "Navigation GNSS/IMU delay [s]",
                "Navigation GNSS/IMU delay sigma [s]",
                0.125,
                0.002,
            ),
            (
                "Navigation antenna height [m]",
                "Navigation antenna height sigma [m]",
                1.5,
                0.2,
            ),
            (
                "Navigation rear-axle distance [m]",
                "Navigation rear-axle distance sigma [m]",
                2.5,
                0.4,
            ),
            (
                "Navigation accelerometer correction X [m/s^2]",
                "Navigation accelerometer correction sigma X [m/s^2]",
                0.1,
                0.02,
            ),
            (
                "Navigation gyro correction Z [deg/s]",
                "Navigation gyro correction sigma Z [deg/s]",
                0.5,
                0.1,
            ),
        ];
        let data = PlotData {
            navigation_cov_nonbias: cases
                .iter()
                .rev()
                .map(|(_, name, _, sigma)| Trace {
                    name: (*name).to_owned(),
                    points: vec![[0.0, *sigma], [1.0, *sigma]],
                })
                .collect(),
            ..PlotData::default()
        };
        let context = egui::Context::default();
        for (name, _, value, sigma) in cases {
            let mean = Trace {
                name: name.to_owned(),
                points: vec![[0.0, value], [1.0, value]],
            };
            let band = UncertaintyBand::for_trace(
                &context,
                &mean,
                &data,
                [0.0, 1.0],
                100,
                0,
                name.to_owned(),
                Color32::WHITE,
            )
            .unwrap();
            let sample = band.segments[0][0];
            assert!((sample.lower - (value - 3.0 * sigma)).abs() < 1.0e-12);
            assert!((sample.upper - (value + 3.0 * sigma)).abs() < 1.0e-12);
        }
        assert!(sigma_channel("Navigation mount psi_c X correction [deg/update]").is_none());
        assert!(sigma_channel("Navigation GNSS/IMU delay sigma [s]").is_none());
    }

    #[test]
    fn independent_sampling_uses_bounded_conservative_sigma_without_extrapolation() {
        let sigma = [[1.0, 1.0], [2.0, 2.0], [10.0, 3.0]];
        let segments = valid_segments(&sigma, true);
        assert_eq!(bounded_sigma(&segments, 1.5, 2.0), Some((2.0, 0)));
        assert!(bounded_sigma(&segments, 0.5, 2.0).is_none());
        assert!(bounded_sigma(&segments, 10.5, 2.0).is_none());
        assert!(bounded_sigma(&segments, 6.0, 2.0).is_none());
    }

    #[test]
    fn sparse_two_hour_transport_remains_visible_without_a_wall_clock_ceiling() {
        let mean = trace(
            &(0..2400)
                .map(|i| [i as f64 * 3.0, 10.0])
                .collect::<Vec<_>>(),
        );
        let sigma = trace(&(0..2400).map(|i| [i as f64 * 3.0, 1.0]).collect::<Vec<_>>());
        let bands = band_segments(&mean, &sigma, None, [0.0, 7200.0], 100);
        assert_eq!(bands.len(), 1);
        assert_eq!(bands[0].first().unwrap().t_s, 0.0);
        assert_eq!(bands[0].last().unwrap().t_s, 7197.0);
    }

    #[test]
    fn relative_cadence_limit_still_splits_an_isolated_long_gap() {
        let times = [0.0, 3.0, 6.0, 9.0, 12.0, 60.0, 63.0, 66.0];
        let mean = trace(&times.map(|t| [t, 10.0]));
        let sigma = trace(&times.map(|t| [t, 1.0]));
        let bands = band_segments(&mean, &sigma, None, [0.0, 70.0], 100);
        assert_eq!(bands.iter().map(Vec::len).collect::<Vec<_>>(), [5, 3]);
    }

    #[test]
    fn independent_sampling_keeps_covariance_extrema_between_mean_samples() {
        let mean = trace(&[[0.0, 10.0], [1.0, 12.0]]);
        let sigma = trace(&[[0.0, 0.1], [0.4, 0.1], [0.5, 2.0], [0.6, 0.1], [1.0, 0.1]]);
        let bands = band_segments(&mean, &sigma, None, [0.0, 1.0], 100);
        let peak = bands
            .iter()
            .flatten()
            .find(|sample| sample.t_s == 0.5)
            .unwrap();
        assert_eq!((peak.lower, peak.upper), (5.0, 17.0));
    }

    #[test]
    fn invalid_variance_overflow_and_timestamp_resets_are_not_rendered() {
        let mean = trace(&[[0.0, 10.0], [0.5, 11.0], [1.0, 12.0]]);
        for invalid in [-1.0, f64::INFINITY, f64::MAX] {
            let sigma = trace(&[[0.0, invalid], [0.5, invalid], [1.0, invalid]]);
            assert!(band_segments(&mean, &sigma, None, [0.0, 1.0], 100).is_empty());
        }
        let sigma = trace(&[[0.0, 0.1], [0.5, 0.1], [0.25, 0.1], [1.0, 0.1]]);
        assert!(band_segments(&mean, &sigma, None, [0.0, 1.0], 100).is_empty());
    }

    #[test]
    fn breaks_sigma_gaps_and_draws_periodic_bands_at_their_display_edges() {
        let mean = trace(&[
            [0.0, 0.0],
            [0.5, 1.0],
            [1.0, 2.0],
            [1.5, 3.0],
            [2.0, 4.0],
            [8.0, 5.0],
            [8.5, 6.0],
        ]);
        let sigma = trace(&[
            [0.0, 0.1],
            [0.5, 0.1],
            [1.0, f64::NAN],
            [1.5, 0.1],
            [2.0, 0.1],
            [8.0, 0.1],
            [8.5, 0.1],
        ]);
        let bands = band_segments(&mean, &sigma, None, [0.0, 9.0], 100);
        assert_eq!(bands.iter().map(Vec::len).collect::<Vec<_>>(), [2, 2, 2]);
        let angles = trace(&[[0.0, 170.0], [0.5, 175.0], [1.0, -175.0], [1.5, -170.0]]);
        let sigma = trace(&[[0.0, 0.1], [0.5, 0.1], [1.0, 0.1], [1.5, 0.1]]);
        let bands = band_segments(&angles, &sigma, Some([-180.0, 180.0]), [0.0, 2.0], 100);
        assert!(!bands.is_empty());
        assert!(bands.iter().flatten().all(|sample| sample.lower >= -180.0
            && sample.upper <= 180.0
            && (sample.lower > 160.0 || sample.upper < -160.0)));
        let yaw = trace(&[[0.0, 350.0], [0.5, 355.0], [1.0, 5.0], [1.5, 10.0]]);
        let (_, yaw_range) = sigma_channel("Navigation yaw [deg]").unwrap();
        assert_eq!(yaw_range, Some([0.0, 360.0]));
        let bands = band_segments(&yaw, &sigma, yaw_range, [0.0, 2.0], 100);
        assert!(!bands.is_empty());
        assert!(bands.iter().flatten().all(|sample| sample.lower >= 0.0
            && sample.upper <= 360.0
            && (sample.lower > 340.0 || sample.upper < 20.0)));
    }

    fn band_area(segments: &[Vec<BandSample>]) -> f64 {
        segments
            .iter()
            .flat_map(|segment| segment.windows(2))
            .map(|pair| {
                (pair[1].t_s - pair[0].t_s)
                    * 0.5
                    * ((pair[0].upper - pair[0].lower) + (pair[1].upper - pair[1].lower))
            })
            .sum()
    }

    #[test]
    fn circular_bands_keep_both_sides_of_the_boundary_and_conserve_their_width() {
        for (angles, range) in [
            ([359.0, 1.0], [0.0, 360.0]),
            ([1.0, 359.0], [0.0, 360.0]),
            ([0.0, 0.0], [0.0, 360.0]),
            ([179.0, -179.0], [-180.0, 180.0]),
        ] {
            let mean = trace(&[[0.0, angles[0]], [1.0, angles[1]]]);
            let sigma = trace(&[[0.0, 1.0], [0.5, 1.0], [1.0, 1.0]]);
            let bands = band_segments(&mean, &sigma, Some(range), [0.0, 1.0], 100);
            assert!(
                (band_area(&bands) - 6.0).abs() < 1.0e-9,
                "wrapping must preserve the ±3σ ribbon area"
            );
            assert!(bands.iter().flatten().all(|sample| sample.lower >= range[0]
                && sample.upper <= range[1]
                && sample.upper - sample.lower <= 6.0));
            assert!(
                bands
                    .iter()
                    .flatten()
                    .any(|sample| sample.lower == range[0])
            );
            assert!(
                bands
                    .iter()
                    .flatten()
                    .any(|sample| sample.upper == range[1])
            );
        }
        assert_eq!(
            sigma_channel("Navigation mount yaw [deg]").unwrap().1,
            Some([-180.0, 180.0])
        );
    }

    #[test]
    fn long_boundary_bands_continue_in_two_strips_without_duplicate_samples() {
        let sample_count = 2500;
        let end = (sample_count - 1) as f64;
        let sigma = trace(
            &(0..sample_count)
                .map(|i| [i as f64, 1.0])
                .collect::<Vec<_>>(),
        );
        for range in [[0.0, 360.0], [-180.0, 180.0]] {
            let mean = trace(
                &(0..sample_count)
                    .map(|i| {
                        let angle = 0.2 * (i as f64 * 0.07).sin();
                        [i as f64, range[0] + angle.rem_euclid(360.0)]
                    })
                    .collect::<Vec<_>>(),
            );
            let bands = band_segments(&mean, &sigma, Some(range), [0.0, end], sample_count);
            assert_eq!(bands.len(), 2, "boundary tails must continue across pairs");
            assert!(bands.iter().all(|band| band.len() == sample_count));
            assert!(
                bands
                    .iter()
                    .flatten()
                    .all(|sample| sample.lower >= range[0] && sample.upper <= range[1])
            );
            assert!((band_area(&bands) - 6.0 * end).abs() < 1.0e-8);
        }
    }

    #[test]
    fn in_range_circular_band_reuses_its_sample_buffer() {
        let samples: Vec<_> = (0..2500)
            .map(|i| BandSample {
                t_s: i as f64,
                lower: 10.0,
                upper: 16.0,
            })
            .collect();
        let buffer = samples.as_ptr();
        let bands = wrap_band_segments(vec![samples], [0.0, 360.0]);
        assert_eq!(bands.len(), 1);
        assert_eq!(bands[0].len(), 2500);
        assert_eq!(bands[0].as_ptr(), buffer);
    }

    #[test]
    fn circular_band_covering_every_heading_is_filled_once_and_pitch_is_not_wrapped() {
        let sigma = trace(&[[0.0, 100.0], [1.0, 100.0]]);
        for angles in [[359.0, 1.0], [90.0, 269.0], [269.0, 90.0]] {
            let mean = trace(&[[0.0, angles[0]], [1.0, angles[1]]]);
            let bands = band_segments(&mean, &sigma, Some([0.0, 360.0]), [0.0, 1.0], 100);
            assert!((band_area(&bands) - 360.0).abs() < 1.0e-9);
        }
        let pitch = trace(&[[0.0, 89.0], [1.0, 89.0]]);
        let sigma = trace(&[[0.0, 1.0], [1.0, 1.0]]);
        assert!(band_segments(&pitch, &sigma, Some([-90.0, 90.0]), [0.0, 1.0], 100).is_empty());
    }

    #[test]
    fn reduction_is_bounded_and_retains_envelope_extrema() {
        let mean = Trace {
            name: String::new(),
            points: (0..1000).map(|i| [i as f64 * 0.01, 0.0]).collect(),
        };
        let sigma = Trace {
            name: String::new(),
            points: (0..1000)
                .map(|i| [i as f64 * 0.01, if i == 501 { 10.0 } else { 1.0 }])
                .collect(),
        };
        let bands = band_segments(&mean, &sigma, None, [0.0, 10.0], 32);
        assert!(bands.iter().map(Vec::len).sum::<usize>() <= 32);
        assert!(bands[0].iter().any(|sample| sample.upper == 30.0));
    }
}
