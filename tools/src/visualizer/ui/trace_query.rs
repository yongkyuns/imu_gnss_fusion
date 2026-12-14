//! Pure trace lookup, filtering, interpolation, and UI-derived trace helpers.

use crate::visualizer::model::{PlotData, Trace, trace_time_gap_limit};

/// Display domains for periodic Euler coordinates. Pitch, errors, and sigmas
/// are not periodic trace values.
pub(super) fn circular_range(name: &str) -> Option<[f64; 2]> {
    let coordinate = ["Navigation ", "Reference ", "Synthetic truth "]
        .into_iter()
        .find_map(|prefix| name.strip_prefix(prefix))?;
    match coordinate {
        "yaw [deg]" => Some([0.0, 360.0]),
        "roll [deg]" | "mount roll [deg]" | "mount yaw [deg]" => Some([-180.0, 180.0]),
        _ => None,
    }
}

pub(super) fn sample_trace_at(trace: &Trace, t_s: f64) -> Option<f64> {
    sample_trace_with_gap(trace, t_s, f64::INFINITY)
}

fn sample_trace_with_gap(trace: &Trace, t_s: f64, gap_limit: f64) -> Option<f64> {
    if !t_s.is_finite() || trace.points.is_empty() {
        return None;
    }
    let points = &trace.points;
    let idx = points.partition_point(|p| p[0] < t_s);
    let b = *points.get(idx)?;
    if !b[0].is_finite() || !b[1].is_finite() {
        return None;
    }
    let range = circular_range(&trace.name);
    let normalize = |value: f64| match range {
        Some([start, end]) => start + (value - start).rem_euclid(end - start),
        None => value,
    };
    if b[0] == t_s {
        return Some(normalize(b[1]));
    }
    let a = *points.get(idx.checked_sub(1)?)?;
    let dt = b[0] - a[0];
    if !a[0].is_finite()
        || !a[1].is_finite()
        || !dt.is_finite()
        || dt <= 0.0
        || dt > gap_limit
        || t_s <= a[0]
        || t_s >= b[0]
    {
        return None;
    }
    let start = normalize(a[1]);
    let delta = if range.is_some() {
        wrap_degrees(normalize(b[1]) - start)
    } else {
        b[1] - start
    };
    let value = normalize(start + ((t_s - a[0]) / dt) * delta);
    value.is_finite().then_some(value)
}

pub(super) fn find_trace_exact<'a>(traces: &'a [Trace], name: &str) -> Option<&'a Trace> {
    traces.iter().find(|trace| trace.name == name)
}

pub(super) fn trace_refs(traces: &[Trace]) -> Vec<&Trace> {
    traces.iter().filter(|t| !t.points.is_empty()).collect()
}

pub(super) fn concat_trace_refs<const N: usize>(groups: [&[Trace]; N]) -> Vec<&Trace> {
    let mut out = Vec::new();
    for group in groups {
        for trace in group {
            if trace.points.is_empty() || out.iter().any(|t: &&Trace| t.name == trace.name) {
                continue;
            }
            out.push(trace);
        }
    }
    out
}

pub(super) fn concat_trace_refs_matching<'a, const N: usize>(
    groups: [&'a [Trace]; N],
    tokens: &[&str],
) -> Vec<&'a Trace> {
    let mut out = Vec::new();
    for group in groups {
        for trace in group {
            if trace.points.is_empty()
                || !tokens.iter().any(|token| trace.name.contains(token))
                || out.iter().any(|t: &&Trace| t.name == trace.name)
            {
                continue;
            }
            out.push(trace);
        }
    }
    out
}

pub(super) fn trace_time_range<'a>(
    traces: impl IntoIterator<Item = &'a Trace>,
) -> Option<(f64, f64)> {
    traces
        .into_iter()
        .filter_map(|trace| {
            let start = trace
                .points
                .iter()
                .find_map(|p| p[0].is_finite().then_some(p[0]))?;
            let end = trace
                .points
                .iter()
                .rev()
                .find_map(|p| p[0].is_finite().then_some(p[0]))?;
            Some((start.min(end), start.max(end)))
        })
        .fold(None, |range, (start, end)| match range {
            Some((min_t, max_t)) => Some((f64::min(min_t, start), f64::max(max_t, end))),
            None => Some((start, end)),
        })
}

pub(super) fn mount_estimate_reference_traces<'a>(
    data: &'a PlotData,
    filter: &str,
    axis: &str,
) -> Option<(&'a Trace, &'a Trace)> {
    let estimate = match filter {
        "Navigation" => find_trace_exact(
            &data.navigation_misalignment,
            &format!("Navigation mount {axis} [deg]"),
        ),
        _ => None,
    }?;
    let reference_name = format!("Reference mount {axis} [deg]");
    let reference = find_trace_exact(&data.navigation_misalignment, &reference_name)?;
    Some((estimate, reference))
}

pub(super) fn vehicle_body_velocity_traces(data: &PlotData) -> Vec<Trace> {
    let velocity_groups = [data.navigation_cmp_vel.as_slice()];
    let attitude_groups = [
        data.navigation_cmp_att.as_slice(),
        data.orientation.as_slice(),
    ];
    [
        BodyVelocityTraceSpec {
            label: "Reference",
            vel_n_names: &["Reference velN [m/s]", "Synthetic truth vN [m/s]"],
            vel_e_names: &["Reference velE [m/s]", "Synthetic truth vE [m/s]"],
            vel_d_names: &["Reference velD [m/s]", "Synthetic truth vD [m/s]"],
            roll_names: &["Reference roll [deg]", "Synthetic truth roll [deg]"],
            pitch_names: &["Reference pitch [deg]", "Synthetic truth pitch [deg]"],
            yaw_names: &["Reference yaw [deg]", "Synthetic truth yaw [deg]"],
        },
        BodyVelocityTraceSpec {
            label: "Navigation",
            vel_n_names: &["Navigation velN [m/s]", "Navigation vN [m/s]"],
            vel_e_names: &["Navigation velE [m/s]", "Navigation vE [m/s]"],
            vel_d_names: &["Navigation velD [m/s]", "Navigation vD [m/s]"],
            roll_names: &["Navigation roll [deg]"],
            pitch_names: &["Navigation pitch [deg]"],
            yaw_names: &["Navigation yaw [deg]"],
        },
    ]
    .into_iter()
    .flat_map(|spec| body_velocity_trace_set(spec, &velocity_groups, &attitude_groups))
    .collect()
}

struct BodyVelocityTraceSpec<'a> {
    label: &'static str,
    vel_n_names: &'a [&'static str],
    vel_e_names: &'a [&'static str],
    vel_d_names: &'a [&'static str],
    roll_names: &'a [&'static str],
    pitch_names: &'a [&'static str],
    yaw_names: &'a [&'static str],
}

fn body_velocity_trace_set(
    spec: BodyVelocityTraceSpec<'_>,
    velocity_groups: &[&[Trace]],
    attitude_groups: &[&[Trace]],
) -> Vec<Trace> {
    let Some(vel_n) = find_trace_by_names(velocity_groups, spec.vel_n_names) else {
        return Vec::new();
    };
    let Some(vel_e) = find_trace_by_names(velocity_groups, spec.vel_e_names) else {
        return Vec::new();
    };
    let Some(vel_d) = find_trace_by_names(velocity_groups, spec.vel_d_names) else {
        return Vec::new();
    };
    let Some(roll) = find_trace_by_names(attitude_groups, spec.roll_names) else {
        return Vec::new();
    };
    let Some(pitch) = find_trace_by_names(attitude_groups, spec.pitch_names) else {
        return Vec::new();
    };
    let Some(yaw) = find_trace_by_names(attitude_groups, spec.yaw_names) else {
        return Vec::new();
    };

    let mut longitudinal = Vec::with_capacity(vel_n.points.len());
    let mut lateral = Vec::with_capacity(vel_n.points.len());
    let mut vertical = Vec::with_capacity(vel_n.points.len());
    let sources =
        [vel_e, vel_d, roll, pitch, yaw].map(|trace| (trace, trace_time_gap_limit(&trace.points)));
    let mut has_values = false;
    for p in &vel_n.points {
        let t_s = p[0];
        let mut body = [f64::NAN; 3];
        if t_s.is_finite()
            && p[1].is_finite()
            && let [
                Some(ve),
                Some(vd),
                Some(roll_deg),
                Some(pitch_deg),
                Some(yaw_deg),
            ] = sources.map(|(trace, gap)| sample_trace_with_gap(trace, t_s, gap))
        {
            body = ned_velocity_to_vehicle_body([p[1], ve, vd], roll_deg, pitch_deg, yaw_deg);
            if body.iter().any(|value| !value.is_finite()) {
                body = [f64::NAN; 3];
            }
        }
        has_values |= body[0].is_finite();
        longitudinal.push([t_s, body[0]]);
        lateral.push([t_s, body[1]]);
        vertical.push([t_s, body[2]]);
    }
    if !has_values {
        return Vec::new();
    }
    [
        Trace {
            name: format!("{} longitudinal [m/s]", spec.label),
            points: longitudinal,
        },
        Trace {
            name: format!("{} lateral [m/s]", spec.label),
            points: lateral,
        },
        Trace {
            name: format!("{} vertical [m/s]", spec.label),
            points: vertical,
        },
    ]
    .into_iter()
    .collect()
}

fn find_trace_by_names<'a>(groups: &[&'a [Trace]], names: &[&str]) -> Option<&'a Trace> {
    groups
        .iter()
        .find_map(|group| names.iter().find_map(|name| find_trace_exact(group, name)))
}

fn ned_velocity_to_vehicle_body(
    vel_ned_mps: [f64; 3],
    roll_deg: f64,
    pitch_deg: f64,
    yaw_deg: f64,
) -> [f64; 3] {
    let (sr, cr) = roll_deg.to_radians().sin_cos();
    let (sp, cp) = pitch_deg.to_radians().sin_cos();
    let (sy, cy) = yaw_deg.to_radians().sin_cos();

    let c_nb = [
        [cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy],
        [cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy],
        [-sp, sr * cp, cr * cp],
    ];
    [
        c_nb[0][0] * vel_ned_mps[0] + c_nb[1][0] * vel_ned_mps[1] + c_nb[2][0] * vel_ned_mps[2],
        c_nb[0][1] * vel_ned_mps[0] + c_nb[1][1] * vel_ned_mps[1] + c_nb[2][1] * vel_ned_mps[2],
        c_nb[0][2] * vel_ned_mps[0] + c_nb[1][2] * vel_ned_mps[1] + c_nb[2][2] * vel_ned_mps[2],
    ]
}

pub(super) fn attitude_error_traces(data: &PlotData, axis: &str) -> Vec<Trace> {
    let Some(reference) = reference_attitude_trace(data, axis) else {
        return Vec::new();
    };
    [(
        "Navigation",
        find_trace_exact(
            &data.navigation_cmp_att,
            &format!("Navigation {axis} [deg]"),
        ),
    )]
    .into_iter()
    .filter_map(|(system, estimate)| {
        estimate.and_then(|estimate| attitude_error_trace(system, axis, estimate, reference))
    })
    .collect()
}

fn reference_attitude_trace<'a>(data: &'a PlotData, axis: &str) -> Option<&'a Trace> {
    let reference_name = format!("Reference {axis} [deg]");
    let synthetic_name = format!("Synthetic truth {axis} [deg]");
    [
        data.navigation_cmp_att.as_slice(),
        data.orientation.as_slice(),
    ]
    .into_iter()
    .find_map(|group| {
        find_trace_exact(group, &reference_name)
            .or_else(|| find_trace_exact(group, &synthetic_name))
    })
}

fn attitude_error_trace(
    system: &str,
    axis: &str,
    estimate: &Trace,
    reference: &Trace,
) -> Option<Trace> {
    let reference_gap = trace_time_gap_limit(&reference.points);
    let mut finite_points = 0;
    let points: Vec<[f64; 2]> = estimate
        .points
        .iter()
        .map(|p| {
            let [t_s, estimate_deg] = *p;
            let error = if t_s.is_finite() && estimate_deg.is_finite() {
                sample_trace_with_gap(reference, t_s, reference_gap)
                    .map(|reference_deg| wrap_degrees(estimate_deg - reference_deg))
                    .filter(|error| error.is_finite())
            } else {
                None
            };
            finite_points += usize::from(error.is_some());
            [t_s, error.unwrap_or(f64::NAN)]
        })
        .collect();
    (finite_points >= 2).then(|| Trace {
        name: format!("{system} {axis} error [deg]"),
        points,
    })
}

pub(super) fn wrap_degrees(value: f64) -> f64 {
    (value + 180.0).rem_euclid(360.0) - 180.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trace(name: &str, points: &[[f64; 2]]) -> Trace {
        Trace {
            name: name.into(),
            points: points.to_vec(),
        }
    }

    #[test]
    fn circular_domains_match_only_periodic_state_coordinates() {
        for source in ["Navigation", "Reference", "Synthetic truth"] {
            assert_eq!(
                circular_range(&format!("{source} yaw [deg]")),
                Some([0.0, 360.0])
            );
            for coordinate in ["roll", "mount roll", "mount yaw"] {
                assert_eq!(
                    circular_range(&format!("{source} {coordinate} [deg]")),
                    Some([-180.0, 180.0])
                );
            }
            for coordinate in ["pitch", "mount pitch", "yaw error", "mount yaw sigma"] {
                assert_eq!(
                    circular_range(&format!("{source} {coordinate} [deg]")),
                    None
                );
            }
        }
    }

    #[test]
    fn interpolation_takes_the_short_arc_only_for_periodic_coordinates() {
        let heading = trace("Reference yaw [deg]", &[[0.0, 359.0], [2.0, 1.0]]);
        assert_eq!(sample_trace_at(&heading, 1.0), Some(0.0));
        let mount = trace("Navigation mount yaw [deg]", &[[0.0, 179.0], [2.0, -179.0]]);
        assert_eq!(sample_trace_at(&mount, 1.0), Some(-180.0));
        let pitch = trace("Navigation pitch [deg]", &[[0.0, 89.0], [2.0, -89.0]]);
        assert_eq!(sample_trace_at(&pitch, 1.0), Some(0.0));
        let scalar = trace("Speed [m/s]", &[[0.0, 359.0], [2.0, 1.0]]);
        assert_eq!(sample_trace_at(&scalar, 1.0), Some(180.0));
    }

    #[test]
    fn interpolation_does_not_extrapolate_or_bridge_nonfinite_samples() {
        let values = trace("Speed [m/s]", &[[1.0, 2.0], [2.0, f64::NAN], [3.0, 6.0]]);
        assert_eq!(sample_trace_at(&values, 0.0), None);
        assert_eq!(sample_trace_at(&values, 1.0), Some(2.0));
        assert_eq!(sample_trace_at(&values, 1.5), None);
        assert_eq!(sample_trace_at(&values, 2.0), None);
        assert_eq!(sample_trace_at(&values, 2.5), None);
        assert_eq!(sample_trace_at(&values, 3.0), Some(6.0));
        assert_eq!(sample_trace_at(&values, 4.0), None);
        assert_eq!(sample_trace_at(&values, f64::NAN), None);
    }

    #[test]
    fn heading_errors_use_short_arc_reference_and_its_actual_coverage() {
        let estimate = trace(
            "Navigation yaw [deg]",
            &[
                [0.0, 359.0],
                [1.0, 359.0],
                [2.0, 0.0],
                [3.0, 1.0],
                [4.0, 1.0],
            ],
        );
        let reference = trace("Reference yaw [deg]", &[[1.0, 359.0], [3.0, 1.0]]);
        let errors = attitude_error_trace("Navigation", "yaw", &estimate, &reference).unwrap();
        assert!(errors.points[0][1].is_nan());
        assert_eq!(&errors.points[1..4], &[[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]);
        assert!(errors.points[4][1].is_nan());
    }

    #[test]
    fn heading_errors_preserve_explicit_and_missing_reference_gaps() {
        let estimate = trace(
            "Navigation yaw [deg]",
            &[
                [0.0, 0.0],
                [0.5, 0.0],
                [1.0, 0.0],
                [2.0, 0.0],
                [6.0, 0.0],
                [10.0, 0.0],
                [11.0, 0.0],
            ],
        );
        let reference = trace(
            "Reference yaw [deg]",
            &[
                [0.0, 0.0],
                [1.0, f64::NAN],
                [2.0, 0.0],
                [3.0, 0.0],
                [10.0, 0.0],
                [11.0, 0.0],
            ],
        );
        let errors = attitude_error_trace("Navigation", "yaw", &estimate, &reference).unwrap();
        for index in [1, 2, 4] {
            assert!(errors.points[index][1].is_nan());
        }
        for index in [0, 3, 5, 6] {
            assert_eq!(errors.points[index][1], 0.0);
        }
    }

    #[test]
    fn body_velocity_uses_circular_heading_and_preserves_missing_coverage() {
        let data = PlotData {
            navigation_cmp_vel: vec![
                trace(
                    "Navigation vN [m/s]",
                    &[[0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [3.0, 1.0], [4.0, 1.0]],
                ),
                trace("Navigation vE [m/s]", &[[0.0, 0.0], [4.0, 0.0]]),
                trace("Navigation vD [m/s]", &[[0.0, 0.0], [4.0, 0.0]]),
            ],
            navigation_cmp_att: vec![
                trace("Navigation roll [deg]", &[[0.0, 0.0], [4.0, 0.0]]),
                trace("Navigation pitch [deg]", &[[0.0, 0.0], [4.0, 0.0]]),
                trace("Navigation yaw [deg]", &[[1.0, 359.0], [3.0, 1.0]]),
            ],
            ..PlotData::default()
        };
        let body = vehicle_body_velocity_traces(&data);
        assert_eq!(body.len(), 3);
        for component in &body {
            assert!(component.points[0][1].is_nan());
            assert!(component.points[4][1].is_nan());
        }
        assert_eq!(body[0].points[2], [2.0, 1.0]);
        assert_eq!(body[1].points[2], [2.0, 0.0]);
        assert_eq!(body[2].points[2], [2.0, 0.0]);
    }
}
