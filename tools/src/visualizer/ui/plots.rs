//! Reusable egui plot sections, overview tiles, decimation, shared cursor, and log axis handling.

use eframe::egui;
use egui_plot::{
    AxisHints, ColorConflictHandling, GridInput, GridMark, Legend, LegendGrouping, Line, LineStyle,
    Plot, PlotPoint, PlotPoints, Points, VLine, uniform_grid_spacer,
};

use crate::visualizer::model::{PlotData, Trace};

use super::colors::{event_marker_color, shared_cursor_color, trace_color, uncertainty_fill};
use super::orthogonal::{OrthogonalViewKind, draw_orthogonal_views_popup};
use super::state::{TraceVisibility, display_filter_trace_name, is_reference_trace_name};
use super::trace_query::trace_time_range;
use super::uncertainty::UncertaintyBand;

const TIME_SERIES_PLOT_HEIGHT: f32 = 200.0;
const PLOT_GRID_MIN_SPACING_PX: f32 = 14.0;
// Grid opacity is independent of tick-label spacing. Keep ordinary 50–100 px
// guides quiet while preserving readable axis values at the same true scale.
const PLOT_GRID_MAX_SPACING_PX: f32 = 3200.0;
const PLOT_X_LABEL_SPACING: egui::emath::Rangef = egui::emath::Rangef {
    min: 64.0,
    max: 80.0,
};
const PLOT_Y_LABEL_SPACING: egui::emath::Rangef = egui::emath::Rangef {
    min: 24.0,
    max: 32.0,
};
#[cfg(target_arch = "wasm32")]
const TIME_SERIES_PLOT_FRAME_PADDING: f32 = 26.0;

pub(super) fn time_series_plot_id(title: &str) -> egui::Id {
    // Keep the same view bounds when a selected plot moves to another layout.
    egui::Id::new(("time_series_plot", title))
}

#[derive(Clone, Copy)]
pub(super) struct PlotRenderOptions<'a> {
    pub(super) max_points_per_trace: usize,
    pub(super) data_revision: u64,
    pub(super) pinned_cursor_t_s: Option<f64>,
    pub(super) uncertainty_data: Option<&'a PlotData>,
    pub(super) time_range: Option<[f64; 2]>,
    pub(super) time_range_revision: u64,
    pub(super) plot_height: Option<f32>,
}

pub(super) struct PlotSpec<'a> {
    title: &'static str,
    traces: Vec<&'a Trace>,
    ghost_traces: Vec<&'a Trace>,
    show_legend: bool,
    y_axis: PlotYAxis,
    interaction: PlotInteraction,
}

pub(super) struct PlotSection<'a> {
    title: Option<&'static str>,
    default_open: bool,
    plots: Vec<PlotSpec<'a>>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum PlotEventMarkerEdge {
    Point,
    SegmentStart,
    SegmentEnd,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct PlotEventMarker {
    pub(super) kind: String,
    pub(super) t_s: f64,
    pub(super) edge: PlotEventMarkerEdge,
}

#[derive(Clone, Copy)]
pub(super) enum PlotInteraction {
    None,
    OrthogonalPopup {
        title: &'static str,
        kind: OrthogonalViewKind,
    },
}

#[derive(Clone, Copy)]
enum PlotYAxis {
    Linear,
    Log10 {
        floor: f64,
        unit: Option<&'static str>,
    },
}

impl<'a> PlotSpec<'a> {
    pub(super) fn with_interaction(mut self, interaction: PlotInteraction) -> Self {
        self.interaction = interaction;
        self
    }

    pub(super) fn with_log_y(mut self, floor: f64, unit: Option<&'static str>) -> Self {
        self.y_axis = PlotYAxis::Log10 { floor, unit };
        self
    }

    pub(super) fn with_ghost_traces(mut self, ghost_traces: Vec<&'a Trace>) -> Self {
        self.ghost_traces = ghost_traces;
        self
    }
}

pub(super) fn plot_section<'a>(
    title: &'static str,
    default_open: bool,
    plots: Vec<PlotSpec<'a>>,
) -> PlotSection<'a> {
    PlotSection {
        title: Some(title),
        default_open,
        plots,
    }
}

pub(super) fn subtle_plot_grid_spacing() -> egui::emath::Rangef {
    egui::emath::Rangef::new(PLOT_GRID_MIN_SPACING_PX, PLOT_GRID_MAX_SPACING_PX)
}

pub(super) fn subdued_plot_grid_marks(input: GridInput) -> Vec<GridMark> {
    if !input.base_step_size.is_finite()
        || input.base_step_size <= 0.0
        || !input.bounds.0.is_finite()
        || !input.bounds.1.is_finite()
        || input.bounds.0 >= input.bounds.1
    {
        return Vec::new();
    }
    let decade = 10.0_f64.powf(input.base_step_size.log10().floor());
    let scaled_step = input.base_step_size / decade;
    // Nested 1–2–5 tiers keep all visible labels on a uniform lattice.
    // The coarsest tier is always at least 5 × the requested base spacing,
    // so even a narrow dock has marks beyond the X-label visibility threshold.
    let steps = if scaled_step < 2.0 {
        [1.0, 5.0, 10.0]
    } else if scaled_step < 5.0 {
        [2.0, 10.0, 50.0]
    } else {
        [5.0, 10.0, 50.0]
    }
    .map(|step| step * decade);
    if steps.iter().any(|step| !step.is_finite() || *step <= 0.0) {
        return Vec::new();
    }
    // Axis labels also use step_size to decide visibility. Keep it truthful;
    // soften grid lines through grid_spacing, independently of label spacing.
    uniform_grid_spacer(move |_| steps)(input)
}

fn format_linear_axis_tick(mark: GridMark) -> String {
    let precision = (-mark.step_size.log10().floor()).clamp(0.0, 12.0) as usize;
    let value = if mark.value.abs() < mark.step_size * 1.0e-8 {
        0.0
    } else {
        mark.value
    };
    format!("{value:.precision$}")
}

pub(super) fn plot_spec<'a>(
    title: &'static str,
    traces: Vec<&'a Trace>,
    show_legend: bool,
) -> PlotSpec<'a> {
    PlotSpec {
        title,
        traces,
        ghost_traces: Vec::new(),
        show_legend,
        y_axis: PlotYAxis::Linear,
        interaction: PlotInteraction::None,
    }
}

pub(super) fn draw_plot_spec_with_cursor_time(
    ui: &mut egui::Ui,
    spec: &PlotSpec<'_>,
    render: PlotRenderOptions<'_>,
    cursor_t_s: Option<f64>,
    ghost_data: Option<&PlotData>,
    event_markers: &[PlotEventMarker],
) -> Option<f64> {
    draw_plot_spec_with_title_label(
        ui,
        spec,
        render,
        cursor_t_s,
        true,
        ghost_data,
        event_markers,
    )
}

/// Non-collapsible plot body for a workspace tile with its own title/actions.
pub(super) fn draw_workspace_plot_spec(
    ui: &mut egui::Ui,
    spec: &PlotSpec<'_>,
    render: PlotRenderOptions<'_>,
    cursor_t_s: Option<f64>,
    ghost_data: Option<&PlotData>,
    event_markers: &[PlotEventMarker],
) -> Option<f64> {
    draw_plot_spec_with_title_label(
        ui,
        spec,
        render,
        cursor_t_s,
        false,
        ghost_data,
        event_markers,
    )
}

pub(super) fn page_header(ui: &mut egui::Ui, title: &str, _subtitle: &str) {
    ui.heading(title);
    ui.add_space(6.0);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn draw_analysis_sections_page(
    ui: &mut egui::Ui,
    title: &str,
    subtitle: &str,
    sections: Vec<PlotSection<'_>>,
    render: PlotRenderOptions<'_>,
    visibility: TraceVisibility,
    cursor_t_s: Option<f64>,
    ghost_data: Option<&PlotData>,
    event_markers: &[PlotEventMarker],
) -> Option<f64> {
    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            let mut hovered_t_s = None;
            page_header(ui, title, subtitle);
            let sections: Vec<PlotSection<'_>> = sections
                .into_iter()
                .filter_map(|mut section| {
                    section.plots = filter_visible_plots(section.plots, visibility);
                    (!section.plots.is_empty()).then_some(section)
                })
                .collect();
            if sections.is_empty() {
                ui.centered_and_justified(|ui| {
                    ui.label(egui::RichText::new("No data").weak());
                });
                return None;
            }

            for section in sections {
                match section.title {
                    Some(title) => {
                        egui::CollapsingHeader::new(title)
                            .default_open(section.default_open)
                            .show(ui, |ui| {
                                if let Some(t_s) = draw_plot_grid(
                                    ui,
                                    section.plots,
                                    render,
                                    hovered_t_s.or(cursor_t_s),
                                    ghost_data,
                                    event_markers,
                                ) {
                                    hovered_t_s = Some(t_s);
                                }
                            });
                    }
                    None => {
                        if let Some(t_s) = draw_plot_grid(
                            ui,
                            section.plots,
                            render,
                            hovered_t_s.or(cursor_t_s),
                            ghost_data,
                            event_markers,
                        ) {
                            hovered_t_s = Some(t_s);
                        }
                    }
                }
            }
            hovered_t_s
        })
        .inner
}

fn draw_plot_spec_with_title_label(
    ui: &mut egui::Ui,
    spec: &PlotSpec<'_>,
    render: PlotRenderOptions<'_>,
    cursor_t_s: Option<f64>,
    show_title_label: bool,
    ghost_data: Option<&PlotData>,
    event_markers: &[PlotEventMarker],
) -> Option<f64> {
    let ghost_traces = spec_ghost_traces(spec, ghost_data);
    let hovered_t_s = draw_plot_with_cursor_time(
        ui,
        spec.title,
        spec.traces.iter().copied(),
        ghost_traces.iter().copied(),
        spec.show_legend,
        spec.y_axis,
        show_title_label,
        render,
        cursor_t_s,
        event_markers,
    );
    if let Some(t_s) = hovered_t_s {
        draw_plot_interaction(ui, spec, t_s);
    }
    hovered_t_s
}

fn draw_plot_interaction(ui: &mut egui::Ui, spec: &PlotSpec<'_>, t_s: f64) {
    match spec.interaction {
        PlotInteraction::None => {}
        PlotInteraction::OrthogonalPopup { title, kind } => {
            draw_orthogonal_views_popup(ui, title, &spec.traces, t_s, kind);
        }
    }
}

fn filter_visible_plots<'a>(
    plots: Vec<PlotSpec<'a>>,
    visibility: TraceVisibility,
) -> Vec<PlotSpec<'a>> {
    plots
        .into_iter()
        .map(|mut plot| {
            plot.traces
                .retain(|trace| visibility.allows_in_plot(plot.title, trace));
            let active_names: Vec<&str> = plot
                .traces
                .iter()
                .map(|trace| trace.name.as_str())
                .collect();
            plot.ghost_traces
                .retain(|trace| active_names.contains(&trace.name.as_str()));
            plot
        })
        .filter(|plot| plot.traces.iter().any(|trace| !trace.points.is_empty()))
        .collect()
}

fn draw_plot_grid(
    ui: &mut egui::Ui,
    plots: Vec<PlotSpec<'_>>,
    render: PlotRenderOptions<'_>,
    cursor_t_s: Option<f64>,
    ghost_data: Option<&PlotData>,
    event_markers: &[PlotEventMarker],
) -> Option<f64> {
    let mut hovered_t_s = None;
    let min_plot_width = 560.0;
    let column_count = ((ui.available_width() / min_plot_width).floor() as usize).clamp(1, 2);
    ui.columns(column_count, |cols| {
        for (idx, spec) in plots.into_iter().enumerate() {
            let column = idx % column_count;
            if let Some(t_s) = draw_plot_spec_with_cursor_time(
                &mut cols[column],
                &spec,
                render,
                hovered_t_s.or(cursor_t_s),
                ghost_data,
                event_markers,
            ) {
                hovered_t_s = Some(t_s);
            }
        }
    });
    hovered_t_s
}

fn spec_ghost_traces<'a>(spec: &PlotSpec<'a>, ghost_data: Option<&'a PlotData>) -> Vec<&'a Trace> {
    let mut ghosts = spec.ghost_traces.clone();
    if let Some(ghost_data) = ghost_data {
        for trace in &spec.traces {
            if ghosts.iter().any(|ghost| ghost.name == trace.name) {
                continue;
            }
            if let Some(ghost) = ghost_data.trace_by_name(&trace.name) {
                ghosts.push(ghost);
            }
        }
    }
    ghosts
}

fn compact_trace_parts(name: &str) -> (Option<&'static str>, &str) {
    let name = name.rsplit_once(" [").map_or(name, |(label, _)| label);
    for (prefix, source) in [
        ("Synthetic truth ", "Synthetic truth"),
        ("Synthetic raw IMU ", "IMU"),
        ("Synthetic GNSS ", "GNSS"),
        ("Reference ", "Reference"),
        ("Raw IMU ", "IMU"),
        ("Navigation ", "Navigation"),
        ("GNSS ", "GNSS"),
        ("NAV ", "GNSS"),
    ] {
        if let Some(signal) = name.strip_prefix(prefix) {
            return (Some(source), signal);
        }
    }
    (None, name)
}

fn compact_signal_key(name: &str) -> Option<&'static str> {
    let (_, signal) = compact_trace_parts(name);
    Some(match signal {
        "roll" | "mount roll" => "roll",
        "pitch" | "mount pitch" => "pitch",
        "yaw" | "mount yaw" => "yaw",
        "posN" | "pN" => "position north",
        "posE" | "pE" => "position east",
        "posD" | "pD" => "position down",
        "velN" | "vN" => "velocity north",
        "velE" | "vE" => "velocity east",
        "velD" | "vD" => "velocity down",
        "horizontal speed" | "speed" => "speed",
        _ => return None,
    })
}

/// Workspace titles already identify a single signal and its units. Keep source
/// names there, and retain component names when a panel contains multiple axes.
fn workspace_trace_labels(traces: &[&Trace]) -> Vec<String> {
    let signal = traces
        .first()
        .and_then(|trace| compact_signal_key(&trace.name));
    let single_signal = signal.is_some()
        && traces
            .iter()
            .all(|trace| compact_signal_key(&trace.name) == signal);
    traces
        .iter()
        .map(|trace| {
            let (source, signal) = compact_trace_parts(&trace.name);
            let Some(source) = source else {
                return display_filter_trace_name(signal);
            };
            if single_signal {
                return source.to_owned();
            }
            let component = match signal {
                "roll" | "mount roll" => "roll",
                "pitch" | "mount pitch" => "pitch",
                "yaw" | "mount yaw" => "yaw",
                "posN" | "pN" | "velN" | "vN" => "north",
                "posE" | "pE" | "velE" | "vE" => "east",
                "posD" | "pD" | "velD" | "vD" => "down",
                "gyro X" | "accel X" | "gyro correction X" | "accelerometer correction X" => "X",
                "gyro Y" | "accel Y" | "gyro correction Y" | "accelerometer correction Y" => "Y",
                "gyro Z" | "accel Z" | "gyro correction Z" | "accelerometer correction Z" => "Z",
                "NHC Y innovation" | "NHC Y NIS" => "Y",
                "NHC Z innovation" | "NHC Z NIS" => "Z",
                _ => signal,
            };
            format!("{source} {component}")
        })
        .collect()
}

#[cfg(target_arch = "wasm32")]
fn responsive_plot_height(width: f32) -> f32 {
    if width < 420.0 {
        160.0
    } else if width < 560.0 {
        180.0
    } else {
        TIME_SERIES_PLOT_HEIGHT
    }
}

fn trace_value_range_for_axis<'a>(
    traces: impl IntoIterator<Item = &'a Trace>,
    y_axis: PlotYAxis,
) -> Option<(f64, f64)> {
    traces
        .into_iter()
        .flat_map(|trace| trace.points.iter().filter_map(|p| display_y(p[1], y_axis)))
        .fold(None, |range, value| match range {
            Some((min_y, max_y)) => Some((f64::min(min_y, value), f64::max(max_y, value))),
            None => Some((value, value)),
        })
}

fn transform_points_for_axis(points: Vec<[f64; 2]>, y_axis: PlotYAxis) -> Vec<[f64; 2]> {
    points
        .into_iter()
        .map(|p| {
            if !p[0].is_finite() {
                return p;
            }
            [p[0], display_y(p[1], y_axis).unwrap_or(f64::NAN)]
        })
        .collect()
}

fn display_y(value: f64, y_axis: PlotYAxis) -> Option<f64> {
    if !value.is_finite() {
        return None;
    }
    match y_axis {
        PlotYAxis::Linear => Some(value),
        PlotYAxis::Log10 { floor, .. } => Some(value.abs().max(floor).log10()),
    }
}

fn format_log_axis_value(log_value: f64, unit: Option<&str>) -> String {
    if !log_value.is_finite() {
        return String::new();
    }
    let value = 10.0_f64.powf(log_value);
    let number = format_physical_value(value);
    match unit {
        Some(unit) => format!("{number} {unit}"),
        None => number,
    }
}

fn format_plot_hover_label(name: &str, value: &PlotPoint, y_axis: PlotYAxis) -> String {
    let y = match y_axis {
        PlotYAxis::Linear => format_physical_value(value.y),
        PlotYAxis::Log10 { unit, .. } => format_log_axis_value(value.y, unit),
    };
    format!("{name}\nx = {:.1}\ny = {y}", value.x)
}

fn format_physical_value(value: f64) -> String {
    let abs = value.abs();
    if abs == 0.0 {
        "0".to_owned()
    } else if !(1.0e-2..1.0e4).contains(&abs) {
        format!("{value:.1e}")
    } else if abs >= 100.0 {
        format!("{value:.0}")
    } else if abs >= 10.0 {
        format!("{value:.1}")
    } else if abs >= 1.0 {
        format!("{value:.2}")
    } else {
        format!("{value:.3}")
    }
}

fn expand_degenerate_range((min, max): (f64, f64)) -> (f64, f64) {
    if min < max {
        (min, max)
    } else {
        let pad = min.abs().max(1.0) * 0.01;
        (min - pad, max + pad)
    }
}

fn time_in_range(t_s: f64, range: Option<(f64, f64)>) -> bool {
    let Some((min_t, max_t)) = range else {
        return false;
    };
    t_s.is_finite() && t_s >= min_t && t_s <= max_t
}

fn ghost_plot_color(color: egui::Color32) -> egui::Color32 {
    egui::Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 82)
}

fn plot_event_marker_color(marker: &PlotEventMarker, visuals: &egui::Visuals) -> egui::Color32 {
    let color = event_marker_color(marker.kind.as_str(), visuals);
    let alpha = match marker.edge {
        PlotEventMarkerEdge::Point => 156,
        PlotEventMarkerEdge::SegmentStart | PlotEventMarkerEdge::SegmentEnd => 118,
    };
    egui::Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), alpha)
}

fn draw_event_markers(
    plot_ui: &mut egui_plot::PlotUi<'_>,
    event_markers: &[PlotEventMarker],
    time_range: Option<(f64, f64)>,
    visuals: &egui::Visuals,
) {
    for marker in event_markers {
        if !time_in_range(marker.t_s, time_range) {
            continue;
        }
        let style = match marker.edge {
            PlotEventMarkerEdge::Point => LineStyle::Dotted { spacing: 4.0 },
            PlotEventMarkerEdge::SegmentStart | PlotEventMarkerEdge::SegmentEnd => {
                LineStyle::Dotted { spacing: 7.0 }
            }
        };
        let width = match marker.edge {
            PlotEventMarkerEdge::Point => 1.35,
            PlotEventMarkerEdge::SegmentStart | PlotEventMarkerEdge::SegmentEnd => 1.15_f32,
        };
        plot_ui.vline(
            VLine::new("event marker", marker.t_s)
                .name("")
                .allow_hover(false)
                .color(plot_event_marker_color(marker, visuals))
                .width(width)
                .style(style),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_plot_with_cursor_time<'a, I>(
    ui: &mut egui::Ui,
    title: &str,
    traces: I,
    ghost_traces: I,
    show_legend: bool,
    y_axis: PlotYAxis,
    show_title_label: bool,
    render: PlotRenderOptions<'_>,
    cursor_t_s: Option<f64>,
    event_markers: &[PlotEventMarker],
) -> Option<f64>
where
    I: IntoIterator<Item = &'a Trace>,
{
    fn visible_decimated(
        points: &[[f64; 2]],
        xmin: f64,
        xmax: f64,
        max_points: usize,
    ) -> Vec<[f64; 2]> {
        fn decimate_finite_slice(slice: &[[f64; 2]], max_points: usize) -> Vec<[f64; 2]> {
            if slice.len() <= max_points || max_points == 0 {
                return slice.to_vec();
            }

            let buckets = (max_points / 6).max(1);
            let x0 = slice.first().map(|p| p[0]).unwrap_or(0.0);
            let x1 = slice.last().map(|p| p[0]).unwrap_or(0.0);
            let span = (x1 - x0).abs();
            if span <= f64::EPSILON {
                let step = ((slice.len() as f64) / (max_points as f64)).ceil() as usize;
                return slice.iter().step_by(step.max(1)).copied().collect();
            }

            let scan_step = 1usize;

            let mut first_b: Vec<Option<usize>> = vec![None; buckets];
            let mut last_b: Vec<Option<usize>> = vec![None; buckets];
            let mut min_b: Vec<Option<(usize, f64)>> = vec![None; buckets];
            let mut max_b: Vec<Option<(usize, f64)>> = vec![None; buckets];
            let mut visit = |i: usize, p: &[f64; 2]| {
                if !p[0].is_finite() || !p[1].is_finite() {
                    return;
                }
                let mut b = (((p[0] - x0) / span) * buckets as f64).floor() as usize;
                if b >= buckets {
                    b = buckets - 1;
                }
                first_b[b].get_or_insert(i);
                last_b[b] = Some(i);
                match min_b[b] {
                    Some((_, y)) if p[1] >= y => {}
                    _ => min_b[b] = Some((i, p[1])),
                }
                match max_b[b] {
                    Some((_, y)) if p[1] <= y => {}
                    _ => max_b[b] = Some((i, p[1])),
                }
            };
            for (i, p) in slice.iter().enumerate().step_by(scan_step) {
                visit(i, p);
            }
            if scan_step > 1
                && let Some((i, p)) = slice.len().checked_sub(1).map(|i| (i, &slice[i]))
            {
                visit(i, p);
            }

            let mut out = Vec::with_capacity(max_points);
            let mut last_idx: Option<usize> = None;
            for b in 0..buckets {
                let mut indices = [
                    first_b[b],
                    first_b[b]
                        .zip(last_b[b])
                        .map(|(first, last)| first + (last - first) / 3),
                    min_b[b].map(|(i, _)| i),
                    max_b[b].map(|(i, _)| i),
                    first_b[b]
                        .zip(last_b[b])
                        .map(|(first, last)| first + 2 * (last - first) / 3),
                    last_b[b],
                ]
                .into_iter()
                .flatten()
                .collect::<Vec<_>>();
                indices.sort_unstable();
                indices.dedup();
                for idx in indices {
                    if last_idx != Some(idx) {
                        out.push(slice[idx]);
                        last_idx = Some(idx);
                    }
                    if out.len() >= max_points {
                        break;
                    }
                }
                if out.len() >= max_points {
                    break;
                }
            }

            if out.is_empty() {
                let step = ((slice.len() as f64) / (max_points as f64)).ceil() as usize;
                return slice
                    .iter()
                    .step_by(step.max(1))
                    .copied()
                    .filter(|p| p[0].is_finite() && p[1].is_finite())
                    .collect();
            }
            out
        }

        if points.is_empty() {
            return Vec::new();
        }
        let lo = points.partition_point(|p| p[0] < xmin);
        let hi = points.partition_point(|p| p[0] <= xmax);
        let start = lo.saturating_sub(1);
        let end = if hi < points.len() {
            hi + 1
        } else {
            points.len()
        };
        let slice = &points[start..end];

        let mut out = Vec::new();
        let mut seg_start = 0usize;
        while seg_start < slice.len() {
            while seg_start < slice.len()
                && (!slice[seg_start][0].is_finite() || !slice[seg_start][1].is_finite())
            {
                out.push(slice[seg_start]);
                seg_start += 1;
            }
            if seg_start >= slice.len() {
                break;
            }
            let mut seg_end = seg_start;
            while seg_end < slice.len()
                && slice[seg_end][0].is_finite()
                && slice[seg_end][1].is_finite()
            {
                seg_end += 1;
            }
            out.extend(decimate_finite_slice(
                &slice[seg_start..seg_end],
                max_points,
            ));
            if seg_end < slice.len() {
                out.push(slice[seg_end]);
            }
            seg_start = seg_end + 1;
        }
        out
    }

    fn finite_line_segments(mut points: Vec<[f64; 2]>) -> Vec<Vec<[f64; 2]>> {
        if points.is_empty() {
            return Vec::new();
        }

        let mut segments = Vec::new();
        let mut segment = Vec::new();
        for point in points.drain(..) {
            if point[0].is_finite() && point[1].is_finite() {
                segment.push(point);
            } else if !segment.is_empty() {
                segments.push(clean_finite_line_segment(segment));
                segment = Vec::new();
            }
        }
        if !segment.is_empty() {
            segments.push(clean_finite_line_segment(segment));
        }
        segments
            .into_iter()
            .filter(|segment| !segment.is_empty())
            .collect()
    }

    fn clean_finite_line_segment(mut points: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
        points.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
        let mut out: Vec<[f64; 2]> = Vec::with_capacity(points.len());
        for point in points {
            match out.last_mut() {
                Some(last) if last[0] == point[0] => {
                    *last = point;
                }
                _ => out.push(point),
            }
        }
        out
    }

    fn draw_trace_ghost_line(
        plot_ui: &mut egui_plot::PlotUi<'_>,
        trace: &Trace,
        label: &str,
        color: egui::Color32,
        y_axis: PlotYAxis,
        visible: [f64; 2],
        render: PlotRenderOptions<'_>,
    ) {
        let [xmin, xmax] = visible;
        let points = visible_decimated(&trace.points, xmin, xmax, render.max_points_per_trace);
        let points = transform_points_for_axis(points, y_axis);
        for segment in finite_line_segments(points) {
            let points: PlotPoints<'_> = segment.into();
            let display_name = display_filter_trace_name(&trace.name);
            plot_ui.line(
                Line::new(display_name.clone(), points)
                    .id(display_name)
                    .name(label)
                    .color(ghost_plot_color(color))
                    .width(1.2_f32)
                    .style(LineStyle::Dashed { length: 8.0 })
                    .allow_hover(false),
            );
        }
    }

    #[cfg(target_arch = "wasm32")]
    {
        let plot_height = render
            .plot_height
            .unwrap_or_else(|| responsive_plot_height(ui.available_width()))
            .max(120.0);
        let desired_size = egui::vec2(
            ui.available_width(),
            plot_height
                + if show_title_label {
                    TIME_SERIES_PLOT_FRAME_PADDING
                } else {
                    0.0
                },
        );
        let (rect, _) = ui.allocate_exact_size(desired_size, egui::Sense::hover());
        if !ui.is_rect_visible(rect) {
            return None;
        }
        return ui
            .scope_builder(egui::UiBuilder::new().max_rect(rect), |ui| {
                draw_plot_body(
                    ui,
                    title,
                    traces,
                    ghost_traces,
                    show_legend,
                    y_axis,
                    show_title_label,
                    render,
                    plot_height,
                    cursor_t_s,
                    event_markers,
                )
            })
            .inner;
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        return ui
            .vertical(|ui| {
                draw_plot_body(
                    ui,
                    title,
                    traces,
                    ghost_traces,
                    show_legend,
                    y_axis,
                    show_title_label,
                    render,
                    render
                        .plot_height
                        .unwrap_or(TIME_SERIES_PLOT_HEIGHT)
                        .max(120.0),
                    cursor_t_s,
                    event_markers,
                )
            })
            .inner;
    }

    #[allow(clippy::too_many_arguments, unreachable_code)]
    fn draw_plot_body<'a, I>(
        ui: &mut egui::Ui,
        title: &str,
        traces: I,
        ghost_traces: I,
        show_legend: bool,
        y_axis: PlotYAxis,
        show_title_label: bool,
        render: PlotRenderOptions<'_>,
        plot_height: f32,
        cursor_t_s: Option<f64>,
        event_markers: &[PlotEventMarker],
    ) -> Option<f64>
    where
        I: IntoIterator<Item = &'a Trace>,
    {
        let traces: Vec<&Trace> = traces.into_iter().collect();
        let ghost_traces: Vec<&Trace> = ghost_traces.into_iter().collect();
        let labels = if show_title_label {
            traces
                .iter()
                .map(|trace| display_filter_trace_name(&trace.name))
                .collect()
        } else {
            workspace_trace_labels(&traces)
        };
        let frame = if show_title_label {
            egui::Frame::group(ui.style())
                .fill(ui.visuals().window_fill)
                .inner_margin(egui::Margin::same(8))
                .corner_radius(egui::CornerRadius::same(8))
        } else {
            egui::Frame::NONE
        };
        frame
            .show(ui, |ui| {
                if show_title_label {
                    ui.label(egui::RichText::new(title).strong());
                }
                if traces.is_empty() {
                    ui.allocate_ui(egui::vec2(ui.available_width(), plot_height), |ui| {
                        ui.centered_and_justified(|ui| {
                            ui.label(egui::RichText::new("No data").weak());
                        });
                    });
                    return None;
                }
                let data_time_range =
                    trace_time_range(traces.iter().chain(ghost_traces.iter()).copied());
                let data_value_range = trace_value_range_for_axis(
                    traces.iter().chain(ghost_traces.iter()).copied(),
                    y_axis,
                );

                let mut plot = Plot::new(title)
                    .id(time_series_plot_id(title))
                    .height(plot_height)
                    .show_background(show_title_label)
                    .grid_spacing(subtle_plot_grid_spacing())
                    .x_grid_spacer(subdued_plot_grid_marks)
                    .y_grid_spacer(subdued_plot_grid_marks)
                    .link_axis("shared_x", egui::Vec2b::new(true, false))
                    .show_x(false)
                    .show_y(false)
                    .custom_x_axes(vec![
                        AxisHints::new_x()
                            .label("Time · s")
                            .label_spacing(PLOT_X_LABEL_SPACING)
                            .formatter(|mark, _| format_linear_axis_tick(mark)),
                    ])
                    .custom_y_axes(vec![
                        AxisHints::new_y()
                            .label_spacing(PLOT_Y_LABEL_SPACING)
                            .formatter(|mark, _| format_linear_axis_tick(mark)),
                    ])
                    .allow_drag(true)
                    .allow_zoom(true)
                    // The surrounding dock owns ordinary wheel/trackpad scrolling.
                    // Modifier-wheel and pinch still zoom; dragging still pans.
                    .allow_scroll(false)
                    .allow_boxed_zoom(true)
                    .allow_axis_zoom_drag(true);
                if let PlotYAxis::Log10 { unit, .. } = y_axis {
                    plot = plot.y_axis_formatter(move |mark, _range| {
                        format_log_axis_value(mark.value, unit)
                    });
                }
                if let Some(range) = data_time_range.map(expand_degenerate_range) {
                    plot = plot.include_x(range.0).include_x(range.1);
                }
                if let Some(range) = data_value_range.map(expand_degenerate_range) {
                    plot = plot.include_y(range.0).include_y(range.1);
                }
                if show_legend {
                    let mut legend = Legend::default()
                        .grouping(LegendGrouping::ById)
                        .background_alpha(0.92)
                        .color_conflict_handling(ColorConflictHandling::PickLast);
                    if !show_title_label {
                        legend = legend.text_style(egui::TextStyle::Small);
                    }
                    plot = plot.legend(legend);
                }
                let visuals = ui.visuals().clone();
                let shared_cursor_color = shared_cursor_color(&visuals);
                plot.show(ui, |plot_ui| {
                    let bounds = plot_ui.plot_bounds();
                    let selection_id = time_series_plot_id(title).with("selected-time-range");
                    let old_revision = plot_ui
                        .ctx()
                        .data(|data| data.get_temp::<u64>(selection_id));
                    let changed = old_revision != Some(render.time_range_revision);
                    let requested_range = if changed {
                        plot_ui.ctx().data_mut(|data| {
                            data.insert_temp(selection_id, render.time_range_revision)
                        });
                        render.time_range.or_else(|| {
                            (old_revision.is_some() || render.time_range_revision > 0)
                                .then_some(data_time_range)
                                .flatten()
                                .map(|(a, b)| [a, b])
                        })
                    } else {
                        None
                    };
                    let range = requested_range
                        .filter(|r| r[0].is_finite() && r[1].is_finite() && r[0] < r[1]);
                    if let Some([start, end]) = range {
                        plot_ui.set_plot_bounds_x(start..=end);
                    }
                    let [xmin, xmax] = range.unwrap_or([bounds.min()[0], bounds.max()[0]]);
                    let pointer_pos = plot_ui
                        .response()
                        .hovered()
                        .then(|| plot_ui.ctx().input(|i| i.pointer.latest_pos()))
                        .flatten();
                    let max_hover_dist_sq =
                        plot_ui.ctx().style().interaction.interact_radius.powi(2);
                    let mut nearest_hover: Option<(String, PlotPoint, f32)> = None;
                    // Paint every translucent fill before the state/reference
                    // curves so overlapping bands cannot wash out another line.
                    if matches!(y_axis, PlotYAxis::Linear)
                        && let Some(data) = render.uncertainty_data
                    {
                        for (t, label) in traces.iter().zip(&labels) {
                            if let Some(band) = UncertaintyBand::for_trace(
                                plot_ui.ctx(),
                                t,
                                data,
                                [xmin, xmax],
                                render.max_points_per_trace,
                                render.data_revision,
                                label.clone(),
                                uncertainty_fill(trace_color(&t.name, &visuals), &visuals),
                            ) {
                                plot_ui.add(band);
                            }
                        }
                    }
                    for (t, label) in traces.iter().zip(&labels) {
                        if t.points.is_empty() {
                            continue;
                        }
                        let line_color = trace_color(&t.name, &visuals);
                        if let Some(ghost) = ghost_traces.iter().find(|ghost| ghost.name == t.name)
                        {
                            draw_trace_ghost_line(
                                plot_ui,
                                ghost,
                                label,
                                line_color,
                                y_axis,
                                [xmin, xmax],
                                render,
                            );
                        }
                        let navigation =
                            visible_decimated(&t.points, xmin, xmax, render.max_points_per_trace);
                        let navigation = transform_points_for_axis(navigation, y_axis);
                        if navigation.is_empty() {
                            continue;
                        }
                        if let Some(pointer_pos) = pointer_pos {
                            let name = display_filter_trace_name(&t.name);
                            for p in navigation
                                .iter()
                                .filter(|p| p[0].is_finite() && p[1].is_finite())
                            {
                                let plot_point = PlotPoint::new(p[0], p[1]);
                                let screen_pos = plot_ui.screen_from_plot(plot_point);
                                let dist_sq = screen_pos.distance_sq(pointer_pos);
                                if dist_sq <= max_hover_dist_sq
                                    && nearest_hover
                                        .as_ref()
                                        .is_none_or(|(_, _, best_dist_sq)| dist_sq < *best_dist_sq)
                                {
                                    nearest_hover = Some((name.clone(), plot_point, dist_sq));
                                }
                            }
                        }
                        if t.name == "yaw initialized" {
                            let points: PlotPoints<'_> = navigation.into();
                            plot_ui.points(
                                Points::new(display_filter_trace_name(&t.name), points)
                                    .name(label)
                                    .radius(4.0_f32)
                                    .color(line_color),
                            );
                        } else {
                            for segment in finite_line_segments(navigation) {
                                let points: PlotPoints<'_> = segment.into();
                                let mut line =
                                    Line::new(display_filter_trace_name(&t.name), points)
                                        .name(label)
                                        .color(line_color)
                                        .width(1.8_f32);
                                if is_reference_trace_name(&t.name) {
                                    line = line
                                        .width(1.6_f32)
                                        .style(LineStyle::Dashed { length: 8.0 });
                                }
                                plot_ui.line(line);
                            }
                        }
                    }
                    draw_event_markers(plot_ui, event_markers, data_time_range, &visuals);
                    if let Some((name, point, _)) = nearest_hover {
                        plot_ui.points(
                            Points::new("", vec![[point.x, point.y]])
                                .radius(3.5_f32)
                                .color(shared_cursor_color)
                                .allow_hover(false),
                        );
                        egui::Tooltip::always_open(
                            plot_ui.ctx().clone(),
                            plot_ui.response().layer_id,
                            plot_ui.response().id.with("trace-hover"),
                            egui::PopupAnchor::Pointer,
                        )
                        .gap(12.0)
                        .show(|ui| {
                            ui.label(format_plot_hover_label(&name, &point, y_axis));
                        });
                    }
                    let hover_t_s = plot_ui
                        .response()
                        .hovered()
                        .then(|| plot_ui.pointer_coordinate().map(|p| p.x))
                        .flatten()
                        .filter(|t| time_in_range(*t, data_time_range));
                    if let Some(cursor_t_s) = render
                        .pinned_cursor_t_s
                        .or(hover_t_s)
                        .or(cursor_t_s)
                        .filter(|t| time_in_range(*t, data_time_range))
                    {
                        plot_ui.vline(
                            VLine::new("Shared cursor", cursor_t_s)
                                .name("")
                                .allow_hover(false)
                                .color(shared_cursor_color)
                                .style(LineStyle::Dotted { spacing: 5.0 }),
                        );
                    }
                    hover_t_s
                })
                .inner
            })
            .inner
    }
}

#[cfg(test)]
mod tests {
    use super::{
        PLOT_GRID_MIN_SPACING_PX, PLOT_X_LABEL_SPACING, PLOT_Y_LABEL_SPACING,
        format_linear_axis_tick, subdued_plot_grid_marks, workspace_trace_labels,
    };
    use crate::visualizer::model::Trace;
    use egui_plot::{GridInput, GridMark};

    fn labels(names: &[&str]) -> Vec<String> {
        let traces: Vec<Trace> = names
            .iter()
            .map(|name| Trace {
                name: (*name).to_owned(),
                points: vec![[0.0, 1.0]],
            })
            .collect();
        workspace_trace_labels(&traces.iter().collect::<Vec<_>>())
    }

    #[test]
    fn workspace_legends_name_sources_for_one_signal_and_components_for_multiple_axes() {
        assert_eq!(
            labels(&[
                "Navigation mount pitch [deg]",
                "Synthetic truth mount pitch [deg]",
            ]),
            ["Navigation", "Synthetic truth"]
        );
        assert_eq!(
            labels(&[
                "Navigation velN [m/s]",
                "GNSS velN [m/s]",
                "Reference velN [m/s]"
            ]),
            ["Navigation", "GNSS", "Reference"]
        );
        assert_eq!(
            labels(&[
                "Navigation roll [deg]",
                "Navigation pitch [deg]",
                "Navigation yaw [deg]"
            ]),
            ["Navigation roll", "Navigation pitch", "Navigation yaw"]
        );
        assert_eq!(
            labels(&[
                "Navigation gyro correction X [deg/s]",
                "Navigation gyro correction Y [deg/s]"
            ]),
            ["Navigation X", "Navigation Y"]
        );
    }

    #[test]
    fn compact_axes_keep_useful_ticks_and_fractional_zoom_precision() {
        let visible = |bounds: (f64, f64), pixels: f64, minimum_spacing: f32| {
            let units_per_pixel = (bounds.1 - bounds.0) / pixels;
            subdued_plot_grid_marks(GridInput {
                bounds,
                base_step_size: units_per_pixel * f64::from(PLOT_GRID_MIN_SPACING_PX),
            })
            .into_iter()
            .filter(|mark| mark.step_size / units_per_pixel > f64::from(minimum_spacing))
            .map(|mark| mark.value)
            .collect::<Vec<_>>()
        };
        assert_eq!(
            visible((0.0, 360.0), 170.0, PLOT_Y_LABEL_SPACING.min),
            [0.0, 100.0, 200.0, 300.0]
        );
        assert_eq!(
            visible((-16.0, 8.0), 170.0, PLOT_Y_LABEL_SPACING.min),
            [-15.0, -10.0, -5.0, 0.0, 5.0]
        );
        assert_eq!(
            visible((45.0, 105.0), 670.0, PLOT_X_LABEL_SPACING.min),
            [50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
        );
        assert_eq!(
            visible((0.0, 200.0), 560.0, PLOT_X_LABEL_SPACING.min),
            [0.0, 50.0, 100.0, 150.0]
        );
        assert_eq!(
            format_linear_axis_tick(GridMark {
                value: 0.5,
                step_size: 0.5,
            }),
            "0.5"
        );
        assert_eq!(
            format_linear_axis_tick(GridMark {
                value: 0.025,
                step_size: 0.005,
            }),
            "0.025"
        );
    }
}
