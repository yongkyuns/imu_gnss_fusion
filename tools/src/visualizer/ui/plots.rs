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
use super::trace_query::{circular_range, trace_time_range};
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

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct PlotResponse {
    pub hovered_t_s: Option<f64>,
    pub selected_range: Option<[f64; 2]>,
}

impl PlotResponse {
    pub(super) fn merge(&mut self, other: Self) {
        self.selected_range = other.selected_range.or(self.selected_range);
        self.hovered_t_s = if self.selected_range.is_some() {
            None
        } else {
            other.hovered_t_s.or(self.hovered_t_s)
        };
    }
}

#[derive(Clone, Copy)]
struct IntervalDrag {
    data_revision: u64,
    cancelled: bool,
    start_t_s: f64,
    end_t_s: f64,
    start_x: f32,
}

fn finish_interval_drag(
    ui: &egui::Ui,
    plot: egui_plot::PlotResponse<Option<f64>>,
    drag_id: egui::Id,
    data_range: Option<(f64, f64)>,
    data_revision: u64,
    selecting: bool,
) -> PlotResponse {
    let mut result = PlotResponse {
        hovered_t_s: (!selecting).then_some(plot.inner).flatten(),
        selected_range: None,
    };
    let Some((start, end)) = data_range.filter(|(start, end)| start < end) else {
        return result;
    };
    let ctx = ui.ctx();
    let mut drag = ctx.data(|data| data.get_temp::<IntervalDrag>(drag_id));
    if ctx.input(|input| input.modifiers.shift)
        && plot.response.drag_started_by(egui::PointerButton::Primary)
        && let Some(origin) = ctx.input(|input| input.pointer.press_origin())
    {
        let time = plot
            .transform
            .value_from_position(origin)
            .x
            .clamp(start, end);
        drag = Some(IntervalDrag {
            data_revision,
            cancelled: false,
            start_t_s: time,
            end_t_s: time,
            start_x: origin.x,
        });
    }
    let Some(mut drag) = drag else {
        return result;
    };
    result.hovered_t_s = None;
    let released = plot.response.drag_stopped_by(egui::PointerButton::Primary);
    let primary_down = ctx.input(|input| input.pointer.primary_down());
    drag.cancelled |= ctx.input(|input| input.key_pressed(egui::Key::Escape));
    if drag.cancelled || (!released && !primary_down) {
        ctx.data_mut(|data| {
            if primary_down {
                data.insert_temp(drag_id, drag);
            } else {
                data.remove::<IntervalDrag>(drag_id);
            }
        });
        return result;
    }
    let Some(pointer) = ctx.input(|input| input.pointer.interact_pos()) else {
        ctx.data_mut(|data| data.remove::<IntervalDrag>(drag_id));
        return result;
    };
    drag.end_t_s = plot
        .transform
        .value_from_position(pointer)
        .x
        .clamp(start, end);
    let range = [
        drag.start_t_s.min(drag.end_t_s),
        drag.start_t_s.max(drag.end_t_s),
    ];
    if released {
        ctx.data_mut(|data| data.remove::<IntervalDrag>(drag_id));
        if (pointer.x - drag.start_x).abs() >= 4.0 && range[1] - range[0] > 1.0e-6 {
            result.selected_range = Some(range);
        }
    } else {
        ctx.data_mut(|data| data.insert_temp(drag_id, drag));
        let mut rect = *plot.transform.frame();
        rect.min.x = plot.transform.position_from_point_x(range[0]);
        rect.max.x = plot.transform.position_from_point_x(range[1]);
        let color = ui.visuals().selection.stroke.color;
        let painter = ui
            .painter()
            .with_clip_rect(plot.response.rect.intersect(ui.clip_rect()));
        painter.rect_filled(
            rect,
            0.0,
            egui::Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 32),
        );
        painter.rect_stroke(
            rect,
            0.0,
            egui::Stroke::new(1.0_f32, color),
            egui::StrokeKind::Inside,
        );
    }
    result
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
) -> PlotResponse {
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
) -> PlotResponse {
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
) -> PlotResponse {
    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            let mut response = PlotResponse::default();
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
                return response;
            }

            for section in sections {
                match section.title {
                    Some(title) => {
                        egui::CollapsingHeader::new(title)
                            .default_open(section.default_open)
                            .show(ui, |ui| {
                                let next = draw_plot_grid(
                                    ui,
                                    section.plots,
                                    render,
                                    response.hovered_t_s.or(cursor_t_s),
                                    ghost_data,
                                    event_markers,
                                );
                                response.merge(next);
                            });
                    }
                    None => {
                        let next = draw_plot_grid(
                            ui,
                            section.plots,
                            render,
                            response.hovered_t_s.or(cursor_t_s),
                            ghost_data,
                            event_markers,
                        );
                        response.merge(next);
                    }
                }
            }
            response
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
) -> PlotResponse {
    let ghost_traces = spec_ghost_traces(spec, ghost_data);
    let response = draw_plot_with_cursor_time(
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
    if let Some(t_s) = response.hovered_t_s {
        draw_plot_interaction(ui, spec, t_s);
    }
    response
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
            plot.ghost_traces
                .retain(|trace| visibility.allows_in_plot(plot.title, trace));
            plot
        })
        .filter(|plot| {
            plot.traces
                .iter()
                .chain(&plot.ghost_traces)
                .any(|trace| !trace.points.is_empty())
        })
        .collect()
}

fn draw_plot_grid(
    ui: &mut egui::Ui,
    plots: Vec<PlotSpec<'_>>,
    render: PlotRenderOptions<'_>,
    cursor_t_s: Option<f64>,
    ghost_data: Option<&PlotData>,
    event_markers: &[PlotEventMarker],
) -> PlotResponse {
    let mut response = PlotResponse::default();
    let min_plot_width = 560.0;
    let column_count = ((ui.available_width() / min_plot_width).floor() as usize).clamp(1, 2);
    ui.columns(column_count, |cols| {
        for (idx, spec) in plots.into_iter().enumerate() {
            let column = idx % column_count;
            let next = draw_plot_spec_with_cursor_time(
                &mut cols[column],
                &spec,
                render,
                response.hovered_t_s.or(cursor_t_s),
                ghost_data,
                event_markers,
            );
            response.merge(next);
        }
    });
    response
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
        "GNSS/IMU delay" => "GNSS/IMU delay",
        "antenna height" => "antenna height",
        "rear-axle distance" => "rear-axle distance",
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
        .flat_map(|trace| {
            let circular = circular_range(&trace.name);
            trace
                .points
                .iter()
                .filter_map(move |p| display_trace_y(p[1], y_axis, circular))
        })
        .fold(None, |range, value| match range {
            Some((min_y, max_y)) => Some((f64::min(min_y, value), f64::max(max_y, value))),
            None => Some((value, value)),
        })
}

fn transform_points_for_axis(
    points: Vec<[f64; 2]>,
    y_axis: PlotYAxis,
    name: &str,
) -> Vec<[f64; 2]> {
    let circular = circular_range(name);
    points
        .into_iter()
        .map(|p| {
            if !p[0].is_finite() {
                return p;
            }
            [
                p[0],
                display_trace_y(p[1], y_axis, circular).unwrap_or(f64::NAN),
            ]
        })
        .collect()
}

fn display_trace_y(value: f64, y_axis: PlotYAxis, circular: Option<[f64; 2]>) -> Option<f64> {
    let value = display_y(value, y_axis)?;
    Some(
        if matches!(y_axis, PlotYAxis::Linear)
            && let Some([low, high]) = circular
        {
            low + (value - low).rem_euclid(high - low)
        } else {
            value
        },
    )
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

fn finite_line_segments(
    mut points: Vec<[f64; 2]>,
    circular: Option<[f64; 2]>,
) -> Vec<Vec<[f64; 2]>> {
    if points.is_empty() {
        return Vec::new();
    }

    let mut segments = Vec::new();
    let mut segment: Vec<[f64; 2]> = Vec::new();
    for point in points.drain(..) {
        if point[0].is_finite() && point[1].is_finite() {
            if let Some([low, high]) = circular
                && segment
                    .last()
                    .is_some_and(|previous| (point[1] - previous[1]).abs() >= (high - low) * 0.5)
            {
                segments.push(clean_finite_line_segment(std::mem::take(&mut segment)));
            }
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

/// Clip display geometry before dashed strokes are tessellated. A very narrow
/// interval must not create millions of offscreen dashes from adjacent samples.
fn clipped_line_segments(
    points: Vec<[f64; 2]>,
    circular: Option<[f64; 2]>,
    range: [f64; 2],
) -> Vec<Vec<[f64; 2]>> {
    finite_line_segments(points, circular)
        .into_iter()
        .flat_map(|segment| clip_polyline(&segment, [Some(range), None]))
        .collect()
}

/// Liang–Barsky clipping of display geometry, preserving route order and gaps.
/// An unconstrained axis remains available for automatic fitting of the plot.
pub(super) fn clip_polyline(
    points: &[[f64; 2]],
    ranges: [Option<[f64; 2]>; 2],
) -> Vec<Vec<[f64; 2]>> {
    if ranges
        .iter()
        .flatten()
        .any(|[low, high]| !low.is_finite() || !high.is_finite() || low > high)
    {
        return Vec::new();
    }
    let clip_edge = |a: [f64; 2], b: [f64; 2]| {
        let mut first = 0.0_f64;
        let mut last = 1.0_f64;
        for (axis, range) in ranges.iter().enumerate() {
            let Some([low, high]) = *range else { continue };
            let delta = b[axis] - a[axis];
            if !delta.is_finite() {
                return None;
            }
            if delta == 0.0 {
                if a[axis] < low || a[axis] > high {
                    return None;
                }
                continue;
            }
            let enter = (low - a[axis]) / delta;
            let leave = (high - a[axis]) / delta;
            first = first.max(enter.min(leave));
            last = last.min(enter.max(leave));
            if first > last {
                return None;
            }
        }
        let point_at = |fraction: f64| {
            let mut point = if fraction == 0.0 {
                a
            } else if fraction == 1.0 {
                b
            } else {
                [0, 1].map(|axis| a[axis] * (1.0 - fraction) + b[axis] * fraction)
            };
            for (axis, range) in ranges.iter().enumerate() {
                if let Some([low, high]) = *range {
                    point[axis] = point[axis].clamp(low, high);
                }
            }
            point
        };
        Some([point_at(first), point_at(last)])
    };
    let mut output = Vec::new();
    let mut segment = Vec::new();
    let mut previous = None;
    for &point in points {
        if !point.iter().all(|value| value.is_finite()) {
            if !segment.is_empty() {
                output.push(std::mem::take(&mut segment));
            }
            previous = None;
            continue;
        }
        let edge = clip_edge(previous.unwrap_or(point), point);
        match edge {
            Some([start, end]) => {
                if segment.last() != Some(&start) {
                    if !segment.is_empty() {
                        output.push(std::mem::take(&mut segment));
                    }
                    segment.push(start);
                }
                if segment.last() != Some(&end) {
                    segment.push(end);
                }
            }
            None if !segment.is_empty() => output.push(std::mem::take(&mut segment)),
            None => {}
        }
        previous = Some(point);
    }
    if !segment.is_empty() {
        output.push(segment);
    }
    output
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
) -> PlotResponse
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
        let points = transform_points_for_axis(points, y_axis, &trace.name);
        for segment in clipped_line_segments(points, circular_range(&trace.name), visible) {
            let points: PlotPoints<'_> = segment.into();
            let display_name = display_filter_trace_name(&trace.name);
            plot_ui.line(
                Line::new(display_name.clone(), points)
                    .id(display_name)
                    .name(label)
                    .color(super::colors::baseline_color(color))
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
            return PlotResponse::default();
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
    ) -> PlotResponse
    where
        I: IntoIterator<Item = &'a Trace>,
    {
        let traces: Vec<&Trace> = traces.into_iter().collect();
        let ghost_traces: Vec<&Trace> = ghost_traces.into_iter().collect();
        let mut label_traces = traces.clone();
        for ghost in &ghost_traces {
            if !label_traces.iter().any(|trace| trace.name == ghost.name) {
                label_traces.push(ghost);
            }
        }
        let labels: Vec<String> = if show_title_label {
            label_traces
                .iter()
                .map(|trace| display_filter_trace_name(&trace.name))
                .collect()
        } else {
            workspace_trace_labels(&label_traces)
        };
        let label_for = |trace: &Trace| {
            let index = label_traces
                .iter()
                .position(|candidate| candidate.name == trace.name)
                .expect("every rendered trace has a label");
            labels[index].as_str()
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
                if traces.is_empty() && ghost_traces.is_empty() {
                    ui.allocate_ui(egui::vec2(ui.available_width(), plot_height), |ui| {
                        ui.centered_and_justified(|ui| {
                            ui.label(egui::RichText::new("No data").weak());
                        });
                    });
                    return PlotResponse::default();
                }
                let data_time_range =
                    trace_time_range(traces.iter().chain(ghost_traces.iter()).copied());
                let data_value_range = trace_value_range_for_axis(
                    traces.iter().chain(ghost_traces.iter()).copied(),
                    y_axis,
                );

                let drag_id = time_series_plot_id(title).with("interval-drag");
                let dragging_interval = ui.ctx().data_mut(|data| {
                    let mut drag = data.get_temp::<IntervalDrag>(drag_id);
                    if let Some(drag) = drag.as_mut()
                        && drag.data_revision != render.data_revision
                    {
                        drag.cancelled = true;
                        drag.data_revision = render.data_revision;
                        data.insert_temp(drag_id, *drag);
                    }
                    drag.is_some()
                });
                let selecting = dragging_interval || ui.input(|input| input.modifiers.shift);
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
                    .allow_drag(!selecting)
                    .allow_zoom(!dragging_interval)
                    // The surrounding dock owns ordinary wheel/trackpad scrolling.
                    // Modifier-wheel and pinch still zoom; dragging still pans.
                    .allow_scroll(false)
                    .allow_boxed_zoom(!selecting)
                    .allow_axis_zoom_drag(!selecting);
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
                let response = plot.show(ui, |plot_ui| {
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
                        for t in &traces {
                            if let Some(band) = UncertaintyBand::for_trace(
                                plot_ui.ctx(),
                                t,
                                data,
                                [xmin, xmax],
                                render.max_points_per_trace,
                                render.data_revision,
                                label_for(t).to_owned(),
                                uncertainty_fill(trace_color(&t.name, &visuals), &visuals),
                            ) {
                                plot_ui.add(band);
                            }
                        }
                    }
                    // A baseline remains inspectable when the current result
                    // has no samples for the same state (for example, no fix).
                    for ghost in &ghost_traces {
                        draw_trace_ghost_line(
                            plot_ui,
                            ghost,
                            label_for(ghost),
                            trace_color(&ghost.name, &visuals),
                            y_axis,
                            [xmin, xmax],
                            render,
                        );
                    }
                    for t in &traces {
                        if t.points.is_empty() {
                            continue;
                        }
                        let label = label_for(t);
                        let line_color = trace_color(&t.name, &visuals);
                        let navigation =
                            visible_decimated(&t.points, xmin, xmax, render.max_points_per_trace);
                        let navigation = transform_points_for_axis(navigation, y_axis, &t.name);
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
                            for segment in clipped_line_segments(
                                navigation,
                                circular_range(&t.name),
                                [xmin, xmax],
                            ) {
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
                        .filter(|t| !selecting && time_in_range(*t, data_time_range));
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
                });
                finish_interval_drag(
                    ui,
                    response,
                    drag_id,
                    data_time_range,
                    render.data_revision,
                    selecting,
                )
            })
            .inner
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::visualizer::model::Trace;
    use egui_plot::{GridInput, GridMark};

    #[test]
    fn trajectory_clipping_bounds_long_edges_in_two_dimensions_and_keeps_gaps_and_direction() {
        let points = [
            [-1.0e6, 0.0],
            [1.0e6, 0.0],
            [f64::NAN; 2],
            [0.0, 1.0e6],
            [0.0, -1.0e6],
            [f64::NAN; 2],
            [1.0e6, 1.0e-7],
            [-1.0e6, 1.0e-7],
        ];
        let bounds = [-1.0e-6, 1.0e-6];
        let clipped = clip_polyline(&points, [Some(bounds), Some(bounds)]);
        assert_eq!(clipped.iter().map(Vec::len).collect::<Vec<_>>(), [2, 2, 2]);
        assert!(
            clipped
                .iter()
                .flatten()
                .flatten()
                .all(|value| bounds[0] <= *value && *value <= bounds[1])
        );
        assert!(
            clipped[0][0][0] < clipped[0][1][0],
            "the first crossing travels east"
        );
        assert!(
            clipped[1][0][1] > clipped[1][1][1],
            "the second crossing travels south"
        );
        assert!(
            clipped[2][0][0] > clipped[2][1][0],
            "the return crossing keeps its reverse order"
        );
    }

    #[test]
    fn narrow_interval_clips_long_dashed_segments_without_bridging_gaps_or_angle_wraps() {
        let range = [100.0, 100.000002];
        let source = vec![[0.0, 5.0], [300.0, 5.0]];
        assert_eq!(
            clipped_line_segments(source.clone(), None, range),
            vec![vec![[range[0], 5.0], [range[1], 5.0]]]
        );
        assert_eq!(
            source,
            [[0.0, 5.0], [300.0, 5.0]],
            "retained/exported samples stay unchanged"
        );
        assert_eq!(
            clipped_line_segments(
                vec![
                    [0.0, 0.0],
                    [50.0, 50.0],
                    [f64::NAN; 2],
                    [150.0, 150.0],
                    [300.0, 300.0]
                ],
                None,
                [40.0, 160.0],
            ),
            vec![
                vec![[40.0, 40.0], [50.0, 50.0]],
                vec![[150.0, 150.0], [160.0, 160.0]]
            ]
        );
        assert!(
            clipped_line_segments(
                vec![[0.0, 359.0], [1.0, 0.0]],
                Some([0.0, 360.0]),
                [0.4, 0.6],
            )
            .is_empty()
        );
    }

    #[test]
    fn baseline_only_specs_follow_layer_visibility_without_requiring_current_samples() {
        let current = Trace {
            name: "Synthetic truth posN [m]".into(),
            points: vec![[0.0, 0.0], [1.0, 1.0]],
        };
        let baseline = Trace {
            name: "Navigation posN [m]".into(),
            points: vec![[0.0, 10.0], [1.0, 11.0]],
        };
        let spec =
            || plot_spec("North Position", vec![&current], true).with_ghost_traces(vec![&baseline]);
        let visible = filter_visible_plots(
            vec![spec()],
            TraceVisibility {
                show_reference: false,
                show_navigation: true,
            },
        );
        assert_eq!(visible.len(), 1);
        assert!(visible[0].traces.is_empty());
        assert_eq!(visible[0].ghost_traces[0].name, baseline.name);
        assert!(
            filter_visible_plots(
                vec![spec()],
                TraceVisibility {
                    show_reference: false,
                    show_navigation: false
                }
            )
            .is_empty()
        );
    }

    #[test]
    fn periodic_curves_split_at_the_display_boundary_without_changing_pitch_or_errors() {
        for (name, values, expected) in [
            (
                "Navigation yaw [deg]",
                [358.0, 359.0, 360.0, 361.0],
                [358.0, 359.0, 0.0, 1.0],
            ),
            (
                "Reference yaw [deg]",
                [1.0, 0.0, -1.0, -2.0],
                [1.0, 0.0, 359.0, 358.0],
            ),
            (
                "Navigation mount yaw [deg]",
                [178.0, 179.0, 180.0, 181.0],
                [178.0, 179.0, -180.0, -179.0],
            ),
        ] {
            let points = values
                .into_iter()
                .enumerate()
                .map(|(i, value)| [i as f64, value])
                .collect();
            let display = transform_points_for_axis(points, PlotYAxis::Linear, name);
            assert_eq!(
                display.iter().map(|point| point[1]).collect::<Vec<_>>(),
                expected
            );
            let segments = finite_line_segments(display.clone(), circular_range(name));
            assert_eq!(segments.iter().map(Vec::len).collect::<Vec<_>>(), [2, 2]);
            let point = PlotPoint::new(display[2][0], display[2][1]);
            assert!(
                format_plot_hover_label(name, &point, PlotYAxis::Linear)
                    .ends_with(&format!("y = {}", format_physical_value(expected[2])))
            );
        }
        for name in ["Navigation pitch [deg]", "Navigation yaw error [deg]"] {
            let points = vec![[0.0, 179.0], [1.0, -179.0]];
            assert_eq!(
                transform_points_for_axis(points.clone(), PlotYAxis::Linear, name),
                points
            );
            assert_eq!(finite_line_segments(points, circular_range(name)).len(), 1);
        }
    }

    fn interval_input(
        context: &egui::Context,
        tick: &mut u32,
        modifiers: egui::Modifiers,
        events: Vec<egui::Event>,
        revision: u64,
    ) -> PlotResponse {
        *tick += 1;
        let trace = Trace {
            name: "Test scalar".to_owned(),
            points: vec![[0.0, 0.0], [10.0, 1.0]],
        };
        let spec = plot_spec("interval-input", vec![&trace], false);
        let mut response = PlotResponse::default();
        let _ = context.run(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(500.0, 240.0),
                )),
                time: Some(f64::from(*tick) / 30.0),
                modifiers,
                events,
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    response = draw_workspace_plot_spec(
                        ui,
                        &spec,
                        PlotRenderOptions {
                            max_points_per_trace: 100,
                            data_revision: revision,
                            pinned_cursor_t_s: None,
                            uncertainty_data: None,
                            time_range: None,
                            time_range_revision: 0,
                            plot_height: Some(180.0),
                        },
                        None,
                        None,
                        &[],
                    );
                });
            },
        );
        response
    }

    #[test]
    fn shift_drag_selects_an_interval_without_pan_or_pin_and_cancels_on_escape_or_new_data() {
        let context = egui::Context::default();
        let mut tick = 0;
        let shift = egui::Modifiers {
            shift: true,
            ..egui::Modifiers::NONE
        };
        for _ in 0..4 {
            interval_input(&context, &mut tick, shift, vec![], 0);
        }
        let memory =
            egui_plot::PlotMemory::load(&context, time_series_plot_id("interval-input")).unwrap();
        let transform = memory.transform();
        let at = |time| {
            egui::pos2(
                transform.position_from_point_x(time),
                transform.frame().center().y,
            )
        };
        let button = |pos, pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: shift,
        };
        for (cancel, revision) in [(false, 0), (true, 0), (false, 1)] {
            interval_input(
                &context,
                &mut tick,
                shift,
                vec![egui::Event::PointerMoved(at(8.0)), button(at(8.0), true)],
                0,
            );
            let dragging = interval_input(
                &context,
                &mut tick,
                shift,
                vec![egui::Event::PointerMoved(at(2.0))],
                0,
            );
            assert_eq!(
                dragging.hovered_t_s, None,
                "selecting must not accidentally pin the release"
            );
            assert_eq!(dragging.selected_range, None, "commit only after releasing");
            if cancel {
                interval_input(
                    &context,
                    &mut tick,
                    shift,
                    vec![egui::Event::Key {
                        key: egui::Key::Escape,
                        physical_key: None,
                        pressed: true,
                        repeat: false,
                        modifiers: shift,
                    }],
                    revision,
                );
            }
            let response = interval_input(
                &context,
                &mut tick,
                shift,
                vec![button(at(2.0), false)],
                revision,
            );
            assert_eq!(response.hovered_t_s, None);
            if cancel || revision != 0 {
                assert_eq!(response.selected_range, None);
            } else {
                let selected = response
                    .selected_range
                    .expect("Shift-drag selected a range");
                assert!((selected[0] - 2.0).abs() < 1.0e-6 && (selected[1] - 8.0).abs() < 1.0e-6);
            }
            assert_eq!(
                egui_plot::PlotMemory::load(&context, time_series_plot_id("interval-input"))
                    .unwrap()
                    .bounds(),
                memory.bounds(),
                "range selection does not pan or zoom before the app applies the interval"
            );
        }
    }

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
