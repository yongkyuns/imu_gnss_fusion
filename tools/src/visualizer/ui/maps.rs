//! Map tile providers and trajectory overlay rendering for real and synthetic runs.

use eframe::egui;
use egui_plot::{GridInput, GridMark, Line, Plot, PlotPoints, VLine, uniform_grid_spacer};
use walkers::sources::{Attribution, Mapbox, MapboxStyle, OpenStreetMap, TileSource};
use walkers::{HttpOptions, HttpTiles, MapMemory, Plugin, lon_lat};

use crate::visualizer::math::{ecef_to_ned, heading_endpoint, lla_to_ecef};
use crate::visualizer::model::{
    HeadingSample, MapCursorSample, PlotData, RoadEventKind, RoadEventSample, RoadSegmentSample,
    Trace,
};
use crate::visualizer::theme::{UiPalette, UiTheme};

use super::colors::{
    MapPalette, SeriesColor, cursor_marker_color, event_marker_color, map_marker_color,
    map_trace_color, marker_outline_color, series_source, tooltip_fill, tooltip_text_color,
};
use super::state::{NAVIGATION_FILTER_LABEL, is_reference_trace_name};
use super::trace_query::sample_trace_at;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum MapColorSource {
    None,
    Speed,
    LongitudinalAccel,
    LateralAccel,
    RoadRoughness,
    VehiclePitch,
}

impl MapColorSource {
    pub(super) const ALL: [Self; 6] = [
        Self::None,
        Self::Speed,
        Self::LongitudinalAccel,
        Self::LateralAccel,
        Self::RoadRoughness,
        Self::VehiclePitch,
    ];

    pub(super) fn label(self) -> &'static str {
        match self {
            Self::None => "Trace color",
            Self::Speed => "Speed",
            Self::LongitudinalAccel => "Long accel",
            Self::LateralAccel => "Lat accel",
            Self::RoadRoughness => "Road roughness",
            Self::VehiclePitch => "Vehicle pitch",
        }
    }

    fn unit(self) -> &'static str {
        match self {
            Self::None => "",
            Self::Speed => "m/s",
            Self::LongitudinalAccel | Self::LateralAccel | Self::RoadRoughness => "m/s^2",
            Self::VehiclePitch => "deg",
        }
    }

    fn diverging(self) -> bool {
        matches!(
            self,
            Self::LongitudinalAccel | Self::LateralAccel | Self::VehiclePitch
        )
    }
}

#[derive(Clone, Copy)]
pub(super) struct MapColorScale {
    source: MapColorSource,
    min: f64,
    max: f64,
}

pub(super) struct MapColorSeries {
    scale: MapColorScale,
    points: Vec<[f64; 2]>,
}

pub(super) fn map_color_series(data: &PlotData, source: MapColorSource) -> Option<MapColorSeries> {
    if source == MapColorSource::None {
        return None;
    }
    let points = map_color_points(data, source)?;
    let (min, max) = map_color_range(&points, source)?;
    Some(MapColorSeries {
        scale: MapColorScale { source, min, max },
        points,
    })
}

fn map_color_points(data: &PlotData, source: MapColorSource) -> Option<Vec<[f64; 2]>> {
    match source {
        MapColorSource::None => None,
        MapColorSource::Speed => navigation_horizontal_speed_points(data),
        MapColorSource::LongitudinalAccel => data
            .vehicle_motion_accel
            .iter()
            .find(|trace| trace.name == "Navigation linear acceleration X [m/s^2]")
            .or_else(|| {
                data.vehicle_motion_accel
                    .iter()
                    .find(|trace| trace.name.contains("linear acceleration X"))
            })
            .map(|trace| trace.points.clone()),
        MapColorSource::LateralAccel => data
            .vehicle_motion_accel
            .iter()
            .find(|trace| trace.name == "Navigation linear acceleration Y [m/s^2]")
            .or_else(|| {
                data.vehicle_motion_accel
                    .iter()
                    .find(|trace| trace.name.contains("linear acceleration Y"))
            })
            .map(|trace| trace.points.clone()),
        MapColorSource::RoadRoughness => data
            .navigation_road_roughness
            .iter()
            .find(|trace| trace.name == "Road roughness RMS [m/s^2]")
            .map(|trace| trace.points.clone()),
        MapColorSource::VehiclePitch => data
            .navigation_cmp_att
            .iter()
            .find(|trace| trace.name == "Navigation pitch [deg]")
            .or_else(|| data.navigation_bump_pitch_speed.first())
            .map(|trace| trace.points.clone()),
    }
}

fn navigation_horizontal_speed_points(data: &PlotData) -> Option<Vec<[f64; 2]>> {
    let vel_n = data.navigation_cmp_vel.iter().find(|trace| {
        trace.name == "Navigation velN [m/s]" || trace.name == "Navigation vN [m/s]"
    })?;
    let vel_e = data.navigation_cmp_vel.iter().find(|trace| {
        trace.name == "Navigation velE [m/s]" || trace.name == "Navigation vE [m/s]"
    })?;
    let points = vel_n
        .points
        .iter()
        .filter_map(|point| {
            let t_s = point[0];
            let vn = point[1];
            let ve = sample_trace_at(vel_e, t_s)?;
            (vn.is_finite() && ve.is_finite()).then_some([t_s, vn.hypot(ve)])
        })
        .collect::<Vec<_>>();
    (!points.is_empty()).then_some(points)
}

fn map_color_range(points: &[[f64; 2]], source: MapColorSource) -> Option<(f64, f64)> {
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for point in points {
        let value = point[1];
        if value.is_finite() {
            min = min.min(value);
            max = max.max(value);
        }
    }
    if !min.is_finite() {
        return None;
    }
    if source.diverging() {
        let limit = min.abs().max(max.abs()).max(1.0e-6);
        Some((-limit, limit))
    } else if (max - min).abs() < 1.0e-9 {
        let pad = max.abs().max(1.0) * 0.05;
        Some((min - pad, max + pad))
    } else {
        Some((min, max))
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn native_tile_cache_dir() -> std::path::PathBuf {
    fn absolute_env(name: &str) -> Option<std::path::PathBuf> {
        std::env::var_os(name)
            .map(std::path::PathBuf::from)
            .filter(|path| path.is_absolute())
    }

    let root = if cfg!(target_os = "windows") {
        absolute_env("LOCALAPPDATA")
    } else if cfg!(target_os = "macos") {
        absolute_env("HOME").map(|home| home.join("Library/Caches"))
    } else {
        absolute_env("XDG_CACHE_HOME")
            .or_else(|| absolute_env("HOME").map(|home| home.join(".cache")))
    };
    root.unwrap_or_else(std::env::temp_dir)
        .join("imu-gnss-fusion")
        .join("map-tiles")
}

fn map_http_options() -> HttpOptions {
    #[cfg(not(target_arch = "wasm32"))]
    {
        HttpOptions {
            cache: Some(native_tile_cache_dir()),
            user_agent: Some(walkers::HeaderValue::from_static(concat!(
                "imu-gnss-fusion/",
                env!("CARGO_PKG_VERSION"),
                " (+https://github.com/yongkyuns/imu_gnss_fusion)"
            ))),
            ..HttpOptions::default()
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        // Browser HTTP caching and its own User-Agent remain in control.
        HttpOptions::default()
    }
}

pub(super) fn map_tiles_from_token(
    token: &str,
    theme: UiTheme,
    egui_ctx: egui::Context,
) -> HttpTiles {
    let token = token.trim();
    let options = map_http_options();
    if token.is_empty() {
        HttpTiles::with_options(OpenStreetMap, options, egui_ctx)
    } else {
        let style = match theme {
            UiTheme::Light => MapboxStyle::Light,
            UiTheme::Dark => MapboxStyle::Dark,
        };
        HttpTiles::with_options(
            Mapbox {
                style,
                high_resolution: true,
                access_token: token.to_string(),
            },
            options,
            egui_ctx,
        )
    }
}

/// A restrained shade reduces bright raster glare without obscuring street labels.
/// It is painted before trajectories; provider-styled Mapbox tiles stay unchanged.
pub(super) struct BasemapTheme {
    shade: egui::Color32,
    palette: MapPalette,
}

impl BasemapTheme {
    pub(super) fn new(theme: UiTheme, attribution: &Attribution) -> Self {
        let light_raster = attribution.url == OpenStreetMap.attribution().url;
        let shade = if theme == UiTheme::Dark && light_raster {
            egui::Color32::from_rgba_unmultiplied(19, 23, 29, 44)
        } else {
            egui::Color32::TRANSPARENT
        };
        Self {
            shade,
            palette: MapPalette::new(theme == UiTheme::Dark && !light_raster),
        }
    }

    pub(super) fn palette(&self) -> MapPalette {
        self.palette
    }
}

impl Plugin for BasemapTheme {
    fn run(
        self: Box<Self>,
        ui: &mut egui::Ui,
        response: &egui::Response,
        _projector: &walkers::Projector,
        _map_memory: &MapMemory,
    ) {
        if self.shade != egui::Color32::TRANSPARENT {
            ui.painter()
                .with_clip_rect(response.rect)
                .rect_filled(response.rect, 0.0, self.shade);
        }
    }
}

pub(super) fn draw_map_attribution(
    ui: &mut egui::Ui,
    map_rect: egui::Rect,
    attribution: &Attribution,
) {
    let mapbox = attribution.url == Mapbox::default().attribution().url;
    let two_rows = mapbox && map_rect.width() < 400.0;
    let height = if two_rows {
        46.0
    } else if mapbox {
        26.0
    } else {
        24.0
    };
    let rect = egui::Rect::from_min_max(
        map_rect.left_bottom() + egui::vec2(8.0, -height - 6.0),
        map_rect.right_bottom() + egui::vec2(-8.0, -6.0),
    );
    ui.scope_builder(
        egui::UiBuilder::new()
            .max_rect(rect)
            .layout(egui::Layout::top_down(egui::Align::Min)),
        |ui| {
            egui::Frame::new()
                .fill(tooltip_fill(ui.visuals()))
                .corner_radius(4.0)
                .inner_margin(egui::Margin::symmetric(6, 3))
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(8.0, 2.0);
                    ui.spacing_mut().interact_size.y = 18.0;
                    let osm = OpenStreetMap.attribution();
                    let brand = |ui: &mut egui::Ui| {
                        let logo = if ui.visuals().dark_mode {
                            attribution.logo_light.clone()
                        } else {
                            attribution.logo_dark.clone()
                        };
                        if let Some(logo) = logo {
                            let response = ui.add(
                                egui::Image::new(logo)
                                    .fit_to_exact_size(egui::vec2(80.0, 18.0))
                                    .alt_text("Mapbox")
                                    .sense(egui::Sense::click()),
                            );
                            if response
                                .on_hover_cursor(egui::CursorIcon::PointingHand)
                                .clicked()
                            {
                                ui.ctx()
                                    .open_url(egui::OpenUrl::new_tab("https://www.mapbox.com/"));
                            }
                        }
                        ui.add(egui::Hyperlink::from_label_and_url(
                            egui::RichText::new("© Mapbox").size(10.5),
                            attribution.url,
                        ));
                    };
                    let credits = |ui: &mut egui::Ui| {
                        ui.add(egui::Hyperlink::from_label_and_url(
                            egui::RichText::new(if mapbox {
                                "© OpenStreetMap"
                            } else {
                                "© OpenStreetMap contributors"
                            })
                            .size(10.5),
                            osm.url,
                        ));
                        if mapbox {
                            ui.add(egui::Hyperlink::from_label_and_url(
                                egui::RichText::new("Improve this map").size(10.5),
                                "https://apps.mapbox.com/feedback/",
                            ));
                        }
                    };
                    if two_rows {
                        ui.horizontal(brand);
                        ui.horizontal(credits);
                    } else {
                        ui.horizontal(|ui| {
                            if mapbox {
                                brand(ui);
                            }
                            credits(ui);
                        });
                    }
                });
        },
    );
}

fn map_footer_clearance(map_width: f32) -> f32 {
    // The provider credit can wrap once in the narrowest supported map column.
    if map_width < 400.0 { 60.0 } else { 36.0 }
}

/// Fit the visible route in Web Mercator coordinates, with room for map controls.
/// Called for a new recording or an explicit recenter, never during normal pan/zoom.
pub(super) fn fitted_route_view(
    traces: &[&Trace],
    viewport: egui::Vec2,
) -> Option<(walkers::Position, f64)> {
    let mut points = traces
        .iter()
        .flat_map(|trace| &trace.points)
        .filter(|point| {
            point[0].is_finite() && point[1].is_finite() && (-90.0..=90.0).contains(&point[1])
        });
    let first_lon = points.clone().next()?[0];
    let mercator = |point: &[f64; 2]| {
        let lon = first_lon + (point[0] - first_lon + 180.0).rem_euclid(360.0) - 180.0;
        let lat = point[1].clamp(-85.051_128_78, 85.051_128_78).to_radians();
        [
            (lon + 180.0) / 360.0,
            0.5 - (std::f64::consts::FRAC_PI_4 + lat / 2.0).tan().ln() / std::f64::consts::TAU,
        ]
    };
    let first = mercator(points.next()?);
    let (mut min, mut max) = (first, first);
    for point in points {
        let projected = mercator(point);
        for axis in 0..2 {
            min[axis] = min[axis].min(projected[axis]);
            max[axis] = max[axis].max(projected[axis]);
        }
    }
    let center_x = (min[0] + max[0]) / 2.0;
    let center_y = (min[1] + max[1]) / 2.0;
    let center_lon = (center_x * 360.0).rem_euclid(360.0) - 180.0;
    let center_lat = (std::f64::consts::PI * (1.0 - 2.0 * center_y))
        .sinh()
        .atan()
        .to_degrees();
    let usable = [
        (viewport.x - 96.0).max(64.0) as f64,
        (viewport.y - 96.0).max(64.0) as f64,
    ];
    let zoom = (0..2)
        .map(|axis| (usable[axis] / (256.0 * (max[axis] - min[axis]).max(1.0e-12))).log2())
        .fold(20.0_f64, f64::min)
        .clamp(1.0, 20.0);
    Some((lon_lat(center_lon, center_lat), zoom))
}

pub(super) struct TrackOverlay<'a> {
    pub(super) palette: MapPalette,
    pub(super) traces: Vec<&'a Trace>,
    pub(super) baseline_traces: Vec<&'a Trace>,
    pub(super) headings: Vec<&'a HeadingSample>,
    pub(super) cursor_samples: Vec<&'a MapCursorSample>,
    pub(super) baseline_cursor_samples: Option<&'a [MapCursorSample]>,
    pub(super) hovered_time: Option<&'a std::cell::Cell<Option<f64>>>,
    pub(super) road_events: Vec<&'a RoadEventSample>,
    pub(super) road_segments: Vec<&'a RoadSegmentSample>,
    pub(super) map_color: Option<MapColorSeries>,
    pub(super) show_heading: bool,
    pub(super) cursor_t_s: Option<f64>,
    pub(super) selected_range: Option<[f64; 2]>,
}

impl Plugin for TrackOverlay<'_> {
    fn run(
        self: Box<Self>,
        ui: &mut egui::Ui,
        response: &egui::Response,
        projector: &walkers::Projector,
        map_memory: &MapMemory,
    ) {
        let map_rect = response.rect.intersect(ui.clip_rect());
        let painter = ui.painter().with_clip_rect(map_rect);
        let visuals = ui.visuals().clone();
        let projection_offset = map_rect.center() - response.rect.center();
        let projection = MapOverlayProjection::new(projector, map_rect, projection_offset);
        let point_stride = map_trace_point_stride(map_memory.zoom());
        let min_step = map_trace_min_pixel_step(map_memory.zoom());
        let min_step_sq = min_step * min_step;
        let mut metric_sources = Vec::with_capacity(2);
        for (tr, baseline) in self
            .baseline_traces
            .iter()
            .map(|trace| (trace, true))
            .chain(self.traces.iter().map(|trace| (trace, false)))
        {
            if tr.points.len() < 2 {
                continue;
            }
            if !baseline
                && let Some(color_scale) = self.map_color.as_ref()
                && draw_colorized_map_trace(
                    &painter,
                    projection,
                    tr,
                    &self.cursor_samples,
                    color_scale,
                    (point_stride, min_step_sq),
                    self.palette,
                )
            {
                if let Some(source) = series_source(&tr.name)
                    && !metric_sources.contains(&source)
                {
                    metric_sources.push(source);
                }
                continue;
            }
            let width = match series_source(&tr.name) {
                Some(SeriesColor::Navigation | SeriesColor::Outage) => 2.6,
                Some(SeriesColor::Reference) => 1.9,
                _ => 2.1,
            };
            let mut segment = Vec::<egui::Pos2>::with_capacity(tr.points.len().min(8192));
            let mut last_drawn: Option<egui::Pos2> = None;
            let mut pending: Option<egui::Pos2> = None;
            for p in tr.points.iter().step_by(point_stride) {
                let lon = p[0];
                let lat = p[1];
                if !lon.is_finite() || !lat.is_finite() || !projection.contains(lon, lat) {
                    if segment.len() >= 2 {
                        draw_map_trace_segment(
                            &painter,
                            segment,
                            &tr.name,
                            self.palette,
                            width,
                            baseline,
                        );
                    }
                    segment = Vec::new();
                    last_drawn = None;
                    pending = None;
                    continue;
                }
                let pos = projection.project(lon, lat);
                match last_drawn {
                    None => {
                        segment.push(pos);
                        last_drawn = Some(pos);
                    }
                    Some(last) if last.distance_sq(pos) >= min_step_sq => {
                        if let Some(pending) = pending.take()
                            && last.distance_sq(pending) >= min_step_sq
                            && pending.distance_sq(pos) >= min_step_sq
                        {
                            segment.push(pending);
                        }
                        segment.push(pos);
                        last_drawn = Some(pos);
                    }
                    Some(_) => {
                        pending = Some(pos);
                    }
                }
            }
            if let (Some(last), Some(pending)) = (last_drawn, pending)
                && last.distance_sq(pending) > 0.0
            {
                segment.push(pending);
            }
            if segment.len() >= 2 {
                draw_map_trace_segment(&painter, segment, &tr.name, self.palette, width, baseline);
            }
        }
        if let Some(range) = self.selected_range {
            draw_selected_interval(
                &painter,
                projection,
                &self,
                range,
                (point_stride, min_step_sq),
            );
        }
        if let Some(color_scale) = self.map_color.as_ref() {
            draw_map_color_legend(&painter, map_rect, color_scale.scale, &visuals);
        }
        let hover_pos = ui.input(|input| input.pointer.hover_pos());
        if let Some(hovered_time) = self.hovered_time
            && response.hovered()
            && !response.dragged()
            && let Some(pointer) = hover_pos.filter(|point| map_rect.contains(*point))
        {
            // The outage-colored trace is a subset of the ordinary navigation
            // path. Its cursor samples omit the gaps between outage windows.
            let is_full_path =
                |trace: &&Trace| trace.name != "Navigation path during GNSS outage (lon,lat)";
            let current = self
                .traces
                .iter()
                .copied()
                .filter(is_full_path)
                .filter_map(|trace| {
                    nearest_projected_map_path(
                        projection,
                        self.cursor_samples
                            .iter()
                            .copied()
                            .filter(|sample| sample.trace_name == trace.name),
                        pointer,
                        point_stride,
                        self.cursor_t_s,
                    )
                });
            let baseline = self
                .baseline_traces
                .iter()
                .copied()
                .filter(is_full_path)
                .filter_map(|trace| {
                    nearest_projected_map_path(
                        projection,
                        self.baseline_cursor_samples?
                            .iter()
                            .filter(|sample| sample.trace_name == trace.name),
                        pointer,
                        point_stride,
                        self.cursor_t_s,
                    )
                });
            hovered_time.set(
                closest_timed_candidate(current.chain(baseline), pointer, self.cursor_t_s)
                    .map(|(_, time)| time),
            );
        }
        if let Some(color_series) = self.map_color.as_ref()
            && let Some(mouse_pos) = hover_pos
            && map_rect.contains(mouse_pos)
            && !map_event_hover_plot_visible(
                projection,
                &self.cursor_samples,
                &self.road_events,
                &self.road_segments,
                mouse_pos,
            )
        {
            draw_map_color_hover_tooltip(
                ui,
                &painter,
                projection,
                &self.cursor_samples,
                color_series,
                mouse_pos,
                point_stride,
            );
        }

        if self.show_heading {
            let mut last_tick_t = f64::NEG_INFINITY;
            for h in &self.headings {
                if h.t_s - last_tick_t < 1.0 {
                    continue;
                }
                last_tick_t = h.t_s;
                let from = projection.project(h.lon_deg, h.lat_deg);
                let (tip_lat, tip_lon) = heading_endpoint(h.lat_deg, h.lon_deg, h.yaw_deg, 6.0);
                let to = projection.project(tip_lon, tip_lat);
                painter.line_segment([from, to], egui::Stroke::new(3.2_f32, self.palette.halo()));
                painter.line_segment(
                    [from, to],
                    egui::Stroke::new(1.6_f32, self.palette.foreground()),
                );
            }
        }

        draw_road_segment_overlays(
            ui,
            &painter,
            projection,
            &self.cursor_samples,
            &self.road_segments,
            &visuals,
        );
        draw_road_event_markers(ui, &painter, projection, &self.road_events, &visuals);

        if let Some(t_s) = self.cursor_t_s {
            draw_map_cursor_markers(
                &painter,
                projection,
                &self.traces,
                &self.cursor_samples,
                t_s,
                &visuals,
                self.palette,
            );
        }

        if self.show_heading
            && let Some(mouse_pos) = ui.input(|i| i.pointer.hover_pos())
            && map_rect.contains(mouse_pos)
        {
            let mut best: Option<(f32, &HeadingSample, egui::Pos2)> = None;
            let step = (self.headings.len() / 200).max(1);
            for h in self.headings.iter().step_by(step) {
                let p = projection.project(h.lon_deg, h.lat_deg);
                let d2 = p.distance_sq(mouse_pos);
                match best {
                    Some((bd2, _, _)) if d2 >= bd2 => {}
                    _ => best = Some((d2, h, p)),
                }
            }
            if let Some((d2, h, p)) = best
                && d2 <= 12.0_f32 * 12.0_f32
            {
                painter.circle_filled(p, 3.0, cursor_marker_color(&visuals));
                let label = format!("t={:.2}s", h.t_s);
                let bg_min = p + egui::vec2(8.0, -24.0);
                let bg_rect = egui::Rect::from_min_size(bg_min, egui::vec2(78.0, 18.0));
                painter.rect_filled(bg_rect, 4.0, tooltip_fill(&visuals));
                painter.text(
                    bg_min + egui::vec2(6.0, 2.0),
                    egui::Align2::LEFT_TOP,
                    label,
                    egui::FontId::monospace(12.0),
                    tooltip_text_color(&visuals),
                );
            }
        }
        draw_map_source_legend(&painter, map_rect, &self, &metric_sources, &visuals);
    }
}

/// The casing follows the same dash geometry, so reference gaps remain visible.
fn draw_map_trace_segment(
    painter: &egui::Painter,
    mut points: Vec<egui::Pos2>,
    name: &str,
    palette: MapPalette,
    width: f32,
    baseline: bool,
) {
    points.dedup();
    if points.len() < 2 {
        return;
    }
    let color = palette.trace_color(name);
    let stroke = egui::Stroke::new(
        width,
        if baseline {
            super::colors::baseline_color(color)
        } else {
            color
        },
    );
    let casing = egui::Stroke::new(width + 1.6, palette.halo());
    if baseline || is_reference_trace_name(name) {
        painter.extend(egui::Shape::dashed_line(&points, casing, 7.0, 5.0));
        painter.extend(egui::Shape::dashed_line(&points, stroke, 7.0, 5.0));
    } else {
        painter.add(egui::epaint::PathShape::line(points.clone(), casing));
        painter.add(egui::epaint::PathShape::line(points, stroke));
    }
}

/// Emphasize the time interval without removing the surrounding route context.
fn draw_selected_interval(
    painter: &egui::Painter,
    projection: MapOverlayProjection<'_>,
    overlay: &TrackOverlay<'_>,
    [start, end]: [f64; 2],
    (stride, min_step_sq): (usize, f32),
) {
    for trace in &overlay.traces {
        let metric = overlay
            .map_color
            .as_ref()
            .filter(|_| is_navigation_map_trace(&trace.name));
        let mut previous = None;
        let mut segment = Vec::new();
        let flush = |segment: &mut Vec<egui::Pos2>| {
            if segment.len() >= 2 {
                draw_map_trace_segment(
                    painter,
                    std::mem::take(segment),
                    &trace.name,
                    overlay.palette,
                    3.8,
                    false,
                );
            }
            segment.clear();
        };
        for sample in overlay
            .cursor_samples
            .iter()
            .copied()
            .filter(|sample| sample.trace_name == trace.name)
            .step_by(stride)
        {
            if sample.t_s >= start
                && sample.t_s <= end
                && sample.lon_deg.is_finite()
                && sample.lat_deg.is_finite()
                && projection.contains(sample.lon_deg, sample.lat_deg)
            {
                let pos = projection.project(sample.lon_deg, sample.lat_deg);
                if let Some(metric) = metric {
                    // Keep the same screen-space density as the ordinary metric
                    // route instead of emitting two shapes per raw IMU sample.
                    if previous.is_some_and(|(last, _): (egui::Pos2, f64)| {
                        last.distance_sq(pos) < min_step_sq
                    }) {
                        continue;
                    }
                    draw_colorized_segment(
                        painter,
                        &mut previous,
                        pos,
                        sample.t_s,
                        metric,
                        overlay.palette,
                        3.8,
                    );
                } else {
                    segment.push(pos);
                }
            } else {
                previous = None;
                flush(&mut segment);
            }
        }
        flush(&mut segment);
    }
}

fn draw_colorized_map_trace(
    painter: &egui::Painter,
    projection: MapOverlayProjection<'_>,
    trace: &Trace,
    cursor_samples: &[&MapCursorSample],
    color_series: &MapColorSeries,
    (point_stride, min_step_sq): (usize, f32),
    palette: MapPalette,
) -> bool {
    if !is_navigation_map_trace(trace.name.as_str()) {
        return false;
    }
    let mut drew_any = false;
    let mut previous: Option<(egui::Pos2, f64)> = None;
    let mut last_drawn: Option<egui::Pos2> = None;
    let mut pending: Option<(egui::Pos2, f64)> = None;

    for sample in cursor_samples
        .iter()
        .copied()
        .filter(|sample| sample.trace_name == trace.name)
        .step_by(point_stride)
    {
        if !sample.t_s.is_finite()
            || !sample.lon_deg.is_finite()
            || !sample.lat_deg.is_finite()
            || !projection.contains(sample.lon_deg, sample.lat_deg)
        {
            previous = None;
            last_drawn = None;
            pending = None;
            continue;
        }
        let pos = projection.project(sample.lon_deg, sample.lat_deg);
        let accepted = match last_drawn {
            None => true,
            Some(last) if last.distance_sq(pos) >= min_step_sq => true,
            Some(_) => {
                pending = Some((pos, sample.t_s));
                false
            }
        };
        if !accepted {
            continue;
        }
        if let Some((pending_pos, pending_t_s)) = pending.take()
            && let Some(last) = last_drawn
            && last.distance_sq(pending_pos) >= min_step_sq
            && pending_pos.distance_sq(pos) >= min_step_sq
        {
            draw_colorized_segment(
                painter,
                &mut previous,
                pending_pos,
                pending_t_s,
                color_series,
                palette,
                2.6,
            );
        }
        draw_colorized_segment(
            painter,
            &mut previous,
            pos,
            sample.t_s,
            color_series,
            palette,
            2.6,
        );
        last_drawn = Some(pos);
        drew_any = true;
    }

    if let Some((pending_pos, pending_t_s)) = pending
        && last_drawn
            .map(|last| last.distance_sq(pending_pos) > 0.0)
            .unwrap_or(false)
    {
        draw_colorized_segment(
            painter,
            &mut previous,
            pending_pos,
            pending_t_s,
            color_series,
            palette,
            2.6,
        );
        drew_any = true;
    }
    drew_any
}

fn is_navigation_map_trace(name: &str) -> bool {
    name == "Navigation path (lon,lat)" || name == "Navigation path during GNSS outage (lon,lat)"
}

fn draw_colorized_segment(
    painter: &egui::Painter,
    previous: &mut Option<(egui::Pos2, f64)>,
    current_pos: egui::Pos2,
    current_t_s: f64,
    color_series: &MapColorSeries,
    palette: MapPalette,
    width: f32,
) {
    if let Some((previous_pos, previous_t_s)) = *previous
        && previous_pos != current_pos
    {
        let color_t_s = 0.5 * (previous_t_s + current_t_s);
        let color = map_color_at(color_series, color_t_s);
        painter.line_segment(
            [previous_pos, current_pos],
            egui::Stroke::new(width + 1.6, palette.halo()),
        );
        painter.line_segment([previous_pos, current_pos], egui::Stroke::new(width, color));
    }
    *previous = Some((current_pos, current_t_s));
}

fn map_color_at(color_series: &MapColorSeries, t_s: f64) -> egui::Color32 {
    let value = sample_points_at(&color_series.points, t_s).unwrap_or(color_series.scale.min);
    map_scalar_color(
        normalize_map_color(value, color_series.scale.min, color_series.scale.max),
        color_series.scale.source.diverging(),
    )
}

fn sample_points_at(points: &[[f64; 2]], t_s: f64) -> Option<f64> {
    let idx = points.partition_point(|point| point[0] < t_s);
    let point = match (idx.checked_sub(1), points.get(idx)) {
        (Some(prev_idx), Some(next)) => {
            let prev = points[prev_idx];
            if (t_s - prev[0]).abs() <= (next[0] - t_s).abs() {
                prev
            } else {
                *next
            }
        }
        (Some(prev_idx), None) => points[prev_idx],
        (None, Some(next)) => *next,
        (None, None) => return None,
    };
    point[1].is_finite().then_some(point[1])
}

fn normalize_map_color(value: f64, min: f64, max: f64) -> f32 {
    if !value.is_finite() || !min.is_finite() || !max.is_finite() || max <= min {
        return 0.0;
    }
    ((value - min) / (max - min)).clamp(0.0, 1.0) as f32
}

fn map_scalar_color(t: f32, diverging: bool) -> egui::Color32 {
    if diverging {
        if t < 0.5 {
            lerp_color(
                egui::Color32::from_rgb(48, 103, 178),
                egui::Color32::from_rgb(236, 237, 232),
                t * 2.0,
            )
        } else {
            lerp_color(
                egui::Color32::from_rgb(236, 237, 232),
                egui::Color32::from_rgb(186, 82, 32),
                (t - 0.5) * 2.0,
            )
        }
    } else {
        // A sequential luminance ramp avoids the artificial bands of a rainbow.
        let stops = [
            egui::Color32::from_rgb(68, 1, 84),
            egui::Color32::from_rgb(59, 82, 139),
            egui::Color32::from_rgb(33, 145, 140),
            egui::Color32::from_rgb(94, 201, 98),
            egui::Color32::from_rgb(253, 231, 37),
        ];
        let scaled = t.clamp(0.0, 1.0) * (stops.len() - 1) as f32;
        let i = scaled.floor() as usize;
        let j = (i + 1).min(stops.len() - 1);
        lerp_color(stops[i], stops[j], scaled - i as f32)
    }
}

fn lerp_color(a: egui::Color32, b: egui::Color32, t: f32) -> egui::Color32 {
    let t = t.clamp(0.0, 1.0);
    let lerp = |x: u8, y: u8| -> u8 { (x as f32 + (y as f32 - x as f32) * t).round() as u8 };
    egui::Color32::from_rgba_unmultiplied(
        lerp(a.r(), b.r()),
        lerp(a.g(), b.g()),
        lerp(a.b(), b.b()),
        lerp(a.a(), b.a()),
    )
}

fn draw_map_source_legend(
    painter: &egui::Painter,
    map_rect: egui::Rect,
    overlay: &TrackOverlay<'_>,
    metric_sources: &[SeriesColor],
    visuals: &egui::Visuals,
) {
    let traces = &overlay.traces;
    let color_scale = overlay.map_color.as_ref().map(|series| series.scale);
    let palette = overlay.palette;
    let reference_label = if traces
        .iter()
        .any(|trace| trace.name.starts_with("Synthetic truth"))
    {
        "Synthetic truth"
    } else {
        "Reference"
    };
    let sources = [
        (SeriesColor::Navigation, "Navigation"),
        (SeriesColor::Gnss, "Input GNSS"),
        (SeriesColor::Reference, reference_label),
        (SeriesColor::Outage, "GNSS outage"),
    ];
    let mut visible: Vec<_> = sources
        .into_iter()
        .filter(|(source, _)| {
            traces
                .iter()
                .any(|trace| trace.points.len() >= 2 && series_source(&trace.name) == Some(*source))
        })
        .map(|(source, label)| (source, label, false))
        .collect();
    if overlay
        .baseline_traces
        .iter()
        .any(|trace| trace.points.len() >= 2)
    {
        visible.push((SeriesColor::Navigation, "Baseline", true));
    }
    if visible.is_empty() {
        return;
    }
    let row_height = 18.0;
    let height = 12.0 + row_height * visible.len() as f32;
    // On a narrow map, sit below the color-source control on the opposite side.
    let top = if map_rect.width() < 300.0 { 42.0 } else { 8.0 };
    let bottom_space =
        map_footer_clearance(map_rect.width()) + if color_scale.is_some() { 54.0 } else { 0.0 };
    if map_rect.width() < 152.0 || map_rect.height() < height + top + bottom_space {
        return;
    }
    let rect = egui::Rect::from_min_size(
        map_rect.left_top() + egui::vec2(8.0, top),
        egui::vec2(136.0, height),
    );
    painter.rect_filled(rect, 5.0, tooltip_fill(visuals).gamma_multiply(0.96));
    for (row, (source, label, baseline)) in visible.into_iter().enumerate() {
        let y = rect.top() + 6.0 + (row as f32 + 0.5) * row_height;
        let a = egui::pos2(rect.left() + 9.0, y);
        let b = a + egui::vec2(23.0, 0.0);
        let color = palette.source_color(source);
        let color = if baseline {
            super::colors::baseline_color(color)
        } else {
            color
        };
        if baseline || source == SeriesColor::Reference {
            painter.extend(egui::Shape::dashed_line(
                &[a, b],
                egui::Stroke::new(3.6_f32, palette.halo()),
                7.0,
                5.0,
            ));
            painter.extend(egui::Shape::dashed_line(
                &[a, b],
                egui::Stroke::new(2.0_f32, color),
                7.0,
                5.0,
            ));
        } else if metric_sources.contains(&source)
            && let Some(scale) = color_scale
        {
            painter.line_segment([a, b], egui::Stroke::new(4.2_f32, palette.halo()));
            for i in 0..12 {
                let t = (i as f32 + 0.5) / 12.0;
                let left = a + (b - a) * (i as f32 / 12.0);
                let right = a + (b - a) * ((i + 1) as f32 / 12.0);
                painter.line_segment(
                    [left, right],
                    egui::Stroke::new(2.6_f32, map_scalar_color(t, scale.source.diverging())),
                );
            }
        } else {
            painter.line_segment([a, b], egui::Stroke::new(4.0_f32, palette.halo()));
            painter.line_segment([a, b], egui::Stroke::new(2.4_f32, color));
        }
        painter.text(
            egui::pos2(rect.left() + 40.0, y),
            egui::Align2::LEFT_CENTER,
            label,
            egui::FontId::proportional(11.5),
            tooltip_text_color(visuals),
        );
    }
}

fn draw_map_color_legend(
    painter: &egui::Painter,
    map_rect: egui::Rect,
    color_scale: MapColorScale,
    visuals: &egui::Visuals,
) {
    let width = (map_rect.width() - 20.0).min(184.0);
    let height = 54.0;
    if width < 140.0 || map_rect.height() < height + 44.0 {
        return;
    }
    let rect = egui::Rect::from_min_size(
        map_rect.left_bottom() + egui::vec2(10.0, -height - map_footer_clearance(map_rect.width())),
        egui::vec2(width, height),
    );
    painter.rect_filled(rect, 5.0, tooltip_fill(visuals));
    painter.text(
        rect.left_top() + egui::vec2(8.0, 6.0),
        egui::Align2::LEFT_TOP,
        format!(
            "{} · {}",
            color_scale.source.label(),
            color_scale.source.unit()
        ),
        egui::FontId::proportional(11.5),
        tooltip_text_color(visuals),
    );
    let gradient_rect = egui::Rect::from_min_size(
        rect.left_top() + egui::vec2(8.0, 23.0),
        egui::vec2(width - 16.0, 7.0),
    );
    let steps = 40;
    for i in 0..steps {
        let t0 = i as f32 / steps as f32;
        let t1 = (i + 1) as f32 / steps as f32;
        let x0 = egui::lerp(gradient_rect.x_range(), t0);
        let x1 = egui::lerp(gradient_rect.x_range(), t1);
        let step_rect = egui::Rect::from_min_max(
            egui::pos2(x0, gradient_rect.top()),
            egui::pos2(x1 + 0.5, gradient_rect.bottom()),
        );
        painter.rect_filled(
            step_rect,
            0.0,
            map_scalar_color((t0 + t1) * 0.5, color_scale.source.diverging()),
        );
    }
    painter.text(
        rect.left_top() + egui::vec2(8.0, 34.0),
        egui::Align2::LEFT_TOP,
        format!("{:.2}", color_scale.min),
        egui::FontId::monospace(11.0),
        tooltip_text_color(visuals),
    );
    painter.text(
        rect.right_top() + egui::vec2(-8.0, 34.0),
        egui::Align2::RIGHT_TOP,
        format!("{:.2}", color_scale.max),
        egui::FontId::monospace(11.0),
        tooltip_text_color(visuals),
    );
}

fn draw_map_color_hover_tooltip(
    ui: &mut egui::Ui,
    painter: &egui::Painter,
    projection: MapOverlayProjection<'_>,
    cursor_samples: &[&MapCursorSample],
    color_series: &MapColorSeries,
    mouse_pos: egui::Pos2,
    point_stride: usize,
) {
    let visuals = ui.visuals().clone();
    let Some((pos, t_s)) =
        nearest_colorized_map_sample(projection, cursor_samples, mouse_pos, point_stride)
    else {
        return;
    };
    let Some(value) = sample_points_at(&color_series.points, t_s) else {
        return;
    };
    let color = map_color_at(color_series, t_s);
    painter.circle_filled(pos, 4.0, color);
    painter.circle_stroke(
        pos,
        4.0,
        egui::Stroke::new(1.2_f32, marker_outline_color(&visuals)),
    );
    draw_map_color_window_markers(
        painter,
        projection,
        cursor_samples,
        t_s,
        10.0,
        color,
        &visuals,
    );
    let bg_min = pos + egui::vec2(10.0, -42.0);
    show_map_color_tooltip(ui, bg_min, color_series, t_s, value, color, &visuals);
}

fn map_event_hover_plot_visible(
    projection: MapOverlayProjection<'_>,
    cursor_samples: &[&MapCursorSample],
    events: &[&RoadEventSample],
    segments: &[&RoadSegmentSample],
    mouse_pos: egui::Pos2,
) -> bool {
    events.iter().any(|event| {
        event_has_trigger_plot(&event.trigger_traces)
            && projection.contains(event.lon_deg, event.lat_deg)
            && projection
                .project(event.lon_deg, event.lat_deg)
                .distance_sq(mouse_pos)
                <= 12.0_f32 * 12.0_f32
    }) || segments.iter().any(|segment| {
        event_has_trigger_plot(&segment.trigger_traces)
            && road_segment_hovered(projection, cursor_samples, segment, mouse_pos)
    })
}

fn event_has_trigger_plot(traces: &[Trace]) -> bool {
    traces
        .iter()
        .any(|trace| trace.points.iter().any(|point| point[1].is_finite()))
}

fn road_segment_hovered(
    projection: MapOverlayProjection<'_>,
    cursor_samples: &[&MapCursorSample],
    segment: &RoadSegmentSample,
    mouse_pos: egui::Pos2,
) -> bool {
    let start = sample_map_cursor_at(
        cursor_samples,
        "Navigation path (lon,lat)",
        segment.start_t_s,
    );
    let end = sample_map_cursor_at(cursor_samples, "Navigation path (lon,lat)", segment.end_t_s);
    [start, end]
        .into_iter()
        .flatten()
        .filter(|sample| projection.contains(sample.lon_deg, sample.lat_deg))
        .map(|sample| projection.project(sample.lon_deg, sample.lat_deg))
        .any(|pos| pos.distance_sq(mouse_pos) <= 13.0_f32 * 13.0_f32)
}

fn draw_map_color_window_markers(
    painter: &egui::Painter,
    projection: MapOverlayProjection<'_>,
    cursor_samples: &[&MapCursorSample],
    center_t_s: f64,
    half_window_s: f64,
    color: egui::Color32,
    visuals: &egui::Visuals,
) {
    let stroke = egui::Stroke::new(1.4_f32, color);
    let outline = egui::Stroke::new(1.2_f32, marker_outline_color(visuals));
    for t_s in [center_t_s - half_window_s, center_t_s + half_window_s] {
        let Some(sample) = sample_colorized_map_cursor_at(cursor_samples, t_s, 2.0) else {
            continue;
        };
        if !projection.contains(sample.lon_deg, sample.lat_deg) {
            continue;
        }
        let pos = projection.project(sample.lon_deg, sample.lat_deg);
        painter.circle_stroke(pos, 4.5, outline);
        painter.circle_stroke(pos, 3.2, stroke);
    }
}

fn nearest_colorized_map_sample(
    projection: MapOverlayProjection<'_>,
    cursor_samples: &[&MapCursorSample],
    mouse_pos: egui::Pos2,
    point_stride: usize,
) -> Option<(egui::Pos2, f64)> {
    nearest_projected_map_path(
        projection,
        cursor_samples
            .iter()
            .copied()
            .filter(|sample| is_navigation_map_trace(&sample.trace_name)),
        mouse_pos,
        point_stride,
        None,
    )
}

fn nearest_projected_map_path<'a>(
    projection: MapOverlayProjection<'_>,
    samples: impl Iterator<Item = &'a MapCursorSample>,
    mouse_pos: egui::Pos2,
    point_stride: usize,
    cursor_time: Option<f64>,
) -> Option<(egui::Pos2, f64)> {
    nearest_timed_path_sample(
        samples.step_by(point_stride.max(1)).map(|sample| {
            (sample.t_s.is_finite()
                && sample.lon_deg.is_finite()
                && sample.lat_deg.is_finite()
                && projection.contains(sample.lon_deg, sample.lat_deg))
            .then(|| {
                (
                    projection.project(sample.lon_deg, sample.lat_deg),
                    sample.t_s,
                )
            })
        }),
        mouse_pos,
        cursor_time,
    )
}

pub(super) fn closest_timed_candidate(
    candidates: impl Iterator<Item = (egui::Pos2, f64)>,
    mouse_pos: egui::Pos2,
    cursor_time: Option<f64>,
) -> Option<(egui::Pos2, f64)> {
    candidates
        .filter(|(point, _)| point.distance_sq(mouse_pos) <= 10.0_f32.powi(2))
        .min_by(|(a, ta), (b, tb)| {
            a.distance_sq(mouse_pos)
                .total_cmp(&b.distance_sq(mouse_pos))
                .then_with(|| {
                    cursor_time.map_or_else(
                        || ta.total_cmp(tb),
                        |time| (ta - time).abs().total_cmp(&(tb - time).abs()),
                    )
                })
        })
}

/// Resolve a screen-space path hit to acquisition time, respecting explicit
/// gaps and preserving the nearby inspection time when paths coincide.
pub(super) fn nearest_timed_path_sample(
    samples: impl Iterator<Item = Option<(egui::Pos2, f64)>>,
    mouse_pos: egui::Pos2,
    cursor_time: Option<f64>,
) -> Option<(egui::Pos2, f64)> {
    let mut previous: Option<(egui::Pos2, f64)> = None;
    let candidates = samples.filter_map(|current| {
        let before = std::mem::replace(&mut previous, current);
        let (point, time) = current?;
        if let Some((start, start_t)) = before.filter(|(_, start_t)| *start_t < time) {
            let (closest, fraction, _) = closest_point_on_segment(start, point, mouse_pos);
            let time = if start == point {
                cursor_time.unwrap_or(start_t).clamp(start_t, time)
            } else {
                start_t + (time - start_t) * f64::from(fraction)
            };
            Some((closest, time))
        } else {
            Some((point, time))
        }
    });
    closest_timed_candidate(candidates, mouse_pos, cursor_time)
}

fn closest_point_on_segment(
    start: egui::Pos2,
    end: egui::Pos2,
    point: egui::Pos2,
) -> (egui::Pos2, f32, f32) {
    let segment = end - start;
    let segment_len_sq = segment.length_sq();
    let fraction = if segment_len_sq > f32::EPSILON {
        ((point - start).dot(segment) / segment_len_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let closest = start + segment * fraction;
    (closest, fraction, closest.distance_sq(point))
}

fn sample_colorized_map_cursor_at(
    samples: &[&MapCursorSample],
    t_s: f64,
    max_dt_s: f64,
) -> Option<MapCursorSample> {
    if !t_s.is_finite() {
        return None;
    }
    samples
        .iter()
        .filter(|sample| is_navigation_map_trace(sample.trace_name.as_str()))
        .min_by(|a, b| {
            let da = (a.t_s - t_s).abs();
            let db = (b.t_s - t_s).abs();
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        })
        .filter(|sample| (sample.t_s - t_s).abs() <= max_dt_s)
        .map(|sample| (**sample).clone())
}

fn show_map_color_tooltip(
    ui: &mut egui::Ui,
    pos: egui::Pos2,
    color_series: &MapColorSeries,
    t_s: f64,
    value: f64,
    color: egui::Color32,
    visuals: &egui::Visuals,
) {
    let id = egui::Id::new(("map_color_tooltip", color_series.scale.source.label()));
    egui::Area::new(id)
        .order(egui::Order::Tooltip)
        .interactable(false)
        .fixed_pos(pos)
        .show(ui.ctx(), |ui| {
            egui::Frame::popup(ui.style())
                .fill(tooltip_fill(visuals))
                .inner_margin(egui::Margin::same(6))
                .corner_radius(egui::CornerRadius::same(4))
                .show(ui, |ui| {
                    ui.set_width(312.0);
                    ui.label(
                        egui::RichText::new(format!(
                            "{}: {:+.3} {}",
                            color_series.scale.source.label(),
                            value,
                            color_series.scale.source.unit()
                        ))
                        .monospace()
                        .color(tooltip_text_color(visuals)),
                    );
                    ui.label(
                        egui::RichText::new(format!("Time: {:.2} s", t_s))
                            .monospace()
                            .color(tooltip_text_color(visuals)),
                    );
                    ui.add_space(4.0);
                    show_map_color_hover_plot(ui, color_series, t_s, color, visuals);
                });
        });
}

fn show_map_color_hover_plot(
    ui: &mut egui::Ui,
    color_series: &MapColorSeries,
    t_s: f64,
    color: egui::Color32,
    visuals: &egui::Visuals,
) {
    let window = map_color_window_points(&color_series.points, t_s, 10.0);
    if window.len() < 2 {
        return;
    }
    let y_range =
        points_y_range(&window).unwrap_or((color_series.scale.min, color_series.scale.max));
    let id = format!("map_color_hover_plot_{}", color_series.scale.source.label());
    let plot = Plot::new(id)
        .height(132.0)
        .show_x(false)
        .show_y(true)
        .grid_spacing(egui::emath::Rangef::new(10.0, 1400.0))
        .x_grid_spacer(popup_plot_grid_marks)
        .y_grid_spacer(popup_plot_grid_marks)
        .allow_drag(false)
        .allow_zoom(false)
        .allow_scroll(false)
        .include_x(t_s - 10.0)
        .include_x(t_s + 10.0)
        .include_y(y_range.0)
        .include_y(y_range.1);
    plot.show(ui, |plot_ui| {
        plot_ui.line(
            Line::new(color_series.scale.source.label(), PlotPoints::from(window))
                .color(SeriesColor::Navigation.resolve(visuals)),
        );
        plot_ui.vline(
            VLine::new("cursor", t_s)
                .name("")
                .allow_hover(false)
                .color(color),
        );
    });
}

fn map_color_window_points(
    points: &[[f64; 2]],
    center_t_s: f64,
    half_window_s: f64,
) -> Vec<[f64; 2]> {
    let start_t_s = center_t_s - half_window_s;
    let end_t_s = center_t_s + half_window_s;
    points
        .iter()
        .copied()
        .filter(|point| {
            point[0].is_finite()
                && point[1].is_finite()
                && point[0] >= start_t_s
                && point[0] <= end_t_s
        })
        .collect()
}

fn points_y_range(points: &[[f64; 2]]) -> Option<(f64, f64)> {
    finite_points_y_range(points.iter())
}

fn finite_points_y_range<'a>(points: impl Iterator<Item = &'a [f64; 2]>) -> Option<(f64, f64)> {
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for point in points {
        if point[1].is_finite() {
            min_y = min_y.min(point[1]);
            max_y = max_y.max(point[1]);
        }
    }
    min_y
        .is_finite()
        .then_some(expand_degenerate_range(min_y, max_y))
}

fn draw_road_event_markers(
    ui: &mut egui::Ui,
    painter: &egui::Painter,
    projection: MapOverlayProjection<'_>,
    events: &[&RoadEventSample],
    visuals: &egui::Visuals,
) {
    let stroke = egui::Stroke::new(1.4_f32, marker_outline_color(visuals));
    let hover_pos = painter.ctx().input(|input| input.pointer.hover_pos());
    for event in events {
        if !projection.contains(event.lon_deg, event.lat_deg) {
            continue;
        }
        let color = event_marker_color(event.kind.as_str(), visuals);
        let pos = projection.project(event.lon_deg, event.lat_deg);
        painter.circle_filled(pos, 6.5, color);
        painter.circle_stroke(pos, 6.5, stroke);
        let Some(hover_pos) = hover_pos else {
            continue;
        };
        if pos.distance_sq(hover_pos) > 12.0_f32 * 12.0_f32 {
            continue;
        }
        let bg_min = pos + egui::vec2(8.0, -26.0);
        show_road_event_tooltip(ui, bg_min, event, color, visuals);
    }
}

fn show_road_event_tooltip(
    ui: &mut egui::Ui,
    pos: egui::Pos2,
    event: &RoadEventSample,
    event_color: egui::Color32,
    visuals: &egui::Visuals,
) {
    let id = egui::Id::new((
        "road_event_tooltip",
        event.kind.as_str(),
        (event.t_s * 100.0).round() as i64,
    ));
    egui::Area::new(id)
        .order(egui::Order::Tooltip)
        .fixed_pos(pos)
        .show(ui.ctx(), |ui| {
            egui::Frame::popup(ui.style())
                .fill(tooltip_fill(visuals))
                .inner_margin(egui::Margin::same(6))
                .corner_radius(egui::CornerRadius::same(4))
                .show(ui, |ui| {
                    ui.set_width(312.0);
                    for line in road_event_tooltip_lines(event) {
                        ui.label(
                            egui::RichText::new(line)
                                .monospace()
                                .color(tooltip_text_color(visuals)),
                        );
                    }
                    if event
                        .trigger_traces
                        .iter()
                        .any(|trace| trace.points.iter().any(|point| point[1].is_finite()))
                    {
                        ui.add_space(4.0);
                        show_event_trigger_plot(ui, event, event_color, visuals);
                    }
                });
        });
}

fn road_event_tooltip_lines(event: &RoadEventSample) -> [String; 4] {
    [
        event.kind.clone(),
        format!(
            "Confidence: {:.0}%",
            100.0 * event.confidence.clamp(0.0, 1.0)
        ),
        format!("Time: {:.2} s", event.t_s),
        format!("Speed: {:.1} km/h", 3.6 * event.speed_mps),
    ]
}

fn draw_road_segment_overlays(
    ui: &mut egui::Ui,
    painter: &egui::Painter,
    projection: MapOverlayProjection<'_>,
    cursor_samples: &[&MapCursorSample],
    segments: &[&RoadSegmentSample],
    visuals: &egui::Visuals,
) {
    let hover_pos = painter.ctx().input(|input| input.pointer.hover_pos());
    for segment in segments {
        let color = road_segment_color(segment.kind.as_str(), visuals);
        let mut previous = None;
        for sample in cursor_samples.iter().copied().filter(|sample| {
            sample.trace_name == "Navigation path (lon,lat)"
                && sample.t_s >= segment.start_t_s
                && sample.t_s <= segment.end_t_s
        }) {
            if !projection.contains(sample.lon_deg, sample.lat_deg) {
                previous = None;
                continue;
            }
            let current = projection.project(sample.lon_deg, sample.lat_deg);
            if let Some(previous) = previous {
                painter.line_segment(
                    [previous, current],
                    egui::Stroke::new(5.0_f32, color.linear_multiply(0.72)),
                );
            }
            previous = Some(current);
        }

        let start = sample_map_cursor_at(
            cursor_samples,
            "Navigation path (lon,lat)",
            segment.start_t_s,
        );
        let end =
            sample_map_cursor_at(cursor_samples, "Navigation path (lon,lat)", segment.end_t_s);
        let start_pos = start
            .filter(|sample| projection.contains(sample.lon_deg, sample.lat_deg))
            .map(|sample| projection.project(sample.lon_deg, sample.lat_deg));
        let end_pos = end
            .filter(|sample| projection.contains(sample.lon_deg, sample.lat_deg))
            .map(|sample| projection.project(sample.lon_deg, sample.lat_deg));

        if let Some(pos) = start_pos {
            painter.circle_filled(pos, 5.5, color);
            painter.circle_stroke(
                pos,
                5.5,
                egui::Stroke::new(1.2_f32, marker_outline_color(visuals)),
            );
        }
        if let Some(pos) = end_pos {
            painter.rect_filled(
                egui::Rect::from_center_size(pos, egui::vec2(10.0, 10.0)),
                2.0,
                color,
            );
            painter.rect_stroke(
                egui::Rect::from_center_size(pos, egui::vec2(10.0, 10.0)),
                2.0,
                egui::Stroke::new(1.2_f32, marker_outline_color(visuals)),
                egui::StrokeKind::Outside,
            );
        }

        let Some(hover_pos) = hover_pos else {
            continue;
        };
        let hover_anchor = [start_pos, end_pos]
            .into_iter()
            .flatten()
            .find(|pos| pos.distance_sq(hover_pos) <= 13.0_f32 * 13.0_f32);
        if let Some(pos) = hover_anchor {
            let label = road_segment_tooltip_lines(segment);
            let bg_min = pos + egui::vec2(8.0, -34.0);
            show_road_segment_tooltip(ui, bg_min, &label, segment, color, visuals);
        }
    }
}

fn road_segment_tooltip_lines(segment: &RoadSegmentSample) -> Vec<String> {
    match RoadEventKind::parse(segment.kind.as_str()) {
        Some(RoadEventKind::Reverse) => {
            return vec![
                segment.kind.clone(),
                format!("Duration: {:.1} s", segment.duration_s),
                format!(
                    "Start/end: {:.1} - {:.1} s",
                    segment.start_t_s, segment.end_t_s
                ),
                format!("Avg speed: {:.1} km/h", 3.6 * segment.mean_speed_mps),
                format!("Peak speed: {:.1} km/h", 3.6 * segment.peak_speed_mps),
            ];
        }
        Some(RoadEventKind::HarshAcceleration) => {
            return vec![
                segment.kind.clone(),
                format!("Duration: {:.1} s", segment.duration_s),
                format!(
                    "Start/end: {:.1} - {:.1} s",
                    segment.start_t_s, segment.end_t_s
                ),
                format!("Avg accel: {:.1} m/s^2", segment.mean_accel_mps2),
                format!("Peak accel: {:.1} m/s^2", segment.peak_accel_mps2),
                format!("Delta speed: {:+.1} km/h", 3.6 * segment.delta_speed_mps),
            ];
        }
        Some(RoadEventKind::HarshBraking) => {
            return vec![
                segment.kind.clone(),
                format!("Duration: {:.1} s", segment.duration_s),
                format!(
                    "Start/end: {:.1} - {:.1} s",
                    segment.start_t_s, segment.end_t_s
                ),
                format!("Avg decel: {:.1} m/s^2", segment.mean_accel_mps2),
                format!("Peak decel: {:.1} m/s^2", segment.peak_accel_mps2),
                format!("Delta speed: {:+.1} km/h", 3.6 * segment.delta_speed_mps),
            ];
        }
        Some(RoadEventKind::HarshCornering) => {
            return vec![
                segment.kind.clone(),
                format!("Duration: {:.1} s", segment.duration_s),
                format!(
                    "Start/end: {:.1} - {:.1} s",
                    segment.start_t_s, segment.end_t_s
                ),
                format!("Avg lateral: {:.1} m/s^2", segment.mean_accel_mps2),
                format!("Peak lateral: {:.1} m/s^2", segment.peak_accel_mps2),
                format!("Speed: {:.1} km/h", 3.6 * segment.mean_speed_mps),
            ];
        }
        Some(RoadEventKind::RoughRoad) => {
            return vec![
                segment.kind.clone(),
                format!("Duration: {:.1} s", segment.duration_s),
                format!(
                    "Start/end: {:.1} - {:.1} s",
                    segment.start_t_s, segment.end_t_s
                ),
                format!("Mean RMS: {:.2} m/s^2", segment.mean_accel_mps2),
                format!("Peak RMS: {:.2} m/s^2", segment.peak_accel_mps2),
                format!("Speed: {:.1} km/h", 3.6 * segment.mean_speed_mps),
            ];
        }
        Some(RoadEventKind::RoadShock) => {
            return vec![
                segment.kind.clone(),
                format!("Duration: {:.2} s", segment.duration_s),
                format!(
                    "Start/end: {:.2} - {:.2} s",
                    segment.start_t_s, segment.end_t_s
                ),
                format!("Peak vertical: {:.1} m/s^2", segment.peak_accel_mps2),
                format!("Speed: {:.1} km/h", 3.6 * segment.mean_speed_mps),
            ];
        }
        _ => {}
    }
    vec![
        segment.kind.clone(),
        format!("Duration: {:.1} s", segment.duration_s),
        format!(
            "Start/end: {:.1} - {:.1} s",
            segment.start_t_s, segment.end_t_s
        ),
        format!("Avg inclination: {:+.1} deg", segment.mean_pitch_deg),
        format!("Peak: {:.1} deg", segment.peak_abs_pitch_deg),
        format!("Speed: {:.1} km/h", 3.6 * segment.mean_speed_mps),
    ]
}

fn show_road_segment_tooltip(
    ui: &mut egui::Ui,
    pos: egui::Pos2,
    lines: &[String],
    segment: &RoadSegmentSample,
    segment_color: egui::Color32,
    visuals: &egui::Visuals,
) {
    let id = egui::Id::new((
        "road_segment_tooltip",
        segment.kind.as_str(),
        (segment.start_t_s * 100.0).round() as i64,
        (segment.end_t_s * 100.0).round() as i64,
    ));
    egui::Area::new(id)
        .order(egui::Order::Tooltip)
        .fixed_pos(pos)
        .show(ui.ctx(), |ui| {
            egui::Frame::popup(ui.style())
                .fill(tooltip_fill(visuals))
                .inner_margin(egui::Margin::same(6))
                .corner_radius(egui::CornerRadius::same(4))
                .show(ui, |ui| {
                    ui.set_width(312.0);
                    for line in lines {
                        ui.label(
                            egui::RichText::new(line)
                                .monospace()
                                .color(tooltip_text_color(visuals)),
                        );
                    }
                    if segment
                        .trigger_traces
                        .iter()
                        .any(|trace| trace.points.iter().any(|point| point[1].is_finite()))
                    {
                        ui.add_space(4.0);
                        show_segment_trigger_plot(ui, segment, segment_color, visuals);
                    }
                });
        });
}

fn show_segment_trigger_plot(
    ui: &mut egui::Ui,
    segment: &RoadSegmentSample,
    segment_color: egui::Color32,
    visuals: &egui::Visuals,
) {
    let id = format!(
        "road_segment_trigger_plot_{}_{}",
        segment.kind,
        (segment.start_t_s * 100.0).round() as i64
    );
    let mut plot = Plot::new(id)
        .height(132.0)
        .show_x(false)
        .show_y(true)
        .grid_spacing(egui::emath::Rangef::new(10.0, 1400.0))
        .x_grid_spacer(popup_plot_grid_marks)
        .y_grid_spacer(popup_plot_grid_marks)
        .allow_drag(false)
        .allow_zoom(false)
        .allow_scroll(false);
    if let Some((x_min, x_max)) = trigger_plot_x_range(segment) {
        plot = plot.include_x(x_min).include_x(x_max);
    }
    if let Some((y_min, y_max)) = trigger_plot_y_range(segment) {
        plot = plot.include_y(y_min).include_y(y_max);
    }
    plot.show(ui, |plot_ui| {
        for (index, trace) in segment.trigger_traces.iter().enumerate() {
            let points: Vec<[f64; 2]> = trace
                .points
                .iter()
                .copied()
                .filter(|point| point[0].is_finite() && point[1].is_finite())
                .collect();
            if points.len() < 2 {
                continue;
            }
            let points: PlotPoints<'_> = points.into();
            plot_ui.line(
                Line::new(trace.name.clone(), points).color(mini_plot_trace_color(index, visuals)),
            );
        }
        plot_ui.vline(
            VLine::new("event start", segment.start_t_s)
                .name("")
                .allow_hover(false)
                .color(segment_color),
        );
        plot_ui.vline(
            VLine::new("event end", segment.end_t_s)
                .name("")
                .allow_hover(false)
                .color(segment_color),
        );
    });
    show_segment_trigger_legend(ui, segment, visuals);
}

fn show_event_trigger_plot(
    ui: &mut egui::Ui,
    event: &RoadEventSample,
    event_color: egui::Color32,
    visuals: &egui::Visuals,
) {
    let id = format!(
        "road_event_trigger_plot_{}_{}",
        event.kind,
        (event.t_s * 100.0).round() as i64
    );
    let mut plot = Plot::new(id)
        .height(132.0)
        .show_x(false)
        .show_y(true)
        .grid_spacing(egui::emath::Rangef::new(10.0, 1400.0))
        .x_grid_spacer(popup_plot_grid_marks)
        .y_grid_spacer(popup_plot_grid_marks)
        .allow_drag(false)
        .allow_zoom(false)
        .allow_scroll(false);
    if event.trigger_window_start_t_s.is_finite()
        && event.trigger_window_end_t_s.is_finite()
        && event.trigger_window_end_t_s > event.trigger_window_start_t_s
    {
        plot = plot
            .include_x(event.trigger_window_start_t_s)
            .include_x(event.trigger_window_end_t_s);
    }
    if let Some((y_min, y_max)) = trigger_trace_y_range(&event.trigger_traces) {
        plot = plot.include_y(y_min).include_y(y_max);
    }
    plot.show(ui, |plot_ui| {
        for (index, trace) in event.trigger_traces.iter().enumerate() {
            let points: Vec<[f64; 2]> = trace
                .points
                .iter()
                .copied()
                .filter(|point| point[0].is_finite() && point[1].is_finite())
                .collect();
            if points.len() < 2 {
                continue;
            }
            let points: PlotPoints<'_> = points.into();
            plot_ui.line(
                Line::new(trace.name.clone(), points).color(mini_plot_trace_color(index, visuals)),
            );
        }
        plot_ui.vline(
            VLine::new("event", event.t_s)
                .name("")
                .allow_hover(false)
                .color(event_color),
        );
    });
    show_trigger_legend(ui, &event.trigger_traces, visuals);
}

fn popup_plot_grid_marks(input: GridInput) -> Vec<GridMark> {
    let range = (input.bounds.1 - input.bounds.0).abs();
    if !range.is_finite() || range <= f64::EPSILON {
        return Vec::new();
    }
    let major_step = nice_grid_step((range / 4.0).max(input.base_step_size));
    uniform_grid_spacer(move |_| [major_step, major_step * 0.5, major_step * 0.25])(input)
}

fn nice_grid_step(raw_step: f64) -> f64 {
    if !raw_step.is_finite() || raw_step <= f64::EPSILON {
        return 1.0;
    }
    let exponent = raw_step.log10().floor();
    let scale = 10.0_f64.powf(exponent);
    let normalized = raw_step / scale;
    let nice = if normalized <= 1.0 {
        1.0
    } else if normalized <= 2.0 {
        2.0
    } else if normalized <= 5.0 {
        5.0
    } else {
        10.0
    };
    nice * scale
}

fn show_segment_trigger_legend(
    ui: &mut egui::Ui,
    segment: &RoadSegmentSample,
    visuals: &egui::Visuals,
) {
    show_trigger_legend(ui, &segment.trigger_traces, visuals);
}

fn show_trigger_legend(ui: &mut egui::Ui, traces: &[Trace], visuals: &egui::Visuals) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(8.0, 2.0);
        for (index, trace) in traces.iter().enumerate() {
            if !trace.points.iter().any(|point| point[1].is_finite()) {
                continue;
            }
            let color = mini_plot_trace_color(index, visuals);
            let (rect, _) = ui.allocate_exact_size(egui::vec2(14.0, 10.0), egui::Sense::hover());
            ui.painter().line_segment(
                [
                    egui::pos2(rect.left(), rect.center().y),
                    egui::pos2(rect.right(), rect.center().y),
                ],
                egui::Stroke::new(2.0_f32, color),
            );
            ui.label(
                egui::RichText::new(trace.name.as_str())
                    .small()
                    .color(tooltip_text_color(visuals)),
            );
        }
    });
}

fn trigger_plot_x_range(segment: &RoadSegmentSample) -> Option<(f64, f64)> {
    if segment.trigger_window_start_t_s.is_finite()
        && segment.trigger_window_end_t_s.is_finite()
        && segment.trigger_window_end_t_s > segment.trigger_window_start_t_s
    {
        return Some((
            segment.trigger_window_start_t_s,
            segment.trigger_window_end_t_s,
        ));
    }
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    for trace in &segment.trigger_traces {
        for point in &trace.points {
            if point[0].is_finite() && point[1].is_finite() {
                min_x = min_x.min(point[0]);
                max_x = max_x.max(point[0]);
            }
        }
    }
    min_x
        .is_finite()
        .then_some(expand_degenerate_range(min_x, max_x))
}

fn trigger_plot_y_range(segment: &RoadSegmentSample) -> Option<(f64, f64)> {
    trigger_trace_y_range(&segment.trigger_traces)
}

fn trigger_trace_y_range(traces: &[Trace]) -> Option<(f64, f64)> {
    finite_points_y_range(traces.iter().flat_map(|trace| trace.points.iter()))
}

fn expand_degenerate_range(min: f64, max: f64) -> (f64, f64) {
    if (max - min).abs() < 1.0e-6 {
        let pad = max.abs().max(1.0) * 0.05;
        (min - pad, max + pad)
    } else {
        let pad = (max - min) * 0.08;
        (min - pad, max + pad)
    }
}

fn mini_plot_trace_color(index: usize, visuals: &egui::Visuals) -> egui::Color32 {
    match index {
        0 => SeriesColor::Navigation.resolve(visuals),
        1 => UiPalette::from_visuals(visuals).accent,
        2 => SeriesColor::Reference.resolve(visuals),
        _ => map_marker_color("event", visuals),
    }
}

fn road_segment_color(kind: &str, visuals: &egui::Visuals) -> egui::Color32 {
    event_marker_color(kind, visuals)
}

pub(super) struct SyntheticTrajectoryTrace {
    pub(super) name: String,
    pub(super) points: Vec<[f64; 2]>,
    pub(super) times: Vec<f64>,
    pub(super) color: egui::Color32,
}

pub(super) struct SyntheticCursorMarker {
    pub(super) name: String,
    pub(super) point: [f64; 2],
    pub(super) color: egui::Color32,
}

pub(super) fn synthetic_trajectory_traces(
    data: &PlotData,
    visuals: &egui::Visuals,
    show_reference: bool,
    show_gnss: bool,
    show_navigation: bool,
) -> Vec<SyntheticTrajectoryTrace> {
    let mut traces = Vec::new();
    if show_reference {
        push_position_pair_trace(
            &mut traces,
            "Reference",
            &data.navigation_cmp_pos,
            "Synthetic truth posN [m]",
            "Synthetic truth posE [m]",
            SeriesColor::Reference.resolve(visuals),
        );
    }
    if show_gnss
        && let Some(reference) =
            first_lonlat_trace_point(&data.navigation_map, "Synthetic truth path")
        && let Some(gnss) = data
            .navigation_map
            .iter()
            .find(|trace| trace.name.contains("Synthetic GNSS path"))
        && let Some(points) = lonlat_trace_to_local_en(gnss, reference)
    {
        let mut times: Vec<_> = data
            .map_cursor
            .iter()
            .filter(|sample| sample.trace_name == "GNSS-only path (lon,lat)")
            .map(|sample| sample.t_s)
            .collect();
        if times.len() != points.len() {
            times.clear();
        }
        traces.push(SyntheticTrajectoryTrace {
            name: "GNSS".to_string(),
            points,
            times,
            color: map_trace_color("GNSS", visuals),
        });
    }
    if show_navigation {
        push_position_pair_trace(
            &mut traces,
            NAVIGATION_FILTER_LABEL,
            &data.navigation_cmp_pos,
            "Navigation posN [m]",
            "Navigation posE [m]",
            map_trace_color("Navigation path (lon,lat)", visuals),
        );
    }
    traces
}

pub(super) fn decimate_trajectory_points(points: &[[f64; 2]], max_points: usize) -> Vec<[f64; 2]> {
    if points.len() <= max_points || max_points < 2 {
        return points.to_vec();
    }
    let stride = points.len().div_ceil(max_points).max(1);
    let mut out: Vec<[f64; 2]> = points.iter().copied().step_by(stride).collect();
    if let Some(last) = points.last().copied()
        && out.last().copied() != Some(last)
    {
        out.push(last);
    }
    out
}

pub(super) fn synthetic_cursor_markers(
    data: &PlotData,
    visuals: &egui::Visuals,
    show_reference: bool,
    show_navigation: bool,
    t_s: f64,
) -> Vec<SyntheticCursorMarker> {
    [
        (
            show_reference,
            "Reference",
            &data.navigation_cmp_pos,
            "Synthetic truth posN [m]",
            "Synthetic truth posE [m]",
            SeriesColor::Reference.resolve(visuals),
        ),
        (
            show_navigation,
            NAVIGATION_FILTER_LABEL,
            &data.navigation_cmp_pos,
            "Navigation posN [m]",
            "Navigation posE [m]",
            map_marker_color("Navigation path (lon,lat)", visuals),
        ),
    ]
    .into_iter()
    .filter_map(|(visible, name, traces, north_name, east_name, color)| {
        if !visible {
            return None;
        }
        synthetic_cursor_point_from_traces(traces, t_s, north_name, east_name).map(|point| {
            SyntheticCursorMarker {
                name: name.to_string(),
                point,
                color,
            }
        })
    })
    .collect()
}

fn draw_map_cursor_markers(
    painter: &egui::Painter,
    projection: MapOverlayProjection<'_>,
    traces: &[&Trace],
    samples: &[&MapCursorSample],
    t_s: f64,
    visuals: &egui::Visuals,
    palette: MapPalette,
) {
    let mut label_origin = None;
    for trace in traces {
        let Some(sample) = sample_map_cursor_at(samples, trace.name.as_str(), t_s) else {
            continue;
        };
        if !projection.contains(sample.lon_deg, sample.lat_deg) {
            continue;
        }
        let origin = projection.project(sample.lon_deg, sample.lat_deg);
        let color = palette.trace_color(trace.name.as_str());
        let stroke = egui::Stroke::new(1.6_f32, palette.halo());
        painter.circle_filled(origin, 5.0, color);
        painter.circle_stroke(origin, 5.0, stroke);
        if let Some(yaw_deg) = sample.yaw_deg {
            let yaw = (yaw_deg as f32).to_radians();
            let dir = egui::vec2(yaw.sin(), -yaw.cos());
            let tip = origin + dir * 25.0;
            let side = egui::vec2(-dir.y, dir.x);
            painter.line_segment([origin, tip], egui::Stroke::new(4.0_f32, palette.halo()));
            painter.line_segment([origin, tip], egui::Stroke::new(2.4_f32, color));
            painter.add(egui::Shape::convex_polygon(
                vec![
                    tip,
                    tip - dir * 8.0 + side * 4.5,
                    tip - dir * 8.0 - side * 4.5,
                ],
                color,
                stroke,
            ));
        }
        label_origin.get_or_insert(origin);
    }

    if let Some(origin) = label_origin {
        let label = format!("{t_s:.2}s");
        let bg_min = origin + egui::vec2(8.0, 8.0);
        let bg_rect = egui::Rect::from_min_size(bg_min, egui::vec2(62.0, 18.0));
        painter.rect_filled(bg_rect, 4.0, tooltip_fill(visuals));
        painter.text(
            bg_min + egui::vec2(6.0, 2.0),
            egui::Align2::LEFT_TOP,
            label,
            egui::FontId::monospace(12.0),
            tooltip_text_color(visuals),
        );
    }
}

fn sample_map_cursor_at(
    samples: &[&MapCursorSample],
    trace_name: &str,
    t_s: f64,
) -> Option<MapCursorSample> {
    if !t_s.is_finite() {
        return None;
    }
    samples
        .iter()
        .filter(|sample| sample.trace_name == trace_name)
        .min_by(|a, b| {
            let da = (a.t_s - t_s).abs();
            let db = (b.t_s - t_s).abs();
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|sample| (**sample).clone())
}

fn map_trace_min_pixel_step(zoom: f64) -> f32 {
    if zoom >= 18.0 {
        0.25
    } else if zoom >= 17.0 {
        0.5
    } else if zoom >= 16.0 {
        1.0
    } else if zoom >= 15.0 {
        2.0
    } else {
        3.0
    }
}

fn map_trace_point_stride(zoom: f64) -> usize {
    if zoom >= 17.0 {
        1
    } else if zoom >= 16.0 {
        2
    } else if zoom >= 15.0 {
        4
    } else {
        8
    }
}

#[derive(Clone, Copy)]
struct MapOverlayProjection<'a> {
    projector: &'a walkers::Projector,
    view: MapViewBounds,
    offset: egui::Vec2,
}

impl<'a> MapOverlayProjection<'a> {
    fn new(
        projector: &'a walkers::Projector,
        visible_rect: egui::Rect,
        offset: egui::Vec2,
    ) -> Self {
        Self {
            projector,
            view: map_view_bounds(projector, visible_rect, offset, 0.15),
            offset,
        }
    }

    fn contains(self, lon_deg: f64, lat_deg: f64) -> bool {
        self.view.contains(lon_deg, lat_deg)
    }

    fn project(self, lon_deg: f64, lat_deg: f64) -> egui::Pos2 {
        let projected = self.projector.project(lon_lat(lon_deg, lat_deg)) + self.offset;
        egui::pos2(projected.x, projected.y)
    }
}

#[derive(Clone, Copy)]
struct MapViewBounds {
    lon_min: f64,
    lon_max: f64,
    lat_min: f64,
    lat_max: f64,
}

impl MapViewBounds {
    fn contains(self, lon: f64, lat: f64) -> bool {
        lon >= self.lon_min && lon <= self.lon_max && lat >= self.lat_min && lat <= self.lat_max
    }
}

fn map_view_bounds(
    projector: &walkers::Projector,
    rect: egui::Rect,
    projection_offset: egui::Vec2,
    margin_fraction: f32,
) -> MapViewBounds {
    let margin = egui::vec2(
        rect.width() * margin_fraction,
        rect.height() * margin_fraction,
    );
    let rect = rect.expand2(margin);
    let corners = [
        rect.left_top(),
        rect.right_top(),
        rect.left_bottom(),
        rect.right_bottom(),
    ];
    let mut lon_min = f64::INFINITY;
    let mut lon_max = f64::NEG_INFINITY;
    let mut lat_min = f64::INFINITY;
    let mut lat_max = f64::NEG_INFINITY;
    for corner in corners {
        let pos = projector.unproject((corner - projection_offset).to_vec2());
        lon_min = lon_min.min(pos.x());
        lon_max = lon_max.max(pos.x());
        lat_min = lat_min.min(pos.y());
        lat_max = lat_max.max(pos.y());
    }
    MapViewBounds {
        lon_min,
        lon_max,
        lat_min,
        lat_max,
    }
}

fn push_position_pair_trace(
    out: &mut Vec<SyntheticTrajectoryTrace>,
    name: &str,
    traces: &[Trace],
    north_name: &str,
    east_name: &str,
    color: egui::Color32,
) {
    let (Some(north), Some(east)) = (
        traces.iter().find(|trace| trace.name == north_name),
        traces.iter().find(|trace| trace.name == east_name),
    ) else {
        return;
    };
    let points = position_pair_to_en_points(north, east);
    if points.len() >= 2 {
        out.push(SyntheticTrajectoryTrace {
            name: name.to_string(),
            points,
            times: north.points.iter().map(|sample| sample[0]).collect(),
            color,
        });
    }
}

fn position_pair_to_en_points(north: &Trace, east: &Trace) -> Vec<[f64; 2]> {
    north
        .points
        .iter()
        .map(|sample| {
            let t_s = sample[0];
            let north_m = sample[1];
            let east_m = sample_trace_at(east, t_s).unwrap_or(f64::NAN);
            if t_s.is_finite() && north_m.is_finite() && east_m.is_finite() {
                [east_m, north_m]
            } else {
                [f64::NAN; 2]
            }
        })
        .collect()
}

fn synthetic_cursor_point_from_traces(
    traces: &[Trace],
    t_s: f64,
    north_name: &str,
    east_name: &str,
) -> Option<[f64; 2]> {
    let north = traces.iter().find(|trace| trace.name == north_name)?;
    let east = traces.iter().find(|trace| trace.name == east_name)?;
    let north_m = sample_trace_at(north, t_s)?;
    let east_m = sample_trace_at(east, t_s)?;
    (north_m.is_finite() && east_m.is_finite()).then_some([east_m, north_m])
}

fn first_lonlat_trace_point(traces: &[Trace], name_contains: &str) -> Option<[f64; 2]> {
    traces
        .iter()
        .find(|trace| trace.name.contains(name_contains))
        .and_then(|trace| {
            trace
                .points
                .iter()
                .copied()
                .find(|point| point[0].is_finite() && point[1].is_finite())
        })
}

fn lonlat_trace_to_local_en(trace: &Trace, reference_lonlat: [f64; 2]) -> Option<Vec<[f64; 2]>> {
    let ref_lon_deg = reference_lonlat[0];
    let ref_lat_deg = reference_lonlat[1];
    if !ref_lon_deg.is_finite() || !ref_lat_deg.is_finite() {
        return None;
    }
    let ref_ecef = lla_to_ecef(ref_lat_deg, ref_lon_deg, 0.0);
    let points: Vec<[f64; 2]> = trace
        .points
        .iter()
        .map(|point| {
            let lon_deg = point[0];
            let lat_deg = point[1];
            if !lon_deg.is_finite() || !lat_deg.is_finite() {
                return [f64::NAN; 2];
            }
            let ecef = lla_to_ecef(lat_deg, lon_deg, 0.0);
            let ned = ecef_to_ned(ecef, ref_ecef, ref_lat_deg, ref_lon_deg);
            [ned[1], ned[0]]
        })
        .collect();
    (points.len() >= 2).then_some(points)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_tiles_use_official_openstreetmap_without_a_token() {
        use walkers::Tiles;

        let source = OpenStreetMap;
        assert_eq!(
            source.tile_url(walkers::TileId {
                x: 2,
                y: 1,
                zoom: 3
            }),
            "https://tile.openstreetmap.org/3/2/1.png"
        );
        for theme in [UiTheme::Light, UiTheme::Dark] {
            let tiles = map_tiles_from_token(" \t", theme, egui::Context::default());
            assert_eq!(tiles.attribution().url, source.attribution().url);
            assert_eq!(tiles.attribution().text, "OpenStreetMap contributors");
            assert_eq!(tiles.tile_size(), 256);
            assert_eq!(
                BasemapTheme::new(theme, &tiles.attribution())
                    .palette()
                    .source_color(SeriesColor::Navigation),
                MapPalette::new(false).source_color(SeriesColor::Navigation),
                "OSM routes need the light-tile palette in either UI theme"
            );

            let configured =
                map_tiles_from_token("test-only-mapbox-token", theme, egui::Context::default());
            assert_eq!(
                configured.attribution().url,
                Mapbox::default().attribution().url
            );
            assert_eq!(configured.tile_size(), 512);
            assert_eq!(
                BasemapTheme::new(theme, &configured.attribution())
                    .palette()
                    .source_color(SeriesColor::Navigation),
                MapPalette::new(theme == UiTheme::Dark).source_color(SeriesColor::Navigation),
                "configured Mapbox tiles follow their selected provider style"
            );
            assert_eq!(
                BasemapTheme::new(theme, &configured.attribution()).shade,
                egui::Color32::TRANSPARENT,
                "provider-styled tiles must not receive another dark overlay"
            );
        }
        assert_eq!(
            BasemapTheme::new(UiTheme::Light, &source.attribution()).shade,
            egui::Color32::TRANSPARENT
        );
        assert_ne!(
            BasemapTheme::new(UiTheme::Dark, &source.attribution()).shade,
            egui::Color32::TRANSPARENT
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn native_tile_requests_identify_the_app_and_keep_an_http_cache() {
        let options = map_http_options();
        let cache = options
            .cache
            .expect("native tiles need persistent HTTP caching");
        assert!(cache.is_absolute());
        assert!(cache.ends_with(std::path::Path::new("imu-gnss-fusion/map-tiles")));
        let user_agent = options
            .user_agent
            .expect("native requests identify the app");
        let user_agent = user_agent.to_str().unwrap();
        assert!(user_agent.starts_with(concat!("imu-gnss-fusion/", env!("CARGO_PKG_VERSION"))));
        assert!(user_agent.contains("https://github.com/yongkyuns/imu_gnss_fusion"));
    }

    #[test]
    fn geographic_map_paints_provider_attribution_in_both_themes() {
        for theme in [UiTheme::Light, UiTheme::Dark] {
            for source in [OpenStreetMap.attribution(), Mapbox::default().attribution()] {
                for map_width in [330.0, 960.0] {
                    let context = egui::Context::default();
                    egui_extras::install_image_loaders(&context);
                    crate::visualizer::theme::apply(
                        &context,
                        crate::visualizer::theme::UiDensity::Comfortable,
                        theme,
                    );
                    let map_rect = egui::Rect::from_min_size(
                        egui::pos2(10.0, 10.0),
                        egui::vec2(map_width, 300.0),
                    );
                    let output = context.run(
                        egui::RawInput {
                            screen_rect: Some(egui::Rect::from_min_size(
                                egui::Pos2::ZERO,
                                egui::vec2(1280.0, 480.0),
                            )),
                            ..Default::default()
                        },
                        |ctx| {
                            egui::CentralPanel::default().show(ctx, |ui| {
                                draw_map_attribution(ui, map_rect, &source);
                            });
                        },
                    );
                    let labels: Vec<_> = output
                        .shapes
                        .iter()
                        .filter_map(|clipped| match &clipped.shape {
                            egui::Shape::Text(text) => {
                                assert!(
                                    map_rect.contains_rect(text.visual_bounding_rect()),
                                    "{theme:?} width={map_width} source={} text={:?} bounds={:?} map={map_rect:?}",
                                    source.url,
                                    text.galley.text(),
                                    text.visual_bounding_rect(),
                                );
                                Some(text.galley.text())
                            }
                            _ => None,
                        })
                        .collect();
                    let mapbox = source.url == Mapbox::default().attribution().url;
                    assert!(labels.contains(&if mapbox {
                        "© OpenStreetMap"
                    } else {
                        "© OpenStreetMap contributors"
                    }));
                    assert_eq!(labels.contains(&"© Mapbox"), mapbox);
                    assert_eq!(labels.contains(&"Improve this map"), mapbox);
                    let painted_logo = output.shapes.iter().any(|shape| match &shape.shape {
                        egui::Shape::Rect(rect)
                            if rect.fill_texture_id() != egui::TextureId::default() =>
                        {
                            assert!(map_rect.contains_rect(rect.rect));
                            true
                        }
                        _ => false,
                    });
                    assert_eq!(
                        painted_logo, mapbox,
                        "the embedded official logo must paint without fetching tiles"
                    );
                }
            }
        }
    }

    #[test]
    fn route_fit_handles_small_routes_and_antimeridian() {
        let route = Trace {
            name: "GNSS path".into(),
            points: vec![[179.9999, 43.0], [f64::NAN; 2], [-179.9999, 43.0001]],
        };
        let (center, zoom) = fitted_route_view(&[&route], egui::vec2(1200.0, 500.0)).unwrap();
        assert!(zoom >= 18.0, "a short route should fill the map");
        assert!(
            center.x().abs() > 179.99,
            "must fit across the antimeridian"
        );
        assert!((center.y() - 43.00005).abs() < 1.0e-7);
        assert!(fitted_route_view(&[], egui::vec2(1200.0, 500.0)).is_none());
    }

    fn trace(name: &str, points: Vec<[f64; 2]>) -> Trace {
        Trace {
            name: name.to_string(),
            points,
        }
    }

    #[test]
    fn map_color_range_is_symmetric_for_diverging_sources() {
        let tr = trace(
            "Navigation linear acceleration X [m/s^2]",
            vec![[0.0, -2.0], [1.0, 3.0]],
        );
        let (min, max) = map_color_range(&tr.points, MapColorSource::LongitudinalAccel).unwrap();
        assert_eq!(min, -3.0);
        assert_eq!(max, 3.0);
    }

    #[test]
    fn metric_interval_emphasis_keeps_color_and_skips_stationary_edges() {
        let series = MapColorSeries {
            scale: MapColorScale {
                source: MapColorSource::Speed,
                min: 0.0,
                max: 10.0,
            },
            points: vec![[0.0, 2.0], [1.0, 8.0]],
        };
        let palette = MapPalette::new(false);
        let context = egui::Context::default();
        let output = context.run(egui::RawInput::default(), |context| {
            let painter = context.layer_painter(egui::LayerId::background());
            for width in [2.6_f32, 3.8_f32] {
                let mut previous = Some((egui::pos2(10.0, 10.0), 0.0));
                draw_colorized_segment(
                    &painter,
                    &mut previous,
                    egui::pos2(30.0, 20.0),
                    1.0,
                    &series,
                    palette,
                    width,
                );
                draw_colorized_segment(
                    &painter,
                    &mut previous,
                    egui::pos2(30.0, 20.0),
                    2.0,
                    &series,
                    palette,
                    width,
                );
            }
        });
        let strokes: Vec<_> = output
            .shapes
            .iter()
            .filter_map(|shape| match &shape.shape {
                egui::Shape::LineSegment { stroke, .. } => Some(*stroke),
                _ => None,
            })
            .collect();
        assert_eq!(
            strokes.len(),
            4,
            "stationary samples must not paint zero-length edges"
        );
        assert_eq!(strokes[1].width, 2.6);
        assert_eq!(strokes[3].width, 3.8);
        assert_eq!(strokes[1].color, map_color_at(&series, 0.5));
        assert_eq!(strokes[3].color, strokes[1].color);
    }

    #[test]
    fn map_color_series_uses_navigation_derived_requested_series() {
        let data = PlotData {
            speed: vec![trace("GNSS speed [m/s]", vec![[0.0, 1.0], [1.0, 2.0]])],
            navigation_cmp_vel: vec![
                trace("Navigation velN [m/s]", vec![[0.0, 3.0], [1.0, 0.0]]),
                trace("Navigation velE [m/s]", vec![[0.0, 4.0], [1.0, 12.0]]),
            ],
            vehicle_motion_accel: vec![trace(
                "Navigation linear acceleration Y [m/s^2]",
                vec![[0.0, -1.0], [1.0, 1.0]],
            )],
            navigation_road_roughness: vec![trace(
                "Road roughness RMS [m/s^2]",
                vec![[0.0, 0.2], [1.0, 0.4]],
            )],
            navigation_cmp_att: vec![trace(
                "Navigation pitch [deg]",
                vec![[0.0, -4.0], [1.0, 2.0]],
            )],
            ..PlotData::default()
        };

        let speed = map_color_series(&data, MapColorSource::Speed).unwrap();
        assert_eq!(speed.points, vec![[0.0, 5.0], [1.0, 12.0]]);
        assert_eq!(speed.scale.min, 5.0);
        assert_eq!(speed.scale.max, 12.0);

        let pitch = map_color_series(&data, MapColorSource::VehiclePitch).unwrap();
        assert_eq!(pitch.points, vec![[0.0, -4.0], [1.0, 2.0]]);
        assert_eq!(pitch.scale.min, -4.0);
        assert_eq!(pitch.scale.max, 4.0);
    }

    #[test]
    fn map_color_hover_window_keeps_only_finite_points_within_time_range() {
        let points = vec![
            [-2.0, 1.0],
            [0.0, 2.0],
            [5.0, f64::NAN],
            [10.0, 3.0],
            [20.1, 4.0],
        ];

        let window = map_color_window_points(&points, 10.0, 10.0);

        assert_eq!(window, vec![[0.0, 2.0], [10.0, 3.0]]);
    }

    #[test]
    fn map_color_window_marker_sampling_uses_navigation_trace_and_time_tolerance() {
        let samples = [
            MapCursorSample {
                trace_name: "GNSS path (lon,lat)".to_string(),
                t_s: 10.0,
                lon_deg: -1.0,
                lat_deg: -1.0,
                yaw_deg: None,
            },
            MapCursorSample {
                trace_name: "Navigation path (lon,lat)".to_string(),
                t_s: 10.1,
                lon_deg: 1.0,
                lat_deg: 2.0,
                yaw_deg: None,
            },
            MapCursorSample {
                trace_name: "Navigation path (lon,lat)".to_string(),
                t_s: 30.0,
                lon_deg: 3.0,
                lat_deg: 4.0,
                yaw_deg: None,
            },
        ];
        let refs = samples.iter().collect::<Vec<_>>();

        let sample = sample_colorized_map_cursor_at(&refs, 10.0, 0.2).unwrap();
        assert_eq!(sample.trace_name, "Navigation path (lon,lat)");
        assert_eq!(sample.lon_deg, 1.0);
        assert!(sample_colorized_map_cursor_at(&refs, 20.0, 0.2).is_none());
    }
}
