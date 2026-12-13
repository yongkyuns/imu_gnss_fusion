//! Stable visual identities for result sources, axes, map overlays, and events.

use eframe::egui::{self, Color32};

use crate::visualizer::{model::RoadEventKind, theme::UiPalette};

use super::state::is_reference_trace_name;

/// Color belongs to the trace identity, never its position in a filtered list.
/// Mean and uncertainty traces share the source/component color. References use
/// muted axis-tinted neutrals and a dashed line to distinguish them from estimates.
pub(super) fn trace_color(name: &str, visuals: &egui::Visuals) -> Color32 {
    let component = trace_component(name);
    if let Some(source) = series_source(name) {
        return source.component_color(component, visuals);
    }
    if let Some(component) = component {
        return SeriesColor::Ekf.component_color(Some(component), visuals);
    }
    // Miscellaneous diagnostic quantities still get a deterministic identity.
    let key = name.split('[').next().unwrap_or(name).trim();
    let hash = key.bytes().fold(2_166_136_261_u32, |hash, byte| {
        (hash ^ u32::from(byte)).wrapping_mul(16_777_619)
    });
    let palette = if visuals.dark_mode {
        [
            Color32::from_rgb(114, 172, 248),
            Color32::from_rgb(84, 204, 181),
            Color32::from_rgb(233, 137, 176),
            Color32::from_rgb(183, 157, 244),
            Color32::from_rgb(236, 183, 80),
            Color32::from_rgb(179, 204, 119),
        ]
    } else {
        [
            Color32::from_rgb(35, 94, 174),
            Color32::from_rgb(11, 119, 103),
            Color32::from_rgb(166, 58, 104),
            Color32::from_rgb(115, 75, 174),
            Color32::from_rgb(139, 92, 0),
            Color32::from_rgb(91, 117, 37),
        ]
    };
    palette[hash as usize % palette.len()]
}

pub(super) fn uncertainty_fill(color: Color32, visuals: &egui::Visuals) -> Color32 {
    Color32::from_rgba_unmultiplied(
        color.r(),
        color.g(),
        color.b(),
        if visuals.dark_mode { 26 } else { 20 },
    )
}

pub(super) fn map_trace_color(name: &str, visuals: &egui::Visuals) -> Color32 {
    series_source(name).map_or_else(|| visuals.text_color(), |source| source.resolve(visuals))
}

pub(super) fn series_source(name: &str) -> Option<SeriesColor> {
    if is_reference_trace_name(name) {
        Some(SeriesColor::Reference)
    } else if name.contains("GNSS outage") || name.contains("gnss outage") {
        // The outage path is a navigation result, not an input GNSS trace.
        Some(SeriesColor::Outage)
    } else if name.starts_with("Align") || name.starts_with("coarse alignment") {
        Some(SeriesColor::Align)
    } else if name.starts_with("EKF")
        || name.starts_with("ekf")
        || name.starts_with("Navigation")
        || name.starts_with("navigation")
    {
        Some(SeriesColor::Ekf)
    } else if name.contains("GNSS") {
        Some(SeriesColor::Gnss)
    } else {
        None
    }
}

/// Existing trace names are the data contract. Match whole component tokens so
/// units or words such as "maximum" cannot accidentally choose the X palette.
fn trace_component(name: &str) -> Option<usize> {
    name.split(|c: char| !c.is_ascii_alphanumeric())
        .find_map(|token| {
            [
                &[
                    "x",
                    "n",
                    "posn",
                    "veln",
                    "vn",
                    "north",
                    "roll",
                    "longitudinal",
                    "forward",
                ][..],
                &[
                    "y", "e", "pose", "vele", "ve", "east", "pitch", "lateral", "right",
                ][..],
                &["z", "d", "posd", "veld", "vd", "down", "yaw", "vertical"][..],
            ]
            .iter()
            .position(|aliases| {
                aliases
                    .iter()
                    .any(|alias| token.eq_ignore_ascii_case(alias))
            })
        })
}

pub(super) fn cursor_marker_color(visuals: &egui::Visuals) -> Color32 {
    UiPalette::from_visuals(visuals).accent
}

pub(super) fn map_marker_color(name: &str, visuals: &egui::Visuals) -> Color32 {
    map_trace_color(name, visuals)
}

pub(super) fn marker_outline_color(visuals: &egui::Visuals) -> Color32 {
    UiPalette::from_visuals(visuals).canvas
}

pub(super) fn tooltip_fill(visuals: &egui::Visuals) -> Color32 {
    UiPalette::from_visuals(visuals).surface
}

pub(super) fn tooltip_text_color(visuals: &egui::Visuals) -> Color32 {
    UiPalette::from_visuals(visuals).text
}

pub(super) fn shared_cursor_color(visuals: &egui::Visuals) -> Color32 {
    let color = UiPalette::from_visuals(visuals).muted_text;
    Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 155)
}

pub(super) fn event_marker_color(kind: &str, visuals: &egui::Visuals) -> Color32 {
    let (dark, light) = match RoadEventKind::parse(kind) {
        Some(RoadEventKind::SpeedBump) => ([237, 190, 88], [146, 96, 0]),
        Some(RoadEventKind::RoadShock) => ([239, 159, 99], [165, 80, 17]),
        Some(RoadEventKind::RoughRoad) => ([179, 204, 119], [91, 117, 37]),
        Some(RoadEventKind::Uphill) => ([239, 161, 110], [157, 76, 35]),
        Some(RoadEventKind::Downhill) => ([107, 189, 233], [21, 111, 160]),
        Some(RoadEventKind::Reverse) => ([183, 157, 244], [115, 75, 174]),
        Some(RoadEventKind::HarshAcceleration) => ([100, 207, 153], [18, 119, 72]),
        Some(RoadEventKind::HarshBraking) => ([249, 135, 136], [177, 49, 59]),
        Some(RoadEventKind::HarshCornering) => ([233, 137, 176], [166, 58, 104]),
        None => return map_marker_color(kind, visuals),
    };
    let [r, g, b] = if visuals.dark_mode { dark } else { light };
    Color32::from_rgb(r, g, b)
}

/// Geographic overlays follow the tile background, not the surrounding UI theme.
/// OSM remains a light raster even when the application uses dark chrome.
#[derive(Clone, Copy)]
pub(super) struct MapPalette {
    dark_tiles: bool,
}

impl MapPalette {
    pub(super) fn new(dark_tiles: bool) -> Self {
        Self { dark_tiles }
    }

    pub(super) fn trace_color(self, name: &str) -> Color32 {
        series_source(name).map_or_else(|| self.foreground(), |source| self.source_color(source))
    }

    pub(super) fn source_color(self, source: SeriesColor) -> Color32 {
        let [r, g, b] = match (source, self.dark_tiles) {
            (SeriesColor::Reference, false) => [67, 78, 96],
            (SeriesColor::Reference, true) => [218, 226, 238],
            (SeriesColor::Ekf, false) => [29, 91, 181],
            (SeriesColor::Ekf, true) => [111, 174, 250],
            (SeriesColor::Align, false) => [163, 73, 32],
            (SeriesColor::Align, true) => [240, 163, 110],
            (SeriesColor::Gnss, false) => [0, 112, 86],
            (SeriesColor::Gnss, true) => [80, 208, 166],
            (SeriesColor::Outage, false) => [174, 95, 0],
            (SeriesColor::Outage, true) => [240, 190, 85],
        };
        Color32::from_rgb(r, g, b)
    }

    pub(super) fn halo(self) -> Color32 {
        if self.dark_tiles {
            Color32::from_rgba_unmultiplied(13, 18, 25, 235)
        } else {
            Color32::from_rgba_unmultiplied(255, 255, 255, 235)
        }
    }

    pub(super) fn foreground(self) -> Color32 {
        if self.dark_tiles {
            Color32::from_rgb(224, 231, 241)
        } else {
            Color32::from_rgb(44, 54, 69)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SeriesColor {
    Reference,
    Ekf,
    Align,
    Gnss,
    Outage,
}

impl SeriesColor {
    pub(super) fn resolve(self, visuals: &egui::Visuals) -> Color32 {
        self.component_color(None, visuals)
    }

    fn component_color(self, component: Option<usize>, visuals: &egui::Visuals) -> Color32 {
        let index = component.unwrap_or(0);
        let colors = match (self, visuals.dark_mode) {
            (Self::Reference, true) => [[201, 219, 239], [210, 231, 215], [235, 213, 232]],
            (Self::Reference, false) => [[69, 88, 114], [67, 99, 79], [111, 79, 106]],
            (Self::Ekf, true) => [[114, 172, 248], [84, 204, 181], [183, 157, 244]],
            (Self::Ekf, false) => [[35, 94, 174], [11, 119, 103], [115, 75, 174]],
            (Self::Align, true) => [[239, 161, 110], [220, 189, 99], [233, 137, 176]],
            (Self::Align, false) => [[157, 76, 35], [131, 99, 16], [166, 58, 104]],
            (Self::Gnss, true) => [[95, 211, 171], [179, 204, 119], [88, 191, 219]],
            (Self::Gnss, false) => [[10, 116, 82], [91, 117, 37], [15, 111, 137]],
            (Self::Outage, true) => [[236, 183, 80]; 3],
            (Self::Outage, false) => [[139, 92, 0]; 3],
        };
        let [r, g, b] = colors[index];
        Color32::from_rgb(r, g, b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn luminance(color: Color32) -> f64 {
        let linear = |v: u8| {
            let v = f64::from(v) / 255.0;
            if v <= 0.04045 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        };
        0.2126 * linear(color.r()) + 0.7152 * linear(color.g()) + 0.0722 * linear(color.b())
    }

    #[test]
    fn geographic_routes_contrast_with_their_casing_on_both_tile_backgrounds() {
        for dark_tiles in [false, true] {
            let palette = MapPalette::new(dark_tiles);
            let casing = if dark_tiles {
                Color32::from_rgb(13, 18, 25)
            } else {
                Color32::WHITE
            };
            for source in [
                SeriesColor::Reference,
                SeriesColor::Ekf,
                SeriesColor::Align,
                SeriesColor::Gnss,
                SeriesColor::Outage,
            ] {
                let a = luminance(palette.source_color(source));
                let b = luminance(casing);
                let contrast = (a.max(b) + 0.05) / (a.min(b) + 0.05);
                assert!(contrast >= 3.0, "{source:?}: {contrast:.2}");
            }
        }
    }

    #[test]
    fn outage_route_is_distinct_from_gnss_input_and_navigation_route() {
        for visuals in [egui::Visuals::light(), egui::Visuals::dark()] {
            let outage = map_trace_color("EKF path during GNSS outage (lon,lat)", &visuals);
            assert_eq!(outage, SeriesColor::Outage.resolve(&visuals));
            assert_ne!(
                outage,
                map_trace_color("GNSS-only path (lon,lat)", &visuals)
            );
            assert_ne!(outage, map_trace_color("EKF path (lon,lat)", &visuals));
        }
    }

    #[test]
    fn component_colors_survive_naming_variants_and_match_uncertainty() {
        for visuals in [egui::Visuals::light(), egui::Visuals::dark()] {
            assert_eq!(
                trace_color("EKF velN [m/s]", &visuals),
                trace_color("EKF vN [m/s]", &visuals)
            );
            assert_eq!(
                trace_color("EKF gyro correction X [deg/s]", &visuals),
                trace_color("EKF gyro correction sigma X [deg/s]", &visuals)
            );
            assert_eq!(
                trace_color("EKF mount roll [deg]", &visuals),
                trace_color("Navigation filter mount roll [deg]", &visuals)
            );
            assert_ne!(
                trace_color("EKF mount roll [deg]", &visuals),
                trace_color("Align roll [deg]", &visuals)
            );
            assert_ne!(
                trace_color("EKF mount roll [deg]", &visuals),
                trace_color("EKF mount pitch [deg]", &visuals)
            );
            assert_ne!(
                trace_color("EKF mount pitch [deg]", &visuals),
                trace_color("EKF mount yaw [deg]", &visuals)
            );
            let reference_axes = [
                "Reference velN [m/s]",
                "Reference velE [m/s]",
                "Reference velD [m/s]",
            ]
            .map(|name| trace_color(name, &visuals));
            assert_ne!(reference_axes[0], reference_axes[1]);
            assert_ne!(reference_axes[1], reference_axes[2]);
            assert_ne!(reference_axes[0], reference_axes[2]);
        }
    }
}
