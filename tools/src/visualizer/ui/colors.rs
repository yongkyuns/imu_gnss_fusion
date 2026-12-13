//! Stable visual identities for result sources, axes, map overlays, and events.

use eframe::egui::{self, Color32};

use crate::visualizer::{model::RoadEventKind, theme::UiPalette};

use super::state::is_reference_trace_name;

/// Color belongs to the trace identity, never its position in a filtered list.
/// Mean and uncertainty traces share the source/component color. References use
/// quieter tones; their renderer also uses a different line style.
pub(super) fn trace_color(name: &str, visuals: &egui::Visuals) -> Color32 {
    let component = trace_component(name);
    if let Some(source) = series_source(name) {
        return source.component_color(component, visuals);
    }
    if let Some(component) = component {
        return SeriesColor::Navigation.component_color(Some(component), visuals);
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
        if visuals.dark_mode { 36 } else { 28 },
    )
}

pub(super) fn map_trace_color(name: &str, visuals: &egui::Visuals) -> Color32 {
    series_source(name).map_or_else(|| visuals.text_color(), |source| source.resolve(visuals))
}

fn series_source(name: &str) -> Option<SeriesColor> {
    if is_reference_trace_name(name) {
        Some(SeriesColor::Reference)
    } else if name.contains("GNSS outage") || name.contains("gnss outage") {
        // The outage path is a navigation result, not an input GNSS trace.
        Some(SeriesColor::Outage)
    } else if name.starts_with("Align") || name.starts_with("coarse alignment") {
        Some(SeriesColor::Align)
    } else if name.starts_with("Navigation") || name.starts_with("navigation") {
        Some(SeriesColor::Navigation)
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

pub(super) fn map_heading_color(visuals: &egui::Visuals) -> Color32 {
    UiPalette::from_visuals(visuals).text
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

#[derive(Clone, Copy)]
pub(super) enum SeriesColor {
    Reference,
    Navigation,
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
            (Self::Reference, true) => [[205, 214, 228], [164, 186, 183], [189, 177, 202]],
            (Self::Reference, false) => [[75, 88, 105], [74, 103, 98], [100, 83, 112]],
            (Self::Navigation, true) => [[114, 172, 248], [84, 204, 181], [183, 157, 244]],
            (Self::Navigation, false) => [[35, 94, 174], [11, 119, 103], [115, 75, 174]],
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

    #[test]
    fn outage_route_is_distinct_from_gnss_input_and_navigation_route() {
        for visuals in [egui::Visuals::light(), egui::Visuals::dark()] {
            let outage = map_trace_color("Navigation path during GNSS outage (lon,lat)", &visuals);
            assert_eq!(outage, SeriesColor::Outage.resolve(&visuals));
            assert_ne!(
                outage,
                map_trace_color("GNSS-only path (lon,lat)", &visuals)
            );
            assert_ne!(
                outage,
                map_trace_color("Navigation path (lon,lat)", &visuals)
            );
        }
    }

    #[test]
    fn component_colors_survive_naming_variants_and_match_uncertainty() {
        for visuals in [egui::Visuals::light(), egui::Visuals::dark()] {
            assert_eq!(
                trace_color("Navigation velN [m/s]", &visuals),
                trace_color("Navigation vN [m/s]", &visuals)
            );
            assert_eq!(
                trace_color("Navigation gyro correction X [deg/s]", &visuals),
                trace_color("Navigation gyro correction sigma X [deg/s]", &visuals)
            );
            assert_eq!(
                trace_color("Navigation mount roll [deg]", &visuals),
                trace_color("Navigation filter mount roll [deg]", &visuals)
            );
            assert_ne!(
                trace_color("Navigation mount roll [deg]", &visuals),
                trace_color("Align roll [deg]", &visuals)
            );
            assert_ne!(
                trace_color("Navigation mount roll [deg]", &visuals),
                trace_color("Navigation mount pitch [deg]", &visuals)
            );
            assert_ne!(
                trace_color("Navigation mount pitch [deg]", &visuals),
                trace_color("Navigation mount yaw [deg]", &visuals)
            );
        }
    }
}
