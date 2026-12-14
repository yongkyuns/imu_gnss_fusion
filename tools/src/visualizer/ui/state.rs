//! Shared UI state enums and trace visibility classification.

use crate::visualizer::model::{PlotData, RoadEventKind, Trace};

pub(super) const NAVIGATION_FILTER_LABEL: &str = "Navigation";

pub(super) fn replay_completion_status(data: &PlotData) -> &'static str {
    if !data.navigation_initialized {
        "Replay complete: navigation did not initialize"
    } else if data.navigation_degraded {
        if data.navigation_health_reason_mask & sensor_fusion::FUSION_HEALTH_REASON_GNSS_REJECTING
            != 0
        {
            "Replay complete: navigation degraded (GNSS updates rejected)"
        } else {
            "Replay complete: navigation degraded"
        }
    } else {
        "Replay complete: navigation initialized"
    }
}

pub(super) fn navigation_health_warning(data: &PlotData) -> Option<&'static str> {
    use sensor_fusion::{
        FUSION_HEALTH_REASON_GNSS_REJECTING, FUSION_HEALTH_REASON_GNSS_STALE,
        FUSION_HEALTH_REASON_NAV_UNUSABLE,
    };
    if !data.navigation_initialized || !data.navigation_degraded {
        return None;
    }
    let reason = data.navigation_health_reason_mask;
    Some(if reason & FUSION_HEALTH_REASON_NAV_UNUSABLE != 0 {
        "At replay end, navigation did not pass its health limits. Inspect the measurement diagnostics."
    } else if reason & FUSION_HEALTH_REASON_GNSS_REJECTING != 0 {
        "At replay end, GNSS position or velocity updates were being rejected. Inspect the measurement diagnostics."
    } else if reason & FUSION_HEALTH_REASON_GNSS_STALE != 0 {
        "At replay end, navigation was continuing without recent accepted GNSS updates."
    } else {
        "At replay end, navigation reported degraded health. Inspect the measurement diagnostics."
    })
}

/// Loaded CSV text with a content identity computed once, outside UI redraws.
#[cfg(any(target_arch = "wasm32", test))]
#[derive(Clone)]
pub(super) struct NamedText {
    pub(super) name: String,
    pub(super) text: String,
    content_hash: u64,
}

#[cfg(any(target_arch = "wasm32", test))]
impl NamedText {
    pub(super) fn new(name: String, text: String) -> Self {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        text.hash(&mut hasher);
        Self {
            name,
            text,
            content_hash: hasher.finish(),
        }
    }

    pub(super) fn snapshot(&self) -> serde_json::Value {
        serde_json::json!({
            "name": self.name,
            "bytes": self.text.len(),
            "contentHash": format!("{:016x}", self.content_hash),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DataOrigin {
    Real,
    Synthetic,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TuningPanel {
    Navigation,
    Initialization,
    RoadEvents,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
pub(super) struct EventVisibility {
    pub show_speed_bump: bool,
    pub show_road_shock: bool,
    pub show_rough_road: bool,
    pub show_uphill: bool,
    pub show_downhill: bool,
    pub show_reverse: bool,
    pub show_harsh_accel: bool,
    pub show_harsh_brake: bool,
    pub show_harsh_cornering: bool,
}

impl Default for EventVisibility {
    fn default() -> Self {
        Self {
            show_speed_bump: true,
            show_road_shock: true,
            show_rough_road: true,
            show_uphill: true,
            show_downhill: true,
            show_reverse: true,
            show_harsh_accel: true,
            show_harsh_brake: true,
            show_harsh_cornering: true,
        }
    }
}

impl EventVisibility {
    pub(super) fn allows_kind(self, kind: &str) -> bool {
        match RoadEventKind::parse(kind) {
            Some(RoadEventKind::SpeedBump) => self.show_speed_bump,
            Some(RoadEventKind::RoadShock) => self.show_road_shock,
            Some(RoadEventKind::RoughRoad) => self.show_rough_road,
            Some(RoadEventKind::Uphill) => self.show_uphill,
            Some(RoadEventKind::Downhill) => self.show_downhill,
            Some(RoadEventKind::Reverse) => self.show_reverse,
            Some(RoadEventKind::HarshAcceleration) => self.show_harsh_accel,
            Some(RoadEventKind::HarshBraking) => self.show_harsh_brake,
            Some(RoadEventKind::HarshCornering) => self.show_harsh_cornering,
            _ => true,
        }
    }

    pub(super) fn set_all(&mut self, enabled: bool) {
        self.show_speed_bump = enabled;
        self.show_road_shock = enabled;
        self.show_rough_road = enabled;
        self.show_uphill = enabled;
        self.show_downhill = enabled;
        self.show_reverse = enabled;
        self.show_harsh_accel = enabled;
        self.show_harsh_brake = enabled;
        self.show_harsh_cornering = enabled;
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct TraceVisibility {
    pub show_reference: bool,
    pub show_navigation: bool,
}

impl TraceVisibility {
    pub(super) fn allows(self, trace: &Trace) -> bool {
        self.allows_in_plot("", trace)
    }

    pub(super) fn allows_in_plot(self, _plot_title: &str, trace: &Trace) -> bool {
        let name = trace.name.as_str();
        if !self.show_reference && is_reference_trace_name(name) {
            return false;
        }
        if !self.show_navigation && is_navigation_trace_name(name) {
            return false;
        }
        true
    }
}

pub(super) fn is_reference_trace_name(name: &str) -> bool {
    name.starts_with("Reference")
        || name.contains(" Reference")
        || name.starts_with("Synthetic truth")
        || name.contains("Synthetic truth")
        || name.contains("truth path")
}

/// Input GNSS is independent of navigation paths labelled with an outage.
pub(super) fn is_input_gnss_trace_name(name: &str) -> bool {
    name.starts_with("GNSS") || name.starts_with("NAV ")
}

fn is_navigation_trace_name(name: &str) -> bool {
    name.starts_with("Navigation")
        || name.contains(" Navigation")
        || name.contains("navigation")
        || name.contains("Navigation initialized")
        || name.contains("navigation initialized")
        || name.contains("mount ready")
}

pub(super) fn display_filter_trace_name(name: &str) -> String {
    name.replace("Navigation", NAVIGATION_FILTER_LABEL)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_snapshot_detects_same_size_csv_replacement() {
        let original = NamedText::new("imu.csv".into(), "time,gx\n0,1\n".into());
        let replacement = NamedText::new("imu.csv".into(), "time,gx\n0,2\n".into());
        let applied = original.snapshot();
        let staged = replacement.snapshot();
        assert_eq!(applied["name"], staged["name"]);
        assert_eq!(applied["bytes"], staged["bytes"]);
        assert_ne!(applied, staged);
        assert_eq!(applied, original.clone().snapshot());
    }

    #[test]
    fn input_gnss_visibility_preserves_navigation_outage_and_reference() {
        assert!(is_input_gnss_trace_name("GNSS-only path (lon,lat)"));
        assert!(!is_input_gnss_trace_name(
            "Navigation path during GNSS outage (lon,lat)"
        ));
        assert!(!is_input_gnss_trace_name("Reference fused path (lon,lat)"));
        assert!(!is_input_gnss_trace_name("Synthetic truth path"));
    }

    fn trace(name: &str) -> Trace {
        Trace {
            name: name.to_string(),
            points: vec![[0.0, 0.0]],
        }
    }

    #[test]
    fn navigation_and_reference_traces_are_visible_when_enabled() {
        let visibility = TraceVisibility {
            show_reference: true,
            show_navigation: true,
        };

        assert!(visibility.allows(&trace("Reference mount roll [deg]")));
        assert!(visibility.allows(&trace("Navigation mount roll [deg]")));
        assert!(visibility.allows(&trace("mount ready")));
    }

    #[test]
    fn source_toggles_are_independent_for_mount_traces() {
        let reference_off = TraceVisibility {
            show_reference: false,
            show_navigation: true,
        };
        assert!(!reference_off.allows(&trace("Reference mount pitch [deg]")));
        assert!(reference_off.allows(&trace("Navigation mount pitch [deg]")));

        let navigation_off = TraceVisibility {
            show_reference: true,
            show_navigation: false,
        };
        assert!(!navigation_off.allows(&trace("Navigation mount roll [deg]")));
        assert!(!navigation_off.allows(&trace(
            "Navigation accelerometer correction sigma X [m/s^2]"
        )));
        assert!(!navigation_off.allows(&trace("Navigation attitude roll sigma [deg]")));
        assert!(!navigation_off.allows(&trace("Navigation pitch HPF [deg]")));
        assert!(!navigation_off.allows(&trace("Navigation vehicle speed [m/s]")));
        assert!(navigation_off.allows(&trace("Reference mount roll [deg]")));
        assert!(!navigation_off.allows(&trace("mount ready")));
        assert!(!navigation_off.allows(&trace("navigation initialized")));
    }

    #[test]
    fn event_visibility_filters_known_event_kinds() {
        let mut visibility = EventVisibility::default();
        assert!(visibility.allows_kind("speed bump"));
        assert!(visibility.allows_kind("road shock"));
        assert!(visibility.allows_kind("rough road"));
        assert!(visibility.allows_kind("uphill"));
        assert!(visibility.allows_kind("harsh braking"));
        assert!(visibility.allows_kind("unknown future event"));

        visibility.show_speed_bump = false;
        visibility.show_road_shock = false;
        visibility.show_rough_road = false;
        visibility.show_downhill = false;
        visibility.show_harsh_cornering = false;
        assert!(!visibility.allows_kind("speed bump"));
        assert!(!visibility.allows_kind("road shock"));
        assert!(!visibility.allows_kind("rough road"));
        assert!(visibility.allows_kind("uphill"));
        assert!(!visibility.allows_kind("downhill"));
        assert!(visibility.allows_kind("harsh acceleration"));
        assert!(!visibility.allows_kind("harsh cornering"));

        visibility.set_all(false);
        assert!(!visibility.allows_kind("reverse"));
        assert!(!visibility.allows_kind("harsh braking"));
        assert!(visibility.allows_kind("unknown future event"));
    }
}
