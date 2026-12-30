//! Display preferences shared by native and browser builds through eframe storage.

use eframe::{Storage, egui};
use serde::{Deserialize, Serialize};

use super::App;
use super::maps::MapColorSource;
use super::state::EventVisibility;
use super::workspace_state::{AnalysisPlot, WorkspaceLayout, WorkspaceState};

const STORAGE_KEY: &str = "imu_gnss_fusion.workspace";
const VERSION: u32 = 2;

/// Keep this separate from App and WorkspaceState: recordings, run settings,
/// tokens, inspection times, and temporary panel focus must never be serialized here.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub(super) struct WorkspacePreferences {
    version: u32,
    layout: WorkspaceLayout,
    plots: Vec<AnalysisPlot>,
    columns: usize,
    plot_height: f32,
    map_fraction: f32,
    show_reference: bool,
    show_heading: bool,
    show_gnss_map: bool,
    show_navigation: bool,
    show_events: bool,
    event_visibility: EventVisibility,
    map_color_source: MapColorSource,
    show_uncertainty: bool,
}

impl WorkspacePreferences {
    fn load(storage: Option<&dyn Storage>) -> Option<Self> {
        let value = storage?.get_string(STORAGE_KEY)?;
        let mut preferences: Self = serde_json::from_str(&value).ok()?;
        // Version 1 showed events by default, so its saved true does not
        // distinguish an explicit opt-in from the previous startup default.
        match preferences.version {
            1 => {
                preferences.version = VERSION;
                preferences.show_events = false;
            }
            VERSION => {}
            _ => return None,
        }
        preferences.validate();
        Some(preferences)
    }

    fn validate(&mut self) {
        let defaults = WorkspaceState::default();
        self.columns = self.columns.clamp(1, 3);
        self.plot_height = finite_clamp(self.plot_height, 150.0, 420.0, defaults.plot_height);
        self.map_fraction = finite_clamp(self.map_fraction, 0.35, 0.78, defaults.map_fraction);
        let mut plots = Vec::with_capacity(self.plots.len().min(AnalysisPlot::ALL.len()));
        for plot in self.plots.iter().copied() {
            if !plots.contains(&plot) {
                plots.push(plot);
            }
        }
        self.plots = plots;
    }

    fn capture(app: &App) -> Self {
        Self {
            version: VERSION,
            layout: app.workspace.layout,
            plots: app.workspace.plots.clone(),
            columns: app.workspace.columns,
            plot_height: app.workspace.plot_height,
            map_fraction: app.workspace.map_fraction,
            show_reference: app.show_reference,
            show_heading: app.show_heading,
            show_gnss_map: app.show_gnss_map,
            show_navigation: app.show_navigation,
            show_events: app.show_events,
            event_visibility: app.event_visibility,
            map_color_source: app.map_color_source,
            show_uncertainty: app.show_uncertainty,
        }
    }

    /// Ordinary redraws compare a few fields without allocating or serializing.
    fn matches(&self, app: &App) -> bool {
        self.layout == app.workspace.layout
            && self.plots == app.workspace.plots
            && self.columns == app.workspace.columns
            && self.plot_height == app.workspace.plot_height
            && self.map_fraction == app.workspace.map_fraction
            && self.show_reference == app.show_reference
            && self.show_heading == app.show_heading
            && self.show_gnss_map == app.show_gnss_map
            && self.show_navigation == app.show_navigation
            && self.show_events == app.show_events
            && self.event_visibility == app.event_visibility
            && self.map_color_source == app.map_color_source
            && self.show_uncertainty == app.show_uncertainty
    }

    fn apply(&self, app: &mut App) {
        app.workspace.layout = self.layout;
        app.workspace.plots.clone_from(&self.plots);
        app.workspace.columns = self.columns;
        app.workspace.plot_height = self.plot_height;
        app.workspace.map_fraction = self.map_fraction;
        app.show_reference = self.show_reference;
        app.show_heading = self.show_heading;
        app.show_gnss_map = self.show_gnss_map;
        app.show_navigation = self.show_navigation;
        app.show_events = self.show_events;
        app.event_visibility = self.event_visibility;
        app.map_color_source = self.map_color_source;
        app.show_uncertainty = self.show_uncertainty;
    }

    fn write(&self, storage: &mut dyn Storage) -> bool {
        let Ok(value) = serde_json::to_string(self) else {
            return false;
        };
        storage.set_string(STORAGE_KEY, value);
        true
    }
}

fn finite_clamp(value: f32, min: f32, max: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        fallback
    }
}

impl App {
    pub(super) fn restore_workspace_preferences(&mut self, storage: Option<&dyn Storage>) {
        if let Some(preferences) = WorkspacePreferences::load(storage) {
            preferences.apply(self);
            self.workspace.saved_preferences = Some(preferences);
        }
    }

    pub(super) fn save_workspace_preferences(&mut self, storage: &mut dyn Storage) -> bool {
        if self
            .workspace
            .saved_preferences
            .as_ref()
            .is_some_and(|saved| saved.matches(self))
        {
            return false;
        }
        let mut preferences = WorkspacePreferences::capture(self);
        preferences.validate();
        if !preferences.write(storage) {
            return false;
        }
        self.workspace.saved_preferences = Some(preferences);
        true
    }

    pub(super) fn save_workspace_preferences_if_changed(
        &mut self,
        ctx: &egui::Context,
        frame: &mut eframe::Frame,
    ) {
        // A resize writes once on release. Discarded layout passes must not
        // commit partially arranged UI state or repeat a write.
        if ctx.will_discard() || ctx.input(|input| input.pointer.any_down()) {
            return;
        }
        if let Some(storage) = frame.storage_mut()
            && self.save_workspace_preferences(storage)
        {
            storage.flush();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[derive(Default)]
    struct MemoryStorage(HashMap<String, String>);

    impl Storage for MemoryStorage {
        fn get_string(&self, key: &str) -> Option<String> {
            self.0.get(key).cloned()
        }

        fn set_string(&mut self, key: &str, value: String) {
            self.0.insert(key.to_owned(), value);
        }

        fn flush(&mut self) {}
    }

    fn preferences() -> WorkspacePreferences {
        WorkspacePreferences {
            version: VERSION,
            layout: WorkspaceLayout::MapAndPlots,
            plots: vec![
                AnalysisPlot::MountPitch,
                AnalysisPlot::Speed,
                AnalysisPlot::Heading,
            ],
            columns: 3,
            plot_height: 280.0,
            map_fraction: 0.55,
            show_reference: false,
            show_heading: true,
            show_gnss_map: false,
            show_navigation: true,
            show_events: true,
            event_visibility: EventVisibility {
                show_rough_road: false,
                ..Default::default()
            },
            map_color_source: MapColorSource::RoadRoughness,
            show_uncertainty: false,
        }
    }

    #[test]
    fn display_preferences_round_trip_with_plot_order_and_layers() {
        let mut storage = MemoryStorage::default();
        let expected = preferences();
        assert!(expected.write(&mut storage));
        assert_eq!(WorkspacePreferences::load(Some(&storage)), Some(expected));

        let mut hidden_plots = preferences();
        hidden_plots.plots.clear();
        assert!(hidden_plots.write(&mut storage));
        assert_eq!(
            WorkspacePreferences::load(Some(&storage)),
            Some(hidden_plots)
        );
    }

    #[test]
    fn version_one_preferences_migrate_to_hidden_events() {
        let mut storage = MemoryStorage::default();
        let mut previous = preferences();
        previous.version = 1;
        assert!(previous.show_events);
        assert!(previous.write(&mut storage));
        previous.version = VERSION;
        previous.show_events = false;
        assert_eq!(WorkspacePreferences::load(Some(&storage)), Some(previous));
    }

    #[test]
    fn missing_malformed_or_different_version_preferences_are_ignored() {
        assert_eq!(WorkspacePreferences::load(None), None);
        let mut storage = MemoryStorage::default();
        assert_eq!(WorkspacePreferences::load(Some(&storage)), None);
        for value in ["not json", "{}", "null"] {
            storage.set_string(STORAGE_KEY, value.to_owned());
            assert_eq!(WorkspacePreferences::load(Some(&storage)), None);
        }
        let mut value = serde_json::to_value(preferences()).unwrap();
        value["version"] = serde_json::json!(VERSION + 1);
        storage.set_string(STORAGE_KEY, value.to_string());
        assert_eq!(WorkspacePreferences::load(Some(&storage)), None);
        value["version"] = serde_json::json!(VERSION);
        value["layout"] = serde_json::json!("unknown_layout");
        storage.set_string(STORAGE_KEY, value.to_string());
        assert_eq!(WorkspacePreferences::load(Some(&storage)), None);
    }

    #[test]
    fn stored_sizes_are_bounded_and_duplicate_plots_keep_their_first_position() {
        let mut expected = preferences();
        expected.columns = 0;
        expected.plot_height = 90_000.0;
        expected.map_fraction = -1.0;
        expected.plots = vec![
            AnalysisPlot::Speed,
            AnalysisPlot::Heading,
            AnalysisPlot::Speed,
            AnalysisPlot::MountPitch,
            AnalysisPlot::Heading,
        ];
        let mut storage = MemoryStorage::default();
        assert!(expected.write(&mut storage));
        let restored = WorkspacePreferences::load(Some(&storage)).unwrap();
        assert_eq!(restored.columns, 1);
        assert_eq!(restored.plot_height, 420.0);
        assert_eq!(restored.map_fraction, 0.35);
        assert_eq!(
            restored.plots,
            [
                AnalysisPlot::Speed,
                AnalysisPlot::Heading,
                AnalysisPlot::MountPitch
            ]
        );

        expected.columns = usize::MAX;
        expected.plot_height = f32::NAN;
        expected.map_fraction = f32::INFINITY;
        expected.validate();
        let defaults = WorkspaceState::default();
        assert_eq!(expected.columns, 3);
        assert_eq!(expected.plot_height, defaults.plot_height);
        assert_eq!(expected.map_fraction, defaults.map_fraction);
    }

    #[test]
    fn saved_document_contains_display_choices_only() {
        let value = serde_json::to_value(preferences()).unwrap();
        let object = value.as_object().unwrap();
        assert_eq!(object.len(), 14);
        for key in [
            "version",
            "layout",
            "plots",
            "columns",
            "plot_height",
            "map_fraction",
            "show_reference",
            "show_heading",
            "show_gnss_map",
            "show_navigation",
            "show_events",
            "event_visibility",
            "map_color_source",
            "show_uncertainty",
        ] {
            assert!(object.contains_key(key), "missing display field {key}");
        }
    }
}
