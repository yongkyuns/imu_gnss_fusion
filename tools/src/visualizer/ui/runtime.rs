//! App construction, runtime lifecycle, replay refresh, and frame update orchestration.

use std::{
    collections::hash_map::DefaultHasher,
    hash::{Hash, Hasher},
};

use eframe::egui;
use walkers::MapMemory;

use crate::visualizer::model::{Page, PlotData, VisualizerMountMode};
#[cfg(not(target_arch = "wasm32"))]
use crate::visualizer::pipeline::synthetic::build_synthetic_plot_data;
use crate::visualizer::stats::map_center_from_traces;
use crate::visualizer::theme::{UiDensity, UiTheme};

#[cfg(not(target_arch = "wasm32"))]
use super::MAPBOX_ACCESS_TOKEN_ENV;
use super::maps::map_tiles_from_token;
use super::state::{DataOrigin, TraceVisibility};
#[cfg(target_arch = "wasm32")]
use super::web::{
    WEB_MAX_POINTS_PER_TRACE, WebDatasetState, WebInputMode, WebPerf, WebRealDataSource,
    WebSyntheticNoise, WebSyntheticScenario, web_initial_mapbox_token, web_initial_ui_theme,
    web_query_flag, web_query_synthetic_noise, web_query_synthetic_scenario, web_remember_ui_theme,
};
use super::{App, ReplayState};

pub(super) const DEFAULT_UI_SCALE: f32 = 0.9;

#[cfg(any(target_arch = "wasm32", test))]
pub(super) fn is_public_mapbox_token(value: &str) -> bool {
    let mut parts = value.trim().split('.');
    let is_part = |part: Option<&str>| {
        part.is_some_and(|part| {
            !part.is_empty()
                && part
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        })
    };
    parts.next() == Some("pk")
        && is_part(parts.next())
        && is_part(parts.next())
        && parts.next().is_none()
}

#[cfg(not(target_arch = "wasm32"))]
fn initial_ui_theme() -> UiTheme {
    std::env::var("IMU_GNSS_FUSION_THEME")
        .ok()
        .and_then(|value| UiTheme::from_value(&value))
        .unwrap_or_default()
}

#[cfg(target_arch = "wasm32")]
fn initial_ui_theme() -> UiTheme {
    web_initial_ui_theme()
}

fn current_ui_density() -> UiDensity {
    #[cfg(target_arch = "wasm32")]
    {
        UiDensity::Compact
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        UiDensity::Comfortable
    }
}

pub(super) fn create_app(
    cc: &eframe::CreationContext<'_>,
    data: PlotData,
    has_itow: bool,
    replay: Option<ReplayState>,
) -> App {
    egui_extras::install_image_loaders(&cc.egui_ctx);
    let ui_theme = initial_ui_theme();
    // Initialize before the first pass: set_zoom_factor would rescale the still
    // empty previous viewport and make the initial route fit use the wrong size.
    // Later zoom changes and theme switches retain the user's chosen scale.
    cc.egui_ctx.options_mut(|options| {
        options.zoom_factor = DEFAULT_UI_SCALE;
        // A plot gesture can add an interval row after the timeline was drawn.
        // Allow its measured height to settle before presenting that frame.
        options.max_passes = std::num::NonZeroUsize::new(3).unwrap();
    });
    super::super::theme::apply(&cc.egui_ctx, current_ui_density(), ui_theme);
    let map_center = map_center_from_traces(&data.navigation_map);
    #[cfg(not(target_arch = "wasm32"))]
    let mapbox_access_token = std::env::var(MAPBOX_ACCESS_TOKEN_ENV).unwrap_or_default();
    #[cfg(target_arch = "wasm32")]
    let mapbox_access_token = web_initial_mapbox_token();
    let data_origin = if replay
        .as_ref()
        .and_then(|replay| replay.synthetic.as_ref())
        .is_some()
    {
        DataOrigin::Synthetic
    } else {
        DataOrigin::Real
    };
    let map_tiles = map_tiles_from_token(&mapbox_access_token, ui_theme, cc.egui_ctx.clone());
    let mut map_memory = MapMemory::default();
    let _ = map_memory.set_zoom(15.0);
    #[cfg(target_arch = "wasm32")]
    let initial_max_points_per_trace = WEB_MAX_POINTS_PER_TRACE;
    #[cfg(not(target_arch = "wasm32"))]
    let initial_max_points_per_trace = 2500;

    #[cfg_attr(not(target_arch = "wasm32"), allow(unused_mut))]
    let tuning_cfg = replay
        .as_ref()
        .map(|replay| replay.filter_cfg)
        .unwrap_or_default();
    let tuning_gnss_outages = replay
        .as_ref()
        .map(|replay| replay.gnss_outages)
        .unwrap_or_default();
    let tuning_misalignment = replay
        .as_ref()
        .map(|replay| replay.misalignment)
        .unwrap_or(VisualizerMountMode::Auto);
    let known_applied_settings = replay.is_some();
    let initial_page = if data.consistency_nees.is_empty() {
        Page::Overview
    } else {
        Page::Diagnostics
    };

    #[cfg_attr(not(target_arch = "wasm32"), allow(unused_mut))]
    let mut app = App {
        workspace: super::workspace_state::WorkspaceState::default(),
        show_uncertainty: true,
        data,
        ghost_data: None,
        current_run_key: replay.as_ref().map(replay_run_key),
        #[cfg(target_arch = "wasm32")]
        pending_run_key: None,
        has_itow,
        max_points_per_trace: initial_max_points_per_trace,
        ui_theme,
        data_origin,
        page: initial_page,
        map_tiles,
        map_memory,
        map_center,
        show_reference: true,
        show_heading: false,
        show_gnss_map: true,
        show_navigation: true,
        show_events: true,
        map_color_source: super::maps::MapColorSource::None,
        event_visibility: super::state::EventVisibility::default(),
        shared_cursor_t_s: None,
        update_inspector_cursor_t_s: None,
        show_update_inspector: false,
        tuning_cfg,
        tuning_gnss_outages,
        tuning_misalignment,
        tuning_panel: None,
        #[cfg(not(target_arch = "wasm32"))]
        replay,
        #[cfg(not(target_arch = "wasm32"))]
        launch_input_description: None,
        #[cfg(not(target_arch = "wasm32"))]
        replay_status: None,
        #[cfg(not(target_arch = "wasm32"))]
        native_recordings: None,
        #[cfg(not(target_arch = "wasm32"))]
        native_replay_job: None,
        #[cfg(target_arch = "wasm32")]
        web_imu_csv: None,
        #[cfg(target_arch = "wasm32")]
        web_gnss_csv: None,
        #[cfg(target_arch = "wasm32")]
        web_reference_attitude_csv: None,
        #[cfg(target_arch = "wasm32")]
        web_reference_mount_csv: None,
        #[cfg(target_arch = "wasm32")]
        web_reference_position_csv: None,
        #[cfg(target_arch = "wasm32")]
        web_reference_motion_csv: None,
        #[cfg(target_arch = "wasm32")]
        web_mapbox_token: mapbox_access_token.clone(),
        #[cfg(target_arch = "wasm32")]
        web_mapbox_token_applied: mapbox_access_token,
        #[cfg(target_arch = "wasm32")]
        show_mapbox_token_window: false,
        #[cfg(target_arch = "wasm32")]
        web_scenario: WebSyntheticScenario::CityBlocks,
        #[cfg(target_arch = "wasm32")]
        web_synthetic_noise: web_query_synthetic_noise().unwrap_or(WebSyntheticNoise::Truth),
        #[cfg(target_arch = "wasm32")]
        web_input_mode: WebInputMode::Synthetic,
        #[cfg(target_arch = "wasm32")]
        web_real_data_source: WebRealDataSource::DroppedCsv,
        #[cfg(target_arch = "wasm32")]
        web_datasets: WebDatasetState::new(),
        #[cfg(target_arch = "wasm32")]
        web_run_progress: 0.0,
        #[cfg(target_arch = "wasm32")]
        web_status: "Drag imu.csv and gnss.csv onto the app, or run a built-in synthetic scenario."
            .to_string(),
        #[cfg(target_arch = "wasm32")]
        web_perf: WebPerf {
            enabled: web_query_flag("bench"),
            ..WebPerf::default()
        },
    };
    app.restore_workspace_preferences(cc.storage);
    app.workspace.replace_recording(&app.data, false);
    if known_applied_settings && app.data.has_trace_points() {
        app.workspace.applied = Some(super::workspace_state::RunSnapshot {
            label: if app.data_origin == DataOrigin::Synthetic {
                "Synthetic scenario"
            } else {
                "Recorded data"
            }
            .to_string(),
            settings: app.current_settings_snapshot(),
        });
    }
    #[cfg(target_arch = "wasm32")]
    let auto_load_dataset = app.web_datasets.auto_load_id.is_some();
    #[cfg(target_arch = "wasm32")]
    if auto_load_dataset {
        app.web_input_mode = WebInputMode::RealData;
        app.web_real_data_source = WebRealDataSource::ManifestDataset;
    }
    #[cfg(target_arch = "wasm32")]
    if !auto_load_dataset {
        if let Some(scenario) = web_query_synthetic_scenario() {
            app.web_scenario = scenario;
        }
        app.refresh_from_web_synthetic(&cc.egui_ctx);
    }
    #[cfg(target_arch = "wasm32")]
    app.start_web_manifest_load(&cc.egui_ctx);
    app
}

impl App {
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn initialize_launch_settings(&mut self, launch: super::LaunchSettings) {
        self.tuning_cfg = launch.filter_cfg;
        self.tuning_gnss_outages = launch.gnss_outages;
        self.tuning_misalignment = launch.misalignment;
        self.native_recordings = launch.native_recordings;
        let label = if let Some(catalog) = &self.native_recordings {
            let description = catalog.selected_description();
            self.launch_input_description = Some(description.clone());
            self.current_run_key = Some(description);
            catalog.selected_label().to_string()
        } else {
            self.launch_input_description = Some(launch.input_description.clone());
            launch.input_description
        };
        if self.data.has_trace_points() {
            self.workspace.applied = Some(super::workspace_state::RunSnapshot {
                label,
                settings: self.current_settings_snapshot(),
            });
        }
    }

    pub(super) fn replace_plot_data(&mut self, data: PlotData, run_key: Option<String>) {
        let same_recording = self.current_run_key.is_some() && self.current_run_key == run_key;
        if !same_recording {
            self.map_memory.follow_my_position();
            self.shared_cursor_t_s = None;
            self.update_inspector_cursor_t_s = None;
        }
        let previous_data = std::mem::replace(&mut self.data, data);
        self.workspace.replace_recording(&self.data, same_recording);
        if !same_recording {
            self.ghost_data = None;
        } else if !self.workspace.baseline_pinned {
            // Move the outgoing result into the single comparison slot. A
            // pinned baseline keeps that slot and its applied settings intact.
            if previous_data.has_trace_points() && self.workspace.applied.is_some() {
                self.ghost_data = Some(previous_data);
                self.workspace.previous = self.workspace.applied.clone();
            } else {
                self.ghost_data = None;
                self.workspace.previous = None;
                self.workspace.show_baseline = false;
            }
        }
        self.workspace.applied = self.workspace.pending.take();
        self.workspace.settings_changed = self
            .workspace
            .applied
            .as_ref()
            .is_some_and(|run| run.settings != self.current_settings_snapshot());
        self.current_run_key = run_key;
    }

    pub(super) fn pin_current_as_baseline(&mut self) -> bool {
        if !self.data.has_trace_points() {
            return false;
        }
        let Some(snapshot) = self.workspace.applied.clone() else {
            return false;
        };
        self.ghost_data = Some(self.data.clone());
        self.workspace.previous = Some(snapshot);
        self.workspace.baseline_pinned = true;
        self.workspace.show_baseline = true;
        true
    }

    pub(super) fn follow_previous_run(&mut self) {
        // Keep the visible comparison until another compatible result succeeds.
        self.workspace.baseline_pinned = false;
    }

    pub(super) fn current_settings_snapshot(&self) -> String {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.native_settings_snapshot(self.launch_input_description.as_deref())
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.settings_snapshot(self.web_input_snapshot())
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn native_settings_snapshot(&self, description: Option<&str>) -> String {
        self.settings_snapshot(serde_json::json!({
            "description": description,
            "synthetic": self.replay.as_ref().and_then(|replay| replay.synthetic.as_ref()),
            "maxRecords": self.replay.as_ref().and_then(|replay| replay.max_records),
        }))
    }

    fn settings_snapshot(&self, input: serde_json::Value) -> String {
        serde_json::to_string_pretty(&serde_json::json!({
            "input": input,
            "navigation": self.tuning_cfg,
            "gnssOutages": self.tuning_gnss_outages,
            "mounting": if self.tuning_misalignment.uses_ref_mount() { "Reference-assisted mount initialization" } else { "Gravity and motion initialization" },
        })).expect("finite replay settings serialize")
    }

    pub(super) fn update_settings_changed(&mut self) {
        self.workspace.settings_changed = self
            .workspace
            .applied
            .as_ref()
            .is_some_and(|run| run.settings != self.current_settings_snapshot());
    }

    pub(super) fn trace_visibility(&self) -> TraceVisibility {
        TraceVisibility {
            show_reference: self.show_reference,
            show_navigation: self.show_navigation,
        }
    }

    pub(super) fn set_ui_theme(&mut self, theme: UiTheme, ctx: &egui::Context) {
        if self.ui_theme == theme {
            return;
        }
        self.ui_theme = theme;
        super::super::theme::apply(ctx, current_ui_density(), self.ui_theme);
        self.refresh_map_tiles(ctx);
        #[cfg(target_arch = "wasm32")]
        web_remember_ui_theme(self.ui_theme);
    }

    pub(super) fn refresh_map_tiles(&mut self, ctx: &egui::Context) {
        #[cfg(target_arch = "wasm32")]
        let token = self.web_mapbox_token_applied.clone();
        #[cfg(not(target_arch = "wasm32"))]
        let token = std::env::var(MAPBOX_ACCESS_TOKEN_ENV).unwrap_or_default();
        self.map_tiles = map_tiles_from_token(&token, self.ui_theme, ctx.clone());
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn refresh_from_replay(&mut self) {
        let Some(replay) = self.replay.as_ref() else {
            return;
        };
        let misalignment = self.tuning_misalignment;
        let filter_cfg = self.tuning_cfg;
        let gnss_outages = self.tuning_gnss_outages;
        if let Some(synthetic) = &replay.synthetic {
            let run_key = replay_run_key(replay);
            self.workspace.pending = Some(super::workspace_state::RunSnapshot {
                label: "Synthetic scenario".to_string(),
                settings: self.current_settings_snapshot(),
            });
            match build_synthetic_plot_data(synthetic, misalignment, filter_cfg, gnss_outages) {
                Ok(data) => {
                    self.replace_plot_data(data, Some(run_key));
                    self.map_center = map_center_from_traces(&self.data.navigation_map);
                    self.has_itow = false;
                    self.data_origin = DataOrigin::Synthetic;
                    self.replay_status =
                        Some(super::state::replay_completion_status(&self.data).to_string());
                }
                Err(err) => {
                    self.workspace.pending = None;
                    self.workspace.show_experiment = true;
                    self.replay_status = Some(format!("Synthetic replay failed: {err}"));
                }
            }
        } else {
            self.replay_status =
                Some("Generic CSV replay can be loaded from the browser UI".to_string());
        }
    }
}

pub(super) fn replay_run_key(replay: &ReplayState) -> String {
    if let Some(synthetic) = &replay.synthetic {
        return format!("synthetic:{synthetic:?}:max={:?}", replay.max_records);
    }
    let mut hasher = DefaultHasher::new();
    replay.bytes.hash(&mut hasher);
    replay.max_records.hash(&mut hasher);
    format!("csv:{:016x}", hasher.finish())
}

impl eframe::App for App {
    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        self.save_workspace_preferences(storage);
    }

    fn persist_egui_memory(&self) -> bool {
        false
    }

    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        #[cfg(not(target_arch = "wasm32"))]
        self.poll_native_recording();

        #[cfg(target_arch = "wasm32")]
        self.consume_dropped_files(ctx);

        #[cfg(target_arch = "wasm32")]
        self.poll_web_dataset_tasks(ctx);
        #[cfg(target_arch = "wasm32")]
        self.poll_web_replay_tasks();

        #[cfg(target_arch = "wasm32")]
        self.publish_web_perf(ctx);

        #[cfg(target_os = "macos")]
        if ctx.input(|i| i.viewport().close_requested()) {
            self.save_workspace_preferences_if_changed(ctx, frame);
            std::process::exit(0);
        }

        #[cfg(target_arch = "wasm32")]
        if self.web_datasets.loading_manifest
            || self.web_datasets.loading_dataset
            || self.web_datasets.loading_replay
        {
            ctx.request_repaint();
        }

        self.draw_top_controls(ctx);
        self.draw_timeline(ctx);
        self.draw_experiment_panel(ctx);
        self.draw_tuning_window(ctx);
        self.draw_update_inspector_window(ctx);
        #[cfg(target_arch = "wasm32")]
        self.draw_mapbox_token_window(ctx);

        #[cfg(target_arch = "wasm32")]
        if (self.web_datasets.loading_dataset || self.web_datasets.loading_replay)
            && !self.data.has_trace_points()
        {
            self.draw_web_bulk_loading_page(ctx);
            return;
        }

        self.draw_current_page(ctx);
        self.save_workspace_preferences_if_changed(ctx, frame);
    }
}

#[cfg(test)]
mod tests {
    use super::is_public_mapbox_token;

    #[test]
    fn browser_mapbox_tokens_reject_secret_and_malformed_values() {
        assert!(is_public_mapbox_token(" pk.test_payload.test_signature "));
        for invalid in [
            "",
            "sk.test_payload.test_signature",
            "tk.test_payload.test_signature",
            "pk.incomplete",
            "pk..signature",
            "pk.payload.signature.extra",
            "pk.payload.signature\nextra",
        ] {
            assert!(!is_public_mapbox_token(invalid));
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    mod baseline {
        use super::super::*;
        use crate::visualizer::model::Trace;
        use crate::visualizer::pipeline::synthetic::{
            SyntheticNoiseMode, SyntheticVisualizerConfig,
        };
        use crate::visualizer::pipeline::{FusionTuningConfig, GnssOutageConfig};
        use crate::visualizer::ui::LaunchSettings;
        use crate::visualizer::ui::workspace_state::RunSnapshot;

        fn data(value: f64) -> PlotData {
            PlotData {
                speed: vec![Trace {
                    name: "Input speed".into(),
                    points: vec![[0.0, value], [1.0, value]],
                }],
                ..Default::default()
            }
        }

        fn snapshot(label: &str) -> RunSnapshot {
            RunSnapshot {
                label: label.into(),
                settings: serde_json::json!({"run": label}).to_string(),
            }
        }

        fn app() -> App {
            let creation = eframe::CreationContext::_new_kittest(egui::Context::default());
            let mut app = create_app(&creation, data(1.0), false, None);
            app.current_run_key = Some("recording-a".into());
            app.workspace.applied = Some(snapshot("run-a"));
            app
        }

        fn complete(app: &mut App, value: f64, label: &str, key: &str) {
            app.workspace.pending = Some(snapshot(label));
            app.replace_plot_data(data(value), Some(key.into()));
        }

        fn assert_baseline(app: &App, value: f64, label: &str) {
            let saved = app.workspace.previous.as_ref().expect("baseline settings");
            assert_eq!(saved.label, label);
            assert_eq!(saved.settings, snapshot(label).settings);
            assert_eq!(
                app.ghost_data.as_ref().expect("baseline data").speed[0].points[0][1],
                value
            );
        }

        #[test]
        fn native_generic_launch_preserves_applied_settings_without_replay_state() {
            let creation = eframe::CreationContext::_new_kittest(egui::Context::default());
            let mut app = create_app(&creation, data(1.0), false, None);
            let mut filter_cfg = FusionTuningConfig {
                buffer_latency_s: 0.875,
                ..Default::default()
            };
            filter_cfg.initialization.delay_s = 4.25;
            let gnss_outages = GnssOutageConfig {
                count: 3,
                duration_s: 7.5,
                seed: 42,
            };
            app.initialize_launch_settings(LaunchSettings {
                input_description: "generic-csv:/recordings/drive-a".into(),
                misalignment: VisualizerMountMode::Manual,
                filter_cfg,
                gnss_outages,
                native_recordings: None,
            });

            assert!(app.replay.is_none());
            assert!(app.current_run_key.is_none());
            let applied = app
                .workspace
                .applied
                .clone()
                .expect("known launch settings");
            let settings: serde_json::Value = serde_json::from_str(&applied.settings).unwrap();
            assert_eq!(applied.label, "generic-csv:/recordings/drive-a");
            assert_eq!(
                settings["input"]["description"],
                "generic-csv:/recordings/drive-a"
            );
            assert!(settings["input"]["synthetic"].is_null());
            let exported_cfg: FusionTuningConfig =
                serde_json::from_value(settings["navigation"].clone()).unwrap();
            assert_eq!(
                serde_json::to_value(exported_cfg).unwrap(),
                serde_json::to_value(filter_cfg).unwrap()
            );
            assert_eq!(
                settings["gnssOutages"],
                serde_json::to_value(gnss_outages).unwrap()
            );
            assert_eq!(
                settings["mounting"],
                "Reference-assisted mount initialization"
            );
            assert_eq!(applied.settings, app.current_settings_snapshot());
            app.update_settings_changed();
            assert!(!app.workspace.settings_changed);

            // Export and baseline metadata must describe the displayed result,
            // even after a user edits the controls without rerunning.
            app.tuning_cfg.initialization.delay_s = 9.0;
            app.update_settings_changed();
            assert!(app.workspace.settings_changed);
            assert_eq!(
                app.workspace.applied.as_ref().unwrap().settings,
                applied.settings
            );
            assert!(app.pin_current_as_baseline());
            assert_eq!(
                app.workspace.previous.as_ref().unwrap().settings,
                applied.settings
            );
        }

        #[test]
        fn initial_data_without_configuration_keeps_applied_settings_unknown() {
            let creation = eframe::CreationContext::_new_kittest(egui::Context::default());
            let mut app = create_app(&creation, data(1.0), false, None);
            assert!(app.workspace.applied.is_none());
            assert!(!app.pin_current_as_baseline());
            assert!(app.workspace.previous.is_none());
        }

        #[test]
        fn pinned_baseline_survives_reruns_then_resumes_following_previous_results() {
            let mut app = app();
            // Draft settings are independent of the currently displayed result.
            app.workspace.pending = Some(snapshot("draft"));
            assert!(app.pin_current_as_baseline());
            assert_baseline(&app, 1.0, "run-a");
            assert!(app.workspace.show_baseline);
            complete(&mut app, 2.0, "run-b", "recording-a");
            complete(&mut app, 3.0, "run-c", "recording-a");
            assert_baseline(&app, 1.0, "run-a");
            assert!(app.workspace.baseline_pinned);
            assert_eq!(app.workspace.applied.as_ref().unwrap().label, "run-c");

            app.follow_previous_run();
            assert_baseline(&app, 1.0, "run-a");
            complete(&mut app, 4.0, "run-d", "recording-a");
            assert_baseline(&app, 3.0, "run-c");
            assert!(!app.workspace.baseline_pinned);
            complete(&mut app, 5.0, "run-e", "recording-a");
            assert_baseline(&app, 4.0, "run-d");
        }

        #[test]
        fn failed_replay_preserves_current_and_baseline_until_new_input_succeeds() {
            let mut app = app();
            assert!(app.pin_current_as_baseline());
            complete(&mut app, 2.0, "run-b", "recording-a");
            app.replay = Some(ReplayState {
                bytes: Vec::new(),
                synthetic: Some(SyntheticVisualizerConfig {
                    motion_def: None,
                    motion_label: "Invalid input".into(),
                    motion_text: None,
                    noise_mode: SyntheticNoiseMode::Truth,
                    disable_imu_noise: false,
                    disable_gnss_noise: false,
                    seed: 1,
                    mount_rpy_deg: [0.0; 3],
                    imu_hz: 100.0,
                    gnss_hz: 1.0,
                    gnss_time_shift_ms: 0.0,
                    early_vel_bias_ned_mps: [0.0; 3],
                    early_fault_window_s: None,
                }),
                max_records: None,
                misalignment: VisualizerMountMode::Auto,
                filter_cfg: app.tuning_cfg,
                gnss_outages: app.tuning_gnss_outages,
            });
            app.refresh_from_replay();
            assert!(app.replay_status.as_ref().unwrap().contains("failed"));
            assert!(app.workspace.pending.is_none());
            assert_eq!(app.data.speed[0].points[0][1], 2.0);
            assert_eq!(
                app.workspace.applied.as_ref().unwrap().settings,
                snapshot("run-b").settings
            );
            assert_eq!(app.current_run_key.as_deref(), Some("recording-a"));
            assert_baseline(&app, 1.0, "run-a");
            assert!(app.workspace.baseline_pinned);

            complete(&mut app, 6.0, "another-input", "recording-b");
            assert!(app.ghost_data.is_none());
            assert!(app.workspace.previous.is_none());
            assert!(!app.workspace.baseline_pinned);
            assert!(!app.workspace.show_baseline);
            assert_eq!(
                app.workspace.applied.as_ref().unwrap().settings,
                snapshot("another-input").settings
            );
        }

        #[test]
        fn results_without_run_settings_cannot_reuse_an_older_applied_snapshot() {
            let mut app = app();
            app.replace_plot_data(data(2.0), Some("recording-a".into()));
            assert!(app.workspace.applied.is_none());
            assert_baseline(&app, 1.0, "run-a");
            assert!(!app.pin_current_as_baseline());
            assert_baseline(&app, 1.0, "run-a");
        }
    }
}
