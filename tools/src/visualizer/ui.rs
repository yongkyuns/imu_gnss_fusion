use anyhow::Result;
#[cfg(not(target_arch = "wasm32"))]
use eframe::egui;
use walkers::{HttpTiles, MapMemory};

use super::model::{Page, PlotData, VisualizerMountMode};
use super::pipeline::synthetic::SyntheticVisualizerConfig;
use super::pipeline::{FusionTuningConfig, GnssOutageConfig};
use super::theme::UiTheme;

mod colors;
mod comparison;
mod controls;
mod downloads;
mod inspector;
mod maps;
#[cfg(not(target_arch = "wasm32"))]
mod native_recordings;
mod orthogonal;
mod pages;
mod plots;
mod preferences;
mod runtime;
mod state;
mod trace_query;
mod tuning;
mod uncertainty;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod visual_test;
#[cfg(target_arch = "wasm32")]
mod web;
mod windows;
mod workspace;
mod workspace_state;

#[cfg(not(target_arch = "wasm32"))]
pub use native_recordings::NativeRecordingCatalog;
use runtime::create_app;
#[cfg(target_arch = "wasm32")]
use state::NamedText;
use state::{DataOrigin, TuningPanel};
#[cfg(target_arch = "wasm32")]
use web::{
    WebDatasetState, WebInputMode, WebPerf, WebRealDataSource, WebSyntheticNoise,
    WebSyntheticScenario,
};

#[cfg(not(target_arch = "wasm32"))]
pub(super) const MAPBOX_ACCESS_TOKEN_ENV: &str = "MAPBOX_ACCESS_TOKEN";
const SYNTHETIC_TRAJECTORY_MAX_POINTS: usize = 2_000;
const LOG_Y_FLOOR: f64 = 1.0e-6;
pub struct App {
    data: PlotData,
    workspace: workspace_state::WorkspaceState,
    show_uncertainty: bool,
    ghost_data: Option<PlotData>,
    current_run_key: Option<String>,
    #[cfg(target_arch = "wasm32")]
    pending_run_key: Option<String>,
    has_itow: bool,
    max_points_per_trace: usize,
    ui_theme: UiTheme,
    data_origin: DataOrigin,
    page: Page,
    map_tiles: HttpTiles,
    map_memory: MapMemory,
    map_center: walkers::Position,
    show_reference: bool,
    show_heading: bool,
    show_gnss_map: bool,
    show_navigation: bool,
    show_events: bool,
    map_color_source: maps::MapColorSource,
    event_visibility: state::EventVisibility,
    shared_cursor_t_s: Option<f64>,
    update_inspector_cursor_t_s: Option<f64>,
    show_update_inspector: bool,
    tuning_cfg: FusionTuningConfig,
    tuning_gnss_outages: GnssOutageConfig,
    tuning_misalignment: VisualizerMountMode,
    tuning_panel: Option<TuningPanel>,
    #[cfg(not(target_arch = "wasm32"))]
    replay: Option<ReplayState>,
    #[cfg(not(target_arch = "wasm32"))]
    launch_input_description: Option<String>,
    #[cfg(not(target_arch = "wasm32"))]
    replay_status: Option<String>,
    #[cfg(not(target_arch = "wasm32"))]
    native_recordings: Option<NativeRecordingCatalog>,
    #[cfg(not(target_arch = "wasm32"))]
    native_replay_job: Option<native_recordings::NativeReplayJob>,
    #[cfg(target_arch = "wasm32")]
    web_imu_csv: Option<NamedText>,
    #[cfg(target_arch = "wasm32")]
    web_gnss_csv: Option<NamedText>,
    #[cfg(target_arch = "wasm32")]
    web_reference_attitude_csv: Option<NamedText>,
    #[cfg(target_arch = "wasm32")]
    web_reference_mount_csv: Option<NamedText>,
    #[cfg(target_arch = "wasm32")]
    web_reference_position_csv: Option<NamedText>,
    #[cfg(target_arch = "wasm32")]
    web_reference_motion_csv: Option<NamedText>,
    #[cfg(target_arch = "wasm32")]
    web_mapbox_token: String,
    #[cfg(target_arch = "wasm32")]
    web_mapbox_token_applied: String,
    #[cfg(target_arch = "wasm32")]
    show_mapbox_token_window: bool,
    #[cfg(target_arch = "wasm32")]
    web_scenario: WebSyntheticScenario,
    #[cfg(target_arch = "wasm32")]
    web_synthetic_noise: WebSyntheticNoise,
    #[cfg(target_arch = "wasm32")]
    web_input_mode: WebInputMode,
    #[cfg(target_arch = "wasm32")]
    web_real_data_source: WebRealDataSource,
    #[cfg(target_arch = "wasm32")]
    web_datasets: WebDatasetState,
    #[cfg(target_arch = "wasm32")]
    web_run_progress: f32,
    #[cfg(target_arch = "wasm32")]
    web_status: String,
    #[cfg(target_arch = "wasm32")]
    web_perf: WebPerf,
}

#[derive(Clone)]
pub struct ReplayState {
    pub bytes: Vec<u8>,
    pub synthetic: Option<SyntheticVisualizerConfig>,
    pub max_records: Option<usize>,
    pub misalignment: VisualizerMountMode,
    pub filter_cfg: FusionTuningConfig,
    pub gnss_outages: GnssOutageConfig,
}

/// Configuration used to produce the initial data, whether or not it can be rerun.
pub struct LaunchSettings {
    pub input_description: String,
    pub misalignment: VisualizerMountMode,
    pub filter_cfg: FusionTuningConfig,
    pub gnss_outages: GnssOutageConfig,
    #[cfg(not(target_arch = "wasm32"))]
    pub native_recordings: Option<NativeRecordingCatalog>,
}

#[cfg(not(target_arch = "wasm32"))]
pub fn run_visualizer(
    data: PlotData,
    has_itow: bool,
    replay: Option<ReplayState>,
    launch: Option<LaunchSettings>,
) -> Result<()> {
    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_maximized(true),
        ..Default::default()
    };
    eframe::run_native(
        "IMU/GNSS Filter Evaluation",
        native_options,
        Box::new(move |cc| {
            let mut app = create_app(cc, data, has_itow, replay);
            if let Some(launch) = launch {
                app.initialize_launch_settings(launch);
            }
            Ok(Box::new(app))
        }),
    )
    .map_err(|e| anyhow::anyhow!("eframe error: {e}"))?;
    Ok(())
}

#[cfg(target_arch = "wasm32")]
pub async fn run_visualizer_web(
    runner: &eframe::WebRunner,
    canvas: eframe::web_sys::HtmlCanvasElement,
    data: PlotData,
    has_itow: bool,
) -> std::result::Result<(), eframe::wasm_bindgen::JsValue> {
    runner
        .start(
            canvas,
            eframe::WebOptions::default(),
            Box::new(move |cc| Ok(Box::new(create_app(cc, data, has_itow, None)))),
        )
        .await
}

#[cfg(target_arch = "wasm32")]
pub fn run_visualizer(
    _data: PlotData,
    _has_itow: bool,
    _replay: Option<ReplayState>,
    _launch: Option<LaunchSettings>,
) -> Result<()> {
    anyhow::bail!("run_visualizer is native-only on wasm; use run_visualizer_web instead")
}
