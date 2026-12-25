//! Small, shared state for arranging analysis panels and inspecting a recording.

use crate::visualizer::model::{PlotData, Trace};

use super::trace_query::{concat_trace_refs_matching, trace_refs, trace_time_range};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum WorkspaceLayout {
    MapAndPlots,
    #[default]
    SideBySide,
    MapOnly,
}

impl WorkspaceLayout {
    pub const ALL: [Self; 3] = [Self::SideBySide, Self::MapAndPlots, Self::MapOnly];

    pub fn label(self) -> &'static str {
        match self {
            Self::MapAndPlots => "Map above plots",
            Self::SideBySide => "Plots beside map",
            Self::MapOnly => "Map focus",
        }
    }
}

/// One catalog is shared by the plot picker and every workspace layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum AnalysisPlot {
    Speed,
    Roll,
    Pitch,
    Heading,
    PositionNorth,
    PositionEast,
    PositionDown,
    VelocityNorth,
    VelocityEast,
    VelocityDown,
    MountRoll,
    MountPitch,
    MountYaw,
    GyroCorrection,
    AccelCorrection,
    GnssImuDelay,
    AntennaHeight,
    RearAxleDistance,
    RawGyro,
    RawAccel,
    Initialization,
    GnssQuality,
    NhcResidual,
    NhcNis,
    RoadRoughness,
}

impl AnalysisPlot {
    pub const ALL: [Self; 25] = [
        Self::Speed,
        Self::Roll,
        Self::Pitch,
        Self::Heading,
        Self::PositionNorth,
        Self::PositionEast,
        Self::PositionDown,
        Self::VelocityNorth,
        Self::VelocityEast,
        Self::VelocityDown,
        Self::MountRoll,
        Self::MountPitch,
        Self::MountYaw,
        Self::GyroCorrection,
        Self::AccelCorrection,
        Self::GnssImuDelay,
        Self::AntennaHeight,
        Self::RearAxleDistance,
        Self::RawGyro,
        Self::RawAccel,
        Self::Initialization,
        Self::GnssQuality,
        Self::NhcResidual,
        Self::NhcNis,
        Self::RoadRoughness,
    ];

    pub fn title(self) -> &'static str {
        match self {
            Self::Speed => "Input GNSS speed · m/s",
            Self::Roll => "Car roll · deg",
            Self::Pitch => "Car pitch · deg",
            Self::Heading => "Car heading · deg",
            Self::PositionNorth => "North position · m",
            Self::PositionEast => "East position · m",
            Self::PositionDown => "Down position · m",
            Self::VelocityNorth => "North velocity · m/s",
            Self::VelocityEast => "East velocity · m/s",
            Self::VelocityDown => "Down velocity · m/s",
            Self::MountRoll => "Mount roll · deg",
            Self::MountPitch => "Mount pitch · deg",
            Self::MountYaw => "Mount yaw · deg",
            Self::GyroCorrection => "Gyro bias correction · deg/s",
            Self::AccelCorrection => "Accelerometer bias correction · m/s²",
            Self::GnssImuDelay => "GNSS/IMU delay · s",
            Self::AntennaHeight => "Antenna height · m",
            Self::RearAxleDistance => "Rear-axle distance · m",
            Self::RawGyro => "Measured angular rate · deg/s",
            Self::RawAccel => "Measured specific force · m/s²",
            Self::Initialization => "Navigation initialization markers",
            Self::GnssQuality => "GNSS carrier-to-noise · dB-Hz",
            Self::NhcResidual => "NHC velocity residual · m/s",
            Self::NhcNis => "NHC normalized innovation",
            Self::RoadRoughness => "Road roughness",
        }
    }

    pub fn traces(self, data: &PlotData) -> Vec<&Trace> {
        let mut traces = match self {
            Self::Speed => trace_refs(&data.speed),
            Self::Roll | Self::Pitch | Self::Heading => {
                let axis = match self {
                    Self::Roll => "roll",
                    Self::Pitch => "pitch",
                    _ => "yaw",
                };
                concat_trace_refs_matching(
                    [
                        data.navigation_cmp_att.as_slice(),
                        data.orientation.as_slice(),
                    ],
                    &[axis],
                )
            }
            Self::PositionNorth | Self::PositionEast | Self::PositionDown => {
                let names: &[&str] = match self {
                    Self::PositionNorth => &["posN", "pN ", "North"],
                    Self::PositionEast => &["posE", "pE ", "East"],
                    _ => &["posD", "pD ", "Down"],
                };
                concat_trace_refs_matching([data.navigation_cmp_pos.as_slice()], names)
            }
            Self::VelocityNorth | Self::VelocityEast | Self::VelocityDown => {
                let names: &[&str] = match self {
                    Self::VelocityNorth => &["velN", "vN "],
                    Self::VelocityEast => &["velE", "vE "],
                    _ => &["velD", "vD "],
                };
                concat_trace_refs_matching([data.navigation_cmp_vel.as_slice()], names)
            }
            Self::MountRoll | Self::MountPitch | Self::MountYaw => {
                let axis = match self {
                    Self::MountRoll => "roll",
                    Self::MountPitch => "pitch",
                    _ => "yaw",
                };
                concat_trace_refs_matching([data.navigation_misalignment.as_slice()], &[axis])
            }
            Self::GyroCorrection => trace_refs(&data.navigation_bias_gyro),
            Self::AccelCorrection => trace_refs(&data.navigation_bias_accel),
            Self::GnssImuDelay | Self::AntennaHeight | Self::RearAxleDistance => {
                let name = match self {
                    Self::GnssImuDelay => "GNSS/IMU delay",
                    Self::AntennaHeight => "antenna height",
                    _ => "rear-axle distance",
                };
                concat_trace_refs_matching([data.navigation_parameters.as_slice()], &[name])
            }
            Self::RawGyro => trace_refs(&data.imu_raw_gyro),
            Self::RawAccel => trace_refs(&data.imu_raw_accel),
            Self::Initialization => concat_trace_refs_matching(
                [data.navigation_cmp_att.as_slice()],
                &["mount ready", "navigation initialized"],
            ),
            Self::GnssQuality => trace_refs(&data.sat_cn0),
            Self::NhcResidual => trace_refs(&data.navigation_nhc_innovation),
            Self::NhcNis => trace_refs(&data.navigation_nhc_nis),
            Self::RoadRoughness => trace_refs(&data.navigation_road_roughness),
        };
        traces.retain(|trace| !trace.points.is_empty());
        without_synthetic_reference_aliases(&traces)
    }
}

/// Synthetic replay exports these same angles under both compatibility names
/// and explicit truth names. Prefer truth only when their sampled data matches.
fn without_synthetic_reference_aliases<'a>(traces: &[&'a Trace]) -> Vec<&'a Trace> {
    traces
        .iter()
        .copied()
        .filter(|trace| {
            let Some(suffix) = trace.name.strip_prefix("Reference ") else {
                return true;
            };
            if !matches!(
                suffix,
                "roll [deg]"
                    | "pitch [deg]"
                    | "yaw [deg]"
                    | "mount roll [deg]"
                    | "mount pitch [deg]"
                    | "mount yaw [deg]"
            ) {
                return true;
            }
            !traces.iter().any(|candidate| {
                candidate.name.strip_prefix("Synthetic truth ") == Some(suffix)
                    && candidate.points.len() == trace.points.len()
                    && candidate.points.iter().zip(&trace.points).all(|(a, b)| {
                        a[0] == b[0] && (a[1] == b[1] || (a[1] - b[1]).abs() <= 1.0e-9)
                    })
            })
        })
        .collect()
}

#[derive(Clone, Debug)]
pub(super) struct RunSnapshot {
    pub label: String,
    pub settings: String,
}

pub(super) struct WorkspaceState {
    pub layout: WorkspaceLayout,
    pub plots: Vec<AnalysisPlot>,
    pub columns: usize,
    pub plot_height: f32,
    pub map_fraction: f32,
    pub show_experiment: bool,
    pub show_baseline: bool,
    pub baseline_pinned: bool,
    pub plot_search: String,
    #[cfg(target_arch = "wasm32")]
    pub dataset_search: String,
    pub focused_plot: Option<AnalysisPlot>,
    pub recenter_requested: bool,
    pub pinned_t_s: Option<f64>,
    pub time_range: Option<[f64; 2]>,
    pub range_revision: u64,
    pub data_revision: u64,
    pub recording_range: Option<[f64; 2]>,
    pub applied: Option<RunSnapshot>,
    pub previous: Option<RunSnapshot>,
    pub pending: Option<RunSnapshot>,
    pub settings_changed: bool,
    pub(super) saved_preferences: Option<super::preferences::WorkspacePreferences>,
}

impl Default for WorkspaceState {
    fn default() -> Self {
        Self {
            layout: WorkspaceLayout::default(),
            plots: vec![AnalysisPlot::Heading, AnalysisPlot::MountPitch],
            columns: 2,
            plot_height: 210.0,
            map_fraction: 0.63,
            show_experiment: false,
            show_baseline: false,
            baseline_pinned: false,
            plot_search: String::new(),
            #[cfg(target_arch = "wasm32")]
            dataset_search: String::new(),
            focused_plot: None,
            recenter_requested: false,
            pinned_t_s: None,
            time_range: None,
            range_revision: 0,
            data_revision: 0,
            recording_range: None,
            applied: None,
            previous: None,
            pending: None,
            settings_changed: false,
            saved_preferences: None,
        }
    }
}

impl WorkspaceState {
    /// Restore panel arrangement without changing the recording or inspection time.
    pub fn reset_layout(&mut self) {
        let defaults = Self::default();
        self.layout = defaults.layout;
        self.plots = defaults.plots;
        self.columns = defaults.columns;
        self.plot_height = defaults.plot_height;
        self.map_fraction = defaults.map_fraction;
        self.focused_plot = None;
    }

    pub fn reset_default_plots(&mut self) {
        self.plots = vec![AnalysisPlot::Heading, AnalysisPlot::MountPitch];
        self.focused_plot = None;
        self.layout = WorkspaceLayout::default();
    }

    pub fn initialization_incomplete(&self, data: &PlotData) -> bool {
        self.applied.is_some() && !data.navigation_initialized
    }

    pub fn navigation_health_warning(&self, data: &PlotData) -> Option<&'static str> {
        self.applied.as_ref()?;
        super::state::navigation_health_warning(data)
    }

    pub fn set_plot_visible(&mut self, plot: AnalysisPlot, visible: bool) {
        if visible && !self.plots.contains(&plot) {
            self.plots.push(plot);
        }
        if visible && self.layout == WorkspaceLayout::MapOnly {
            self.layout = WorkspaceLayout::default();
        }
        if !visible {
            self.plots.retain(|item| *item != plot);
            if self.focused_plot == Some(plot) {
                self.focused_plot = None;
            }
        }
    }

    pub fn move_plot(&mut self, plot: AnalysisPlot, offset: isize) {
        if let Some(index) = self.plots.iter().position(|item| *item == plot) {
            let next = index
                .saturating_add_signed(offset)
                .min(self.plots.len() - 1);
            self.plots.swap(index, next);
        }
    }

    pub fn select_range(&mut self, range: Option<[f64; 2]>) {
        let range = range.and_then(|[a, b]| {
            let [min, max] = self.recording_range?;
            let a = a.clamp(min, max);
            let b = b.clamp(min, max);
            (a.is_finite() && b.is_finite() && (b - a).abs() > 1.0e-6)
                .then_some([a.min(b), a.max(b)])
        });
        if self.time_range != range {
            self.time_range = range;
            self.range_revision = self.range_revision.wrapping_add(1);
        }
    }

    pub fn replace_recording(&mut self, data: &PlotData, same_recording: bool) {
        self.data_revision = self.data_revision.wrapping_add(1);
        self.recording_range = recording_range(data);
        if !same_recording {
            self.recenter_requested = true;
            self.pinned_t_s = None;
            self.time_range = None;
            self.range_revision = self.range_revision.wrapping_add(1);
            self.previous = None;
            self.show_baseline = false;
            self.baseline_pinned = false;
        }
    }
}

pub(super) fn recording_range(data: &PlotData) -> Option<[f64; 2]> {
    trace_time_range(
        [
            data.imu_raw_gyro.as_slice(),
            data.imu_raw_accel.as_slice(),
            data.speed.as_slice(),
            data.navigation_cmp_vel.as_slice(),
            data.navigation_cmp_att.as_slice(),
        ]
        .into_iter()
        .flatten(),
    )
    .map(|(start, end)| [start, end])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reset_layout_restores_panels_and_sizes_without_changing_inspection_state() {
        let mut state = WorkspaceState {
            layout: WorkspaceLayout::MapOnly,
            plots: vec![AnalysisPlot::Speed, AnalysisPlot::RoadRoughness],
            columns: 3,
            plot_height: 400.0,
            map_fraction: 0.75,
            focused_plot: Some(AnalysisPlot::Speed),
            pinned_t_s: Some(37.0),
            time_range: Some([20.0, 60.0]),
            recording_range: Some([0.0, 200.0]),
            show_baseline: true,
            applied: Some(RunSnapshot {
                label: "Current recording".into(),
                settings: "applied settings".into(),
            }),
            ..Default::default()
        };

        state.reset_layout();

        let defaults = WorkspaceState::default();
        assert_eq!(state.layout, defaults.layout);
        assert_eq!(state.plots, defaults.plots);
        assert_eq!(state.columns, defaults.columns);
        assert_eq!(state.plot_height, defaults.plot_height);
        assert_eq!(state.map_fraction, defaults.map_fraction);
        assert_eq!(state.focused_plot, None);
        assert_eq!(state.pinned_t_s, Some(37.0));
        assert_eq!(state.time_range, Some([20.0, 60.0]));
        assert_eq!(state.recording_range, Some([0.0, 200.0]));
        assert!(state.show_baseline);
        let applied = state.applied.unwrap();
        assert_eq!(applied.label, "Current recording");
        assert_eq!(applied.settings, "applied settings");
    }

    #[test]
    fn desktop_default_and_plot_recovery_keep_the_tall_map_layout() {
        let mut state = WorkspaceState::default();
        assert_eq!(WorkspaceLayout::default(), WorkspaceLayout::SideBySide);
        assert_eq!(state.layout, WorkspaceLayout::SideBySide);
        assert!((0.60..=0.65).contains(&state.map_fraction));

        state.layout = WorkspaceLayout::MapOnly;
        state.set_plot_visible(AnalysisPlot::Speed, true);
        assert_eq!(state.layout, WorkspaceLayout::SideBySide);
        assert!(state.plots.contains(&AnalysisPlot::Speed));

        state.layout = WorkspaceLayout::MapAndPlots;
        state.set_plot_visible(AnalysisPlot::Roll, true);
        assert_eq!(state.layout, WorkspaceLayout::MapAndPlots);

        state.layout = WorkspaceLayout::MapOnly;
        state.focused_plot = Some(AnalysisPlot::Speed);
        state.reset_default_plots();
        assert_eq!(state.layout, WorkspaceLayout::SideBySide);
        assert_eq!(
            state.plots,
            [AnalysisPlot::Heading, AnalysisPlot::MountPitch]
        );
        assert_eq!(state.focused_plot, None);
    }

    #[test]
    fn initialization_outcome_uses_completed_run_metadata_not_visible_traces() {
        let mut workspace = WorkspaceState::default();
        let mut data = PlotData {
            imu_raw_gyro: vec![Trace {
                name: "Measured angular rate X [deg/s]".into(),
                points: vec![[0.0, 0.0]],
            }],
            ..Default::default()
        };
        assert!(!workspace.initialization_incomplete(&data));
        workspace.applied = Some(RunSnapshot {
            label: "Recording".into(),
            settings: "{}".into(),
        });
        assert!(workspace.initialization_incomplete(&data));
        assert_eq!(
            super::super::state::replay_completion_status(&data),
            "Replay complete: navigation did not initialize"
        );
        // A pending rerun leaves the displayed result's outcome unchanged.
        workspace.pending = workspace.applied.clone();
        assert!(workspace.initialization_incomplete(&data));
        // Output trimming may remove every navigation point after initialization.
        data.navigation_initialized = true;
        assert!(data.navigation_cmp_att.is_empty());
        assert!(!workspace.initialization_incomplete(&data));
        assert_eq!(
            super::super::state::replay_completion_status(&data),
            "Replay complete: navigation initialized"
        );
        assert_eq!(data.imu_raw_gyro[0].points, [[0.0, 0.0]]);
    }

    #[test]
    fn degraded_receiver_health_remains_visible_until_a_new_result_is_applied() {
        let mut workspace = WorkspaceState::default();
        let mut data = PlotData {
            navigation_initialized: true,
            navigation_degraded: true,
            navigation_health_reason_mask: sensor_fusion::FUSION_HEALTH_REASON_GNSS_REJECTING,
            ..Default::default()
        };
        assert!(workspace.navigation_health_warning(&data).is_none());
        workspace.applied = Some(RunSnapshot {
            label: "Recording".into(),
            settings: "{}".into(),
        });
        assert!(!workspace.initialization_incomplete(&data));
        let warning = workspace.navigation_health_warning(&data).unwrap();
        assert!(warning.contains("GNSS position or velocity updates were being rejected"));
        assert_eq!(
            super::super::state::replay_completion_status(&data),
            "Replay complete: navigation degraded (GNSS updates rejected)"
        );
        workspace.pending = workspace.applied.clone();
        assert_eq!(workspace.navigation_health_warning(&data), Some(warning));
        assert!(data.navigation_cmp_pos.is_empty());

        data.navigation_degraded = false;
        data.navigation_health_reason_mask = 0;
        assert!(workspace.navigation_health_warning(&data).is_none());
        assert_eq!(
            super::super::state::replay_completion_status(&data),
            "Replay complete: navigation initialized"
        );
    }

    #[test]
    fn layouts_preserve_panel_order_and_selection() {
        let mut state = WorkspaceState::default();
        state.set_plot_visible(AnalysisPlot::Speed, true);
        state.set_plot_visible(AnalysisPlot::Speed, true);
        state.move_plot(AnalysisPlot::Speed, -1);
        state.layout = WorkspaceLayout::SideBySide;
        assert_eq!(
            state.plots,
            [
                AnalysisPlot::Heading,
                AnalysisPlot::Speed,
                AnalysisPlot::MountPitch
            ]
        );
        state.focused_plot = Some(AnalysisPlot::Speed);
        state.set_plot_visible(AnalysisPlot::Speed, false);
        assert_eq!(state.focused_plot, None);
        assert_eq!(state.plots.len(), 2);
    }

    #[test]
    fn selection_is_finite_ordered_and_inside_recording() {
        let mut state = WorkspaceState {
            recording_range: Some([10.0, 100.0]),
            ..Default::default()
        };
        state.select_range(Some([120.0, 50.0]));
        assert_eq!(state.time_range, Some([50.0, 100.0]));
        let revision = state.range_revision;
        state.select_range(Some([50.0, 100.0]));
        assert_eq!(state.range_revision, revision);
        state.select_range(Some([f64::NAN, 20.0]));
        assert_eq!(state.time_range, None);
    }

    #[test]
    fn catalog_omits_empty_traces_and_matching_synthetic_aliases_only() {
        let trace = |name: &str, points: &[[f64; 2]]| Trace {
            name: name.to_owned(),
            points: points.to_vec(),
        };
        let data = PlotData {
            navigation_cmp_att: vec![
                trace("Navigation yaw [deg]", &[]),
                trace("Reference yaw [deg]", &[[0.0, 1.0], [1.0, 2.0]]),
                trace("Reference pitch [deg]", &[[0.0, 5.0]]),
            ],
            orientation: vec![
                trace("Synthetic truth yaw [deg]", &[[0.0, 1.0], [1.0, 2.0]]),
                trace("Synthetic truth pitch [deg]", &[[0.0, 6.0]]),
            ],
            navigation_bias_gyro: vec![trace("Navigation gyro correction X [deg/s]", &[])],
            ..Default::default()
        };
        let heading = AnalysisPlot::Heading.traces(&data);
        assert_eq!(heading.len(), 1);
        assert_eq!(heading[0].name, "Synthetic truth yaw [deg]");
        assert_eq!(AnalysisPlot::Pitch.traces(&data).len(), 2);
        assert!(AnalysisPlot::GyroCorrection.traces(&data).is_empty());
        // Catalog filtering leaves the data and compatibility keys untouched.
        assert_eq!(data.navigation_cmp_att.len(), 3);
    }

    #[test]
    fn catalog_exposes_each_estimated_scalar_state() {
        let states = [
            (AnalysisPlot::GnssImuDelay, "Navigation GNSS/IMU delay [s]"),
            (AnalysisPlot::AntennaHeight, "Navigation antenna height [m]"),
            (
                AnalysisPlot::RearAxleDistance,
                "Navigation rear-axle distance [m]",
            ),
        ];
        let data = PlotData {
            navigation_parameters: states
                .iter()
                .map(|(_, name)| Trace {
                    name: (*name).to_owned(),
                    points: vec![[0.0, 1.0]],
                })
                .collect(),
            ..Default::default()
        };
        for (plot, name) in states {
            assert!(AnalysisPlot::ALL.contains(&plot));
            assert_eq!(plot.traces(&data).len(), 1);
            assert_eq!(plot.traces(&data)[0].name, name);
            assert!(super::super::uncertainty::sigma_channel(name).is_some());
        }
    }
}
