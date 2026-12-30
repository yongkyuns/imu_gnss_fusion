//! Visualizer page composition for overview, motion, mount, calibration, sensors, and diagnostics.

use eframe::egui;
use egui_plot::{Legend, Line, Plot, PlotPoint, PlotPoints, Points};
use walkers::{Map, Tiles};

use crate::visualizer::model::{HeadingSample, MapCursorSample, Page, PlotData, Trace};

use super::maps::{
    BasemapTheme, MapColorSource, TrackOverlay, closest_timed_candidate,
    decimate_trajectory_points, draw_map_attribution, map_color_series, nearest_timed_path_sample,
    synthetic_cursor_markers, synthetic_trajectory_traces,
};
use super::orthogonal::OrthogonalViewKind;
use super::plots::{
    PlotEventMarker, PlotEventMarkerEdge, PlotInteraction, PlotResponse, clip_polyline,
    draw_analysis_sections_page, plot_section, plot_spec, subdued_plot_grid_marks,
    subtle_plot_grid_spacing,
};
use super::state::{DataOrigin, display_filter_trace_name, is_reference_trace_name};
use super::trace_query::{
    attitude_error_traces, concat_trace_refs, concat_trace_refs_matching, trace_refs,
    vehicle_body_velocity_traces,
};
use super::workspace_state::AnalysisPlot;
use super::{App, LOG_Y_FLOOR, SYNTHETIC_TRAJECTORY_MAX_POINTS};

impl App {
    pub(super) fn draw_current_page(&mut self, ctx: &egui::Context) {
        let baseline = self
            .ghost_data
            .as_ref()
            .filter(|_| self.workspace.show_baseline);
        // Apply each page's existing selector to both results. A missing
        // current estimate must not remove its saved baseline from the page.
        let run_plot = |title, select: fn(&PlotData) -> Vec<&Trace>, show_legend| {
            plot_spec(title, select(&self.data), show_legend)
                .with_ghost_traces(baseline.map(select).unwrap_or_default())
        };

        match self.page {
            Page::Overview => {
                egui::CentralPanel::default().show(ctx, |ui| {
                    self.draw_workspace(ui);
                });
            }
            Page::Motion => {
                let car_velocity = vehicle_body_velocity_traces(&self.data);
                let baseline_car_velocity = baseline
                    .map(vehicle_body_velocity_traces)
                    .unwrap_or_default();
                let roll_attitude_error = attitude_error_traces(&self.data, "roll");
                let pitch_attitude_error = attitude_error_traces(&self.data, "pitch");
                let yaw_attitude_error = attitude_error_traces(&self.data, "yaw");
                let ghost_roll_attitude_error = baseline
                    .map(|data| attitude_error_traces(data, "roll"))
                    .unwrap_or_default();
                let ghost_pitch_attitude_error = baseline
                    .map(|data| attitude_error_traces(data, "pitch"))
                    .unwrap_or_default();
                let ghost_yaw_attitude_error = baseline
                    .map(|data| attitude_error_traces(data, "yaw"))
                    .unwrap_or_default();
                let mut plot_response = PlotResponse::default();
                egui::CentralPanel::default().show(ctx, |ui| {
                    let event_markers = self.timeseries_event_markers();
                    plot_response = draw_analysis_sections_page(
                        ui,
                        "Motion",
                        "Car-frame motion, velocity, attitude errors, and attitude comparisons.",
                        vec![
                            plot_section(
                                "Car Motion",
                                true,
                                vec![
                                    run_plot(
                                        "Angular Velocity",
                                        |data| trace_refs(&data.vehicle_motion_gyro),
                                        true,
                                    ),
                                    run_plot(
                                        "Gravity-compensated Acceleration",
                                        |data| trace_refs(&data.vehicle_motion_accel),
                                        true,
                                    ),
                                ],
                            ),
                            plot_section(
                                "Car-frame Velocity (FRD)",
                                false,
                                vec![
                                    plot_spec(
                                        "Car Forward Velocity [m/s]",
                                        concat_trace_refs_matching(
                                            [car_velocity.as_slice()],
                                            &["longitudinal"],
                                        ),
                                        true,
                                    )
                                    .with_ghost_traces(
                                        concat_trace_refs_matching(
                                            [baseline_car_velocity.as_slice()],
                                            &["longitudinal"],
                                        ),
                                    ),
                                    plot_spec(
                                        "Car Right Velocity [m/s]",
                                        concat_trace_refs_matching(
                                            [car_velocity.as_slice()],
                                            &["lateral"],
                                        ),
                                        true,
                                    )
                                    .with_ghost_traces(
                                        concat_trace_refs_matching(
                                            [baseline_car_velocity.as_slice()],
                                            &["lateral"],
                                        ),
                                    ),
                                    plot_spec(
                                        "Car Down Velocity [m/s]",
                                        concat_trace_refs_matching(
                                            [car_velocity.as_slice()],
                                            &["vertical"],
                                        ),
                                        true,
                                    )
                                    .with_ghost_traces(
                                        concat_trace_refs_matching(
                                            [baseline_car_velocity.as_slice()],
                                            &["vertical"],
                                        ),
                                    ),
                                ],
                            ),
                            plot_section(
                                "NED Velocity",
                                true,
                                vec![
                                    run_plot(
                                        "North Velocity",
                                        |data| {
                                            concat_trace_refs_matching(
                                                [data.navigation_cmp_vel.as_slice()],
                                                &["velN", "vN "],
                                            )
                                        },
                                        true,
                                    ),
                                    run_plot(
                                        "East Velocity",
                                        |data| {
                                            concat_trace_refs_matching(
                                                [data.navigation_cmp_vel.as_slice()],
                                                &["velE", "vE "],
                                            )
                                        },
                                        true,
                                    ),
                                    run_plot(
                                        "Down Velocity",
                                        |data| {
                                            concat_trace_refs_matching(
                                                [data.navigation_cmp_vel.as_slice()],
                                                &["velD", "vD "],
                                            )
                                        },
                                        true,
                                    ),
                                ],
                            ),
                            plot_section(
                                "Attitude Error",
                                true,
                                vec![
                                    plot_spec("Roll Error", trace_refs(&roll_attitude_error), true)
                                        .with_ghost_traces(trace_refs(&ghost_roll_attitude_error)),
                                    plot_spec(
                                        "Pitch Error",
                                        trace_refs(&pitch_attitude_error),
                                        true,
                                    )
                                    .with_ghost_traces(trace_refs(&ghost_pitch_attitude_error)),
                                    plot_spec("Yaw Error", trace_refs(&yaw_attitude_error), true)
                                        .with_ghost_traces(trace_refs(&ghost_yaw_attitude_error)),
                                ],
                            ),
                            plot_section(
                                "Car Attitude",
                                false,
                                vec![
                                    run_plot(
                                        "Car Attitude · Roll, Pitch, Yaw",
                                        |data| {
                                            concat_trace_refs_matching(
                                                [
                                                    data.navigation_cmp_att.as_slice(),
                                                    data.orientation.as_slice(),
                                                ],
                                                &["roll [deg]", "pitch [deg]", "yaw [deg]"],
                                            )
                                        },
                                        true,
                                    )
                                    .with_interaction(
                                        PlotInteraction::OrthogonalPopup {
                                            title: "Car attitude · q_nc",
                                            kind: OrthogonalViewKind::Vehicle,
                                        },
                                    ),
                                    run_plot(
                                        "Roll",
                                        |data| {
                                            concat_trace_refs_matching(
                                                [
                                                    data.navigation_cmp_att.as_slice(),
                                                    data.orientation.as_slice(),
                                                ],
                                                &["roll"],
                                            )
                                        },
                                        true,
                                    ),
                                    run_plot(
                                        "Pitch",
                                        |data| {
                                            concat_trace_refs_matching(
                                                [
                                                    data.navigation_cmp_att.as_slice(),
                                                    data.orientation.as_slice(),
                                                ],
                                                &["pitch"],
                                            )
                                        },
                                        true,
                                    ),
                                    run_plot(
                                        "Yaw",
                                        |data| {
                                            concat_trace_refs_matching(
                                                [
                                                    data.navigation_cmp_att.as_slice(),
                                                    data.orientation.as_slice(),
                                                ],
                                                &["yaw"],
                                            )
                                        },
                                        true,
                                    ),
                                ],
                            ),
                            plot_section(
                                "NED Position",
                                false,
                                vec![
                                    run_plot(
                                        "North Position",
                                        |data| {
                                            concat_trace_refs_matching(
                                                [data.navigation_cmp_pos.as_slice()],
                                                &["posN"],
                                            )
                                        },
                                        true,
                                    ),
                                    run_plot(
                                        "East Position",
                                        |data| {
                                            concat_trace_refs_matching(
                                                [data.navigation_cmp_pos.as_slice()],
                                                &["posE"],
                                            )
                                        },
                                        true,
                                    ),
                                    run_plot(
                                        "Down Position",
                                        |data| {
                                            concat_trace_refs_matching(
                                                [data.navigation_cmp_pos.as_slice()],
                                                &["posD"],
                                            )
                                        },
                                        true,
                                    ),
                                ],
                            ),
                        ],
                        self.plot_render_options(),
                        self.trace_visibility(),
                        self.active_cursor(),
                        baseline,
                        &event_markers,
                    );
                });
                self.remember_plot_response(ctx, plot_response);
            }
            Page::Mount => {
                let mut plot_response = PlotResponse::default();
                egui::CentralPanel::default().show(ctx, |ui| {
                    let event_markers = self.timeseries_event_markers();
                    plot_response = draw_analysis_sections_page(
                        ui,
                        "Mount",
                        "Mounting rotation and its marginal uncertainty in the navigation filter.",
                        vec![
                            plot_section(
                                "Sensor-to-car Orientation",
                                false,
                                vec![
                                    run_plot(
                                        "Mount Orientation · Roll, Pitch, Yaw",
                                        |data| {
                                            concat_trace_refs_matching(
                                                [data.navigation_misalignment.as_slice()],
                                                &["roll [deg]", "pitch [deg]", "yaw [deg]"],
                                            )
                                        },
                                        true,
                                    )
                                    .with_interaction(
                                        PlotInteraction::OrthogonalPopup {
                                            title: "Sensor-to-car mounting · q_cs",
                                            kind: OrthogonalViewKind::Mount,
                                        },
                                    ),
                                ],
                            ),
                            plot_section(
                                "Mount Estimates",
                                true,
                                vec![
                                    run_plot(
                                        "Mount Roll",
                                        |data| {
                                            concat_trace_refs_matching(
                                                [data.navigation_misalignment.as_slice()],
                                                &["mount roll", "Reference mount roll"],
                                            )
                                        },
                                        true,
                                    ),
                                    run_plot(
                                        "Mount Pitch",
                                        |data| {
                                            concat_trace_refs_matching(
                                                [data.navigation_misalignment.as_slice()],
                                                &["mount pitch", "Reference mount pitch"],
                                            )
                                        },
                                        true,
                                    ),
                                    run_plot(
                                        "Mount Yaw",
                                        |data| {
                                            concat_trace_refs_matching(
                                                [data.navigation_misalignment.as_slice()],
                                                &["mount yaw", "Reference mount yaw"],
                                            )
                                        },
                                        true,
                                    ),
                                    run_plot(
                                        "Mount Quaternion Error [deg]",
                                        |data| {
                                            concat_trace_refs_matching(
                                                [data.navigation_misalignment.as_slice()],
                                                &["quaternion error"],
                                            )
                                        },
                                        true,
                                    )
                                    .with_log_y(LOG_Y_FLOOR, Some("deg")),
                                ],
                            ),
                            plot_section(
                                "Mounting Uncertainty",
                                true,
                                vec![
                                    run_plot(
                                        "Mounting Standard Deviation [deg]",
                                        |data| trace_refs(&data.navigation_mount_sigma),
                                        true,
                                    )
                                    .with_log_y(LOG_Y_FLOOR, Some("deg")),
                                ],
                            ),
                        ],
                        self.plot_render_options(),
                        self.trace_visibility(),
                        self.active_cursor(),
                        self.workspace
                            .show_baseline
                            .then_some(self.ghost_data.as_ref())
                            .flatten(),
                        &event_markers,
                    );
                });
                self.remember_plot_response(ctx, plot_response);
            }
            Page::Calibration => {
                let mut plot_response = PlotResponse::default();
                egui::CentralPanel::default().show(ctx, |ui| {
                    let event_markers = self.timeseries_event_markers();
                    plot_response = draw_analysis_sections_page(
                        ui,
                        "Calibration",
                        "Additive IMU corrections, timing, antenna and rear-axle geometry, and navigation uncertainty.",
                        vec![
                            plot_section(
                                "Calibration States",
                                true,
                                vec![
                                    run_plot(
                                        "Gyro Correction",
                                        |data| {
                                            concat_trace_refs([data
                                                .navigation_bias_gyro
                                                .as_slice()])
                                        },
                                        true,
                                    ),
                                    run_plot(
                                        "Accelerometer Correction",
                                        |data| {
                                            concat_trace_refs([data
                                                .navigation_bias_accel
                                                .as_slice()])
                                        },
                                        true,
                                    ),
                                    run_plot(
                                        AnalysisPlot::GnssImuDelay.title(),
                                        |data| AnalysisPlot::GnssImuDelay.traces(data),
                                        true,
                                    ),
                                    run_plot(
                                        AnalysisPlot::AntennaHeight.title(),
                                        |data| AnalysisPlot::AntennaHeight.traces(data),
                                        true,
                                    ),
                                    run_plot(
                                        AnalysisPlot::RearAxleDistance.title(),
                                        |data| AnalysisPlot::RearAxleDistance.traces(data),
                                        true,
                                    ),
                                ],
                            ),
                            plot_section(
                                "Covariance Diagonals",
                                false,
                                vec![
                                    run_plot(
                                        "Bias Sigma",
                                        |data| {
                                            concat_trace_refs([data.navigation_cov_bias.as_slice()])
                                        },
                                        true,
                                    )
                                    .with_log_y(LOG_Y_FLOOR, None),
                                    run_plot(
                                        "Non-bias Sigma",
                                        |data| {
                                            concat_trace_refs([data
                                                .navigation_cov_nonbias
                                                .as_slice()])
                                        },
                                        true,
                                    )
                                    .with_log_y(LOG_Y_FLOOR, None),
                                ],
                            ),
                        ],
                        self.plot_render_options(),
                        self.trace_visibility(),
                        self.active_cursor(),
                        self.workspace
                            .show_baseline
                            .then_some(self.ghost_data.as_ref())
                            .flatten(),
                        &event_markers,
                    );
                });
                self.remember_plot_response(ctx, plot_response);
            }
            Page::Sensors => {
                let mut plot_response = PlotResponse::default();
                egui::CentralPanel::default().show(ctx, |ui| {
                    let event_markers = self.timeseries_event_markers();
                    plot_response = draw_analysis_sections_page(
                        ui,
                        "Sensors",
                        "Raw and calibrated sensor signals.",
                        vec![plot_section(
                            "Source Sensors",
                            true,
                            vec![
                                run_plot(
                                    "GNSS Signal Strength",
                                    |data| trace_refs(&data.sat_cn0),
                                    false,
                                ),
                                run_plot(
                                    "Raw IMU Gyro",
                                    |data| trace_refs(&data.imu_raw_gyro),
                                    true,
                                ),
                                run_plot(
                                    "Raw IMU Accel",
                                    |data| trace_refs(&data.imu_raw_accel),
                                    true,
                                ),
                                run_plot(
                                    "Calibrated IMU Gyro",
                                    |data| {
                                        data.imu_cal_gyro
                                            .iter()
                                            .filter(|trace| {
                                                !trace.name.starts_with("IMU measurement ")
                                            })
                                            .collect()
                                    },
                                    true,
                                ),
                                run_plot(
                                    "Calibrated IMU Accel",
                                    |data| {
                                        data.imu_cal_accel
                                            .iter()
                                            .filter(|trace| {
                                                !trace.name.starts_with("IMU measurement ")
                                            })
                                            .collect()
                                    },
                                    true,
                                ),
                            ],
                        )],
                        self.plot_render_options(),
                        self.trace_visibility(),
                        self.active_cursor(),
                        self.workspace
                            .show_baseline
                            .then_some(self.ghost_data.as_ref())
                            .flatten(),
                        &event_markers,
                    );
                });
                self.remember_plot_response(ctx, plot_response);
            }
            Page::Diagnostics => {
                let mut plot_response = PlotResponse::default();
                egui::CentralPanel::default().show(ctx, |ui| {
                    let event_markers = self.timeseries_event_markers();
                    let mut sections = vec![
                        plot_section(
                            "Physical Observation Blocks",
                            true,
                            vec![run_plot(
                                "Constraint Normalized Innovation Squared",
                                |data| trace_refs(&data.navigation_nhc_nis),
                                true,
                            )],
                        ),
                        plot_section(
                            "Filter Update Diagnostics",
                            true,
                            vec![run_plot(
                                "Navigation Mount Correction",
                                |data| trace_refs(&data.navigation_mount_dx),
                                true,
                            )],
                        ),
                    ];
                    let has_points = |select: fn(&PlotData) -> &[Trace]| {
                        select(&self.data)
                            .iter()
                            .chain(baseline.map(select).unwrap_or_default())
                            .any(|trace| !trace.points.is_empty())
                    };
                    let mut calibration_plots = Vec::new();
                    if has_points(|data| &data.consistency_nees) {
                        calibration_plots.push(run_plot(
                            "Ensemble NEES / State Dimension (target 1)",
                            |data| trace_refs(&data.consistency_nees),
                            true,
                        ));
                    }
                    if has_points(|data| &data.consistency_coverage) {
                        calibration_plots.push(run_plot(
                            "Marginal 95% Coverage (target 0.95)",
                            |data| trace_refs(&data.consistency_coverage),
                            true,
                        ));
                    }
                    if has_points(|data| &data.consistency_error_scale) {
                        calibration_plots.push(run_plot(
                            "RMSE / Predicted RMS Sigma (target 1)",
                            |data| trace_refs(&data.consistency_error_scale),
                            true,
                        ));
                    }
                    if !calibration_plots.is_empty() {
                        sections.insert(
                            0,
                            plot_section(
                                "Covariance Calibration at Fixed Checkpoints",
                                true,
                                calibration_plots,
                            ),
                        );
                    }
                    plot_response = draw_analysis_sections_page(
                        ui,
                        "Diagnostics",
                        "Physical observation tests, navigation corrections, and available covariance calibration results.",
                        sections,
                        self.plot_render_options(),
                        self.trace_visibility(),
                        self.active_cursor(),
                        self.workspace
                            .show_baseline
                            .then_some(self.ghost_data.as_ref())
                            .flatten(),
                        &event_markers,
                    );
                });
                self.remember_plot_response(ctx, plot_response);
            }
            Page::Events => {
                self.draw_trip_summary_panel(ctx);
                let mut plot_response = PlotResponse::default();
                egui::CentralPanel::default().show(ctx, |ui| {
                    let event_markers = self.timeseries_event_markers();
                    plot_response = draw_analysis_sections_page(
                        ui,
                        "Events",
                        "Detector signals for road-event investigation. Event markers are overlaid on each plot.",
                        vec![
                            plot_section(
                                "Speed Bumps",
                                true,
                                vec![
                                    run_plot("Navigation Bump Pitch", |data| concat_trace_refs_matching([data.navigation_bump_pitch_speed.as_slice()], &["pitch"]), true),
                                    run_plot("Navigation Bump Speed", |data| concat_trace_refs_matching([data.navigation_bump_pitch_speed.as_slice()], &["speed"]), true),
                                    run_plot("Speed Bump Detector", |data| trace_refs(&data.navigation_bump_diag), true),
                                ],
                            ),
                            plot_section(
                                "Hills And Reverse",
                                true,
                                vec![run_plot("Pitch, Speed, Forward Velocity", |data| concat_trace_refs_matching([data.navigation_road_event_motion.as_slice()], &["Event vehicle pitch", "Event forward velocity", "Event speed"]), true)],
                            ),
                            plot_section(
                                "Harsh Acceleration And Braking",
                                true,
                                vec![run_plot(
                                    "Longitudinal Event Signals",
                                    |data| concat_trace_refs_matching([data.navigation_road_event_motion.as_slice()], &["Event forward velocity", "Event longitudinal accel raw", "Event longitudinal accel EMA"]),
                                    true,
                                )],
                            ),
                            plot_section(
                                "Harsh Cornering",
                                true,
                                vec![run_plot(
                                    "Lateral Load, Yaw Rate, Speed",
                                    |data| concat_trace_refs_matching([data.navigation_road_event_motion.as_slice()], &["Event lateral accel", "Event yaw rate", "Event speed"]),
                                    true,
                                )],
                            ),
                            plot_section(
                                "Road Surface",
                                true,
                                vec![run_plot("Roughness And Shocks", |data| trace_refs(&data.navigation_road_roughness), true)],
                            ),
                        ],
                        self.plot_render_options(),
                        self.trace_visibility(),
                        self.active_cursor(),
                        self.workspace.show_baseline.then_some(self.ghost_data.as_ref()).flatten(),
                        &event_markers,
                    );
                });
                self.remember_plot_response(ctx, plot_response);
            }
        }
    }

    fn draw_trip_summary_panel(&self, ctx: &egui::Context) {
        let summary = &self.data.trip_summary;
        if summary.sample_count == 0 {
            return;
        }
        egui::TopBottomPanel::top("events_trip_summary_panel")
            .resizable(false)
            .show(ctx, |ui| {
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    ui.strong("Trip");
                    trip_stat_label(
                        ui,
                        "Distance",
                        format!("{:.2} km", summary.distance_m / 1000.0),
                    );
                    trip_stat_label(ui, "Duration", format_duration(summary.duration_s));
                    trip_stat_label(ui, "Moving", format_duration(summary.moving_duration_s));
                    trip_stat_label(
                        ui,
                        "Mean speed",
                        format!("{:.1} km/h", 3.6 * summary.mean_speed_mps),
                    );
                    trip_stat_label(
                        ui,
                        "Peak speed",
                        format!("{:.1} km/h", 3.6 * summary.peak_speed_mps),
                    );
                    trip_stat_label(
                        ui,
                        "Reverse",
                        format!(
                            "{:.0} m / {}",
                            summary.reverse_distance_m,
                            format_duration(summary.reverse_duration_s)
                        ),
                    );
                    trip_stat_label(
                        ui,
                        "Elevation",
                        if summary.elevation_valid {
                            format!(
                                "GNSS z +{:.0} / -{:.0} m",
                                summary.elevation_gain_m, summary.elevation_loss_m
                            )
                        } else {
                            "GNSS z n/a".to_string()
                        },
                    );
                    trip_stat_label(
                        ui,
                        "Events",
                        format!(
                            "{} bump, {} hill, {} reverse, {} harsh",
                            summary.events.speed_bumps,
                            summary.events.uphill + summary.events.downhill,
                            summary.events.reverse,
                            summary.events.harsh_acceleration
                                + summary.events.harsh_braking
                                + summary.events.harsh_cornering
                        ),
                    );
                    trip_stat_label(
                        ui,
                        "Rates",
                        format!(
                            "{:.1} bump/km, {:.1} harsh/km",
                            summary.speed_bumps_per_km, summary.harsh_events_per_km
                        ),
                    );
                    trip_stat_label(
                        ui,
                        "Roughness",
                        format!(
                            "{:.2} m/s^2 {}",
                            summary.road_roughness_rms_mps2,
                            roughness_level_label(summary.road_roughness_level)
                        ),
                    );
                });
                ui.add_space(6.0);
            });
    }

    pub(super) fn timeseries_event_markers(&self) -> Vec<PlotEventMarker> {
        if !self.show_events {
            return Vec::new();
        }

        let point_markers = self
            .data
            .road_events
            .iter()
            .filter(|event| {
                event.t_s.is_finite() && self.event_visibility.allows_kind(event.kind.as_str())
            })
            .map(|event| PlotEventMarker {
                kind: event.kind.clone(),
                t_s: event.t_s,
                edge: PlotEventMarkerEdge::Point,
            });
        let segment_markers = self
            .data
            .road_segments
            .iter()
            .filter(|segment| self.event_visibility.allows_kind(segment.kind.as_str()))
            .flat_map(|segment| {
                [
                    PlotEventMarker {
                        kind: segment.kind.clone(),
                        t_s: segment.start_t_s,
                        edge: PlotEventMarkerEdge::SegmentStart,
                    },
                    PlotEventMarker {
                        kind: segment.kind.clone(),
                        t_s: segment.end_t_s,
                        edge: PlotEventMarkerEdge::SegmentEnd,
                    },
                ]
            })
            .filter(|marker| marker.t_s.is_finite());

        point_markers.chain(segment_markers).collect()
    }

    pub(super) fn draw_map_body(
        &mut self,
        ui: &mut egui::Ui,
        size: egui::Vec2,
        cursor_t_s: Option<f64>,
    ) {
        if self.data_origin == DataOrigin::Synthetic {
            self.draw_synthetic_trajectory_body(ui, size, cursor_t_s);
            return;
        }

        let mut map_traces: Vec<&Trace> = self.data.navigation_map.iter().collect();
        if !self.show_gnss_map {
            map_traces.retain(|t| !super::state::is_input_gnss_trace_name(&t.name));
        }
        if !self.show_reference {
            map_traces.retain(|t| !is_reference_trace_name(t.name.as_str()));
        }
        if !self.show_navigation {
            map_traces.retain(|t| !t.name.contains("Navigation"));
        }
        let baseline = self
            .ghost_data
            .as_ref()
            .filter(|_| self.workspace.show_baseline && self.show_navigation);
        let baseline_traces: Vec<&Trace> = baseline
            .map(|data| {
                data.navigation_map
                    .iter()
                    .filter(|trace| trace.name.starts_with("Navigation"))
                    .collect()
            })
            .unwrap_or_default();
        if !ui.ctx().will_discard()
            && std::mem::take(&mut self.workspace.recenter_requested)
            && let Some((center, zoom)) = super::maps::fitted_route_view(
                &map_traces
                    .iter()
                    .chain(&baseline_traces)
                    .copied()
                    .collect::<Vec<_>>(),
                size,
            )
        {
            self.map_center = center;
            let _ = self.map_memory.set_zoom(zoom);
            self.map_memory.follow_my_position();
        }
        let headings: Vec<&HeadingSample> = if self.show_navigation {
            self.data.navigation_map_heading.iter().collect()
        } else {
            Vec::new()
        };
        let cursor_samples: Vec<&MapCursorSample> = self
            .data
            .map_cursor
            .iter()
            .filter(|sample| {
                map_traces
                    .iter()
                    .any(|trace| trace.name == sample.trace_name)
            })
            .collect();
        let road_events: Vec<_> = if self.show_events {
            self.data
                .road_events
                .iter()
                .filter(|event| self.event_visibility.allows_kind(event.kind.as_str()))
                .collect()
        } else {
            Vec::new()
        };
        let road_segments: Vec<_> = if self.show_events {
            self.data
                .road_segments
                .iter()
                .filter(|segment| self.event_visibility.allows_kind(segment.kind.as_str()))
                .collect()
        } else {
            Vec::new()
        };
        let map_color = self
            .show_navigation
            .then(|| map_color_series(&self.data, self.map_color_source))
            .flatten();
        let attribution = self.map_tiles.attribution();
        let basemap = BasemapTheme::new(self.ui_theme, &attribution);
        let hovered_time = std::cell::Cell::new(None);
        let track = TrackOverlay {
            palette: basemap.palette(),
            baseline_traces,
            traces: map_traces,
            headings,
            cursor_samples,
            baseline_cursor_samples: baseline.map(|data| data.map_cursor.as_slice()),
            hovered_time: self.workspace.pinned_t_s.is_none().then_some(&hovered_time),
            road_events,
            road_segments,
            map_color,
            show_heading: self.show_heading,
            cursor_t_s,
            selected_range: self.workspace.time_range,
        };
        let _map_response = ui.add_sized(
            size,
            Map::new(
                Some(&mut self.map_tiles),
                &mut self.map_memory,
                self.map_center,
            )
            .with_plugin(basemap)
            .with_plugin(track)
            .double_click_to_zoom(true),
        );
        self.draw_map_color_source_control(ui, _map_response.rect);
        draw_map_attribution(ui, _map_response.rect, &attribution);
        self.remember_plot_response(
            ui.ctx(),
            PlotResponse {
                hovered_t_s: hovered_time.get(),
                ..Default::default()
            },
        );
    }

    fn draw_map_color_source_control(&mut self, ui: &mut egui::Ui, map_rect: egui::Rect) {
        let control_size = egui::vec2(132.0, 28.0);
        if map_rect.width() < control_size.x + 16.0 || map_rect.height() < control_size.y + 16.0 {
            return;
        }
        let top_offset = 8.0;
        let control_rect = egui::Rect::from_min_size(
            map_rect.right_top() + egui::vec2(-control_size.x - 8.0, top_offset),
            control_size,
        );
        ui.scope_builder(egui::UiBuilder::new().max_rect(control_rect), |ui| {
            ui.set_min_width(control_size.x);
            ui.add_enabled_ui(self.show_navigation, |ui| {
                egui::ComboBox::from_id_salt("map_color_source_overlay")
                    .width(control_size.x)
                    .selected_text(if self.show_navigation {
                        self.map_color_source.label()
                    } else {
                        "Navigation hidden"
                    })
                    .show_ui(ui, |ui| {
                        for source in MapColorSource::ALL {
                            ui.selectable_value(&mut self.map_color_source, source, source.label());
                        }
                    });
            });
        });
    }

    fn draw_synthetic_trajectory_body(
        &mut self,
        ui: &mut egui::Ui,
        size: egui::Vec2,
        cursor_t_s: Option<f64>,
    ) {
        let traces = synthetic_trajectory_traces(
            &self.data,
            ui.visuals(),
            self.show_reference,
            self.show_gnss_map,
            self.show_navigation,
        );
        let baseline_traces = self
            .ghost_data
            .as_ref()
            .filter(|_| self.workspace.show_baseline && self.show_navigation)
            .map(|data| synthetic_trajectory_traces(data, ui.visuals(), false, false, true))
            .unwrap_or_default();
        if traces.is_empty() && baseline_traces.is_empty() {
            ui.allocate_ui(size, |ui| {
                ui.centered_and_justified(|ui| {
                    ui.label(egui::RichText::new("No local trajectory").weak());
                });
            });
            return;
        }

        let cursor_markers = cursor_t_s.map(|t_s| {
            synthetic_cursor_markers(
                &self.data,
                ui.visuals(),
                self.show_reference,
                self.show_navigation,
                t_s,
            )
        });
        let mut plot = Plot::new("synthetic_local_trajectory")
            .width(size.x)
            .height(size.y)
            .data_aspect(1.0)
            .grid_spacing(subtle_plot_grid_spacing())
            .x_grid_spacer(subdued_plot_grid_marks)
            .y_grid_spacer(subdued_plot_grid_marks)
            .legend(Legend::default())
            .include_x(0.0)
            .include_y(0.0)
            .x_axis_label("East [m]")
            .y_axis_label("North [m]")
            .x_axis_formatter(|mark, _range| format!("{:.0}", mark.value))
            .y_axis_formatter(|mark, _range| format!("{:.0}", mark.value))
            .allow_drag(true)
            .allow_zoom(true)
            .allow_scroll(true)
            .allow_boxed_zoom(true)
            .allow_axis_zoom_drag(true);
        if !ui.ctx().will_discard() && std::mem::take(&mut self.workspace.recenter_requested) {
            plot = plot.reset();
        }
        let response = plot.show(ui, |plot_ui| {
            let pointer = plot_ui
                .response()
                .hover_pos()
                .filter(|_| self.workspace.pinned_t_s.is_none() && !plot_ui.response().dragged());
            let hover = pointer.and_then(|pointer| {
                let candidates = traces.iter().chain(&baseline_traces).filter_map(|trace| {
                    nearest_timed_path_sample(
                        trace.points.iter().zip(&trace.times).map(|(point, time)| {
                            (time.is_finite() && point.iter().all(|v| v.is_finite())).then(|| {
                                (
                                    plot_ui.screen_from_plot(PlotPoint::new(point[0], point[1])),
                                    *time,
                                )
                            })
                        }),
                        pointer,
                        cursor_t_s,
                    )
                });
                closest_timed_candidate(candidates, pointer, cursor_t_s).map(|(_, time)| time)
            });
            let bounds = plot_ui.plot_bounds();
            let auto = plot_ui.auto_bounds();
            let resetting = plot_ui.response().double_clicked();
            // Full geometry is needed when fitting/resetting an axis. Manual
            // views clip before dashed strokes are expanded into screen shapes.
            let clip_ranges = [
                (!auto.x && !resetting).then_some([bounds.min()[0], bounds.max()[0]]),
                (!auto.y && !resetting).then_some([bounds.min()[1], bounds.max()[1]]),
            ];
            for (trace, baseline) in baseline_traces
                .into_iter()
                .map(|trace| (trace, true))
                .chain(traces.into_iter().map(|trace| (trace, false)))
            {
                for mut segment in
                    trajectory_line_segments(&trace.points, SYNTHETIC_TRAJECTORY_MAX_POINTS)
                        .into_iter()
                        .flat_map(|segment| {
                            if baseline {
                                clip_polyline(&segment, clip_ranges)
                            } else {
                                vec![segment]
                            }
                        })
                {
                    // Distinct f64 positions can still collapse onto the same f32
                    // screen coordinate. Avoid zero-length edges in the tessellator.
                    segment.dedup_by(|a, b| {
                        plot_ui.screen_from_plot(PlotPoint::new(a[0], a[1]))
                            == plot_ui.screen_from_plot(PlotPoint::new(b[0], b[1]))
                    });
                    let name = if baseline {
                        format!("{} baseline", display_filter_trace_name(&trace.name))
                    } else {
                        display_filter_trace_name(&trace.name)
                    };
                    let color = if baseline {
                        super::colors::baseline_color(trace.color)
                    } else {
                        trace.color
                    };
                    if segment.len() == 1 {
                        plot_ui.points(Points::new(name, segment).radius(2.0_f32).color(color));
                    } else {
                        let points: PlotPoints<'_> = segment.into();
                        let mut line = Line::new(name, points).color(color);
                        if baseline {
                            line = line.style(egui_plot::LineStyle::Dashed { length: 8.0 });
                        }
                        plot_ui.line(line);
                    }
                }
            }
            if let Some(markers) = cursor_markers {
                for marker in markers
                    .into_iter()
                    .filter(|marker| marker.point.iter().all(|coordinate| coordinate.is_finite()))
                {
                    plot_ui.points(
                        Points::new(
                            format!("{} cursor", display_filter_trace_name(&marker.name)),
                            vec![marker.point],
                        )
                        .radius(5.0_f32)
                        .color(marker.color),
                    );
                }
            }
            hover
        });
        self.remember_plot_response(
            ui.ctx(),
            PlotResponse {
                hovered_t_s: response.inner,
                ..Default::default()
            },
        );
    }
}

/// Keep route order and explicit gaps while removing stationary duplicate points.
/// Splitting before reduction prevents the sampling stride from hiding a gap.
fn trajectory_line_segments(points: &[[f64; 2]], max_points: usize) -> Vec<Vec<[f64; 2]>> {
    let segments: Vec<_> = points
        .split(|point| !point[0].is_finite() || !point[1].is_finite())
        .filter(|segment| !segment.is_empty())
        .map(|segment| {
            let mut points = segment.to_vec();
            points.dedup();
            points
        })
        .collect();
    let point_count = segments.iter().map(Vec::len).sum::<usize>().max(1);
    segments
        .into_iter()
        .map(|segment| {
            let budget = max_points
                .saturating_mul(segment.len())
                .div_ceil(point_count)
                .max(2);
            let mut reduced = decimate_trajectory_points(&segment, budget);
            reduced.dedup();
            reduced
        })
        .collect()
}

fn trip_stat_label(ui: &mut egui::Ui, label: &str, value: String) {
    ui.separator();
    ui.label(egui::RichText::new(label).weak());
    ui.label(value);
}

fn roughness_level_label(level: u8) -> &'static str {
    match level {
        0 => "very smooth",
        1 => "smooth",
        2 => "light texture",
        3 => "moderate",
        4 => "rough",
        5 => "very rough",
        _ => "severe",
    }
}

fn format_duration(seconds: f64) -> String {
    if seconds >= 3600.0 {
        format!("{:.1} h", seconds / 3600.0)
    } else if seconds >= 60.0 {
        format!("{:.1} min", seconds / 60.0)
    } else {
        format!("{:.1} s", seconds)
    }
}

#[cfg(test)]
mod tests {
    use super::trajectory_line_segments;

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn retained_navigation_baseline_renders_without_current_estimates_or_reference_layers() {
        use super::*;
        use crate::visualizer::ui::colors::{baseline_color, trace_color};
        use crate::visualizer::ui::plots::time_series_plot_id;
        use crate::visualizer::ui::runtime::create_app;
        use crate::visualizer::ui::workspace_state::{AnalysisPlot, WorkspaceLayout};

        fn trace(name: &str, values: [f64; 2]) -> Trace {
            Trace {
                name: name.into(),
                points: vec![[0.0, values[0]], [1.0, values[1]]],
            }
        }
        fn visit(shape: &egui::Shape, visitor: &mut impl FnMut(&egui::Shape)) {
            if let egui::Shape::Vec(shapes) = shape {
                for shape in shapes {
                    visit(shape, visitor);
                }
            } else {
                visitor(shape);
            }
        }
        fn render(app: &mut App, context: &egui::Context) -> egui::FullOutput {
            let mut output = egui::FullOutput::default();
            for frame in 0..3 {
                output = context.run(
                    egui::RawInput {
                        screen_rect: Some(egui::Rect::from_min_size(
                            egui::Pos2::ZERO,
                            egui::vec2(1400.0, 900.0),
                        )),
                        time: Some(frame as f64 / 30.0),
                        ..Default::default()
                    },
                    |ctx| app.draw_current_page(ctx),
                );
            }
            output
        }
        fn assert_baseline_curve(
            output: &egui::FullOutput,
            context: &egui::Context,
            title: &str,
            name: &str,
        ) {
            let memory = egui_plot::PlotMemory::load(context, time_series_plot_id(title))
                .expect("a baseline-only panel is still a plot");
            let frame = *memory.transform().frame();
            let color = baseline_color(trace_color(name, &context.style().visuals));
            let mut painted = false;
            for clipped in &output.shapes {
                visit(&clipped.shape, &mut |shape| {
                    if let egui::Shape::LineSegment { points, stroke } = shape {
                        let midpoint = points[0].lerp(points[1], 0.5);
                        painted |= stroke.color == color
                            && frame.contains(points[0])
                            && frame.contains(points[1])
                            && (midpoint.y - frame.center().y).abs() < frame.height() * 0.25;
                    }
                });
            }
            assert!(
                painted,
                "the saved curve is painted inside {title}, beyond its legend"
            );
        }

        for show_reference in [true, false] {
            let current = PlotData {
                navigation_cmp_pos: vec![
                    trace("Synthetic truth posN [m]", [0.0, 1.0]),
                    trace("Synthetic truth posE [m]", [0.0, 1.0]),
                ],
                navigation_cmp_vel: vec![trace("Synthetic truth vN [m/s]", [0.0, 1.0])],
                ..Default::default()
            };
            let baseline = PlotData {
                navigation_cmp_pos: vec![
                    trace("Navigation posN [m]", [10.0, 20.0]),
                    trace("Navigation posE [m]", [30.0, 40.0]),
                ],
                navigation_cmp_vel: vec![trace("Navigation velN [m/s]", [10.0, 20.0])],
                ..Default::default()
            };
            let context = egui::Context::default();
            let creation = eframe::CreationContext::_new_kittest(context.clone());
            let mut app = create_app(&creation, current, false, None);
            app.data_origin = DataOrigin::Synthetic;
            app.ghost_data = Some(baseline);
            app.workspace.show_baseline = true;
            app.workspace.layout = WorkspaceLayout::SideBySide;
            app.workspace.plots = vec![AnalysisPlot::PositionNorth];
            app.show_reference = show_reference;
            app.show_gnss_map = false;
            let output = render(&mut app, &context);
            assert_baseline_curve(
                &output,
                &context,
                AnalysisPlot::PositionNorth.title(),
                "Navigation posN [m]",
            );
            let mut trajectory = false;
            for clipped in &output.shapes {
                visit(&clipped.shape, &mut |shape| {
                    if let egui::Shape::Text(text) = shape {
                        trajectory |= text.galley.text() == "Navigation baseline";
                    }
                });
            }
            assert!(
                trajectory,
                "the synthetic map keeps its baseline when current navigation is absent"
            );

            app.page = Page::Motion;
            let output = render(&mut app, &context);
            assert_baseline_curve(&output, &context, "North Velocity", "Navigation velN [m/s]");
        }
    }

    #[test]
    fn trajectory_segments_preserve_gaps_and_route_order_without_stationary_edges() {
        let points = [
            [3.0, 2.0],
            [3.0, 2.0],
            [1.0, 4.0],
            [2.0, 3.0],
            [f64::NAN, f64::NAN],
            [7.0, 8.0],
            [7.0, 8.0],
            [f64::INFINITY, 0.0],
            [8.0, 9.0],
            [9.0, 10.0],
        ];
        let segments = trajectory_line_segments(&points, 100);
        assert_eq!(
            segments,
            vec![
                vec![[3.0, 2.0], [1.0, 4.0], [2.0, 3.0]],
                vec![[7.0, 8.0]],
                vec![[8.0, 9.0], [9.0, 10.0]],
            ]
        );

        // Even a tight render budget must never connect either side of a gap.
        let reduced = trajectory_line_segments(&points, 2);
        assert_eq!(reduced.len(), 3);
        for (full, reduced) in segments.iter().zip(&reduced) {
            assert_eq!(reduced.first(), full.first());
            assert_eq!(reduced.last(), full.last());
            assert!(reduced.iter().flatten().all(|value| value.is_finite()));
            assert!(reduced.windows(2).all(|edge| edge[0] != edge[1]));
        }
    }
}
