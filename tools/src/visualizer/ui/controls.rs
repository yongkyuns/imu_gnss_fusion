//! Compact application header and progressively disclosed experiment controls.

use super::App;
use super::state::TuningPanel;
#[cfg(target_arch = "wasm32")]
use super::web::{
    WebDatasetEntry, WebInputMode, WebRealDataSource, WebSyntheticNoise, WebSyntheticScenario,
    draw_web_run_button,
};
use crate::visualizer::model::Page;
use crate::visualizer::theme::UiTheme;
use eframe::egui;

impl App {
    pub(super) fn draw_top_controls(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("application_header")
            .frame(egui::Frame::new().fill(self.ui_theme.palette().surface).inner_margin(egui::Margin::symmetric(14, 9)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("IMU/GNSS Evaluation").size(19.0).strong());
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        self.draw_run_action(ui, ctx);
                        ui.menu_button("Configure", |ui| {
                            for (panel, label) in [(TuningPanel::Navigation, "Navigation filter"), (TuningPanel::Initialization, "Initialization"), (TuningPanel::RoadEvents, "Road events")] {
                                if ui.button(label).clicked() { self.tuning_panel = Some(panel); ui.close(); }
                            }
                        });
                        ui.menu_button(self.ui_theme.display_label(), |ui| {
                            let mut theme = self.ui_theme;
                            ui.selectable_value(&mut theme, UiTheme::Light, "Light theme");
                            ui.selectable_value(&mut theme, UiTheme::Dark, "Dark theme");
                            if theme != self.ui_theme { self.set_ui_theme(theme, ctx); }
                            ui.separator();
                            #[cfg(target_arch = "wasm32")]
                            if ui.button("Map provider…").clicked() { self.show_mapbox_token_window = true; ui.close(); }
                        });
                        ui.toggle_value(&mut self.workspace.show_experiment, "Recording").on_hover_text("Choose input data and inspect the applied run");
                    });
                });
                ui.horizontal_wrapped(|ui| {
                    #[cfg(not(target_arch = "wasm32"))]
                    let show_label = !self.draw_native_recording_picker(ui);
                    #[cfg(target_arch = "wasm32")]
                    let show_label = true;
                    if show_label {
                        let label = self.workspace.applied.as_ref().map(|run| run.label.as_str()).unwrap_or("Choose a recording or synthetic scenario");
                        ui.add(egui::Label::new(egui::RichText::new(label).color(self.ui_theme.palette().muted_text)).truncate()).on_hover_text(label);
                    }
                    if self.workspace.settings_changed { ui.colored_label(self.ui_theme.palette().warning, "Settings changed · results unchanged"); }
                    #[cfg(target_arch = "wasm32")]
                    if self.web_datasets.loading_replay || self.web_datasets.loading_dataset { ui.spinner(); ui.weak(&self.web_status); }
                    #[cfg(not(target_arch = "wasm32"))]
                    if let Some(status) = &self.replay_status {
                        if self.native_replay_job.is_some() { ui.spinner(); ui.weak(status); }
                        else if status.contains("failed") { ui.colored_label(self.ui_theme.palette().warning, status); }
                    }
                });
                if self.workspace.initialization_incomplete(&self.data) {
                    ui.horizontal_wrapped(|ui| {
                        ui.colored_label(self.ui_theme.palette().warning, "Navigation did not initialize");
                        if ui.button("Initialization").clicked() {
                            self.tuning_panel = Some(TuningPanel::Initialization);
                        }
                    });
                    ui.label("Automatic startup needs a stationary gravity window followed by informative IMU/GNSS motion. Raw and reference data remain available.");
                }
                if let Some(warning) = self.workspace.navigation_health_warning(&self.data) {
                    ui.horizontal_wrapped(|ui| {
                        ui.colored_label(self.ui_theme.palette().warning, "Navigation degraded");
                        if ui.button("Measurement diagnostics").clicked() {
                            self.page = Page::Diagnostics;
                        }
                    });
                    ui.label(warning);
                }
                ui.add_space(3.0);
                ui.horizontal_wrapped(|ui| {
                    ui.selectable_value(&mut self.page, Page::Overview, "Workspace");
                    ui.menu_button(if self.page == Page::Overview { "Analysis views" } else { "Analysis views · open" }, |ui| {
                        for (page, label) in [(Page::Motion,"Motion"),(Page::Mount,"Alignment & mounting"),(Page::Calibration,"Calibration states"),(Page::Sensors,"Input sensors"),(Page::Events,"Road events"),(Page::Diagnostics,"Measurement diagnostics")] {
                            if ui.selectable_label(self.page == page, label).clicked() { self.page = page; ui.close(); }
                        }
                    });
                    ui.separator();
                    self.draw_plot_picker(ui);
                    self.draw_layout_picker(ui);
                    ui.checkbox(&mut self.show_uncertainty, "±3σ").on_hover_text("Show modeled marginal ±3σ uncertainty around compatible estimated states. These bands describe the filter covariance, not guaranteed accuracy. States without a valid propagated covariance have no band.");
                    self.draw_layer_picker(ui);
                    self.draw_comparison_menu(ui);
                    ui.toggle_value(&mut self.show_update_inspector, "Inspect update");
                });
            });
    }

    pub(super) fn run_selected_input(&mut self, ctx: &egui::Context) {
        if !self.can_run_selected_input() {
            return;
        }
        #[cfg(target_arch = "wasm32")]
        match self.web_input_mode {
            WebInputMode::Synthetic => self.refresh_from_web_synthetic(ctx),
            WebInputMode::RealData => match self.web_real_data_source {
                WebRealDataSource::DroppedCsv => {
                    self.refresh_from_generic_csv(ctx);
                }
                WebRealDataSource::ManifestDataset => self.start_web_dataset_load(ctx),
            },
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(catalog) = &self.native_recordings {
                self.start_native_recording(catalog.selected(), ctx);
            } else {
                self.refresh_from_replay();
            }
        }
    }

    pub(super) fn can_run_selected_input(&self) -> bool {
        #[cfg(target_arch = "wasm32")]
        {
            if self.web_datasets.loading_dataset || self.web_datasets.loading_replay {
                return false;
            }
            match self.web_input_mode {
                WebInputMode::Synthetic => true,
                WebInputMode::RealData => match self.web_real_data_source {
                    WebRealDataSource::DroppedCsv => {
                        self.web_imu_csv.is_some() && self.web_gnss_csv.is_some()
                    }
                    WebRealDataSource::ManifestDataset => {
                        !self.web_datasets.loading_manifest
                            && !self.web_datasets.datasets.is_empty()
                    }
                },
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.native_replay_job.is_none()
                && (self.native_recordings.is_some()
                    || self
                        .replay
                        .as_ref()
                        .is_some_and(|replay| replay.synthetic.is_some()))
        }
    }

    fn draw_run_action(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let palette = self.ui_theme.palette();
        let enabled = self.can_run_selected_input();
        #[cfg(target_arch = "wasm32")]
        let (busy, progress) = {
            let busy = self.web_datasets.loading_dataset || self.web_datasets.loading_replay;
            (busy, self.web_run_progress)
        };
        let label = if self.workspace.settings_changed {
            "Run with changes"
        } else {
            "Run evaluation"
        };
        let clicked = ui
            .scope(|ui| {
                ui.visuals_mut().selection.bg_fill = palette.accent;
                ui.visuals_mut().override_text_color = Some(palette.on_accent);
                #[cfg(target_arch = "wasm32")]
                {
                    draw_web_run_button(
                        ui,
                        enabled,
                        busy,
                        progress,
                        if busy { "Running…" } else { label },
                    )
                }
                #[cfg(not(target_arch = "wasm32"))]
                {
                    ui.add_enabled(
                        enabled,
                        egui::Button::new(if self.native_replay_job.is_some() {
                            "Running…"
                        } else {
                            label
                        })
                        .fill(palette.accent),
                    )
                    .on_hover_text(if enabled {
                        "Evaluate the current configuration"
                    } else {
                        "Run unavailable"
                    })
                    .clicked()
                }
            })
            .inner;
        if clicked {
            self.run_selected_input(ctx);
        }
    }

    pub(super) fn draw_experiment_panel(&mut self, ctx: &egui::Context) {
        if !self.workspace.show_experiment {
            return;
        }
        egui::SidePanel::left("experiment_panel").default_width(280.0).width_range(240.0..=420.0).resizable(true).show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.heading("Recording");
                ui.add_space(8.0);
                #[cfg(target_arch = "wasm32")]
                ui.add_enabled_ui(
                    !self.web_datasets.loading_dataset && !self.web_datasets.loading_replay,
                    |ui| self.draw_input_picker(ui),
                );
                #[cfg(not(target_arch = "wasm32"))]
                if self.native_recordings.is_none() { ui.label("Inputs are supplied when launching the native visualizer."); }
                ui.separator();
                if let Some([start, end]) = self.workspace.recording_range {
                    ui.label(format!("Duration  {:.1} s", end - start));
                    ui.weak(format!("Time span  {start:.1}–{end:.1} s"));
                }
                ui.collapsing("Reference availability", |ui| {
                    for (label, traces) in [("Position", self.data.navigation_cmp_pos.as_slice()), ("Attitude", self.data.navigation_cmp_att.as_slice()), ("Mounting", self.data.navigation_misalignment.as_slice())] {
                        let available = traces.iter().any(|trace| super::state::is_reference_trace_name(&trace.name) && !trace.points.is_empty());
                        ui.label(format!("{label}: {}", if available { "provided" } else { "not provided" }));
                    }
                    ui.weak("A supplied reference solution is not necessarily independent ground truth. Coverage may differ by signal.");
                });
                ui.add_space(10.0);
                ui.heading("Runs");
                if let Some(run) = &self.workspace.applied {
                    ui.strong("Current result"); ui.label(&run.label);
                    ui.collapsing("Applied configuration", |ui| { ui.add(egui::Label::new(egui::RichText::new(&run.settings).monospace()).wrap()); });
                }
                if let Some(run) = &self.workspace.previous {
                    ui.separator(); ui.strong("Baseline"); ui.label(&run.label);
                    ui.weak(if self.workspace.baseline_pinned { "Kept fixed across reruns of this recording." } else { "The next successful rerun replaces this baseline with the outgoing result." });
                    ui.collapsing("Baseline configuration", |ui| { ui.add(egui::Label::new(egui::RichText::new(&run.settings).monospace()).wrap()); });
                }
                #[cfg(not(target_arch = "wasm32"))]
                if let Some(status) = &self.replay_status { ui.separator(); ui.label(status); }
            });
        });
    }

    #[cfg(target_arch = "wasm32")]
    fn draw_input_picker(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(
                &mut self.web_input_mode,
                WebInputMode::Synthetic,
                "Synthetic",
            );
            ui.selectable_value(
                &mut self.web_input_mode,
                WebInputMode::RealData,
                "Recorded data",
            );
        });
        ui.horizontal_wrapped(|ui| {
            ui.label(match self.web_input_mode {
                WebInputMode::Synthetic => "Scenario:",
                WebInputMode::RealData => "Input:",
            });
            match self.web_input_mode {
                WebInputMode::Synthetic => {
                    egui::ComboBox::from_id_salt("web_synthetic_scenario_select")
                        .selected_text(self.web_scenario.display_label())
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut self.web_scenario,
                                WebSyntheticScenario::CityBlocks,
                                WebSyntheticScenario::CityBlocks.display_label(),
                            );
                            ui.selectable_value(
                                &mut self.web_scenario,
                                WebSyntheticScenario::FigureEight,
                                WebSyntheticScenario::FigureEight.display_label(),
                            );
                            ui.selectable_value(
                                &mut self.web_scenario,
                                WebSyntheticScenario::FigureEightEarlyVelocityFault,
                                WebSyntheticScenario::FigureEightEarlyVelocityFault.display_label(),
                            );
                            ui.selectable_value(
                                &mut self.web_scenario,
                                WebSyntheticScenario::FigureEightRollExcitation,
                                WebSyntheticScenario::FigureEightRollExcitation.display_label(),
                            );
                            ui.selectable_value(
                                &mut self.web_scenario,
                                WebSyntheticScenario::StraightAccelBrake,
                                WebSyntheticScenario::StraightAccelBrake.display_label(),
                            );
                            ui.selectable_value(
                                &mut self.web_scenario,
                                WebSyntheticScenario::ObservabilityStraight,
                                WebSyntheticScenario::ObservabilityStraight.display_label(),
                            );
                            ui.selectable_value(
                                &mut self.web_scenario,
                                WebSyntheticScenario::ObservabilityAccelBrake,
                                WebSyntheticScenario::ObservabilityAccelBrake.display_label(),
                            );
                            ui.selectable_value(
                                &mut self.web_scenario,
                                WebSyntheticScenario::ObservabilityTurns,
                                WebSyntheticScenario::ObservabilityTurns.display_label(),
                            );
                            ui.selectable_value(
                                &mut self.web_scenario,
                                WebSyntheticScenario::ObservabilityTurnsAccel,
                                WebSyntheticScenario::ObservabilityTurnsAccel.display_label(),
                            );
                        });
                    let noise_label = ui.add(
                        egui::Label::new(egui::RichText::new("Noise:").underline())
                            .sense(egui::Sense::hover()),
                    );
                    if noise_label.hovered() {
                        egui::Tooltip::always_open(
                            ui.ctx().clone(),
                            ui.layer_id(),
                            noise_label.id,
                            noise_label.rect,
                        )
                        .width(560.0)
                        .show(draw_synthetic_noise_help);
                    }
                    egui::ComboBox::from_id_salt("web_synthetic_noise_select")
                        .selected_text(self.web_synthetic_noise.display_label())
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut self.web_synthetic_noise,
                                WebSyntheticNoise::Truth,
                                WebSyntheticNoise::Truth.display_label(),
                            )
                            .on_hover_text(WebSyntheticNoise::Truth.tooltip());
                            ui.selectable_value(
                                &mut self.web_synthetic_noise,
                                WebSyntheticNoise::Low,
                                WebSyntheticNoise::Low.display_label(),
                            )
                            .on_hover_text(WebSyntheticNoise::Low.tooltip());
                            ui.selectable_value(
                                &mut self.web_synthetic_noise,
                                WebSyntheticNoise::Mid,
                                WebSyntheticNoise::Mid.display_label(),
                            )
                            .on_hover_text(WebSyntheticNoise::Mid.tooltip());
                            ui.selectable_value(
                                &mut self.web_synthetic_noise,
                                WebSyntheticNoise::High,
                                WebSyntheticNoise::High.display_label(),
                            )
                            .on_hover_text(WebSyntheticNoise::High.tooltip());
                        });
                }
                WebInputMode::RealData => {
                    let selected_text = match self.web_real_data_source {
                        WebRealDataSource::DroppedCsv => "Dropped CSV files".to_string(),
                        WebRealDataSource::ManifestDataset => self
                            .web_datasets
                            .datasets
                            .get(self.web_datasets.selected)
                            .map(WebDatasetEntry::display_label)
                            .unwrap_or_else(|| "No manifest entries".to_string()),
                    };
                    egui::ComboBox::from_id_salt("web_real_data_select")
                        .selected_text(selected_text)
                        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                        .show_ui(ui, |ui| {
                            ui.add(
                                egui::TextEdit::singleline(&mut self.workspace.dataset_search)
                                    .hint_text("Search recordings"),
                            );
                            ui.separator();
                            ui.label(egui::RichText::new("Local files").strong());
                            if ui
                                .selectable_value(
                                    &mut self.web_real_data_source,
                                    WebRealDataSource::DroppedCsv,
                                    "Dropped CSV files",
                                )
                                .clicked()
                            {
                                ui.close();
                            }
                            let groups = ["UBX/reference datasets", "iOS recordings"];
                            for group in groups {
                                let mut showed_group = false;
                                for (idx, dataset) in self.web_datasets.datasets.iter().enumerate()
                                {
                                    if dataset.picker_group_label() != group
                                        || (!self.workspace.dataset_search.is_empty()
                                            && !dataset.display_label().to_lowercase().contains(
                                                &self.workspace.dataset_search.to_lowercase(),
                                            ))
                                    {
                                        continue;
                                    }
                                    if !showed_group {
                                        ui.separator();
                                        ui.label(egui::RichText::new(group).strong());
                                        showed_group = true;
                                    }
                                    let selected = self.web_real_data_source
                                        == WebRealDataSource::ManifestDataset
                                        && self.web_datasets.selected == idx;
                                    if ui
                                        .selectable_label(selected, dataset.display_label())
                                        .clicked()
                                    {
                                        self.web_real_data_source =
                                            WebRealDataSource::ManifestDataset;
                                        self.web_datasets.selected = idx;
                                        ui.close();
                                    }
                                }
                            }
                        });
                }
            }
        });
        match self.web_input_mode {
            WebInputMode::Synthetic => {}
            WebInputMode::RealData => {
                let imu_name = self
                    .web_imu_csv
                    .as_ref()
                    .map(|f| f.name.as_str())
                    .unwrap_or("no imu.csv");
                let gnss_name = self
                    .web_gnss_csv
                    .as_ref()
                    .map(|f| f.name.as_str())
                    .unwrap_or("no gnss.csv");
                let ref_att = self
                    .web_reference_attitude_csv
                    .as_ref()
                    .map(|f| f.name.as_str())
                    .unwrap_or("no reference attitude");
                ui.collapsing("Loaded files", |ui| {
                    ui.label(imu_name);
                    ui.label(gnss_name);
                    ui.label(ref_att);
                });
                if self.web_datasets.loading_manifest {
                    ui.label("loading manifest...");
                } else if self.web_datasets.datasets.is_empty() {
                    ui.label("no manifest entries");
                }
                if let WebRealDataSource::ManifestDataset = self.web_real_data_source
                    && let Some(dataset) =
                        self.web_datasets.datasets.get(self.web_datasets.selected)
                    && let Some(description) = dataset.description.as_deref()
                {
                    ui.label(description);
                }
            }
        }
        ui.label(&self.web_status);
        self.update_settings_changed();
    }
}

#[cfg(target_arch = "wasm32")]
fn draw_synthetic_noise_help(ui: &mut egui::Ui) {
    ui.label(egui::RichText::new("Synthetic noise presets").strong());
    ui.add_space(2.0);
    ui.label(
        "Noise is applied to generated IMU and GNSS measurements. Values are 1-sigma figures.",
    );
    ui.add_space(8.0);

    egui::Grid::new("synthetic_noise_help_grid")
        .num_columns(5)
        .spacing([16.0, 5.0])
        .striped(true)
        .show(ui, |ui| {
            ui.strong("Preset");
            ui.strong("Gyro");
            ui.strong("Accel");
            ui.strong("GNSS pos");
            ui.strong("GNSS vel");
            ui.end_row();

            noise_help_row(ui, "None", "exact", "exact", "exact", "exact");
            noise_help_row(
                ui,
                "Low noise",
                "0.05 deg/sqrt(hr)\n1 deg/hr drift",
                "0.015 m/s/sqrt(hr)\n0.0002 m/s^2 drift",
                "0.8 m horiz\n1.2 m vert",
                "0.03 m/s horiz\n0.05 m/s vert",
            );
            noise_help_row(
                ui,
                "Mid noise",
                "0.3 deg/sqrt(hr)\n10 deg/hr drift",
                "0.05 m/s/sqrt(hr)\n0.001 m/s^2 drift",
                "3 m horiz\n5 m vert",
                "0.10 m/s horiz\n0.15 m/s vert",
            );
            noise_help_row(
                ui,
                "High noise",
                "1.0 deg/sqrt(hr)\n30 deg/hr drift",
                "0.12 m/s/sqrt(hr)\n0.005 m/s^2 drift",
                "8 m horiz\n12 m vert",
                "0.30 m/s horiz\n0.50 m/s vert",
            );
        });

    ui.add_space(6.0);
    ui.label("Mid noise is intended to be close to a consumer IMU/GNSS noise level.");
}

#[cfg(target_arch = "wasm32")]
fn noise_help_row(
    ui: &mut egui::Ui,
    preset: &str,
    gyro: &str,
    accel: &str,
    gnss_pos: &str,
    gnss_vel: &str,
) {
    ui.label(egui::RichText::new(preset).strong());
    ui.label(gyro);
    ui.label(accel);
    ui.label(gnss_pos);
    ui.label(gnss_vel);
    ui.end_row();
}
