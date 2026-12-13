//! Floating tuning and update-inspector windows.

use eframe::egui;

use crate::visualizer::model::VisualizerMountMode;
use crate::visualizer::pipeline::{FusionTuningConfig, GnssOutageConfig};

use super::App;
use super::inspector::{render_update_inspector_contents, update_inspector_view_model};
#[cfg(target_arch = "wasm32")]
use super::runtime::is_public_mapbox_token;
use super::state::TuningPanel;
use super::tuning::{draw_initialization_tuning, draw_navigation_tuning, draw_road_event_tuning};
#[cfg(target_arch = "wasm32")]
use super::web::web_remember_mapbox_token;

impl App {
    pub(super) fn draw_tuning_window(&mut self, ctx: &egui::Context) {
        let Some(panel) = self.tuning_panel else {
            return;
        };
        let mut open = true;
        let mut apply_replay = false;
        let title = match panel {
            TuningPanel::Navigation => "Navigation filter configuration",
            TuningPanel::Initialization => "Initialization configuration",
            TuningPanel::RoadEvents => "Road event configuration",
        };
        egui::Window::new(title)
            .open(&mut open)
            .resizable(true)
            .default_width(620.0)
            .show(ctx, |ui| {
                match panel {
                    TuningPanel::Navigation => draw_navigation_tuning(
                        ui,
                        &mut self.tuning_misalignment,
                        &mut self.tuning_cfg,
                    ),
                    TuningPanel::Initialization => {
                        draw_initialization_tuning(ui, &mut self.tuning_cfg)
                    }
                    TuningPanel::RoadEvents => draw_road_event_tuning(ui, &mut self.tuning_cfg),
                }
                ui.separator();
                ui.horizontal_wrapped(|ui| {
                    if ui.button("Reset section defaults").clicked() {
                        let defaults = FusionTuningConfig::default();
                        match panel {
                            TuningPanel::Navigation => {
                                self.tuning_misalignment = VisualizerMountMode::Auto;
                                self.tuning_gnss_outages = GnssOutageConfig::default();
                                self.tuning_cfg = defaults;
                            }
                            TuningPanel::Initialization => {
                                self.tuning_cfg.initialization = defaults.initialization
                            }
                            TuningPanel::RoadEvents => {
                                self.tuning_cfg.harsh_behavior_preset =
                                    defaults.harsh_behavior_preset
                            }
                        }
                    }
                    if ui
                        .add_enabled(
                            self.can_run_selected_input(),
                            egui::Button::new("Run with changes"),
                        )
                        .clicked()
                    {
                        apply_replay = true;
                    }
                });
            });
        if !open {
            self.tuning_panel = None;
        }
        self.update_settings_changed();
        if apply_replay {
            self.run_selected_input(ctx);
        }
    }

    pub(super) fn draw_update_inspector_window(&mut self, ctx: &egui::Context) {
        if !self.show_update_inspector {
            return;
        }
        let mut open = true;
        egui::Window::new("Update Inspector")
            .open(&mut open)
            .resizable(true)
            .default_size(egui::vec2(820.0, 320.0))
            .min_size(egui::vec2(420.0, 160.0))
            .vscroll(true)
            .show(ctx, |ui| {
                let Some(t_s) = self.update_inspector_cursor_t_s else {
                    ui.label(
                        egui::RichText::new(
                            "Pin a time on the timeline or hover a plot to inspect recent updates.",
                        )
                        .weak(),
                    );
                    return;
                };
                let Some((samples, columns, max_abs)) =
                    update_inspector_view_model(&self.data, t_s)
                else {
                    ui.label(
                        egui::RichText::new(format!(
                            "No update inspector samples near t={t_s:.2}s."
                        ))
                        .weak(),
                    );
                    return;
                };
                render_update_inspector_contents(ui, &self.data, t_s, &samples, &columns, max_abs);
            });
        if !open {
            self.show_update_inspector = false;
        }
    }

    #[cfg(target_arch = "wasm32")]
    pub(super) fn draw_mapbox_token_window(&mut self, ctx: &egui::Context) {
        if !self.show_mapbox_token_window {
            return;
        }

        let mut open = true;
        let mut changed = false;
        let mut clear = false;
        egui::Window::new("Map provider")
            .open(&mut open)
            .resizable(false)
            .collapsible(false)
            .default_width(360.0)
            .show(ctx, |ui| {
                ui.label("Mapbox public access token");
                ui.label(
                    egui::RichText::new(
                        "A configured token uses Mapbox in the selected theme. Leave blank for OpenStreetMap.",
                    )
                    .weak(),
                );
                ui.add_space(6.0);
                let response = ui.add(
                    egui::TextEdit::singleline(&mut self.web_mapbox_token)
                        .desired_width(f32::INFINITY)
                        .password(true)
                        .hint_text("Public token beginning with pk."),
                );
                changed |= response.changed();
                if !self.web_mapbox_token.trim().is_empty()
                    && !is_public_mapbox_token(&self.web_mapbox_token)
                {
                    ui.colored_label(
                        self.ui_theme.palette().error,
                        "Use a public pk. token. The current provider is unchanged.",
                    );
                }
                ui.label(
                    egui::RichText::new(
                        "If tiles do not load, check the token's styles:tiles scope and allowed website origin.",
                    )
                    .weak(),
                );
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui.button("Clear").clicked() {
                        clear = true;
                    }
                    if ui.button("Close").clicked() {
                        self.show_mapbox_token_window = false;
                    }
                });
            });

        if clear {
            self.web_mapbox_token.clear();
            changed = true;
        }
        if (changed || self.web_mapbox_token != self.web_mapbox_token_applied)
            && (self.web_mapbox_token.trim().is_empty()
                || is_public_mapbox_token(&self.web_mapbox_token))
        {
            self.web_mapbox_token = self.web_mapbox_token.trim().to_owned();
            web_remember_mapbox_token(&self.web_mapbox_token);
            self.web_mapbox_token_applied = self.web_mapbox_token.clone();
            self.refresh_map_tiles(ctx);
        }
        if !open {
            self.show_mapbox_token_window = false;
        }
    }
}
