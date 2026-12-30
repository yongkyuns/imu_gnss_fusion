//! Map-centered workspace. Layouts arrange the same plot and map renderers.

use eframe::egui;
use egui::containers::menu::{MenuButton, MenuConfig};

use super::App;
use super::plots::{PlotRenderOptions, PlotResponse, draw_workspace_plot_spec, plot_spec};
use super::workspace_state::{AnalysisPlot, WorkspaceLayout};
use crate::visualizer::model::Page;

pub(super) fn settings_menu(
    ui: &mut egui::Ui,
    label: impl Into<egui::WidgetText>,
    contents: impl FnOnce(&mut egui::Ui),
) {
    // The menu default closes on every click, including clicks that focus an editor.
    let label: egui::WidgetText = label.into();
    MenuButton::new(label)
        .config(MenuConfig::new().close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside))
        .ui(ui, contents);
}

fn resize_handle(
    ui: &mut egui::Ui,
    id: egui::Id,
    rect: egui::Rect,
    vertical: bool,
    hint: &str,
) -> egui::Response {
    let response = ui
        .interact(rect, id, egui::Sense::drag())
        .on_hover_cursor(if vertical {
            egui::CursorIcon::ResizeHorizontal
        } else {
            egui::CursorIcon::ResizeVertical
        })
        .on_hover_text(hint);
    let active = response.hovered() || response.dragged();
    let color = if active {
        ui.visuals().selection.stroke.color
    } else {
        ui.visuals().widgets.noninteractive.bg_stroke.color
    };
    let half = if vertical {
        egui::vec2(0.0, 18.0_f32.min(rect.height() / 3.0))
    } else {
        egui::vec2(18.0_f32.min(rect.width() / 3.0), 0.0)
    };
    ui.painter().line_segment(
        [rect.center() - half, rect.center() + half],
        egui::Stroke::new(if active { 3.0_f32 } else { 2.0_f32 }, color),
    );
    response
}

fn interval_handles(
    ui: &mut egui::Ui,
    width: f32,
    recording: [f64; 2],
    range: &mut [f64; 2],
) -> bool {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(width.max(20.0), 18.0), egui::Sense::hover());
    let rail = rect.shrink2(egui::vec2(7.0, 0.0));
    let span = recording[1] - recording[0];
    let x_at = |time: f64| rail.left() + ((time - recording[0]) / span) as f32 * rail.width();
    let before = *range;
    let minimum = (span * 1.0e-9).max(2.0e-6).min(range[1] - range[0]);
    let midpoint = (x_at(range[0]) + x_at(range[1])) / 2.0;
    for index in 0..2 {
        let center = egui::pos2(x_at(range[index]), rail.center().y);
        let mut hit_rect = egui::Rect::from_center_size(center, egui::vec2(16.0, 18.0));
        // Keep both endpoints reachable even when their circles overlap.
        if index == 0 {
            hit_rect.max.x = hit_rect.max.x.min(midpoint);
        } else {
            hit_rect.min.x = hit_rect.min.x.max(midpoint);
        }
        let response = ui
            .interact(
                hit_rect,
                egui::Id::new(("timeline_interval", index)),
                egui::Sense::drag(),
            )
            .on_hover_cursor(egui::CursorIcon::ResizeHorizontal)
            .on_hover_text(format!(
                "{} of interval: {:.2} s · drag to adjust",
                if index == 0 { "Start" } else { "End" },
                range[index]
            ));
        if response.dragged()
            && let Some(pointer) = response.interact_pointer_pos()
        {
            let time = recording[0]
                + ((pointer.x - rail.left()) / rail.width()).clamp(0.0, 1.0) as f64 * span;
            range[index] = if index == 0 {
                time.clamp(recording[0], (range[1] - minimum).max(recording[0]))
            } else {
                time.clamp((range[0] + minimum).min(recording[1]), recording[1])
            };
        }
    }
    let y = rail.center().y;
    let color = ui.visuals().selection.stroke.color;
    ui.painter().line_segment(
        [egui::pos2(rail.left(), y), egui::pos2(rail.right(), y)],
        ui.visuals().widgets.noninteractive.bg_stroke,
    );
    ui.painter().line_segment(
        [egui::pos2(x_at(range[0]), y), egui::pos2(x_at(range[1]), y)],
        egui::Stroke::new(3.0_f32, color),
    );
    for time in *range {
        ui.painter()
            .circle_filled(egui::pos2(x_at(time), y), 5.0, color);
    }
    before != *range
}

impl App {
    pub(super) fn plot_render_options(&self) -> PlotRenderOptions<'_> {
        PlotRenderOptions {
            max_points_per_trace: self.max_points_per_trace,
            uncertainty_data: self.show_uncertainty.then_some(&self.data),
            time_range: self.workspace.time_range,
            time_range_revision: self.workspace.range_revision,
            data_revision: self.workspace.data_revision,
            pinned_cursor_t_s: self.workspace.pinned_t_s,
            plot_height: None,
        }
    }

    pub(super) fn active_cursor(&self) -> Option<f64> {
        self.workspace.pinned_t_s.or(self.shared_cursor_t_s)
    }

    pub(super) fn remember_plot_response(&mut self, ctx: &egui::Context, response: PlotResponse) {
        let previous = self.active_cursor();
        let previous_pin = self.workspace.pinned_t_s;
        let previous_range = self.workspace.range_revision;
        if let Some(range) = response.selected_range {
            self.workspace.select_range(Some(range));
        }
        if let Some(time) = response.hovered_t_s.filter(|time| time.is_finite()) {
            if ctx.input(|input| {
                !input.modifiers.shift
                    && input.pointer.primary_clicked()
                    && !input
                        .pointer
                        .button_double_clicked(egui::PointerButton::Primary)
            }) {
                self.workspace.pinned_t_s = Some(time);
            }
            let selected = self.workspace.pinned_t_s.unwrap_or(time);
            self.shared_cursor_t_s = Some(selected);
            self.update_inspector_cursor_t_s = Some(selected);
        }
        if previous != self.active_cursor()
            || previous_pin != self.workspace.pinned_t_s
            || previous_range != self.workspace.range_revision
        {
            // Timeline, map, and earlier plots must finish this frame in sync.
            ctx.request_discard("plot inspection changed");
            if !ctx.will_discard() {
                ctx.request_repaint();
            }
        }
    }

    pub(super) fn draw_plot_picker(&mut self, ui: &mut egui::Ui) {
        settings_menu(
            ui,
            format!("Plots · {}", self.workspace.plots.len()),
            |ui| {
                ui.set_min_width(260.0);
                ui.add(
                    egui::TextEdit::singleline(&mut self.workspace.plot_search)
                        .hint_text("Find a plot"),
                );
                let search = self.workspace.plot_search.to_lowercase();
                egui::ScrollArea::vertical().max_height(390.0).show(ui, |ui| {
                    let mut found = false;
                    for plot in AnalysisPlot::ALL {
                        let title = plot.title().to_lowercase();
                        if !search.split_whitespace().all(|word| title.contains(word)) {
                            continue;
                        }
                        let mut selected = self.workspace.plots.contains(&plot);
                        let available = !plot.traces(&self.data).is_empty()
                            || (self.workspace.show_baseline
                                && self.ghost_data.as_ref().is_some_and(|baseline| {
                                    !plot.traces(baseline).is_empty()
                                }));
                        if !available && !selected {
                            continue;
                        }
                        found = true;
                        let response = ui.checkbox(&mut selected, plot.title());
                        if !available {
                            response.clone().on_hover_text(
                                "No samples for this selected plot. Uncheck to remove it.",
                            );
                        }
                        if response.changed() {
                            self.workspace.set_plot_visible(plot, selected);
                            self.page = Page::Overview;
                        }
                    }
                    if !found {
                        ui.weak("No matching plots with samples");
                    }
                });
                ui.separator();
                ui.horizontal(|ui| {
                    if ui.button("Default plots").clicked() {
                        self.workspace.reset_default_plots();
                        self.page = Page::Overview;
                        ui.close();
                    }
                    if ui.button("Hide plots").clicked() {
                        self.workspace.plots.clear();
                        self.workspace.focused_plot = None;
                        ui.close();
                    }
                });
            },
        );
    }

    pub(super) fn draw_layout_picker(&mut self, ui: &mut egui::Ui) {
        settings_menu(ui, "Layout", |ui| {
            for layout in WorkspaceLayout::ALL {
                if ui
                    .selectable_value(&mut self.workspace.layout, layout, layout.label())
                    .clicked()
                {
                    self.page = Page::Overview;
                    ui.close();
                }
            }
            ui.separator();
            ui.add(egui::Slider::new(&mut self.workspace.columns, 1..=3).text("Plot columns"));
            ui.add(
                egui::Slider::new(&mut self.workspace.plot_height, 150.0..=420.0)
                    .text("Plot height")
                    .suffix(" px"),
            );
            ui.add(
                egui::Slider::new(&mut self.workspace.map_fraction, 0.35..=0.78)
                    .text("Map share")
                    .show_value(false),
            );
            ui.weak(
                "Drag the divider to resize the map; drag a plot's bottom edge to resize plots.",
            );
            ui.weak("Drag panel titles to reorder; Arrange offers keyboard-accessible moves.");
            ui.separator();
            if ui.button("Reset layout").clicked() {
                self.workspace.reset_layout();
                self.page = Page::Overview;
                ui.close();
            }
        });
    }

    pub(super) fn draw_layer_picker(&mut self, ui: &mut egui::Ui) {
        settings_menu(ui, "Layers", |ui| {
            ui.strong("Estimates and reference");
            ui.checkbox(&mut self.show_navigation, "Navigation filter");
            ui.checkbox(&mut self.show_reference, "Reference / synthetic truth");
            ui.separator();
            ui.strong("Map overlays");
            ui.checkbox(&mut self.show_gnss_map, "Input GNSS");
            ui.checkbox(&mut self.show_heading, "Heading arrows");
            ui.checkbox(&mut self.show_events, "Road events");
            ui.collapsing("Road event types", |ui| {
                for (visible, label) in [
                    (&mut self.event_visibility.show_speed_bump, "Speed bumps"),
                    (&mut self.event_visibility.show_road_shock, "Road shocks"),
                    (&mut self.event_visibility.show_rough_road, "Rough road"),
                    (&mut self.event_visibility.show_uphill, "Uphill"),
                    (&mut self.event_visibility.show_downhill, "Downhill"),
                    (&mut self.event_visibility.show_reverse, "Reverse"),
                    (
                        &mut self.event_visibility.show_harsh_accel,
                        "Harsh acceleration",
                    ),
                    (&mut self.event_visibility.show_harsh_brake, "Harsh braking"),
                    (
                        &mut self.event_visibility.show_harsh_cornering,
                        "Harsh cornering",
                    ),
                ] {
                    ui.checkbox(visible, label);
                }
                ui.horizontal(|ui| {
                    if ui.button("All").clicked() {
                        self.event_visibility.set_all(true);
                    }
                    if ui.button("None").clicked() {
                        self.event_visibility.set_all(false);
                    }
                });
            });
        });
    }

    pub(super) fn draw_workspace(&mut self, ui: &mut egui::Ui) {
        let available = ui.available_size();
        let height = available.y.max(1.0);
        if self.workspace.layout == WorkspaceLayout::MapOnly || self.workspace.plots.is_empty() {
            self.draw_workspace_map(ui, height);
            return;
        }
        let (_, area) = ui.allocate_space(egui::vec2(available.x, height));
        let beside = self.workspace.layout == WorkspaceLayout::SideBySide && available.x >= 850.0;
        let axis = if beside { 0 } else { 1 };
        let gap = 12.0_f32.min(area.size()[axis]);
        let extent = (area.size()[axis] - gap).max(1.0);
        let (min_map, min_plots) = if beside {
            (330.0, 360.0)
        } else {
            (180.0, self.workspace.plot_height + 58.0)
        };
        // On a very short window, share the space proportionally instead of
        // pushing either surface over the timeline.
        let minimum_scale = (extent / (min_map + min_plots)).min(1.0);
        let lower = min_map * minimum_scale;
        let upper = (extent - min_plots * minimum_scale).max(lower);
        let map_extent = (extent * self.workspace.map_fraction).clamp(lower, upper);
        let mut divider = area;
        divider.min[axis] += map_extent;
        divider.max[axis] = divider.min[axis] + gap;
        let resize = resize_handle(
            ui,
            egui::Id::new("workspace_divider"),
            divider,
            beside,
            "Drag to resize the map and plots. Layout offers an exact map share.",
        );
        if resize.dragged()
            && let Some(pointer) = resize.interact_pointer_pos()
        {
            let requested = (pointer[axis] - area.min[axis] - gap / 2.0).clamp(lower, upper);
            self.workspace.map_fraction = (requested / extent).clamp(0.35, 0.78);
        }
        let map_extent = (extent * self.workspace.map_fraction).clamp(lower, upper);
        let mut map_rect = area;
        map_rect.max[axis] = area.min[axis] + map_extent;
        let mut plots_rect = area;
        plots_rect.min[axis] = map_rect.max[axis] + gap;

        let mut map_ui = ui.new_child(
            egui::UiBuilder::new()
                .id_salt("workspace_map")
                .max_rect(map_rect)
                .layout(egui::Layout::top_down(egui::Align::Min)),
        );
        map_ui.set_clip_rect(ui.clip_rect().intersect(map_rect));
        self.draw_workspace_map(&mut map_ui, map_rect.height());
        let mut plots_ui = ui.new_child(
            egui::UiBuilder::new()
                .id_salt("workspace_plot_dock")
                .max_rect(plots_rect)
                .layout(egui::Layout::top_down(egui::Align::Min)),
        );
        plots_ui.set_clip_rect(ui.clip_rect().intersect(plots_rect));
        self.draw_plot_dock(&mut plots_ui, plots_rect.height());
    }

    fn draw_workspace_map(&mut self, ui: &mut egui::Ui, height: f32) {
        let palette = self.ui_theme.palette();
        let frame = egui::Frame::new()
            .fill(palette.surface)
            .stroke(egui::Stroke::new(1.0_f32, palette.outline))
            .corner_radius(7)
            .inner_margin(6);
        let content_bottom = ui.next_widget_position().y + height - frame.total_margin().bottom;
        frame.show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.strong(if self.data_origin == super::state::DataOrigin::Synthetic {
                    "Trajectory"
                } else {
                    "Map"
                });
                if let Some([a, b]) = self.workspace.time_range {
                    ui.weak(format!("Selected interval {a:.1}–{b:.1} s"));
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("Recenter").clicked() {
                        self.map_memory.follow_my_position();
                        self.workspace.recenter_requested = true;
                    }
                });
            });
            let size = egui::vec2(
                ui.available_width(),
                (content_bottom - ui.next_widget_position().y).max(1.0),
            );
            self.draw_map_body(ui, size, self.active_cursor());
        });
    }

    fn draw_plot_dock(&mut self, ui: &mut egui::Ui, height: f32) {
        if let Some(plot) = self.workspace.focused_plot {
            let hovered = self.draw_analysis_panel(ui, plot, Some(height));
            self.remember_plot_response(ui.ctx(), hovered);
            return;
        }
        let plots = self.workspace.plots.clone();
        let cols = self
            .workspace
            .columns
            .min(((ui.available_width() + 12.0) / 360.0).floor().max(1.0) as usize)
            .min(plots.len())
            .max(1);
        let rows = plots.len().div_ceil(cols);
        let row_height = self.workspace.plot_height + 58.0;
        let mut hovered = PlotResponse::default();
        egui::ScrollArea::vertical()
            .id_salt("workspace_plots")
            .max_height(height)
            .auto_shrink([false, false])
            .show_rows(ui, row_height, rows, |ui, visible_rows| {
                for row in visible_rows {
                    ui.columns(cols, |columns| {
                        for (column, ui) in columns.iter_mut().enumerate() {
                            if let Some(plot) = plots.get(row * cols + column) {
                                hovered.merge(self.draw_analysis_panel(ui, *plot, None));
                            }
                        }
                    });
                }
            });
        self.remember_plot_response(ui.ctx(), hovered);
    }

    fn draw_analysis_panel(
        &mut self,
        ui: &mut egui::Ui,
        plot: AnalysisPlot,
        expanded_height: Option<f32>,
    ) -> PlotResponse {
        let palette = self.ui_theme.palette();
        let frame = egui::Frame::new()
            .fill(palette.surface)
            .stroke(egui::Stroke::new(1.0_f32, palette.outline))
            .corner_radius(7)
            .inner_margin(8);
        let content_bottom = expanded_height
            .map(|height| ui.next_widget_position().y + height - frame.total_margin().bottom);
        let (response, dropped) = ui.dnd_drop_zone::<AnalysisPlot, _>(frame, |ui| {
            ui.horizontal(|ui| {
                ui.dnd_drag_source(egui::Id::new(("analysis_panel",plot)), plot, |ui| { ui.strong(plot.title()); });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.menu_button("Arrange", |ui| {
                        if ui.button("Move earlier").clicked() { self.workspace.move_plot(plot, -1); ui.close(); }
                        if ui.button("Move later").clicked() { self.workspace.move_plot(plot, 1); ui.close(); }
                        if ui.button(if self.workspace.focused_plot == Some(plot) { "Show all selected plots" } else { "Expand this plot" }).clicked() {
                            self.workspace.focused_plot = if self.workspace.focused_plot == Some(plot) { None } else { Some(plot) }; ui.close();
                        }
                        if ui.button("Hide plot").clicked() { self.workspace.set_plot_visible(plot,false); ui.close(); }
                    });
                });
            });
            let plot_height = content_bottom
                .map(|bottom| (bottom - ui.next_widget_position().y).max(120.0))
                .unwrap_or(self.workspace.plot_height);
            let traces = plot.traces(&self.data);
            let visible: Vec<_> = traces.iter().copied().filter(|trace| self.trace_visibility().allows(trace)).collect();
            let baseline = self.ghost_data.as_ref().filter(|_| self.workspace.show_baseline);
            let baseline_traces = baseline.map(|data| plot.traces(data)).unwrap_or_default();
            let visible_baseline: Vec<_> = baseline_traces.iter().copied().filter(|trace| self.trace_visibility().allows(trace)).collect();
            if visible.is_empty() && visible_baseline.is_empty() {
                ui.allocate_ui(egui::vec2(ui.available_width(),plot_height), |ui| {
                    ui.centered_and_justified(|ui| { ui.weak(if traces.is_empty() && baseline_traces.is_empty() { "No samples for this signal in the recording. Choose another plot from Plots." } else { "All series are hidden. Enable a source in Layers." }); });
                });
                return PlotResponse::default();
            }
            let spec = plot_spec(plot.title(), visible, true).with_ghost_traces(visible_baseline);
            let events = self.timeseries_event_markers();
            let mut options = self.plot_render_options();
            options.plot_height = Some(plot_height);
            draw_workspace_plot_spec(ui, &spec, options, self.active_cursor(), baseline, &events)
        });
        if expanded_height.is_none() {
            let mut grip = response.response.rect;
            grip.min.y = grip.max.y - 8.0;
            let resize = resize_handle(
                ui,
                egui::Id::new(("plot_height", plot)),
                grip,
                false,
                "Drag to resize all plots. Layout offers an exact plot height.",
            );
            let initial_height_id = resize.id.with("initial_height");
            if resize.drag_started() {
                ui.ctx().data_mut(|data| {
                    data.insert_temp(initial_height_id, self.workspace.plot_height);
                });
            }
            if let Some(delta) = resize.total_drag_delta()
                && let Some(initial) = ui
                    .ctx()
                    .data(|data| data.get_temp::<f32>(initial_height_id))
            {
                self.workspace.plot_height = (initial + delta.y).clamp(150.0, 420.0);
            }
        }
        if let Some(dragged) = dropped
            && let (Some(a), Some(b)) = (
                self.workspace.plots.iter().position(|p| *p == *dragged),
                self.workspace.plots.iter().position(|p| *p == plot),
            )
        {
            self.workspace.plots.swap(a, b);
        }
        response.inner
    }

    pub(super) fn draw_timeline(&mut self, ctx: &egui::Context) {
        let Some([start, end]) = self.workspace.recording_range else {
            return;
        };
        if end <= start {
            return;
        }
        if ctx.current_pass_index() == 0 && !ctx.wants_keyboard_input() {
            let delta = ctx.input(|input| {
                if input.key_pressed(egui::Key::ArrowRight) {
                    1.0
                } else if input.key_pressed(egui::Key::ArrowLeft) {
                    -1.0
                } else {
                    0.0
                }
            });
            if delta != 0.0 {
                let step = ((end - start) / 1000.0).max(0.01)
                    * if ctx.input(|input| input.modifiers.shift) {
                        10.0
                    } else {
                        1.0
                    };
                self.workspace.pinned_t_s =
                    Some((self.active_cursor().unwrap_or(start) + delta * step).clamp(start, end));
            }
            if ctx.input(|input| input.key_pressed(egui::Key::Escape)) {
                self.workspace.pinned_t_s = None;
                self.shared_cursor_t_s = None;
            }
        }
        let available_rect = ctx.available_rect();
        let timeline = egui::TopBottomPanel::bottom("recording_timeline").frame(egui::Frame::new().fill(self.ui_theme.palette().surface).inner_margin(egui::Margin::symmetric(14,8))).show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.strong("Timeline").on_hover_text(if self.has_itow {
                    "GNSS time of week, in seconds"
                } else {
                    "Recording time, in seconds"
                });
                let mut time = self.active_cursor().unwrap_or(start).clamp(start,end);
                ui.spacing_mut().slider_width = (ui.available_width()-330.0).max(100.0);
                if ui.add(egui::Slider::new(&mut time, start..=end).show_value(false).text("")).changed() { self.workspace.pinned_t_s=Some(time); }
                if ui.add(egui::DragValue::new(&mut time).range(start..=end).speed(0.1).fixed_decimals(2).suffix(" s")).changed() { self.workspace.pinned_t_s=Some(time); }
                if ui.selectable_label(self.workspace.pinned_t_s.is_some(), if self.workspace.pinned_t_s.is_some() { "Pinned" } else { "Follow pointer" }).on_hover_text("Hover a plot to inspect its time. Click a plot or use the timeline to pin it. Esc follows the pointer again.").clicked() {
                    self.workspace.pinned_t_s = if self.workspace.pinned_t_s.is_some() { None } else { Some(time) };
                    if self.workspace.pinned_t_s.is_none() { self.shared_cursor_t_s = None; }
                }
                settings_menu(ui, "Interval", |ui| {
                    ui.weak("Shift-drag on a plot to select an interval.");
                    let mut range = self.workspace.time_range.unwrap_or([start,end]);
                    let from_changed = ui.horizontal(|ui| { ui.label("From"); ui.add(egui::DragValue::new(&mut range[0]).range(start..=end).suffix(" s")).changed() }).inner;
                    let to_changed = ui.horizontal(|ui| { ui.label("To"); ui.add(egui::DragValue::new(&mut range[1]).range(start..=end).suffix(" s")).changed() }).inner;
                    if from_changed || to_changed { self.workspace.select_range(Some(range)); }
                    if ui.button("Whole recording").clicked() { self.workspace.select_range(None); ui.close(); }
                });
            });
            if let Some(mut range) = self.workspace.time_range {
                ui.horizontal(|ui| {
                    ui.small("Interval");
                    let width = (ui.available_width() - 118.0).max(20.0);
                    if interval_handles(ui, width, [start, end], &mut range) {
                        self.workspace.select_range(Some(range));
                    }
                    if ui.small_button("Whole recording").clicked() { self.workspace.select_range(None); }
                });
            }
            ui.horizontal_wrapped(|ui| {
                if let Some([a,b]) = self.workspace.time_range { ui.weak(format!("Plot interval {a:.1}–{b:.1} s · {:.1} s",b-a)); }
                else { ui.weak(format!("Whole recording {start:.1}–{end:.1} s")); }
                ui.separator(); ui.weak("Hover to inspect · Click to pin · Shift-drag for interval · Esc follows pointer");
                if self.workspace.focused_plot.is_some() && ui.small_button("Show all plots").clicked() { self.workspace.focused_plot=None; }
            });
        });
        // A bottom panel starts at its cached height (one row on its first pass).
        // If our wrapped rows change that height, egui initially grows it downward.
        // Reuse its measured height in the next pass before fitting the map above it.
        let timeline_rect = timeline.response.rect;
        if timeline_rect.height() <= available_rect.height()
            && (timeline_rect.bottom() - available_rect.bottom()).abs()
                > ctx.pixels_per_point().recip()
        {
            ctx.request_discard("timeline height changed");
        }
        if let Some(time) = self.workspace.pinned_t_s {
            self.shared_cursor_t_s = Some(time);
            self.update_inspector_cursor_t_s = Some(time);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{egui, interval_handles};

    fn frame(
        context: &egui::Context,
        range: &mut [f64; 2],
        tick: &mut u32,
        events: Vec<egui::Event>,
    ) {
        *tick += 1;
        let _ = context.run(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(360.0, 100.0),
                )),
                time: Some(f64::from(*tick) / 60.0),
                events,
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default()
                    .frame(egui::Frame::NONE.inner_margin(30))
                    .show(ctx, |ui| {
                        interval_handles(ui, 280.0, [0.0, 10.0], range);
                    });
            },
        );
    }

    #[test]
    fn either_endpoint_can_be_dragged_for_narrow_ranges_at_both_recording_edges() {
        for initial in [[0.0, 1.5e-6], [10.0 - 1.5e-6, 10.0]] {
            for index in 0_usize..2 {
                let context = egui::Context::default();
                let mut range = initial;
                let mut tick = 0;
                for _ in 0..2 {
                    frame(&context, &mut range, &mut tick, Vec::new());
                }
                let id = |index: usize| egui::Id::new(("timeline_interval", index));
                let left = context.read_response(id(0)).unwrap().rect;
                let right = context.read_response(id(1)).unwrap().rect;
                assert!(
                    left.right() <= right.left(),
                    "endpoint hit regions must not overlap"
                );
                assert!(left.width() > 4.0 && right.width() > 4.0);
                let from = if index == 0 {
                    left.center()
                } else {
                    right.center()
                };
                let to = from + egui::vec2(if index == 0 { -25.0 } else { 25.0 }, 0.0);
                let button = |pos, pressed| egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: egui::Modifiers::NONE,
                };
                frame(
                    &context,
                    &mut range,
                    &mut tick,
                    vec![egui::Event::PointerMoved(from), button(from, true)],
                );
                frame(
                    &context,
                    &mut range,
                    &mut tick,
                    vec![egui::Event::PointerMoved(to)],
                );
                assert!(
                    context.read_response(id(index)).unwrap().dragged(),
                    "endpoint {index} must be selectable for {initial:?}"
                );
                assert!(!context.read_response(id(1 - index)).unwrap().dragged());
                assert_eq!(range[1 - index], initial[1 - index]);
                assert!(range[0] >= 0.0 && range[0] < range[1] && range[1] <= 10.0);
                if index == 0 && initial[0] > 0.0 {
                    assert!(range[0] < initial[0] - 0.1, "start expands leftward");
                } else if index == 1 && initial[1] < 10.0 {
                    assert!(range[1] > initial[1] + 0.1, "end expands rightward");
                } else {
                    assert_eq!(
                        range[index], initial[index],
                        "the recording edge clamps the drag"
                    );
                }
                frame(&context, &mut range, &mut tick, vec![button(to, false)]);
            }
        }
    }
}
