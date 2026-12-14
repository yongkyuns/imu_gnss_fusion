//! Comparison controls and exports of retained samples and applied settings.

use super::App;
use super::uncertainty::sigma_channel;
use super::workspace::settings_menu;
use super::workspace_state::{AnalysisPlot, RunSnapshot};
use crate::visualizer::model::PlotData;
use anyhow::{Context, Result};
use eframe::egui;
use serde::Serialize;
use serde_json::Value;
use std::fmt::Write as _;

const SAMPLE_NOTE: &str = "Retained plot samples, which may be reduced for browser transport. Original timestamps and values are preserved without resampling. Null values mark nonfinite or missing samples. These are not full-resolution benchmark results.";

#[derive(Serialize)]
struct ComparisonExport<'a> {
    schema_version: u8,
    time_basis: &'static str,
    recording_range_s: Option<[f64; 2]>,
    selected_interval_s: Option<[f64; 2]>,
    selected_plots: &'a [AnalysisPlot],
    sample_note: &'static str,
    sigma_multiplier: Option<f64>,
    current: ExportRun<'a>,
    baseline: Option<ExportRun<'a>>,
}

#[derive(Serialize)]
struct ExportRun<'a> {
    label: Option<&'a str>,
    applied_settings: Option<Value>,
    navigation_initialized: bool,
    navigation_degraded: bool,
    navigation_health_reason_mask: u32,
    plots: Vec<ExportPlot<'a>>,
}

#[derive(Serialize)]
struct ExportPlot<'a> {
    plot: AnalysisPlot,
    title: &'static str,
    traces: Vec<ExportTrace<'a>>,
}

#[derive(Serialize)]
struct ExportTrace<'a> {
    name: &'a str,
    /// Present only for a sigma channel, naming the state it describes.
    sigma_for: Option<&'a str>,
    points: &'a [[f64; 2]],
}

/// Keep internal gap markers. Do not invent samples at the interval edges.
fn interval_points(points: &[[f64; 2]], range: Option<[f64; 2]>) -> &[[f64; 2]] {
    let Some([start, end]) = range else {
        return points;
    };
    let inside = |point: &[f64; 2]| point[0].is_finite() && (start..=end).contains(&point[0]);
    match (
        points.iter().position(inside),
        points.iter().rposition(inside),
    ) {
        (Some(first), Some(last)) => &points[first..=last],
        _ => &[],
    }
}

fn export_run<'a>(
    data: &'a PlotData,
    snapshot: Option<&'a RunSnapshot>,
    selected: &[AnalysisPlot],
    range: Option<[f64; 2]>,
    uncertainty: bool,
) -> Result<ExportRun<'a>> {
    let plots = selected
        .iter()
        .map(|&plot| {
            let mut traces = Vec::new();
            for trace in plot.traces(data) {
                traces.push(ExportTrace {
                    name: &trace.name,
                    sigma_for: None,
                    points: interval_points(&trace.points, range),
                });
                if uncertainty
                    && let Some((name, _)) = sigma_channel(&trace.name)
                    && let Some(sigma) = data.trace_by_name(name)
                    && !traces.iter().any(|entry| entry.name == sigma.name)
                {
                    traces.push(ExportTrace {
                        name: &sigma.name,
                        sigma_for: Some(&trace.name),
                        points: interval_points(&sigma.points, range),
                    });
                }
            }
            ExportPlot {
                plot,
                title: plot.title(),
                traces,
            }
        })
        .collect();
    Ok(ExportRun {
        label: snapshot.map(|run| run.label.as_str()),
        applied_settings: snapshot
            .map(|run| serde_json::from_str(&run.settings))
            .transpose()
            .context("Could not read the applied run settings")?,
        navigation_initialized: data.navigation_initialized,
        navigation_degraded: data.navigation_degraded,
        navigation_health_reason_mask: data.navigation_health_reason_mask,
        plots,
    })
}

impl ComparisonExport<'_> {
    fn csv(&self) -> String {
        let mut output = String::from("run,plot,trace,sigma_for,time_s,value\n");
        for (role, run) in [
            ("current", Some(&self.current)),
            ("baseline", self.baseline.as_ref()),
        ] {
            let Some(run) = run else { continue };
            for plot in &run.plots {
                for trace in &plot.traces {
                    for &[time, value] in trace.points {
                        for field in [role, plot.title, trace.name, trace.sigma_for.unwrap_or("")] {
                            output.push('"');
                            output.push_str(&field.replace('"', "\"\""));
                            output.push_str("\",");
                        }
                        if time.is_finite() {
                            let _ = write!(output, "{time}");
                        }
                        output.push(',');
                        if value.is_finite() {
                            let _ = write!(output, "{value}");
                        }
                        output.push('\n');
                    }
                }
            }
        }
        output
    }
}

fn settings_differences(
    path: &str,
    baseline: &Value,
    current: &Value,
    rows: &mut Vec<(String, String, String)>,
) {
    if baseline == current {
        return;
    }
    if let (Some(before), Some(after)) = (baseline.as_object(), current.as_object()) {
        let keys: std::collections::BTreeSet<_> = before.keys().chain(after.keys()).collect();
        for key in keys {
            let field = if path.is_empty() {
                key.clone()
            } else {
                format!("{path}.{key}")
            };
            settings_differences(
                &field,
                before.get(key).unwrap_or(&Value::Null),
                after.get(key).unwrap_or(&Value::Null),
                rows,
            );
        }
    } else {
        rows.push((path.to_string(), baseline.to_string(), current.to_string()));
    }
}

impl App {
    pub(super) fn draw_comparison_menu(&mut self, ui: &mut egui::Ui) {
        settings_menu(ui, "Compare", |ui| {
            ui.set_min_width(290.0);
            ui.set_max_width(380.0);
            ui.strong("Baseline");
            ui.add_enabled(
                self.ghost_data.is_some(),
                egui::Checkbox::new(&mut self.workspace.show_baseline, "Show baseline traces"),
            );
            if ui
                .add_enabled(
                    self.workspace.applied.is_some() && self.data.has_trace_points(),
                    egui::Button::new("Use current run as baseline"),
                )
                .clicked()
                && ui.ctx().current_pass_index() == 0
            {
                self.pin_current_as_baseline();
            }
            if self.ghost_data.is_some() {
                let mut keep = self.workspace.baseline_pinned;
                if ui.checkbox(&mut keep, "Keep baseline on rerun").changed() {
                    if keep {
                        self.workspace.baseline_pinned = true;
                    } else {
                        self.follow_previous_run();
                    }
                }
                ui.weak(if self.workspace.baseline_pinned {
                    "Kept until you replace it or load another recording."
                } else {
                    "The next successful rerun replaces it with the current result."
                });
                self.draw_settings_differences(ui);
            } else {
                ui.weak("Save this result, or rerun to compare with the previous result.");
            }
            ui.separator();
            ui.strong("Export selected plots");
            if let Some([start, end]) = self.workspace.time_range {
                ui.weak(format!("Interval {start:.2}–{end:.2} s"));
            } else {
                ui.weak("Whole recording");
            }
            ui.label("Includes all sources in the selected plots and any saved baseline.");
            ui.weak("Retained plot samples; browser data may be reduced.");
            self.draw_export_actions(ui);
        });
    }

    fn draw_export_actions(&self, ui: &mut egui::Ui) {
        #[cfg(not(target_arch = "wasm32"))]
        let directory = {
            let id = ui.id().with("export-directory");
            let mut directory = ui
                .ctx()
                .data(|data| data.get_temp::<String>(id))
                .unwrap_or_else(|| ".".to_string());
            ui.horizontal(|ui| {
                ui.label("Folder");
                ui.text_edit_singleline(&mut directory);
            });
            ui.ctx()
                .data_mut(|data| data.insert_temp(id, directory.clone()));
            directory
        };
        #[cfg(target_arch = "wasm32")]
        let directory = String::new();
        let status_id = ui.id().with("export-status");
        let mut status = ui
            .ctx()
            .data(|data| data.get_temp::<Option<Result<String, String>>>(status_id))
            .flatten();
        ui.add_enabled_ui(self.data.has_trace_points() && !self.workspace.plots.is_empty(), |ui| {
            ui.horizontal(|ui| {
                for (label, extension, mime) in [("Comparison JSON", "json", "application/json"), ("Samples CSV", "csv", "text/csv;charset=utf-8")] {
                    if ui.button(label).on_hover_text(if extension == "json" { "Samples, exact applied configurations, interval, and uncertainty channels in one file." } else { "Sample rows only. Use Comparison JSON to include the applied configurations and sample limits." }).clicked() && ui.ctx().current_pass_index() == 0 {
                        status = Some(self.comparison_export().and_then(|report| {
                            let contents = if extension == "json" { serde_json::to_string(&report)? } else { report.csv() };
                            #[cfg(target_arch = "wasm32")]
                            let stamp = js_sys::Date::now() as u64;
                            #[cfg(not(target_arch = "wasm32"))]
                            let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_millis();
                            super::downloads::save_export(&format!("imu-gnss-comparison-{stamp}.{extension}"), &contents, mime, &directory)
                        }).map_err(|error| error.to_string()));
                    }
                }
            });
        });
        if let Some(result) = &status {
            match result {
                Ok(message) => {
                    ui.label(message);
                }
                Err(message) => {
                    ui.colored_label(ui.visuals().error_fg_color, message);
                }
            }
        }
        ui.ctx()
            .data_mut(|data| data.insert_temp(status_id, status));
    }

    fn draw_settings_differences(&self, ui: &mut egui::Ui) {
        ui.collapsing("Applied settings differences", |ui| {
            let settings = self
                .workspace
                .previous
                .as_ref()
                .zip(self.workspace.applied.as_ref())
                .and_then(|(baseline, current)| {
                    Some((
                        serde_json::from_str::<Value>(&baseline.settings).ok()?,
                        serde_json::from_str::<Value>(&current.settings).ok()?,
                    ))
                });
            let Some((baseline, current)) = settings else {
                ui.weak("Applied settings are unavailable for this result.");
                return;
            };
            let mut rows = Vec::new();
            settings_differences("", &baseline, &current, &mut rows);
            if rows.is_empty() {
                ui.weak("Applied settings match.");
            }
            egui::ScrollArea::vertical()
                .max_height(230.0)
                .show(ui, |ui| {
                    for (path, before, after) in rows {
                        ui.strong(path);
                        ui.label(format!("Baseline: {before}"));
                        ui.label(format!("Current: {after}"));
                        ui.add_space(4.0);
                    }
                });
            ui.weak("Only completed runs are compared; pending edits are excluded.");
        });
    }

    fn comparison_export(&self) -> Result<ComparisonExport<'_>> {
        let selected = self.workspace.plots.as_slice();
        let range = self.workspace.time_range;
        Ok(ComparisonExport {
            schema_version: 1,
            time_basis: if self.has_itow {
                "gnss_time_of_week_seconds"
            } else {
                "recording_seconds"
            },
            recording_range_s: self.workspace.recording_range,
            selected_interval_s: range,
            selected_plots: selected,
            sample_note: SAMPLE_NOTE,
            sigma_multiplier: self.show_uncertainty.then_some(3.0),
            current: export_run(
                &self.data,
                self.workspace.applied.as_ref(),
                selected,
                range,
                self.show_uncertainty,
            )?,
            baseline: self
                .ghost_data
                .as_ref()
                .map(|data| {
                    export_run(
                        data,
                        self.workspace.previous.as_ref(),
                        selected,
                        range,
                        self.show_uncertainty,
                    )
                })
                .transpose()?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::visualizer::model::Trace;

    #[test]
    fn interval_export_keeps_gaps_original_times_and_applied_settings() {
        let data = PlotData {
            navigation_cmp_att: vec![Trace {
                name: "Navigation yaw [deg]".into(),
                points: vec![
                    [-1.0, 357.0],
                    [0.0, 359.0],
                    [f64::NAN, f64::NAN],
                    [0.75, f64::NAN],
                    [1.0, 1.0],
                    [2.0, 3.0],
                ],
            }],
            navigation_cov_nonbias: vec![Trace {
                name: "Navigation car attitude yaw sigma [deg]".into(),
                points: vec![[0.0, 0.3], [0.6, 0.4], [2.0, 0.5]],
            }],
            ..Default::default()
        };
        let snapshot = RunSnapshot {
            label: "Completed A".into(),
            settings: r#"{"navigation":{"noise":0.3}}"#.into(),
        };
        let run = export_run(
            &data,
            Some(&snapshot),
            &[AnalysisPlot::Heading],
            Some([0.0, 1.0]),
            true,
        )
        .unwrap();
        let json: Value = serde_json::from_str(&serde_json::to_string(&run).unwrap()).unwrap();
        assert_eq!(json["applied_settings"]["navigation"]["noise"], 0.3);
        assert_eq!(
            json["plots"][0]["traces"][0]["points"],
            serde_json::json!([[0.0, 359.0], [null, null], [0.75, null], [1.0, 1.0]])
        );
        assert_eq!(
            json["plots"][0]["traces"][1]["sigma_for"],
            "Navigation yaw [deg]"
        );
        assert_eq!(
            json["plots"][0]["traces"][1]["points"],
            serde_json::json!([[0.0, 0.3], [0.6, 0.4]])
        );
        assert!(interval_points(&data.navigation_cmp_att[0].points, Some([4.0, 5.0])).is_empty());
    }

    #[test]
    fn csv_keeps_current_and_baseline_on_their_own_timestamps() {
        let current = PlotData {
            speed: vec![Trace {
                name: "Speed \"input\" [m/s]".into(),
                points: vec![[1.0, 4.0], [2.0, f64::NAN]],
            }],
            ..Default::default()
        };
        let baseline = PlotData {
            speed: vec![Trace {
                name: "Speed \"input\" [m/s]".into(),
                points: vec![[1.5, 5.0]],
            }],
            ..Default::default()
        };
        let report = ComparisonExport {
            schema_version: 1,
            time_basis: "recording_seconds",
            recording_range_s: Some([1.0, 2.0]),
            selected_interval_s: None,
            selected_plots: &[AnalysisPlot::Speed],
            sample_note: SAMPLE_NOTE,
            sigma_multiplier: None,
            current: export_run(&current, None, &[AnalysisPlot::Speed], None, false).unwrap(),
            baseline: Some(
                export_run(&baseline, None, &[AnalysisPlot::Speed], None, false).unwrap(),
            ),
        };
        let csv = report.csv();
        assert_eq!(csv.lines().count(), 4);
        assert!(csv.contains("\"Speed \"\"input\"\" [m/s]\",\"\",1,4\n"));
        assert!(csv.contains("\"\",2,\n"));
        assert!(csv.contains(
            "\"baseline\",\"Input GNSS speed · m/s\",\"Speed \"\"input\"\" [m/s]\",\"\",1.5,5\n"
        ));
    }

    #[test]
    fn settings_comparison_reports_changed_applied_fields_only() {
        let mut rows = Vec::new();
        settings_differences(
            "",
            &serde_json::json!({"navigation":{"noise":1,"enabled":true},"outages":[]}),
            &serde_json::json!({"navigation":{"noise":2,"enabled":true},"outages":[[10,20]]}),
            &mut rows,
        );
        assert_eq!(
            rows,
            vec![
                ("navigation.noise".into(), "1".into(), "2".into()),
                ("outages".into(), "[]".into(), "[[10,20]]".into())
            ]
        );
    }
}
