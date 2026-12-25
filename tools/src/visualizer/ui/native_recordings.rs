//! Native replay catalog and one background recording evaluation at a time.

use std::{
    path::{Path, PathBuf},
    sync::mpsc::{self, Receiver, TryRecvError},
};

use anyhow::{Context, Result, bail};
use eframe::egui;

use crate::visualizer::{
    model::PlotData,
    replay_job::{GenericReplayJobConfig, load_generic_replay_dir, run_generic_replay_job},
    stats::map_center_from_traces,
};

use super::{App, state::DataOrigin, workspace_state::RunSnapshot};

#[derive(Clone, Debug, serde::Deserialize)]
struct Recording {
    label: String,
    path: PathBuf,
}

impl Recording {
    fn description(&self) -> String {
        format!("generic-csv:{}", self.path.display())
    }
}

#[derive(serde::Deserialize)]
struct Manifest {
    recordings: Vec<Recording>,
}

/// Ordered local CSV recordings. The initial directory must be in the catalog.
pub struct NativeRecordingCatalog {
    recordings: Vec<Recording>,
    selected: usize,
}

impl NativeRecordingCatalog {
    pub fn load(initial: &Path, manifest: Option<&Path>) -> Result<Self> {
        let initial = initial.canonicalize()?;
        let recordings = if let Some(manifest) = manifest {
            let contents = std::fs::read_to_string(manifest)?;
            let mut manifest_data: Manifest = serde_json::from_str(&contents)
                .with_context(|| format!("Invalid recording catalog {}", manifest.display()))?;
            let parent = manifest.parent().unwrap_or_else(|| Path::new("."));
            for entry in &mut manifest_data.recordings {
                entry.path = parent.join(&entry.path).canonicalize()?;
            }
            manifest_data.recordings
        } else {
            vec![Recording {
                label: format!("generic-csv:{}", initial.display()),
                path: initial.clone(),
            }]
        };
        let mut paths = std::collections::HashSet::new();
        for entry in &recordings {
            if entry.label.trim().is_empty()
                || !entry.path.join("imu.csv").is_file()
                || !entry.path.join("gnss.csv").is_file()
                || !paths.insert(entry.path.clone())
            {
                bail!("Invalid or duplicate recording: {}", entry.path.display());
            }
        }
        let selected = recordings
            .iter()
            .position(|entry| entry.path == initial)
            .context("Initial replay directory is missing from the recording catalog")?;
        Ok(Self {
            recordings,
            selected,
        })
    }

    pub(super) fn selected(&self) -> usize {
        self.selected
    }

    pub(super) fn selected_description(&self) -> String {
        self.recordings[self.selected].description()
    }

    pub(super) fn selected_label(&self) -> &str {
        &self.recordings[self.selected].label
    }
}

pub(super) struct NativeReplayJob {
    index: usize,
    snapshot: RunSnapshot,
    receiver: Receiver<Result<PlotData>>,
}

impl App {
    pub(super) fn draw_native_recording_picker(&mut self, ui: &mut egui::Ui) -> bool {
        let Some(catalog) = self.native_recordings.as_ref() else {
            return false;
        };
        if catalog.recordings.len() < 2 {
            return false;
        }
        let current = catalog.selected;
        let mut selected = current;
        ui.label("Recording");
        ui.add_enabled_ui(self.native_replay_job.is_none(), |ui| {
            if ui
                .add_enabled(current > 0, egui::Button::new("Prev"))
                .on_hover_text("Previous recording")
                .clicked()
            {
                selected = current - 1;
            }
            egui::ComboBox::from_id_salt("native_recording_catalog")
                .selected_text(catalog.selected_label())
                .width(250.0)
                .show_ui(ui, |ui| {
                    for (index, entry) in catalog.recordings.iter().enumerate() {
                        ui.selectable_value(&mut selected, index, &entry.label);
                    }
                });
            if ui
                .add_enabled(
                    current + 1 < catalog.recordings.len(),
                    egui::Button::new("Next"),
                )
                .on_hover_text("Next recording")
                .clicked()
            {
                selected = current + 1;
            }
        });
        ui.weak(format!("{} / {}", current + 1, catalog.recordings.len()));
        if selected != current {
            self.start_native_recording(selected, ui.ctx());
        }
        true
    }

    pub(super) fn start_native_recording(&mut self, index: usize, ctx: &egui::Context) {
        if self.native_replay_job.is_some() {
            return;
        }
        let Some(entry) = self
            .native_recordings
            .as_ref()
            .and_then(|catalog| catalog.recordings.get(index))
            .cloned()
        else {
            return;
        };
        let config = GenericReplayJobConfig::complete(
            self.tuning_misalignment,
            self.tuning_cfg,
            self.tuning_gnss_outages,
        );
        let snapshot = RunSnapshot {
            label: entry.label.clone(),
            settings: self.native_settings_snapshot(Some(&entry.description())),
        };
        let (sender, receiver) = mpsc::channel();
        let ctx = ctx.clone();
        let worker = std::thread::Builder::new()
            .name("recorded-replay".into())
            .spawn(move || {
                let result = load_generic_replay_dir(&entry.path)
                    .and_then(|input| run_generic_replay_job(&input, config));
                let _ = sender.send(result);
                ctx.request_repaint();
            });
        if let Err(error) = worker {
            self.replay_status = Some(format!("Recording evaluation failed: {error}"));
            return;
        }
        self.replay_status = Some(format!("Loading {}…", snapshot.label));
        self.native_replay_job = Some(NativeReplayJob {
            index,
            snapshot,
            receiver,
        });
    }

    pub(super) fn poll_native_recording(&mut self) {
        let Some(job) = self.native_replay_job.as_ref() else {
            return;
        };
        let result = match job.receiver.try_recv() {
            Ok(result) => result,
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => Err(anyhow::anyhow!("Replay worker stopped")),
        };
        let job = self
            .native_replay_job
            .take()
            .expect("pending recording job");
        match result {
            Ok(data) => {
                let catalog = self.native_recordings.as_mut().expect("recording catalog");
                catalog.selected = job.index;
                let key = catalog.selected_description();
                self.launch_input_description = Some(key.clone());
                self.workspace.pending = Some(job.snapshot);
                self.replace_plot_data(data, Some(key));
                self.map_center = map_center_from_traces(&self.data.navigation_map);
                self.has_itow = false;
                self.data_origin = DataOrigin::Real;
                self.replay_status =
                    Some(super::state::replay_completion_status(&self.data).into());
            }
            Err(error) => {
                self.replay_status = Some(format!("Recording evaluation failed: {error:#}"));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::visualizer::{
        model::VisualizerMountMode,
        pipeline::{FusionTuningConfig, GnssOutageConfig},
        ui::{LaunchSettings, runtime::create_app},
    };

    #[test]
    fn switching_recordings_commits_only_successful_results() -> Result<()> {
        let root = std::env::temp_dir().join(format!(
            "imu-gnss-recordings-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos(),
        ));
        let first = root.join("first");
        let second = root.join("second");
        for (dir, speed) in [(&first, 1.0), (&second, 4.0)] {
            std::fs::create_dir_all(dir)?;
            std::fs::write(
                dir.join("imu.csv"),
                "t_s,gx_radps,gy_radps,gz_radps,ax_mps2,ay_mps2,az_mps2\n0,0,0,0,0,0,-9.80665\n0.01,0,0,0,0,0,-9.80665\n0.02,0,0,0,0,0,-9.80665\n",
            )?;
            std::fs::write(
                dir.join("gnss.csv"),
                format!(
                    "t_s,lat_deg,lon_deg,height_m,vn_mps,ve_mps,vd_mps,pos_std_n_m,pos_std_e_m,pos_std_d_m,vel_std_n_mps,vel_std_e_mps,vel_std_d_mps\n0,43,-79,100,{speed},0,0,1,1,1,0.1,0.1,0.1\n"
                ),
            )?;
        }
        let manifest = root.join("recordings.json");
        std::fs::write(
            &manifest,
            r#"{"recordings":[{"label":"First","path":"first"},{"label":"Second","path":"second"}]}"#,
        )?;
        let catalog = NativeRecordingCatalog::load(&first, Some(&manifest))?;
        assert_eq!(catalog.selected_label(), "First");
        let config = GenericReplayJobConfig::complete(
            VisualizerMountMode::Auto,
            FusionTuningConfig::default(),
            GnssOutageConfig::default(),
        );
        let first_data = run_generic_replay_job(&load_generic_replay_dir(&first)?, config)?;
        let ctx = egui::Context::default();
        let creation = eframe::CreationContext::_new_kittest(ctx.clone());
        let mut app = create_app(&creation, first_data, false, None);
        app.initialize_launch_settings(LaunchSettings {
            input_description: catalog.selected_description(),
            misalignment: config.misalignment,
            filter_cfg: config.filter_cfg,
            gnss_outages: config.gnss_outages,
            native_recordings: Some(catalog),
        });
        assert!(app.pin_current_as_baseline());
        let finish = |app: &mut App| {
            for _ in 0..300 {
                app.poll_native_recording();
                if app.native_replay_job.is_none() {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            panic!("recording replay timed out");
        };
        app.start_native_recording(1, &ctx);
        assert!(!app.can_run_selected_input());
        assert_eq!(app.workspace.applied.as_ref().unwrap().label, "First");
        finish(&mut app);
        assert_eq!(app.workspace.applied.as_ref().unwrap().label, "Second");
        assert_eq!(app.data.speed[0].points[0][1], 4.0);
        assert!(app.ghost_data.is_none());
        assert!(!app.workspace.settings_changed);
        std::fs::write(first.join("imu.csv"), "invalid CSV\nnot-a-sample\n")?;
        app.start_native_recording(0, &ctx);
        finish(&mut app);
        assert_eq!(
            app.native_recordings.as_ref().unwrap().selected_label(),
            "Second"
        );
        assert_eq!(app.workspace.applied.as_ref().unwrap().label, "Second");
        assert_eq!(app.data.speed[0].points[0][1], 4.0);
        assert!(app.replay_status.as_ref().unwrap().contains("failed"));
        std::fs::remove_dir_all(&root)?;
        Ok(())
    }
}
