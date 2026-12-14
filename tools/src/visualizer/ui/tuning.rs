//! Physical navigation profile and downstream road-event controls.
use crate::visualizer::model::VisualizerMountMode;
use crate::visualizer::pipeline::FusionTuningConfig;
use eframe::egui;
use road_events::HarshBehaviorPreset;

pub(super) fn draw_navigation_tuning(
    ui: &mut egui::Ui,
    mount: &mut VisualizerMountMode,
    cfg: &mut FusionTuningConfig,
) {
    ui.horizontal(|ui| {
        ui.label("Mount initialization");
        ui.selectable_value(mount, VisualizerMountMode::Auto, "Automatic");
        ui.selectable_value(mount, VisualizerMountMode::Manual, "Reference prior");
    });
    ui.label("Continuous noise intensities describe the physical input stream; receiver covariance belongs to each fix.");
    ui.collapsing("IMU noise intensities", |ui| {
        for i in 0..3 {
            value(
                ui,
                &format!("Accel {} [m²/s³]", ["X", "Y", "Z"][i]),
                &mut cfg.noise.imu[i][i],
                1e-6,
            );
            value(
                ui,
                &format!("Gyro {} [rad²/s]", ["X", "Y", "Z"][i]),
                &mut cfg.noise.imu[i + 3][i + 3],
                1e-8,
            );
            value(
                ui,
                &format!("Accel correction drift {} [m²/s⁵]", ["X", "Y", "Z"][i]),
                &mut cfg.noise.bias_clock[i][i],
                1e-10,
            );
            value(
                ui,
                &format!("Gyro correction drift {} [rad²/s³]", ["X", "Y", "Z"][i]),
                &mut cfg.noise.bias_clock[i + 3][i + 3],
                1e-12,
            );
        }
        value(
            ui,
            "Clock drift intensity [s]",
            &mut cfg.noise.bias_clock[6][6],
            1e-10,
        );
    });
    ui.collapsing("Qualified vehicle constraints", |ui| {
        ui.checkbox(&mut cfg.constraints.rear_axle, "Rear-axle no-slip model");
        ui.checkbox(&mut cfg.constraints.gyro_turn, "Gyro-turn mounting tilt model");
        ui.horizontal(|ui| {
            ui.label("Pseudo update stride");
            ui.add(
                egui::DragValue::new(&mut cfg.pseudo_measurement_stride)
                    .range(1..=1000)
                    .speed(1),
            )
            .on_hover_text("1 updates every IMU interval; 10 gives about 10 Hz for 100 Hz IMU input. Constraints and their noise accumulate across all raw intervals, using the same noise intensities.");
        });
        ui.label("Use only for a supported motion profile. Small innovations alone do not establish absence of slip or bank.");
        for i in 0..2 {
            value(ui, &format!("Rear-axle {} intensity [m²/s]", ["lateral","vertical"][i]), &mut cfg.noise.rear_axle[i][i], 0.001);
            value(ui, &format!("Gyro-turn {} intensity [rad²/s]", ["roll","pitch"][i]), &mut cfg.noise.gyro_turn[i][i], 1e-6);
        }
        value(ui, "Minimum qualified turn rate [rad/s]", &mut cfg.constraints.min_turn_rate_radps, 0.001);
        value(ui, "Turn qualification duration [s]", &mut cfg.constraints.turn_qualification_s, 0.1);
        value(ui, "Turn confidence [standard deviations]", &mut cfg.constraints.turn_confidence_sigma, 0.1);
    });
    ui.collapsing("Timing and geometry", |ui| {
        ui.horizontal(|ui| {
            ui.label("Buffer latency [s]");
            ui.add(
                egui::DragValue::new(&mut cfg.buffer_latency_s)
                    .speed(0.01)
                    .range(0.0..=10.0),
            );
        });
        value(
            ui,
            "Maximum physical IMU interval [s]",
            &mut cfg.max_interval_s,
            0.001,
        );
        value(
            ui,
            "Initial GNSS/IMU delay [s]",
            &mut cfg.initialization.delay_s,
            0.001,
        );
        value(
            ui,
            "Antenna height above IMU [m]",
            &mut cfg.initialization.antenna_height_m,
            0.01,
        );
        value(
            ui,
            "Rearward axle distance [m]",
            &mut cfg.initialization.rear_axle_distance_m,
            0.01,
        );
        for (i, axis) in ["X", "Y", "Z"].into_iter().enumerate() {
            if i != 2 {
                value(
                    ui,
                    &format!("Fixed antenna {axis} [m]"),
                    &mut cfg.antenna_fixed_car[i],
                    0.01,
                );
            }
            if i != 0 {
                value(
                    ui,
                    &format!("Fixed rear-axle {axis} [m]"),
                    &mut cfg.rear_fixed_car[i],
                    0.01,
                );
            }
        }
    });
}

pub(super) fn draw_initialization_tuning(ui: &mut egui::Ui, cfg: &mut FusionTuningConfig) {
    ui.label("Automatic startup finds sensor tilt from gravity, then aligns yaw by matching IMU and GNSS velocity changes. Gyro turns subsequently refine mounting tilt.");
    value(
        ui,
        "Gravity initialization duration [s]",
        &mut cfg.initialization.gravity_duration_s,
        0.1,
    );
    value(
        ui,
        "Stationary gyro change gate [squared Mahalanobis distance]",
        &mut cfg.initialization.stationary_gyro_change_gate,
        0.1,
    );
    let mut heading_known = cfg.initialization.heading_prior_rad.is_some();
    if ui
        .checkbox(&mut heading_known, "Initial car heading prior available")
        .changed()
    {
        cfg.initialization.heading_prior_rad = heading_known.then_some(0.0);
    }
    if let Some(heading) = &mut cfg.initialization.heading_prior_rad {
        let mut degrees = heading.to_degrees();
        value(
            ui,
            "Initial heading [deg clockwise from true north]",
            &mut degrees,
            1.0,
        );
        *heading = degrees.to_radians();
    }
    ui.label("A heading prior allows stationary startup with a known mounting prior. Automatic mounting waits for informative motion; course at rest is not a heading measurement.");
    ui.checkbox(
        &mut cfg.initialization.initial_motion_forward,
        "First alignment motion is forward",
    );
    value(
        ui,
        "Maximum startup yaw uncertainty [rad]",
        &mut cfg.initialization.motion_yaw_sigma_rad,
        0.01,
    );
    value(
        ui,
        "Maximum motion alignment window [s]",
        &mut cfg.initialization.motion_window_max_s,
        0.5,
    );
    value(
        ui,
        "Gravity residual standard deviation [m/s²]",
        &mut cfg.initialization.gravity_residual_std_mps2,
        0.01,
    );
    value(
        ui,
        "Required turn excitation [rad]",
        &mut cfg.initialization.minimum_turn_angle_rad,
        0.01,
    );
    value(
        ui,
        "Coarse tilt uncertainty threshold [rad]",
        &mut cfg.initialization.coarse_tilt_sigma_rad,
        0.001,
    );
    for (first, label, unit) in [
        (0, "Position", "m"),
        (3, "Velocity", "m/s"),
        (6, "Sensor attitude", "rad"),
        (9, "Accelerometer correction", "m/s²"),
        (12, "Gyro correction", "rad/s"),
        (15, "Mounting", "rad"),
    ] {
        ui.collapsing(format!("{label} prior standard deviation"), |ui| {
            for i in 0..3 {
                value(
                    ui,
                    &format!("{} [{unit}]", ["X", "Y", "Z"][i]),
                    &mut cfg.initialization.prior_std[first + i],
                    0.001,
                );
            }
        });
    }
    for (i, label) in [
        (18, "Delay prior σ [s]"),
        (19, "Antenna-height prior σ [m]"),
        (20, "Rear-distance prior σ [m]"),
    ] {
        value(ui, label, &mut cfg.initialization.prior_std[i], 0.001);
    }
}

pub(super) fn draw_road_event_tuning(ui: &mut egui::Ui, cfg: &mut FusionTuningConfig) {
    ui.label("Road-event sensitivity is independent of navigation-filter covariance.");
    for (preset, label) in [
        (HarshBehaviorPreset::Sensitive, "Sensitive"),
        (HarshBehaviorPreset::Balanced, "Balanced"),
        (HarshBehaviorPreset::Conservative, "Conservative"),
    ] {
        ui.selectable_value(&mut cfg.harsh_behavior_preset, preset, label);
    }
}

fn value(ui: &mut egui::Ui, label: &str, value: &mut f32, speed: f64) {
    ui.horizontal(|ui| {
        ui.label(label);
        ui.add(egui::DragValue::new(value).speed(speed));
    });
}
