//! Serializable physical profiles for replay; one conversion creates the runtime.
use anyhow::{Result, anyhow};
use road_events::HarshBehaviorPreset;
use sensor_fusion::navigation::SpectralDensity;
use sensor_fusion::{Config, InitialTravelDirection, MountMode, SensorFusion};
use stack_algebra::robotics::{Rotation, Vector3};
use stack_algebra::{Matrix, Vector};

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct NoiseProfile {
    /// Covariance intensities, never per-sample variances.
    pub imu: [[f32; 6]; 6],
    pub bias_clock: [[f32; 7]; 7],
    pub rear_axle: [[f32; 2]; 2],
    pub gyro_turn: [[f32; 2]; 2],
}

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct InitializationProfile {
    /// OAN local error ordering, SI standard deviations.
    pub prior_std: [f32; 21],
    pub gravity_duration_s: f32,
    pub min_start_speed_mps: f32,
    pub motion_window_max_s: f32,
    pub initial_motion_forward: bool,
    pub delay_s: f32,
    pub antenna_height_m: f32,
    pub rear_axle_distance_m: f32,
}

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ConstraintProfile {
    pub rear_axle: bool,
    pub gyro_turn: bool,
    pub min_turn_rate_radps: f32,
    pub turn_qualification_s: f32,
    pub turn_confidence_sigma: f32,
}

/// Compact direct-aperture Schmidt gyro-turn observation.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SchmidtTurnProfile {
    pub axis_std_rad: [f32; 2],
    pub axis_correlation_s: [f32; 2],
}

/// Editable replay profile. Unshown initialization/health checks retain the
/// common runtime profile; no caller-side IMU filtering or decimation is added.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct FusionTuningConfig {
    pub noise: NoiseProfile,
    pub initialization: InitializationProfile,
    pub constraints: ConstraintProfile,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schmidt_turn: Option<SchmidtTurnProfile>,
    pub buffer_latency_s: f64,
    pub max_interval_s: f32,
    #[serde(default = "default_pseudo_measurement_stride")]
    pub pseudo_measurement_stride: u16,
    pub antenna_fixed_car: [f32; 3],
    pub rear_fixed_car: [f32; 3],
    pub harsh_behavior_preset: HarshBehaviorPreset,
}

fn default_pseudo_measurement_stride() -> u16 {
    Config::default().filter.pseudo_measurement_stride.get()
}

impl Default for FusionTuningConfig {
    fn default() -> Self {
        let config = Config::default();
        let initial = config.initialization;
        Self {
            noise: NoiseProfile {
                imu: config.filter.noise.imu.intensity().to_rows(),
                bias_clock: config.filter.noise.bias_clock.intensity().to_rows(),
                rear_axle: config.filter.noise.rear_axle.intensity().to_rows(),
                gyro_turn: config.filter.noise.gyro_turn.intensity().to_rows(),
            },
            initialization: InitializationProfile {
                prior_std: initial.prior_std.into_array(),
                gravity_duration_s: initial.gravity_duration_s,
                min_start_speed_mps: initial.min_start_speed_mps,
                motion_window_max_s: initial.motion_window_max_s,
                initial_motion_forward: initial.initial_travel_direction
                    == InitialTravelDirection::Forward,
                delay_s: initial.delay_s,
                antenna_height_m: initial.antenna_height_m,
                rear_axle_distance_m: initial.rear_axle_distance_m,
            },
            constraints: ConstraintProfile {
                rear_axle: config.constraints.rear_axle,
                gyro_turn: config.constraints.gyro_turn,
                min_turn_rate_radps: config.constraints.min_turn_rate_radps,
                turn_qualification_s: config.constraints.turn_qualification_s,
                turn_confidence_sigma: config.constraints.turn_confidence_sigma,
            },
            schmidt_turn: None,
            buffer_latency_s: config.timing.buffer_latency_s,
            max_interval_s: config.filter.max_interval_s,
            pseudo_measurement_stride: config.filter.pseudo_measurement_stride.get(),
            antenna_fixed_car: config.filter.geometry.antenna_fixed_car.into_array(),
            rear_fixed_car: config.filter.geometry.rear_fixed_car.into_array(),
            harsh_behavior_preset: HarshBehaviorPreset::Balanced,
        }
    }
}

impl FusionTuningConfig {
    /// Convert physical units exactly once; configuration is then immutable.
    pub fn runtime_config(self, mount_q_cs: Option<[f32; 4]>) -> Result<Config> {
        let mut config = Config::default();
        let failure = |error| anyhow!("invalid navigation noise profile: {error:?}");
        config.filter.noise.imu =
            SpectralDensity::correlated(Matrix::from_rows(self.noise.imu)).map_err(failure)?;
        config.filter.noise.bias_clock =
            SpectralDensity::correlated(Matrix::from_rows(self.noise.bias_clock))
                .map_err(failure)?;
        config.filter.noise.rear_axle =
            SpectralDensity::correlated(Matrix::from_rows(self.noise.rear_axle))
                .map_err(failure)?;
        config.filter.noise.gyro_turn =
            SpectralDensity::correlated(Matrix::from_rows(self.noise.gyro_turn))
                .map_err(failure)?;
        if let Some(profile) = self.schmidt_turn {
            let model = sensor_fusion::navigation::SchmidtTurnModel {
                direct_aperture: true,
                axis_std_rad: profile.axis_std_rad,
                axis_correlation_s: profile.axis_correlation_s,
            };
            if !model.is_valid() {
                return Err(anyhow!("invalid compact Schmidt turn profile"));
            }
            config.filter.schmidt_turn = Some(model);
        }
        config.filter.max_interval_s = self.max_interval_s;
        config.filter.pseudo_measurement_stride =
            core::num::NonZeroU16::new(self.pseudo_measurement_stride)
                .ok_or_else(|| anyhow!("pseudo measurement stride must be positive"))?;
        config.filter.geometry.antenna_fixed_car = Vector3::from_array(self.antenna_fixed_car);
        config.filter.geometry.rear_fixed_car = Vector3::from_array(self.rear_fixed_car);
        config.initialization.prior_std = Vector::from_array(self.initialization.prior_std);
        config.initialization.gravity_duration_s = self.initialization.gravity_duration_s;
        config.initialization.min_start_speed_mps = self.initialization.min_start_speed_mps;
        config.initialization.motion_window_max_s = self.initialization.motion_window_max_s;
        config.initialization.initial_travel_direction =
            if self.initialization.initial_motion_forward {
                InitialTravelDirection::Forward
            } else {
                InitialTravelDirection::Reverse
            };
        config.initialization.delay_s = self.initialization.delay_s;
        config.initialization.antenna_height_m = self.initialization.antenna_height_m;
        config.initialization.rear_axle_distance_m = self.initialization.rear_axle_distance_m;
        config.initialization.mount_mode = match mount_q_cs {
            Some(q) => MountMode::Manual(
                Rotation::new(q).ok_or_else(|| anyhow!("invalid mounting quaternion"))?,
            ),
            None => MountMode::Auto,
        };
        config.timing.buffer_latency_s = self.buffer_latency_s;
        config.constraints.rear_axle = self.constraints.rear_axle;
        config.constraints.gyro_turn = self.constraints.gyro_turn;
        config.constraints.min_turn_rate_radps = self.constraints.min_turn_rate_radps;
        config.constraints.turn_qualification_s = self.constraints.turn_qualification_s;
        config.constraints.turn_confidence_sigma = self.constraints.turn_confidence_sigma;
        Ok(config)
    }

    pub fn create_filter(self, mount_q_cs: Option<[f32; 4]>) -> Result<SensorFusion> {
        SensorFusion::with_config(self.runtime_config(mount_q_cs)?)
            .map_err(|error| anyhow!("invalid navigation configuration: {error:?}"))
    }
}

#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GnssOutageConfig {
    pub count: usize,
    pub duration_s: f64,
    pub seed: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serialized_profile_retains_physical_noise_and_geometry() {
        let mut profile = FusionTuningConfig::default();
        profile.initialization.antenna_height_m = 1.2;
        profile.initialization.delay_s = 0.025;
        profile.initialization.min_start_speed_mps = 2.2;
        profile.noise.imu[0][0] = 4e-5;
        profile.pseudo_measurement_stride = 5;
        let serialized = serde_json::to_string(&profile).unwrap();
        let restored: FusionTuningConfig = serde_json::from_str(&serialized).unwrap();
        let config = restored.runtime_config(None).unwrap();
        assert_eq!(config.filter.noise.imu.intensity()[(0, 0)], 4e-5);
        assert_eq!(config.filter.pseudo_measurement_stride.get(), 5);
        assert_eq!(config.initialization.antenna_height_m, 1.2);
        assert_eq!(config.initialization.delay_s, 0.025);
        assert_eq!(config.initialization.min_start_speed_mps, 2.2);
    }

    #[test]
    fn serialized_profile_enables_compact_schmidt_turn() {
        let mut profile = FusionTuningConfig {
            schmidt_turn: Some(SchmidtTurnProfile {
                axis_std_rad: [0.04911165, 0.043211564],
                axis_correlation_s: [0.4227031, 1.0290558],
            }),
            ..Default::default()
        };
        profile.noise.gyro_turn[1][1] = 1.6878051e-5;
        let restored: FusionTuningConfig =
            serde_json::from_str(&serde_json::to_string(&profile).unwrap()).unwrap();
        let fusion = restored.create_filter(None).unwrap();
        let config = fusion.config();
        let model = config.filter.schmidt_turn.unwrap();
        assert!(model.direct_aperture);
        assert_eq!(
            model.axis_std_rad,
            profile.schmidt_turn.unwrap().axis_std_rad
        );
        assert_eq!(
            model.axis_correlation_s,
            profile.schmidt_turn.unwrap().axis_correlation_s
        );
        assert_eq!(
            config.filter.noise.gyro_turn.intensity()[(1, 1)],
            profile.noise.gyro_turn[1][1]
        );
    }

    #[test]
    fn invalid_noise_is_reported_instead_of_replaced_by_defaults() {
        let mut profile = FusionTuningConfig::default();
        profile.noise.gyro_turn[0][0] = -1.0;
        assert!(profile.create_filter(None).is_err());
    }
}
