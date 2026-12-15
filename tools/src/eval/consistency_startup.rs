//! Automatic startup through the public streaming API. Truth is used only to
//! generate physical measurements and score published states, never to seed it.

use super::*;
use sensor_fusion::navigation::geodetic;
use sensor_fusion::{GnssSample, ImuSample, SensorFusion, Update, VelocityMode};

/// Availability and readiness events for one independently generated stream.
/// Available-state statistics remain conditional on initialization succeeding.
#[derive(Clone, Debug, Default, Serialize)]
pub struct StartupEvents {
    pub initialization_epoch_s: Option<f64>,
    pub mount_ready_epoch_s: Option<f64>,
    pub final_navigation_available: bool,
    /// The runtime drops these receiver fixes and can continue on the next call.
    pub rejected_inputs: Vec<StartupInputRejection>,
}

#[derive(Clone, Debug, Serialize)]
pub struct StartupInputRejection {
    /// Epoch of the API input/final-drain call detecting the rejection, not
    /// necessarily the rejected receiver fix's acquisition or receipt epoch.
    pub input_epoch_s: f64,
    pub reason: &'static str,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run(
    settings: &ConsistencyConfig,
    config: FilterConfig,
    inputs: &[ImuInput],
    epochs: &[u16],
    accumulators: &mut [ConsistencyAccumulator],
    car_accumulators: &mut [CarAttitudeAccumulator],
    checkpoint_nis: &mut [[PointwiseNisAccumulator; 4]],
    innovations: &mut [InnovationAccumulator; 4],
    timing_rejections: &mut usize,
    rng: &mut StdRng,
    events: &mut StartupEvents,
) -> std::result::Result<(), (f64, String)> {
    if inputs.is_empty()
        || epochs.len() != accumulators.len()
        || epochs.len() != car_accumulators.len()
        || epochs.len() != checkpoint_nis.len()
    {
        return Err((0.0, "invalid startup input/checkpoint dimensions".into()));
    }
    let mut runtime_config = sensor_fusion::Config {
        filter: config,
        ..sensor_fusion::Config::default()
    };
    runtime_config.timing.buffer_latency_s = 0.1;
    // Approximate installation priors, chosen independently of the truth
    // constants. Automatic mount/yaw acquisition and zero sensor-correction
    // means are the production defaults; no true initial attitude is supplied.
    runtime_config.initialization.antenna_height_m = 1.5;
    runtime_config.initialization.rear_axle_distance_m = 1.25;
    runtime_config.initialization.delay_s = 0.0;
    let mut fusion = SensorFusion::with_config(runtime_config)
        .map_err(|e| (0.0, format!("startup construction: {e:?}")))?;
    let mut scored = vec![false; epochs.len()];

    let mut record = |fusion: &SensorFusion, report: Option<&StepReport>| {
        if let Some(report) = report {
            *timing_rejections += usize::from(report.timing_rejected);
            for (block, accumulator) in innovations.iter_mut().enumerate() {
                accumulator.observe(report, block);
            }
        }
        let Some(filter) = fusion.navigation() else {
            return Ok::<(), (f64, String)>(());
        };
        let epoch = filter.epoch_s();
        if events.initialization_epoch_s.is_none() {
            // Delayed fixes arrive after their IMU aperture, so this is normally
            // captured immediately after process_gnss, before any core step.
            // The public elapsed-time metric also covers initialization during
            // an IMU call that releases its first buffered interval.
            events.initialization_epoch_s =
                Some(epoch - f64::from(fusion.health().metrics.post_init_time_s));
        }
        if events.mount_ready_epoch_s.is_none() && fusion.mount_ready() {
            events.mount_ready_epoch_s = Some(epoch);
        }
        if let Some(index) = epochs
            .iter()
            .position(|t| (f64::from(*t) - epoch).abs() < 1e-9)
            && !scored[index]
        {
            // Retain the innovation even if state/covariance scoring fails.
            if let Some(report) = report {
                observe_checkpoint_nis(report, &mut checkpoint_nis[index]);
            }
            let snapshot = fusion
                .navigation_snapshot()
                .map_err(|e| (epoch, format!("startup snapshot: {e:?}")))?
                .ok_or_else(|| (epoch, "startup state disappeared".into()))?;
            let truth = truth_state(
                Scenario::Startup,
                epoch,
                settings.roll_pitch_amplitude_scale,
            );
            score(&snapshot, &truth, &mut accumulators[index])
                .map_err(|e| (epoch, format!("startup covariance: {e}")))?;
            car_accumulators[index]
                .observe(&snapshot, &truth)
                .map_err(|e| (epoch, format!("startup car attitude: {e}")))?;
            scored[index] = true;
        }
        Ok(())
    };

    let hz = usize::from(settings.imu_hz);
    let dt = 1.0 / f64::from(settings.imu_hz);
    let white_scales = settings
        .imu_white_noise_family
        .scales(settings.physical_imu_scale(Scenario::Startup));
    let mut gnss_rng = StdRng::seed_from_u64(rng.random());
    let first = noisy_input(inputs[0], dt, white_scales, rng);
    // Establish the first interval boundary. This packet is not integrated as
    // an additional aperture and does not provide a known initial state.
    check_update(
        fusion.process_imu(imu_sample(0.0, first)),
        0.0,
        &mut events.rejected_inputs,
    )?;
    let mut receiver_error = [0.0; 6];
    let mut pending_fix: Option<(f64, GnssSample)> = None;
    for (i, ideal) in inputs.iter().enumerate() {
        let end = (i + 1) as f64 / f64::from(settings.imu_hz);
        // Receiver delivery latency is independent of its acquisition-clock
        // offset. Process packets in arrival order, ahead of an IMU on ties.
        if pending_fix
            .as_ref()
            .is_some_and(|(receipt, _)| *receipt <= end)
        {
            let (receipt, fix) = pending_fix.take().unwrap();
            check_update(
                fusion.process_gnss(fix),
                receipt,
                &mut events.rejected_inputs,
            )?;
            record(&fusion, None)?;
        }
        if (i + 1) % (hz / 2) == 0 {
            let physical_epoch = end - settings.gnss_phase();
            let observation = gnss_observation(
                Scenario::Startup,
                physical_epoch,
                settings,
                &mut gnss_rng,
                &mut receiver_error,
            )
            .map_err(|e| (end, e.to_string()))?;
            let fix = streaming_fix(observation).map_err(|reason| (end, reason))?;
            if pending_fix.is_some() {
                return Err((end, "receiver delivery queue overlap".into()));
            }
            pending_fix = Some((physical_epoch + 0.05, fix));
        }
        let input = noisy_input(*ideal, dt, white_scales, rng);
        let mut observer_error = None;
        let update = fusion.process_imu_with_observer(imu_sample(end, input), |fusion, report| {
            if observer_error.is_none() {
                observer_error = record(fusion, Some(report)).err();
            }
        });
        check_update(update, end, &mut events.rejected_inputs)?;
        if let Some(error) = observer_error {
            return Err(error);
        }
        record(&fusion, None)?;
    }
    if let Some((receipt, fix)) = pending_fix {
        check_update(
            fusion.process_gnss(fix),
            receipt,
            &mut events.rejected_inputs,
        )?;
        record(&fusion, None)?;
    }
    // An uninitialized run has no navigation intervals to drain. Its missing
    // checkpoints and unavailable final state remain explicit in the report.
    if fusion.navigation().is_some() {
        loop {
            let mut observer_error = None;
            let update = fusion.end_trip_with_observer(|fusion, report| {
                if observer_error.is_none() {
                    observer_error = record(fusion, Some(report)).err();
                }
            });
            let end = inputs.len() as f64 / f64::from(settings.imu_hz);
            let retry = check_update(update, end, &mut events.rejected_inputs)?;
            if let Some(error) = observer_error {
                return Err(error);
            }
            record(&fusion, None)?;
            // A recoverable late-fix event pops that fix but leaves the IMU
            // aperture queued. Drain again, just as the next IMU call would.
            if !retry {
                break;
            }
        }
    }
    events.final_navigation_available = fusion.navigation().is_some();
    Ok(())
}

fn check_update(
    update: Update,
    receipt_s: f64,
    rejected: &mut Vec<StartupInputRejection>,
) -> std::result::Result<bool, (f64, String)> {
    match update.error {
        None => Ok(false),
        Some(sensor_fusion::RuntimeError::ObservationTooLate) => {
            rejected.push(StartupInputRejection {
                input_epoch_s: receipt_s,
                reason: "observation_too_late",
            });
            Ok(true)
        }
        Some(error) => Err((receipt_s, format!("startup streaming input: {error:?}"))),
    }
}

fn noisy_input(input: ImuInput, dt: f64, white_scales: [f64; 6], rng: &mut StdRng) -> ImuInput {
    add_imu_noise(input, dt, white_scales, ACCEL_BIAS, GYRO_BIAS, rng)
}

fn imu_sample(t_s: f64, input: ImuInput) -> ImuSample {
    ImuSample {
        t_s,
        gyro_radps: input.angular_rate,
        accel_mps2: input.specific_force,
    }
}

/// The streaming API accepts diagonal position covariance in local NED and a
/// complete velocity covariance. Startup generates isotropic ECEF position
/// noise so that this coordinate conversion preserves the specified likelihood.
fn streaming_fix(observation: GnssObservation) -> std::result::Result<GnssSample, String> {
    let velocity_mode = match observation.velocity_projection {
        VelocityProjection::Ecef => VelocityMode::ThreeDimensional,
        VelocityProjection::Unavailable => VelocityMode::Unavailable,
        VelocityProjection::HorizontalNed(_) => {
            return Err("synthetic startup requires ECEF or unavailable velocity".into());
        }
    };
    let position = geodetic::ecef_to_geodetic(observation.position_e)
        .ok_or_else(|| "invalid synthetic receiver position".to_owned())?;
    let q_en = geodetic::ned_to_ecef(position[0], position[1])
        .ok_or_else(|| "invalid synthetic receiver frame".to_owned())?;
    let c_ne = q_en.inverse().matrix();
    let covariance = observation.covariance.covariance();
    let position_variance = covariance[(0, 0)];
    for i in 0..3 {
        for j in 0..6 {
            let expected = if i == j { position_variance } else { 0.0 };
            if (covariance[(i, j)] - expected).abs() > 1e-6 * position_variance {
                return Err("startup requires isotropic independent position covariance".into());
            }
        }
    }
    let rotation = c_ne.cast::<f64>();
    let rotated = rotation
        * covariance
            .block_at::<3, 3, 3, 3>()
            .to_matrix()
            .cast::<f64>()
        * rotation.T();
    // Receiver input requires exact symmetry. Round each mathematically equal
    // pair once at the f64-to-f32 boundary, without changing its eigenvalues by
    // adding any diagonal floor or process noise.
    let velocity_covariance = Matrix::<3, 3>::from_fn(|i, j| rotated[(i.min(j), i.max(j))] as f32);
    Ok(GnssSample {
        t_s: observation.stamp_s,
        lat_deg: position[0].to_degrees(),
        lon_deg: position[1].to_degrees(),
        height_m: position[2],
        vel_ned_mps: Vector3::from_vector(c_ne * observation.velocity_e.as_vector()),
        velocity_mode,
        pos_std_m: Vector::from_array([position_variance.sqrt(); 3]),
        vel_std_mps: Vector::from_fn(|i, _| velocity_covariance[(i, i)].sqrt()),
        velocity_covariance_ned: Some(velocity_covariance),
        heading_rad: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_position_only_preserves_unavailable_velocity_mode() {
        let settings = ConsistencyConfig {
            use_gnss_velocity: false,
            ..ConsistencyConfig::default()
        };
        let mut rng = StdRng::seed_from_u64(1);
        let observation =
            gnss_observation(Scenario::Startup, 0.495, &settings, &mut rng, &mut [0.0; 6]).unwrap();
        let sample = streaming_fix(observation).unwrap();
        assert_eq!(sample.velocity_mode, VelocityMode::Unavailable);
        let mut fusion = SensorFusion::new();
        assert!(fusion.process_gnss(sample).error.is_none());
    }

    #[test]
    fn streaming_receiver_covariance_is_exactly_symmetric_after_rotation() {
        let settings = ConsistencyConfig::default();
        let mut rng = StdRng::seed_from_u64(1);
        let observation =
            gnss_observation(Scenario::Startup, 0.495, &settings, &mut rng, &mut [0.0; 6]).unwrap();
        let sample = streaming_fix(observation).unwrap();
        let covariance = sample.velocity_covariance_ned.unwrap();
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(covariance[(i, j)], covariance[(j, i)]);
            }
        }
        let _ = Udu::from_covariance(&covariance).unwrap();
        let mut fusion = SensorFusion::new();
        assert!(fusion.process_gnss(sample).error.is_none());
    }
}
