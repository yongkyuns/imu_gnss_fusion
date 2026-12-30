//! Interval covariance forecast and physical observation assembly.
//! The numerical gate and joint correction are implemented by DenseConditioner.

#[cfg(feature = "schmidt-turn")]
use super::SchmidtTurnState;
use super::sources::{
    ApertureSources, LATENT_SOURCE_START, LatentQuadrature, add_block_noise, scale_sample_noise,
};
use super::{
    ConstraintValidity, FACTOR_COLUMNS, FORECAST_FACTOR_COLUMNS, FilterError, GnssObservation,
    IMU_FACTOR_COLUMNS, NavigationFilter, Observations, PendingCovariance,
};
use crate::navigation::dense::DenseCovariance;
use crate::navigation::dense::{DenseConditioner, DenseCorrection, write_forecast};
use crate::navigation::estimation::{MeasurementKind, ObservationBlock};
use crate::navigation::measurement;
use crate::navigation::prediction::Prediction;
use crate::navigation::state::NominalState;
use stack_algebra::Factor;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use stack_algebra::Float as _;
use stack_algebra::Matrix;

impl NavigationFilter {
    #[inline(never)]
    pub(super) fn flush_covariance(
        &self,
        batch: &PendingCovariance,
        candidate: &mut DenseCovariance,
        #[cfg(feature = "schmidt-turn")] turn_state: Option<&mut Option<SchmidtTurnState>>,
    ) -> Result<(), FilterError> {
        let prediction = batch.prediction()?;
        self.flush_covariance_prediction(&prediction, candidate)?;
        #[cfg(feature = "schmidt-turn")]
        if let Some(state) = turn_state {
            *state = state.map(|axis| axis.forecast(&prediction)).transpose()?;
        }
        Ok(())
    }

    // Keep the common-noise factor workspace separate from the interval and
    // pending-batch prediction frames on embedded targets.
    #[inline(never)]
    fn flush_covariance_prediction(
        &self,
        prediction: &Prediction,
        candidate: &mut DenseCovariance,
    ) -> Result<(), FilterError> {
        let white = self.config.noise.imu.factor();
        let mut factor = Factor::<21, FORECAST_FACTOR_COLUMNS>::zero();
        prediction.forecast_factors(&white, &mut factor);
        scale_sample_noise(&mut factor, 1.0 / prediction.dt.sqrt());
        let midpoint = prediction.state_at(prediction.dt * 0.5)?;
        let latent = LatentQuadrature::new(prediction, &midpoint, &self.config, None);
        latent.fill_error(prediction.dt, &mut factor);
        write_forecast(
            &self.covariance,
            &factor,
            LATENT_SOURCE_START + latent.columns(),
            candidate,
        )?;
        Ok(())
    }

    // Dispatch once while retaining the smaller factor capacity on IMU-only epochs.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn condition(
        &self,
        covariance: &DenseCovariance,
        prediction: &Prediction,
        observations: Observations,
        gnss_epoch_offset: Option<f32>,
        measured_aperture_s: f32,
        pseudo_valid_duration_s: [f32; 2],
        #[cfg(feature = "schmidt-turn")] direct_axis: Option<&SchmidtTurnState>,
    ) -> Result<DenseCorrection, FilterError> {
        if observations.gnss.is_some() {
            self.condition_with_capacity::<FACTOR_COLUMNS>(
                covariance,
                prediction,
                observations,
                gnss_epoch_offset,
                measured_aperture_s,
                pseudo_valid_duration_s,
                #[cfg(feature = "schmidt-turn")]
                direct_axis,
            )
        } else {
            self.condition_with_capacity::<IMU_FACTOR_COLUMNS>(
                covariance,
                prediction,
                observations,
                None,
                measured_aperture_s,
                pseudo_valid_duration_s,
                #[cfg(feature = "schmidt-turn")]
                direct_axis,
            )
        }
    }

    // Keep the larger receiver source factor out of the common IMU stack.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn condition_with_capacity<const C: usize>(
        &self,
        covariance: &DenseCovariance,
        prediction: &Prediction,
        observations: Observations,
        gnss_epoch_offset: Option<f32>,
        measured_aperture_s: f32,
        pseudo_valid_duration_s: [f32; 2],
        #[cfg(feature = "schmidt-turn")] direct_axis: Option<&SchmidtTurnState>,
    ) -> Result<DenseCorrection, FilterError> {
        #[cfg(feature = "schmidt-turn")]
        let axis_moments;
        let mut update =
            DenseConditioner::<C>::new(self.config.calibration.considered(), covariance);
        let white = self.config.noise.imu.factor();
        let mean_scale = 1.0 / measured_aperture_s.sqrt();
        prediction.forecast_factors(&white, &mut update.error);
        scale_sample_noise(&mut update.error, mean_scale);
        let midpoint = prediction.state_at(prediction.dt * 0.5)?;
        #[cfg(feature = "schmidt-turn")]
        {
            axis_moments = direct_axis.map(|state| {
                state.direct_moments(prediction, &midpoint, observations.constraints.gyro_turn)
            });
            update.turn_axis = axis_moments.as_ref();
        }
        let latent = LatentQuadrature::new(prediction, &midpoint, &self.config, gnss_epoch_offset);
        latent.fill_error(prediction.dt, &mut update.error);
        let rear_column = LATENT_SOURCE_START + latent.columns();
        let turn_column = rear_column
            + if observations.constraints.rear_axle {
                2
            } else {
                0
            };
        let receiver_column = turn_column
            + if observations.constraints.gyro_turn {
                2
            } else {
                0
            };
        update.columns = receiver_column + if observations.gnss.is_some() { 6 } else { 0 };
        debug_assert!(update.columns <= C);
        let sources = ApertureSources {
            white: &white,
            mean_scale,
            pseudo_valid_duration_s,
            latent: &latent,
            rear_column,
            turn_column,
            receiver_column,
        };
        if let (Some(gnss), Some(offset)) = (observations.gnss, gnss_epoch_offset) {
            self.condition_receiver(
                &mut update,
                prediction,
                &midpoint,
                &sources,
                gnss,
                offset,
                observations.constraints,
            )?;
        } else {
            self.condition_constraints(
                &mut update,
                prediction,
                &midpoint,
                &sources,
                observations.constraints,
            )?;
        }
        Ok(update.finish(rear_column)?)
    }

    // The receiver model is evaluated once. Build and gate one physical block
    // at a time; retain only its prepared innovations for subsequent blocks.
    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::op_ref)]
    fn condition_receiver<const C: usize>(
        &self,
        update: &mut DenseConditioner<'_, C>,
        prediction: &Prediction,
        midpoint: &NominalState,
        sources: &ApertureSources<'_>,
        gnss: GnssObservation,
        offset: f32,
        validity: ConstraintValidity,
    ) -> Result<(), FilterError> {
        let dense = prediction.dense(offset)?;
        let mut instantaneous =
            measurement::gnss_at_timestamp(&dense.state, prediction.input, &self.config.geometry);
        let mut model = Prediction::transport_gnss(&dense, &instantaneous);
        gnss.velocity_projection.apply(&mut model);
        gnss.velocity_projection.apply(&mut instantaneous);
        let local_h = instantaneous.h;

        let gates = self.config.gates.limits();
        let dimensions = gnss.velocity_projection.dimensions();
        let noise = gnss.covariance.factor();
        let mut velocity = ObservationBlock::<C, 3>::zero(dimensions);
        if dimensions != 0 {
            let projected = gnss.velocity_projection.matrix() * gnss.velocity_e.as_vector();
            for row in 0..dimensions {
                velocity.residual[row] = projected[row] - model.value[row + 3] as f32;
            }
            sources.fill_block(&mut velocity, &model, 3, &local_h, offset, false);
            add_block_noise(&mut velocity, &noise, 3, sources.receiver_column, 1.0);
            let gate = if dimensions == 2 {
                self.config.gates.gnss_horizontal_velocity
            } else {
                gates[MeasurementKind::GnssVelocity.index()]
            };
            update.update(&velocity, MeasurementKind::GnssVelocity, gate)?;
        }

        let mut position = ObservationBlock::<C, 3>::zero(3);
        for row in 0..3 {
            position.residual[row] = (gnss.position_e[row] - model.value[row]) as f32;
        }
        sources.fill_block(&mut position, &model, 0, &local_h, offset, false);
        add_block_noise(&mut position, &noise, 0, sources.receiver_column, 1.0);
        update.update(
            &position,
            MeasurementKind::GnssPosition,
            gates[MeasurementKind::GnssPosition.index()],
        )?;
        self.condition_constraints(update, prediction, midpoint, sources, validity)
    }

    #[inline(never)]
    fn condition_constraints<const C: usize>(
        &self,
        update: &mut DenseConditioner<'_, C>,
        prediction: &Prediction,
        midpoint: &NominalState,
        sources: &ApertureSources<'_>,
        validity: ConstraintValidity,
    ) -> Result<(), FilterError> {
        if !validity.rear_axle && !validity.gyro_turn {
            return Ok(());
        }
        let model = prediction.integrated_constraints_selected(
            &self.config.geometry,
            validity.rear_axle,
            validity.gyro_turn,
        );
        let local_h = if sources.latent.columns() != 0 {
            measurement::constraints_selected(
                midpoint,
                prediction.input,
                &self.config.geometry,
                validity.rear_axle,
                validity.gyro_turn,
            )
            .h
        } else {
            Matrix::zeros()
        };
        // A selected constraint average has independent covariance R/T.
        // Its residual is integrated over the raw aperture h, giving the
        // factor sqrt(h)*sqrt(h/T)*sqrt(R). Shared sources are unchanged.
        let scale = |family: usize| {
            prediction.dt.sqrt() * (prediction.dt / sources.pseudo_valid_duration_s[family]).sqrt()
        };
        let gates = self.config.gates.limits();

        // Reverse physical and scalar order matches the existing conditioner.
        let mut turn = ObservationBlock::<C, 2>::zero(if validity.gyro_turn { 2 } else { 0 });
        if validity.gyro_turn {
            for row in 0..2 {
                turn.residual[row] = -model.value[row + 2] as f32;
            }
            sources.fill_block(&mut turn, &model, 2, &local_h, prediction.dt, true);
            add_block_noise(
                &mut turn,
                &self.config.noise.gyro_turn.factor(),
                0,
                sources.turn_column,
                scale(1),
            );
            update.update(
                &turn,
                MeasurementKind::GyroTurn,
                gates[MeasurementKind::GyroTurn.index()],
            )?;
        }
        if validity.rear_axle {
            let mut rear = ObservationBlock::<C, 2>::zero(2);
            for row in 0..2 {
                rear.residual[row] = -model.value[row] as f32;
            }
            sources.fill_block(&mut rear, &model, 0, &local_h, prediction.dt, true);
            add_block_noise(
                &mut rear,
                &self.config.noise.rear_axle.factor(),
                0,
                sources.rear_column,
                scale(0),
            );
            update.update(
                &rear,
                MeasurementKind::RearAxleVelocity,
                gates[MeasurementKind::RearAxleVelocity.index()],
            )?;
        }
        Ok(())
    }
}
