//! Coupled attitude, car course and lever-arm geometry, including derivatives.
//!
//! The fixed-point solve matches the integrated specific force to GNSS velocity
//! change. Antenna and rear-axle velocities depend on the same attitude and
//! mounting estimate, so the geometry and orientation are solved together.
use super::*;

/// Immutable data for one matched IMU/GNSS alignment interval.
pub(super) struct AlignmentGeometry<'a> {
    pub alignment: &'a MotionAlignment,
    pub last: GnssObservation,
    pub time: f32,
    pub earth: Rotation<Ecef, Ecef>,
    pub earth0: Rotation<Ecef, Ecef>,
    pub q_en: Rotation<Ecef, Ned>,
    pub j_angle: Mat3,
    pub j_force: Mat3,
}

/// A nominal attitude/course estimate and the geometry needed to differentiate it.
pub(super) struct AlignmentEstimate {
    pub state: NominalState,
    pub rotation: Mat3,
    // TRIAD second vector in the original sensor frame and ECEF, respectively.
    pub alpha: Vector3<Sensor>,
    pub beta: Vector3<Ecef>,
    pub up: Vector3<Ecef>,
    pub rear_velocity_n: Vector3<Ned>,
    pub antenna_acceleration0: Vector3<Ecef>,
    pub antenna_acceleration1: Vector3<Ecef>,
    q_ec0: Rotation<Ecef, Car>,
    q_ec_origin: Rotation<Ecef, Car>,
    q_es0: Rotation<Ecef, Sensor>,
    q_ec1: Rotation<Ecef, Car>,
    antenna0: Vector3<Ecef>,
    antenna_origin: Vector3<Ecef>,
    antenna1: Vector3<Ecef>,
    rear1: Vector3<Ecef>,
    rate_e: Vector3<Ecef>,
    rate0_e: Vector3<Ecef>,
    gamma0: Mat3,
    gamma1: Mat3,
    gamma_origin: Mat3,
    earth_derivative: Mat3,
    relative_transport: Mat3,
    relative_bias_jacobian: Mat3,
    base_transport: Mat3,
    base_bias_jacobian: Mat3,
}

/// Perturbation induced by one independent physical noise source or prior.
#[derive(Default)]
pub(super) struct NoiseDirection {
    pub relative: Vector3<Sensor>,
    pub base_relative: Vector3<Sensor>,
    pub integral: Vector3<Sensor>,
    pub quiet_force: Vector3<Sensor>,
    pub gyro: Vector3<Sensor>,
    pub base_gyro: Vector3<Sensor>,
    pub origin_position: Vector3<Ecef>,
    pub p0: Vector3<Ecef>,
    pub v0: Vector3<Ecef>,
    pub p1: Vector3<Ecef>,
    pub v1: Vector3<Ecef>,
    pub car_tilt_n: Vector<2>,
    pub mount: Vector3<Car>,
    pub height: f32,
    pub rear: f32,
}

/// Derivative of the fixed-point map and the resulting navigation quantities.
pub(super) struct AlignmentDerivative {
    pub fixed_point: Vector<4>,
    pub position: Vector3<Ecef>,
    pub velocity: Vector3<Ecef>,
    pub attitude: Vector3<Ecef>,
    pub mounting: Vector3<Car>,
    pub earth_bias: Vector3<Sensor>,
}

impl<'a> AlignmentGeometry<'a> {
    pub fn new(
        alignment: &'a MotionAlignment,
        last: GnssObservation,
    ) -> Result<Self, InitializationError> {
        let time = (alignment.epoch_s - alignment.start_s) as f32;
        let elapsed = (alignment.epoch_s - alignment.origin_s) as f32;
        let baseline = (alignment.start_s - alignment.origin_s) as f32;
        let earth = Rotation::from_rotation_vector(EARTH_RATE * elapsed)
            .ok_or(InitializationError::InvalidObservation)?;
        let earth0 = Rotation::from_rotation_vector(EARTH_RATE * baseline)
            .ok_or(InitializationError::InvalidObservation)?;
        let lla =
            ecef_to_geodetic(last.position_e).ok_or(InitializationError::InvalidObservation)?;
        let q_en = ned_to_ecef(lla[0], lla[1]).ok_or(InitializationError::InvalidObservation)?;
        Ok(Self {
            alignment,
            last,
            time,
            earth,
            earth0,
            q_en,
            j_angle: alignment
                .gyro_sensitivity
                .block_at::<3, 3, 0, 0>()
                .to_matrix(),
            j_force: alignment
                .gyro_sensitivity
                .block_at::<3, 3, 3, 0>()
                .to_matrix(),
        })
    }

    /// Iterate the sensor attitude (TRIAD) and car course until both agree
    /// with the lever-arm-corrected velocities. No solution means insufficient
    /// motion or failure to converge, not a fabricated heading.
    pub fn solve_alignment(&self) -> Result<Option<AlignmentEstimate>, InitializationError> {
        let a = self.alignment;
        let (g0, _) = gravity(a.first.position_e);
        let (g1, _) = gravity(self.last.position_e);
        let (g_origin, _) = gravity(a.origin.position_e);
        let beta = self.velocity_change(a.first.velocity_e, self.last.velocity_e, g0, g1);
        let Some(mut rotation) = triad_rotation(
            a.quiet_force.as_vector(),
            a.integral.as_vector(),
            (-g_origin).as_vector(),
            beta.as_vector(),
        ) else {
            return Ok(None);
        };
        let velocity_n = self.q_en.inverse() * self.last.velocity_e;
        let Some(mut course) = self.course_from_velocity(velocity_n) else {
            return Ok(None);
        };
        // Four unknown coordinates; insufficient or ambiguous motion returns no prior.
        for _ in 0..12 {
            let candidate = self.estimate_geometry(rotation, course)?;
            let Some(next_rotation) = triad_rotation(
                a.quiet_force.as_vector(),
                candidate.alpha.as_vector(),
                candidate.up.as_vector(),
                candidate.beta.as_vector(),
            ) else {
                return Ok(None);
            };
            let Some(next_course) = self.course_from_velocity(candidate.rear_velocity_n) else {
                return Ok(None);
            };
            let rotation_change = (next_rotation - rotation)
                .iter()
                .map(|value| value.abs())
                .fold(0., f32::max);
            let (course_sine, course_cosine) = (next_course - course).sin_cos();
            let course_change = course_sine.atan2(course_cosine).abs();
            rotation = next_rotation;
            course = next_course;
            if rotation_change <= 64. * f32::EPSILON && course_change <= 64. * f32::EPSILON {
                return self.estimate_geometry(rotation, course).map(Some);
            }
        }
        Ok(None)
    }

    /// Construct the navigation state and velocity references for a trial
    /// original sensor attitude and current car course.
    fn estimate_geometry(
        &self,
        rotation: Mat3,
        course: f32,
    ) -> Result<AlignmentEstimate, InitializationError> {
        let a = self.alignment;
        let config = a.config;
        let q_es0 = Rotation::<Ecef, Sensor>::from_matrix(rotation)
            .ok_or(InitializationError::InvalidObservation)?;
        let earth_s = if config.filter.calibration.gyro_correction {
            Vector3::<Sensor>::from_vector(rotation.T() * EARTH_RATE.as_vector())
        } else {
            Vector3::default()
        };
        let earth_derivative = if config.filter.calibration.gyro_correction {
            rotation.T() * skew(EARTH_RATE.as_vector())
        } else {
            Mat3::zeros()
        };
        let angle = self.j_angle * earth_s.as_vector();
        let correction =
            Rotation::<Sensor, Sensor>::from_rotation_vector(Vector3::from_vector(angle))
                .ok_or(InitializationError::InvalidObservation)?;
        let relative = correction * a.relative;
        let relative_transport = correction.matrix();
        let relative_bias_jacobian = left_jacobian(&angle) * self.j_angle;
        let q_es = self.earth.inverse() * q_es0 * relative;
        let q_ec1 = match config.initialization.mount_mode {
            MountMode::Auto => {
                self.q_en
                    * Rotation::<Ned, Car>::from_rotation_vector(Vector3::new(0., 0., course))
                        .ok_or(InitializationError::InvalidObservation)?
            }
            MountMode::Manual(q) => q_es * q.inverse(),
        };
        let q_cs = match config.initialization.mount_mode {
            MountMode::Auto => q_ec1.inverse() * q_es,
            MountMode::Manual(q) => q,
        };
        let q_ec_origin = q_es0 * q_cs.inverse();
        let base_angle = a.base_gyro_sensitivity * earth_s.as_vector();
        let base_correction =
            Rotation::<Sensor, Sensor>::from_rotation_vector(Vector3::from_vector(base_angle))
                .ok_or(InitializationError::InvalidObservation)?;
        let base_relative = base_correction * a.base_relative;
        let base_transport = base_correction.matrix();
        let base_bias_jacobian = left_jacobian(&base_angle) * a.base_gyro_sensitivity;
        let q_es0 = self.earth0.inverse() * q_es0 * base_relative;
        let q_ec0 = q_es0 * q_cs.inverse();
        let mut antenna_c = config.filter.geometry.antenna_fixed_car;
        antenna_c.z -= config.initialization.antenna_height_m;
        let mut rear_c = config.filter.geometry.rear_fixed_car;
        rear_c.x -= config.initialization.rear_axle_distance_m;
        let antenna0 = q_ec0 * antenna_c;
        let antenna_origin = q_ec_origin * antenna_c;
        let antenna1 = q_ec1 * antenna_c;
        let rear1 = q_ec1 * rear_c;
        let p0 = a.first.position_e - antenna0.cast::<f64>();
        let p1 = self.last.position_e - antenna1.cast::<f64>();
        let p_origin = a.origin.position_e - antenna_origin.cast::<f64>();
        let gyro_bias = a.gyro_correction + earth_s;
        let rate_e = q_es * (a.last_input.angular_rate + gyro_bias) - EARTH_RATE;
        let velocity1 = self.last.velocity_e - rate_e.cross(&antenna1);
        let rate0_e = q_es0 * (a.base_input.angular_rate + gyro_bias) - EARTH_RATE;
        let velocity0 = a.first.velocity_e - rate0_e.cross(&antenna0);
        let rear_velocity = self.last.velocity_e + rate_e.cross(&(rear1 - antenna1));
        let (g0, gamma0) = gravity(p0);
        let (g1, gamma1) = gravity(p1);
        let (g_origin, gamma_origin) = gravity(p_origin);
        let beta = self.velocity_change(velocity0, velocity1, g0, g1);
        let alpha = a.integral + Vector3::from_vector(self.j_force * earth_s.as_vector());
        let acceleration0 =
            g0 + q_es0 * a.base_input.specific_force - EARTH_RATE.cross(&velocity0) * 2.;
        let acceleration1 =
            g1 + q_es * a.last_input.specific_force - EARTH_RATE.cross(&velocity1) * 2.;
        let rate_derivative = -EARTH_RATE.cross(&rate_e);
        let antenna_acceleration1 = acceleration1
            + (rate_derivative.cross(&antenna1) + rate_e.cross(&rate_e.cross(&antenna1)));
        let antenna_acceleration0 = acceleration0
            + ((-EARTH_RATE.cross(&rate0_e)).cross(&antenna0)
                + rate0_e.cross(&rate0_e.cross(&antenna0)));
        let state = NominalState {
            x_e: p1,
            v_e: velocity1,
            q_es,
            b_f: Vector3::default(),
            b_omega: gyro_bias,
            q_cs,
            delay_s: config.initialization.delay_s,
            height_m: config.initialization.antenna_height_m,
            rear_distance_m: config.initialization.rear_axle_distance_m,
        };
        Ok(AlignmentEstimate {
            state,
            rotation,
            alpha,
            beta,
            up: -g_origin,
            rear_velocity_n: self.q_en.inverse() * rear_velocity,
            antenna_acceleration0,
            antenna_acceleration1,
            q_ec0,
            q_ec_origin,
            q_es0,
            q_ec1,
            antenna0,
            antenna_origin,
            antenna1,
            rear1,
            rate_e,
            rate0_e,
            gamma0,
            gamma1,
            gamma_origin,
            earth_derivative,
            relative_transport,
            relative_bias_jacobian,
            base_transport,
            base_bias_jacobian,
        })
    }

    fn velocity_change(
        &self,
        v0: Vector3<Ecef>,
        v1: Vector3<Ecef>,
        g0: Vector3<Ecef>,
        g1: Vector3<Ecef>,
    ) -> Vector3<Ecef> {
        (self.earth * v1 - self.earth0 * v0)
            - (self.earth0 * (g0 - EARTH_RATE.cross(&v0))
                + self.earth * (g1 - EARTH_RATE.cross(&v1)))
                * (0.5 * self.time)
    }

    /// Differentiate the same geometry and TRIAD/course map along one input
    /// perturbation, retaining correlations between the resulting quantities.
    pub fn differentiate(
        &self,
        c: &AlignmentEstimate,
        parameters: Vector<4>,
        s: &NoiseDirection,
    ) -> Result<AlignmentDerivative, InitializationError> {
        let dr = Vector3::<Ecef>::from_vector(*parameters.segment_at::<3, 0>());
        let earth_bias = Vector3::<Sensor>::from_vector(c.earth_derivative * dr.as_vector());
        let relative = c.relative_transport * s.relative.as_vector()
            + c.relative_bias_jacobian * earth_bias.as_vector();
        let attitude = self.earth.inverse() * (dr + Vector3::from_vector(c.rotation * relative));
        let car1 = match self.alignment.config.initialization.mount_mode {
            MountMode::Auto => {
                self.q_en * Vector3::new(s.car_tilt_n.x, s.car_tilt_n.y, parameters.w)
            }
            MountMode::Manual(_) => attitude - c.q_ec1 * s.mount,
        };
        let mounting = c.q_ec1.inverse() * (attitude - car1);
        let base_relative = c.base_transport * s.base_relative.as_vector()
            + c.base_bias_jacobian * earth_bias.as_vector();
        let base_attitude =
            self.earth0.inverse() * (dr + Vector3::from_vector(c.rotation * base_relative));
        let car0 = base_attitude - c.q_ec0 * mounting;
        let car_origin = dr - c.q_ec_origin * mounting;
        let da0 = car0.cross(&c.antenna0) + c.q_ec0 * Vector3::new(0., 0., -s.height);
        let da1 = car1.cross(&c.antenna1) + c.q_ec1 * Vector3::new(0., 0., -s.height);
        let da_origin =
            car_origin.cross(&c.antenna_origin) + c.q_ec_origin * Vector3::new(0., 0., -s.height);
        let drr = car1.cross(&c.rear1) + c.q_ec1 * Vector3::new(-s.rear, 0., 0.);
        let rate = attitude.cross(&(c.rate_e + EARTH_RATE)) + c.state.q_es * (s.gyro + earth_bias);
        let position0 = s.p0 - da0;
        let position_origin = s.origin_position - da_origin;
        let position = s.p1 - da1;
        let velocity = s.v1 - (rate.cross(&c.antenna1) + c.rate_e.cross(&da1));
        let rate0 =
            base_attitude.cross(&(c.rate0_e + EARTH_RATE)) + c.q_es0 * (s.base_gyro + earth_bias);
        let velocity0 = s.v0 - (rate0.cross(&c.antenna0) + c.rate0_e.cross(&da0));
        let rear_velocity =
            s.v1 + (rate.cross(&(c.rear1 - c.antenna1)) + c.rate_e.cross(&(drr - da1)));
        let beta = self.velocity_change(
            velocity0,
            velocity,
            Vector3::from_vector(c.gamma0 * position0.as_vector()),
            Vector3::from_vector(c.gamma1 * position.as_vector()),
        );
        let up = -(c.gamma_origin * position_origin.as_vector());
        let alpha = s.integral.as_vector() + self.j_force * earth_bias.as_vector();
        let next_rotation = triad_rotation_direction(
            self.alignment.quiet_force.as_vector(),
            c.alpha.as_vector(),
            c.up.as_vector(),
            c.beta.as_vector(),
            s.quiet_force.as_vector(),
            &alpha,
            &up,
            beta.as_vector(),
        )
        .ok_or(InitializationError::InvalidObservation)?;
        let next_course = if matches!(
            self.alignment.config.initialization.mount_mode,
            MountMode::Auto
        ) {
            let dv = self.q_en.inverse() * rear_velocity;
            let v = c.rear_velocity_n;
            (-v.y * dv.x + v.x * dv.y) / (v.x * v.x + v.y * v.y)
        } else {
            0.
        };
        Ok(AlignmentDerivative {
            fixed_point: Vector::from_array([
                next_rotation.x,
                next_rotation.y,
                next_rotation.z,
                next_course,
            ]),
            position,
            velocity,
            attitude,
            mounting,
            earth_bias,
        })
    }

    /// Invert I - dF/dx for the four coupled attitude/course coordinates.
    /// A singular matrix means the alignment sensitivity is not identifiable.
    pub fn fixed_point_inverse(
        &self,
        candidate: &AlignmentEstimate,
    ) -> Result<Option<Matrix<4, 4>>, InitializationError> {
        let mut matrix = Matrix::<4, 4>::eye();
        for k in 0..4 {
            let mut direction = Vector::zeros();
            direction[k] = 1.;
            let output = self
                .differentiate(candidate, direction, &NoiseDirection::default())?
                .fixed_point;
            for r in 0..4 {
                matrix[(r, k)] -= output[r];
            }
        }
        Ok(matrix.try_inverse().ok())
    }

    fn course_from_velocity(&self, velocity_n: Vector3<Ned>) -> Option<f32> {
        if matches!(
            self.alignment.config.initialization.mount_mode,
            MountMode::Manual(_)
        ) {
            return Some(0.);
        }
        let speed_squared = velocity_n.x * velocity_n.x + velocity_n.y * velocity_n.y;
        if !speed_squared.is_finite() || speed_squared <= 0. {
            return None;
        }
        Some(
            velocity_n.y.atan2(velocity_n.x)
                + match self
                    .alignment
                    .config
                    .initialization
                    .initial_travel_direction
                {
                    InitialTravelDirection::Forward => 0.,
                    InitialTravelDirection::Reverse => core::f32::consts::PI,
                },
        )
    }
}
