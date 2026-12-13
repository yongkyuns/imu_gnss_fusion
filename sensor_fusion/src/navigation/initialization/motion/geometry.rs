//! Coupled coarse attitude and lever geometry, with analytic directions.
use super::*;

pub(super) struct Problem<'a> {
    pub alignment: &'a MotionAlignment,
    pub last: GnssObservation,
    pub time: f32,
    pub earth: Rotation<Ecef, Ecef>,
    pub earth0: Rotation<Ecef, Ecef>,
    pub q_en: Rotation<Ecef, Ned>,
    pub j_angle: Mat3,
    pub j_force: Mat3,
}

pub(super) struct Candidate {
    pub state: NominalState,
    pub rotation: Mat3,
    pub alpha: [f32; 3],
    pub beta: [f32; 3],
    pub up: [f32; 3],
    pub rear_velocity_n: [f32; 3],
    pub antenna_acceleration0: [f32; 3],
    pub antenna_acceleration1: [f32; 3],
    q_ec0: Rotation<Ecef, Car>,
    q_ec_origin: Rotation<Ecef, Car>,
    q_es0: Rotation<Ecef, Sensor>,
    q_ec1: Rotation<Ecef, Car>,
    antenna0: [f32; 3],
    antenna_origin: [f32; 3],
    antenna1: [f32; 3],
    rear1: [f32; 3],
    rate_e: [f32; 3],
    rate0_e: [f32; 3],
    gamma0: Mat3,
    gamma1: Mat3,
    gamma_origin: Mat3,
    earth_derivative: Mat3,
    relative_transport: Mat3,
    relative_bias_jacobian: Mat3,
    base_transport: Mat3,
    base_bias_jacobian: Mat3,
}

#[derive(Default)]
pub(super) struct Source {
    pub relative: [f32; 3],
    pub base_relative: [f32; 3],
    pub integral: [f32; 3],
    pub quiet_force: [f32; 3],
    pub gyro: [f32; 3],
    pub base_gyro: [f32; 3],
    pub origin_position: [f32; 3],
    pub p0: [f32; 3],
    pub v0: [f32; 3],
    pub p1: [f32; 3],
    pub v1: [f32; 3],
    pub car_tilt_n: [f32; 2],
    pub mount: [f32; 3],
    pub height: f32,
    pub rear: f32,
}

pub(super) struct Direction {
    pub fixed_point: [f32; 4],
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    pub attitude: [f32; 3],
    pub mounting: [f32; 3],
    pub earth_bias: [f32; 3],
}

impl<'a> Problem<'a> {
    pub fn new(
        alignment: &'a MotionAlignment,
        last: GnssObservation,
    ) -> Result<Self, InitializationError> {
        let time = (alignment.epoch_s - alignment.start_s) as f32;
        let elapsed = (alignment.epoch_s - alignment.origin_s) as f32;
        let baseline = (alignment.start_s - alignment.origin_s) as f32;
        let earth = Rotation::new(rotation_vector_quaternion(EARTH_RATE.map(|v| v * elapsed)))
            .ok_or(InitializationError::InvalidObservation)?;
        let earth0 = Rotation::new(rotation_vector_quaternion(EARTH_RATE.map(|v| v * baseline)))
            .ok_or(InitializationError::InvalidObservation)?;
        let lla = ecef_to_geodetic(Position::new(last.position_e))
            .ok_or(InitializationError::InvalidObservation)?;
        let q_en = ned_to_ecef(lla[0], lla[1]).ok_or(InitializationError::InvalidObservation)?;
        Ok(Self {
            alignment,
            last,
            time,
            earth,
            earth0,
            q_en,
            j_angle: core::array::from_fn(|r| alignment.gyro_sensitivity[r]),
            j_force: core::array::from_fn(|r| alignment.gyro_sensitivity[3 + r]),
        })
    }

    pub fn solve(&self) -> Result<Option<Candidate>, InitializationError> {
        let a = self.alignment;
        let (g0, _) = gravity(a.first.position_e);
        let (g1, _) = gravity(self.last.position_e);
        let (g_origin, _) = gravity(a.origin.position_e);
        let beta = self.velocity_change(a.first.velocity_e, self.last.velocity_e, g0, g1);
        let Some(mut rotation) = triad(a.quiet_force, a.integral, g_origin.map(|v| -v), beta)
        else {
            return Ok(None);
        };
        let velocity_n = self
            .q_en
            .inverse()
            .rotate(Vector3::new(self.last.velocity_e))
            .components;
        let Some(mut course) = self.course(velocity_n) else {
            return Ok(None);
        };
        // Four unknown coordinates; insufficient or ambiguous motion returns no prior.
        for _ in 0..12 {
            let candidate = self.evaluate(rotation, course)?;
            let Some(next_rotation) =
                triad(a.quiet_force, candidate.alpha, candidate.up, candidate.beta)
            else {
                return Ok(None);
            };
            let Some(next_course) = self.course(candidate.rear_velocity_n) else {
                return Ok(None);
            };
            let rotation_change = (0..3)
                .flat_map(|r| (0..3).map(move |k| (next_rotation[r][k] - rotation[r][k]).abs()))
                .fold(0., f32::max);
            let course_change = libm::atan2f(
                libm::sinf(next_course - course),
                libm::cosf(next_course - course),
            )
            .abs();
            rotation = next_rotation;
            course = next_course;
            if rotation_change <= 64. * f32::EPSILON && course_change <= 64. * f32::EPSILON {
                return self.evaluate(rotation, course).map(Some);
            }
        }
        Ok(None)
    }

    pub fn evaluate(&self, rotation: Mat3, course: f32) -> Result<Candidate, InitializationError> {
        let a = self.alignment;
        let config = a.config;
        let q_es0 = Rotation::<Ecef, Sensor>::from_matrix(rotation)
            .ok_or(InitializationError::InvalidObservation)?;
        let earth_s = if config.filter.calibration.gyro_correction {
            mat_vec(transpose(rotation), EARTH_RATE)
        } else {
            [0.; 3]
        };
        let earth_derivative = if config.filter.calibration.gyro_correction {
            mat_mul(transpose(rotation), skew(EARTH_RATE))
        } else {
            [[0.; 3]; 3]
        };
        let correction = Rotation::<Sensor, Sensor>::new(rotation_vector_quaternion(mat_vec(
            self.j_angle,
            earth_s,
        )))
        .ok_or(InitializationError::InvalidObservation)?;
        let relative = correction.compose(&a.relative);
        let relative_transport = correction.matrix();
        let relative_bias_jacobian =
            mat_mul(left_jacobian(mat_vec(self.j_angle, earth_s)), self.j_angle);
        let q_es = self.earth.inverse().compose(&q_es0).compose(&relative);
        let q_ec1 = match config.initialization.mount_mode {
            MountMode::Auto => self.q_en.compose(
                &Rotation::new(rotation_vector_quaternion([0., 0., course]))
                    .ok_or(InitializationError::InvalidObservation)?,
            ),
            MountMode::Manual(q) => q_es.compose(
                &Rotation::<Car, Sensor>::new(q)
                    .ok_or(InitializationError::InvalidObservation)?
                    .inverse(),
            ),
        };
        let q_cs = match config.initialization.mount_mode {
            MountMode::Auto => q_ec1.inverse().compose(&q_es),
            MountMode::Manual(q) => {
                Rotation::new(q).ok_or(InitializationError::InvalidObservation)?
            }
        };
        let q_ec_origin = q_es0.compose(&q_cs.inverse());
        let base_correction = Rotation::<Sensor, Sensor>::new(rotation_vector_quaternion(mat_vec(
            a.base_gyro_sensitivity,
            earth_s,
        )))
        .ok_or(InitializationError::InvalidObservation)?;
        let base_relative = base_correction.compose(&a.base_relative);
        let base_transport = base_correction.matrix();
        let base_bias_jacobian = mat_mul(
            left_jacobian(mat_vec(a.base_gyro_sensitivity, earth_s)),
            a.base_gyro_sensitivity,
        );
        let q_es0 = self
            .earth0
            .inverse()
            .compose(&q_es0)
            .compose(&base_relative);
        let q_ec0 = q_es0.compose(&q_cs.inverse());
        let antenna_c = [
            config.filter.geometry.antenna_fixed_car[0],
            config.filter.geometry.antenna_fixed_car[1],
            config.filter.geometry.antenna_fixed_car[2] - config.initialization.antenna_height_m,
        ];
        let rear_c = [
            config.filter.geometry.rear_fixed_car[0] - config.initialization.rear_axle_distance_m,
            config.filter.geometry.rear_fixed_car[1],
            config.filter.geometry.rear_fixed_car[2],
        ];
        let antenna0 = q_ec0.rotate(Vector3::new(antenna_c)).components;
        let antenna_origin = q_ec_origin.rotate(Vector3::new(antenna_c)).components;
        let antenna1 = q_ec1.rotate(Vector3::new(antenna_c)).components;
        let rear1 = q_ec1.rotate(Vector3::new(rear_c)).components;
        let p0 = core::array::from_fn(|r| a.first.position_e[r] - f64::from(antenna0[r]));
        let p1 = core::array::from_fn(|r| self.last.position_e[r] - f64::from(antenna1[r]));
        let p_origin =
            core::array::from_fn(|r| a.origin.position_e[r] - f64::from(antenna_origin[r]));
        let gyro_bias = add(a.gyro_correction, earth_s);
        let rate_e = sub(
            q_es.rotate(Vector3::new(add(a.last_input.angular_rate, gyro_bias)))
                .components,
            EARTH_RATE,
        );
        let velocity1 = sub(self.last.velocity_e, cross(rate_e, antenna1));
        let rate0_e = sub(
            q_es0
                .rotate(Vector3::new(add(a.base_input.angular_rate, gyro_bias)))
                .components,
            EARTH_RATE,
        );
        let velocity0 = sub(a.first.velocity_e, cross(rate0_e, antenna0));
        let rear_velocity = add(self.last.velocity_e, cross(rate_e, sub(rear1, antenna1)));
        let (g0, gamma0) = gravity(p0);
        let (g1, gamma1) = gravity(p1);
        let (g_origin, gamma_origin) = gravity(p_origin);
        let beta = self.velocity_change(velocity0, velocity1, g0, g1);
        let alpha = add(a.integral, mat_vec(self.j_force, earth_s));
        let acceleration0 = sub(
            add(
                g0,
                q_es0
                    .rotate(Vector3::new(a.base_input.specific_force))
                    .components,
            ),
            cross(EARTH_RATE, velocity0).map(|v| 2. * v),
        );
        let acceleration1 = sub(
            add(
                g1,
                q_es.rotate(Vector3::new(a.last_input.specific_force))
                    .components,
            ),
            cross(EARTH_RATE, velocity1).map(|v| 2. * v),
        );
        let rate_derivative = cross(EARTH_RATE, rate_e).map(|v| -v);
        let antenna_acceleration1 = add(
            acceleration1,
            add(
                cross(rate_derivative, antenna1),
                cross(rate_e, cross(rate_e, antenna1)),
            ),
        );
        let antenna_acceleration0 = add(
            acceleration0,
            add(
                cross(cross(EARTH_RATE, rate0_e).map(|v| -v), antenna0),
                cross(rate0_e, cross(rate0_e, antenna0)),
            ),
        );
        let state = NominalState {
            x_e: Position::new(p1),
            v_e: Vector3::new(velocity1),
            q_es,
            b_f: Vector3::new([0.; 3]),
            b_omega: Vector3::new(gyro_bias),
            q_cs,
            delay_s: config.initialization.delay_s,
            height_m: config.initialization.antenna_height_m,
            rear_distance_m: config.initialization.rear_axle_distance_m,
        };
        Ok(Candidate {
            state,
            rotation,
            alpha,
            beta,
            up: g_origin.map(|v| -v),
            rear_velocity_n: self
                .q_en
                .inverse()
                .rotate(Vector3::new(rear_velocity))
                .components,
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

    fn velocity_change(&self, v0: [f32; 3], v1: [f32; 3], g0: [f32; 3], g1: [f32; 3]) -> [f32; 3] {
        let e = self.earth.matrix();
        let e0 = self.earth0.matrix();
        sub(
            sub(mat_vec(e, v1), mat_vec(e0, v0)),
            add(
                mat_vec(e0, sub(g0, cross(EARTH_RATE, v0))),
                mat_vec(e, sub(g1, cross(EARTH_RATE, v1))),
            )
            .map(|v| 0.5 * self.time * v),
        )
    }

    pub fn direction(
        &self,
        c: &Candidate,
        parameters: [f32; 4],
        s: &Source,
    ) -> Result<Direction, InitializationError> {
        let dr = [parameters[0], parameters[1], parameters[2]];
        let earth_bias = mat_vec(c.earth_derivative, dr);
        let relative = add(
            mat_vec(c.relative_transport, s.relative),
            mat_vec(c.relative_bias_jacobian, earth_bias),
        );
        let attitude = self
            .earth
            .inverse()
            .rotate(Vector3::new(add(dr, mat_vec(c.rotation, relative))))
            .components;
        let car1 = match self.alignment.config.initialization.mount_mode {
            MountMode::Auto => {
                self.q_en
                    .rotate(Vector3::new([
                        s.car_tilt_n[0],
                        s.car_tilt_n[1],
                        parameters[3],
                    ]))
                    .components
            }
            MountMode::Manual(_) => sub(attitude, c.q_ec1.rotate(Vector3::new(s.mount)).components),
        };
        let mounting = c
            .q_ec1
            .inverse()
            .rotate(Vector3::new(sub(attitude, car1)))
            .components;
        let base_relative = add(
            mat_vec(c.base_transport, s.base_relative),
            mat_vec(c.base_bias_jacobian, earth_bias),
        );
        let base_attitude = self
            .earth0
            .inverse()
            .rotate(Vector3::new(add(dr, mat_vec(c.rotation, base_relative))))
            .components;
        let car0 = sub(
            base_attitude,
            c.q_ec0.rotate(Vector3::new(mounting)).components,
        );
        let car_origin = sub(dr, c.q_ec_origin.rotate(Vector3::new(mounting)).components);
        let da0 = add(
            cross(car0, c.antenna0),
            c.q_ec0.rotate(Vector3::new([0., 0., -s.height])).components,
        );
        let da1 = add(
            cross(car1, c.antenna1),
            c.q_ec1.rotate(Vector3::new([0., 0., -s.height])).components,
        );
        let da_origin = add(
            cross(car_origin, c.antenna_origin),
            c.q_ec_origin
                .rotate(Vector3::new([0., 0., -s.height]))
                .components,
        );
        let drr = add(
            cross(car1, c.rear1),
            c.q_ec1.rotate(Vector3::new([-s.rear, 0., 0.])).components,
        );
        let rate = add(
            cross(attitude, add(c.rate_e, EARTH_RATE)),
            c.state
                .q_es
                .rotate(Vector3::new(add(s.gyro, earth_bias)))
                .components,
        );
        let position0 = sub(s.p0, da0);
        let position_origin = sub(s.origin_position, da_origin);
        let position = sub(s.p1, da1);
        let velocity = sub(s.v1, add(cross(rate, c.antenna1), cross(c.rate_e, da1)));
        let rate0 = add(
            cross(base_attitude, add(c.rate0_e, EARTH_RATE)),
            c.q_es0
                .rotate(Vector3::new(add(s.base_gyro, earth_bias)))
                .components,
        );
        let velocity0 = sub(s.v0, add(cross(rate0, c.antenna0), cross(c.rate0_e, da0)));
        let rear_velocity = add(
            s.v1,
            add(
                cross(rate, sub(c.rear1, c.antenna1)),
                cross(c.rate_e, sub(drr, da1)),
            ),
        );
        let beta = self.velocity_change(
            velocity0,
            velocity,
            mat_vec(c.gamma0, position0),
            mat_vec(c.gamma1, position),
        );
        let up = mat_vec(c.gamma_origin, position_origin).map(|v| -v);
        let alpha = add(s.integral, mat_vec(self.j_force, earth_bias));
        let next_rotation = triad_direction(
            self.alignment.quiet_force,
            c.alpha,
            c.up,
            c.beta,
            s.quiet_force,
            alpha,
            up,
            beta,
        )?;
        let next_course = if matches!(
            self.alignment.config.initialization.mount_mode,
            MountMode::Auto
        ) {
            let dv = self
                .q_en
                .inverse()
                .rotate(Vector3::new(rear_velocity))
                .components;
            let v = c.rear_velocity_n;
            (-v[1] * dv[0] + v[0] * dv[1]) / (v[0] * v[0] + v[1] * v[1])
        } else {
            0.
        };
        Ok(Direction {
            fixed_point: [
                next_rotation[0],
                next_rotation[1],
                next_rotation[2],
                next_course,
            ],
            position,
            velocity,
            attitude,
            mounting,
            earth_bias,
        })
    }

    pub fn inverse_jacobian(
        &self,
        candidate: &Candidate,
    ) -> Result<Option<[[f32; 4]; 4]>, InitializationError> {
        let mut matrix: [[f32; 4]; 4] =
            core::array::from_fn(|r| core::array::from_fn(|k| if r == k { 1. } else { 0. }));
        for k in 0..4 {
            let mut direction = [0.; 4];
            direction[k] = 1.;
            let output = self
                .direction(candidate, direction, &Source::default())?
                .fixed_point;
            for r in 0..4 {
                matrix[r][k] -= output[r];
            }
        }
        Ok(inverse4(matrix))
    }

    fn course(&self, velocity_n: [f32; 3]) -> Option<f32> {
        if matches!(
            self.alignment.config.initialization.mount_mode,
            MountMode::Manual(_)
        ) {
            return Some(0.);
        }
        let speed_squared = velocity_n[0] * velocity_n[0] + velocity_n[1] * velocity_n[1];
        if !speed_squared.is_finite() || speed_squared <= 0. {
            return None;
        }
        Some(
            libm::atan2f(velocity_n[1], velocity_n[0])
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

fn inverse4(matrix: [[f32; 4]; 4]) -> Option<[[f32; 4]; 4]> {
    let mut augmented: [[f32; 8]; 4] = core::array::from_fn(|r| {
        core::array::from_fn(|k| {
            if k < 4 {
                matrix[r][k]
            } else if k == 4 + r {
                1.
            } else {
                0.
            }
        })
    });
    for column in 0..4 {
        let mut pivot = column;
        for r in column + 1..4 {
            if augmented[r][column].abs() > augmented[pivot][column].abs() {
                pivot = r;
            }
        }
        augmented.swap(column, pivot);
        let diagonal = augmented[column][column];
        if !diagonal.is_finite() || diagonal == 0. {
            return None;
        }
        for k in 0..8 {
            augmented[column][k] /= diagonal;
        }
        for r in 0..4 {
            if r != column {
                let multiplier = augmented[r][column];
                for k in 0..8 {
                    augmented[r][k] -= multiplier * augmented[column][k];
                }
            }
        }
    }
    let inverse: [[f32; 4]; 4] =
        core::array::from_fn(|r| core::array::from_fn(|k| augmented[r][4 + k]));
    inverse
        .iter()
        .flatten()
        .all(|v| v.is_finite())
        .then_some(inverse)
}
