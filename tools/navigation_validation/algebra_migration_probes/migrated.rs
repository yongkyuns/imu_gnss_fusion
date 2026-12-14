//! Link-only Cortex-M4 probe; this is not a board startup program.
//! Paired files use identical scalar inputs and calls across the API migration.

#![no_std]
#![no_main]
use core::hint::black_box;
use sensor_fusion::navigation::geodetic::{Vector, Vector3};
use sensor_fusion::{Config, GnssSample, ImuSample, SensorFusion, VelocityMode};

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    loop {
        core::hint::spin_loop();
    }
}
#[unsafe(no_mangle)]
pub extern "C" fn _start() -> ! {
    let mut config = Config::default();
    config.initialization.heading_prior_rad = Some(black_box(0.0));
    let mut fusion = SensorFusion::with_config(black_box(config)).unwrap();
    let mut t = 0.0_f64;
    let mut tick = 0_u32;
    loop {
        black_box(fusion.process_imu(ImuSample {
            t_s: black_box(t),
            gyro_radps: Vector3::from_array([0.0; 3]),
            accel_mps2: Vector3::from_array([0.0, 0.0, -9.8]),
        }));
        if tick % 10 == 0 {
            black_box(fusion.process_gnss(GnssSample {
                t_s: black_box(t),
                lat_deg: 0.0,
                lon_deg: 0.0,
                height_m: 0.0,
                vel_ned_mps: Vector3::from_array([0.0; 3]),
                velocity_mode: VelocityMode::ThreeDimensional,
                pos_std_m: Vector::from_array([1.0; 3]),
                vel_std_mps: Vector::from_array([0.1; 3]),
                velocity_covariance_ned: None,
                heading_rad: Some(0.0),
            }));
        }
        black_box(fusion.solution());
        tick = tick.wrapping_add(1);
        t += 0.01;
    }
}
