use crate::datasets::generic_replay::{GenericGnssSample, GenericImuSample};

pub enum ReplayEvent<'a> {
    Imu(usize, &'a GenericImuSample),
    Gnss(usize, &'a GenericGnssSample),
}

pub fn for_each_event<E>(
    imu_samples: &[GenericImuSample],
    gnss_samples: &[GenericGnssSample],
    mut f: impl FnMut(ReplayEvent<'_>) -> Result<(), E>,
) -> Result<(), E> {
    let mut imu_idx = 0usize;
    let mut gnss_idx = 0usize;
    while imu_idx < imu_samples.len() || gnss_idx < gnss_samples.len() {
        let next_imu_t = imu_samples.get(imu_idx).map(|s| s.t_s);
        let next_gnss_t = gnss_samples.get(gnss_idx).map(|s| s.t_s);
        let take_imu = match (next_imu_t, next_gnss_t) {
            // A fix at an IMU endpoint belongs to the interval ending there.
            (Some(ti), Some(tg)) => ti < tg,
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (None, None) => break,
        };
        if take_imu {
            f(ReplayEvent::Imu(imu_idx, &imu_samples[imu_idx]))?;
            imu_idx += 1;
        } else {
            f(ReplayEvent::Gnss(gnss_idx, &gnss_samples[gnss_idx]))?;
            gnss_idx += 1;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gnss_precedes_imu_at_shared_endpoint() {
        let imu = [GenericImuSample {
            t_s: 1.0,
            gyro_radps: [0.0; 3],
            accel_mps2: [0.0, 0.0, -9.81],
        }];
        let gnss = [GenericGnssSample::from_numeric_row(&[
            1.0, 43.0, -79.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.1, 0.1, 0.1,
        ])
        .unwrap()];
        let mut events = Vec::new();
        for_each_event(&imu, &gnss, |event| {
            events.push(matches!(event, ReplayEvent::Gnss(..)));
            Ok::<_, ()>(())
        })
        .unwrap();
        assert_eq!(events, [true, false]);
    }
}
