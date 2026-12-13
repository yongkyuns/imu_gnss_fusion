import Foundation

/// Covariance of one receiver horizontal-velocity fix, in (m/s)^2.
struct GnssHorizontalVelocityCovariance: Equatable, Sendable {
    let northNorth: Double
    let northEast: Double
    let eastEast: Double

    static func fromSpeedAndCourse(
        northMps: Double,
        eastMps: Double,
        speedAccuracyMps: Double?,
        courseAccuracyDeg: Double?
    ) -> Self? {
        let speed = hypot(northMps, eastMps)
        guard speed.isFinite, speed > GnssVelocityResolver.stationarySpeedThresholdMps,
              let speedAccuracyMps, speedAccuracyMps.isFinite, speedAccuracyMps > 0.0,
              let courseAccuracyDeg, courseAccuracyDeg.isFinite, courseAccuracyDeg > 0.0,
              courseAccuracyDeg <= GnssVelocityResolver.maxCourseAccuracyForVelocityDeg
        else { return nil }
        let cosine = northMps / speed
        let sine = eastMps / speed
        let speedVariance = speedAccuracyMps * speedAccuracyMps
        let transverseStd = speed * courseAccuracyDeg * .pi / 180.0
        let transverseVariance = transverseStd * transverseStd
        // J diag(sigma_speed^2, sigma_course^2) J^T for
        // [v_N,v_E] = [speed*cos(course),speed*sin(course)].
        return Self(
            northNorth: cosine * cosine * speedVariance + sine * sine * transverseVariance,
            northEast: cosine * sine * (speedVariance - transverseVariance),
            eastEast: sine * sine * speedVariance + cosine * cosine * transverseVariance
        )
    }
}

struct GnssFusionInput: Equatable, Sendable {
    let positionStdM: NavigationVectorNED
    /// The down component is only a representative value; this adapter never
    /// contributes a vertical-velocity observation from CoreLocation/barometer data.
    let velocityNedMps: NavigationVectorNED?
    let horizontalVelocityCovariance: GnssHorizontalVelocityCovariance?

    static func make(
        latitudeDeg: Double,
        longitudeDeg: Double,
        altitudeM: Double,
        velN: Double?,
        velE: Double?,
        hAcc: Double,
        vAcc: Double,
        speedAccuracyMps: Double?,
        courseAccuracyDeg: Double?
    ) -> GnssFusionInput? {
        guard latitudeDeg.isFinite,
              longitudeDeg.isFinite,
              altitudeM.isFinite,
              (-90.0...90.0).contains(latitudeDeg),
              (-180.0...180.0).contains(longitudeDeg),
              hAcc.isFinite, hAcc > 0.0,
              vAcc.isFinite, vAcc > 0.0
        else { return nil }
        let velocity: NavigationVectorNED?
        if let velN, let velE, velN.isFinite, velE.isFinite {
            velocity = NavigationVectorNED(north: velN, east: velE, down: 0.0)
        } else {
            velocity = nil
        }
        // Keep position when velocity is missing. Unknown speed remains unknown
        // at the runtime boundary and cannot qualify stationary initialization.
        let covariance = velocity.flatMap {
            GnssHorizontalVelocityCovariance.fromSpeedAndCourse(
                northMps: $0.north, eastMps: $0.east,
                speedAccuracyMps: speedAccuracyMps,
                courseAccuracyDeg: courseAccuracyDeg
            )
        }
        return GnssFusionInput(
            positionStdM: NavigationVectorNED(north: hAcc, east: hAcc, down: vAcc),
            velocityNedMps: velocity,
            horizontalVelocityCovariance: covariance
        )
    }
}
