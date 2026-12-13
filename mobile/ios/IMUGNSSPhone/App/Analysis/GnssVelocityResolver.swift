import Foundation

enum GnssVelocityResolver {
    static let stationarySpeedThresholdMps = 0.25
    static let maxCourseAccuracyForVelocityDeg = 45.0

    static func horizontalVelocity(
        speedMps: Double?,
        courseDeg: Double?,
        courseAccuracyDeg: Double?
    ) -> (northMps: Double, eastMps: Double)? {
        guard let speedMps, speedMps >= 0.0, speedMps.isFinite else {
            return nil
        }
        if speedMps <= stationarySpeedThresholdMps {
            return (0.0, 0.0)
        }
        guard isCourseUsable(courseDeg: courseDeg, courseAccuracyDeg: courseAccuracyDeg),
              let courseDeg
        else {
            return nil
        }
        let headingRad = courseDeg * .pi / 180.0
        return (
            speedMps * cos(headingRad),
            speedMps * sin(headingRad)
        )
    }

    static func isCourseUsable(courseDeg: Double?, courseAccuracyDeg: Double?) -> Bool {
        guard let courseDeg, courseDeg >= 0.0, courseDeg.isFinite else { return false }
        guard let courseAccuracyDeg = validNonNegative(courseAccuracyDeg) else { return true }
        return courseAccuracyDeg <= maxCourseAccuracyForVelocityDeg
    }

    private static func validNonNegative(_ value: Double?) -> Double? {
        guard let value, value.isFinite, value >= 0.0 else { return nil }
        return value
    }
}
