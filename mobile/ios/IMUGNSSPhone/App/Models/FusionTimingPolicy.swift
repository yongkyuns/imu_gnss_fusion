import Foundation

enum FusionTimingPolicy {
    static let maxGnssImuGapSec: TimeInterval = 1.0

    static func hasFreshImu(
        for gnssSampleDate: Date,
        lastImuSampleDate: Date?,
        maxGapSec: TimeInterval = maxGnssImuGapSec
    ) -> Bool {
        guard let lastImuSampleDate else { return false }
        return abs(gnssSampleDate.timeIntervalSince(lastImuSampleDate)) <= maxGapSec
    }

    // Date reconstruction can differ by an ULP when adding the stream epoch.
    // This tolerance only matches display samples; acquisition times are never changed.
    static func isSamePhysicalEpoch(_ first: Date, _ second: Date) -> Bool {
        let a = first.timeIntervalSinceReferenceDate
        let b = second.timeIntervalSinceReferenceDate
        return abs(a - b) <= 2.0 * max(a.ulp, b.ulp)
    }
}
