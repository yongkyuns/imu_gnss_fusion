import XCTest
@testable import IMUGNSSPhone

final class FusionTimingPolicyTests: XCTestCase {
    func testGnssRequiresRecentImuSample() {
        let gnssDate = Date(timeIntervalSince1970: 100.0)

        XCTAssertFalse(FusionTimingPolicy.hasFreshImu(
            for: gnssDate,
            lastImuSampleDate: nil
        ))
        XCTAssertTrue(FusionTimingPolicy.hasFreshImu(
            for: gnssDate,
            lastImuSampleDate: Date(timeIntervalSince1970: 99.5)
        ))
        XCTAssertTrue(FusionTimingPolicy.hasFreshImu(
            for: gnssDate,
            lastImuSampleDate: Date(timeIntervalSince1970: 100.5)
        ))
        XCTAssertFalse(FusionTimingPolicy.hasFreshImu(
            for: gnssDate,
            lastImuSampleDate: Date(timeIntervalSince1970: 98.9)
        ))
    }

    func testFixedLagEpochMatchingRetainsDistinctAcquisitionSamples() {
        let origin = Date(timeIntervalSince1970: 1_000_000_000.0)
        let first = origin.addingTimeInterval(0.001)
        let rebuilt = origin.addingTimeInterval(first.timeIntervalSince(origin))
        let next = origin.addingTimeInterval(0.002)
        XCTAssertTrue(FusionTimingPolicy.isSamePhysicalEpoch(first, rebuilt))
        XCTAssertFalse(FusionTimingPolicy.isSamePhysicalEpoch(first, next))
        XCTAssertFalse(FusionTimingPolicy.isSamePhysicalEpoch(first, origin))
    }
}
