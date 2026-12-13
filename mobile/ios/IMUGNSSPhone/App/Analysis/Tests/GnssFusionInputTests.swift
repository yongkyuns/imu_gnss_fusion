import XCTest
@testable import IMUGNSSPhone

final class GnssFusionInputTests: XCTestCase {
    private func input(
        north: Double? = 3.0, east: Double? = 4.0,
        horizontalAccuracy: Double = 4.0, verticalAccuracy: Double = 8.0,
        speedAccuracy: Double? = 0.5, courseAccuracy: Double? = 10.0
    ) -> GnssFusionInput? {
        GnssFusionInput.make(
            latitudeDeg: 37.0, longitudeDeg: -122.0, altitudeM: 8.0,
            velN: north, velE: east,
            hAcc: horizontalAccuracy, vAcc: verticalAccuracy,
            speedAccuracyMps: speedAccuracy,
            courseAccuracyDeg: courseAccuracy
        )
    }

    func testMissingHorizontalVelocityDoesNotInventStationaryData() {
        XCTAssertNotNil(input(north: nil))
        XCTAssertNil(input(north: nil)?.velocityNedMps)
        XCTAssertNil(input(east: nil)?.velocityNedMps)
        XCTAssertNil(input(north: nil)?.horizontalVelocityCovariance)
    }

    func testReceiverPositionAccuracyMustBeAvailable() {
        XCTAssertNil(input(horizontalAccuracy: -1.0))
        XCTAssertNil(input(verticalAccuracy: .nan))
        let observation = input()
        XCTAssertEqual(observation?.positionStdM.north, 4.0)
        XCTAssertEqual(observation?.positionStdM.east, 4.0)
        XCTAssertEqual(observation?.positionStdM.down, 8.0)
    }

    func testSpeedAndCourseUncertaintyProduceTheFullHorizontalCovariance() {
        let covariance = input(north: 5.0, east: 0.0)?.horizontalVelocityCovariance
        XCTAssertEqual(covariance?.northNorth ?? .nan, 0.25, accuracy: 1e-12)
        XCTAssertEqual(covariance?.northEast ?? .nan, 0.0, accuracy: 1e-12)
        XCTAssertEqual(covariance?.eastEast ?? .nan, pow(5.0 * 10.0 * .pi / 180.0, 2), accuracy: 1e-12)
        let rotated = input(north: 3.0, east: 4.0)?.horizontalVelocityCovariance
        XCTAssertNotEqual(rotated?.northEast, 0.0)
        let determinant = (rotated?.northNorth ?? .nan) * (rotated?.eastEast ?? .nan)
            - pow(rotated?.northEast ?? .nan, 2)
        XCTAssertGreaterThan(determinant, 0.0)
    }

    func testUnavailableVelocityUncertaintySuppressesOnlyVelocityRows() {
        XCTAssertNotNil(input(speedAccuracy: nil))
        XCTAssertNil(input(speedAccuracy: nil)?.horizontalVelocityCovariance)
        XCTAssertNil(input(courseAccuracy: nil)?.horizontalVelocityCovariance)
        XCTAssertNil(input(courseAccuracy: 90.0)?.horizontalVelocityCovariance)
        XCTAssertNil(input(north: 0.0, east: 0.0)?.horizontalVelocityCovariance)
    }

}
