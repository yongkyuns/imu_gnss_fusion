import XCTest
@testable import IMUGNSSPhone

final class MountMemorySettingsTests: XCTestCase {
    func testMountMemoryDefaultsRoundTripEnabledAndCalibration() {
        let suiteName = "MountMemorySettingsTests.roundTrip.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let savedAt = Date(timeIntervalSince1970: 1_764_000_000)
        let calibration = SavedMountCalibration(
            qCS: Quaternion(w: 2.0, x: 0.0, y: 0.0, z: 0.0),
            savedAt: savedAt
        )!

        MountMemoryDefaults.saveEnabled(true, to: defaults)
        MountMemoryDefaults.saveCalibration(calibration, to: defaults)

        let loaded = MountMemoryDefaults.load(from: defaults)
        XCTAssertTrue(loaded.isEnabled)
        XCTAssertEqual(loaded.savedCalibration?.qCS, .identity)
        XCTAssertEqual(loaded.savedCalibration?.savedAt.timeIntervalSince1970 ?? 0.0, savedAt.timeIntervalSince1970)
        XCTAssertTrue(loaded.canUseSavedMount)
    }

    func testMountMemoryRejectsInvalidQuaternion() {
        XCTAssertNil(SavedMountCalibration(
            qCS: Quaternion(w: .nan, x: 0.0, y: 0.0, z: 0.0),
            savedAt: Date()
        ))
        XCTAssertNil(SavedMountCalibration(
            qCS: Quaternion(w: 0.0, x: 0.0, y: 0.0, z: 0.0),
            savedAt: Date()
        ))
    }

    func testLegacyMountMigratesInverseOnceWithoutLosingSettings() {
        let suiteName = "MountMemorySettingsTests.migration.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let savedAt = 1_764_000_123.0
        let legacy = Quaternion(w: 2.0, x: 0.3, y: -0.7, z: 1.1)
        let expected = legacy.conjugated.normalized
        defaults.set(true, forKey: "mountMemoryEnabled")
        defaults.set(savedAt, forKey: "mountMemorySavedAt")
        defaults.set(legacy.w, forKey: "mountMemoryQBVW")
        defaults.set(legacy.x, forKey: "mountMemoryQBVX")
        defaults.set(legacy.y, forKey: "mountMemoryQBVY")
        defaults.set(legacy.z, forKey: "mountMemoryQBVZ")

        let migrated = MountMemoryDefaults.load(from: defaults)
        XCTAssertTrue(migrated.isEnabled)
        XCTAssertTrue(migrated.canUseSavedMount)
        XCTAssertEqual(migrated.savedCalibration?.qCS, expected)
        XCTAssertEqual(migrated.savedCalibration?.savedAt.timeIntervalSince1970, savedAt)
        XCTAssertEqual(defaults.double(forKey: "mountMemoryQCSW"), expected.w, accuracy: 1e-12)
        XCTAssertEqual(defaults.double(forKey: "mountMemoryQCSX"), expected.x, accuracy: 1e-12)
        XCTAssertEqual(defaults.double(forKey: "mountMemoryQCSY"), expected.y, accuracy: 1e-12)
        XCTAssertEqual(defaults.double(forKey: "mountMemoryQCSZ"), expected.z, accuracy: 1e-12)
        for suffix in ["W", "X", "Y", "Z"] {
            XCTAssertNil(defaults.object(forKey: "mountMemoryQBV\(suffix)"))
        }

        let reloaded = MountMemoryDefaults.load(from: defaults)
        let q = reloaded.savedCalibration!.qCS
        XCTAssertEqual(q.w, expected.w, accuracy: 1e-12)
        XCTAssertEqual(q.x, expected.x, accuracy: 1e-12)
        XCTAssertEqual(q.y, expected.y, accuracy: 1e-12)
        XCTAssertEqual(q.z, expected.z, accuracy: 1e-12)
        XCTAssertEqual(reloaded.savedCalibration?.savedAt.timeIntervalSince1970, savedAt)
    }

    func testNativeMountTakesPrecedenceAndClearRemovesBothFormats() {
        let suiteName = "MountMemorySettingsTests.clearMigration.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let calibration = SavedMountCalibration(
            qCS: Quaternion(w: 0.8, x: -0.2, y: 0.3, z: 0.1),
            savedAt: Date(timeIntervalSince1970: 1_764_000_000)
        )!
        MountMemoryDefaults.saveEnabled(true, to: defaults)
        MountMemoryDefaults.saveCalibration(calibration, to: defaults)
        defaults.set(1.0, forKey: "mountMemoryQBVW")
        for suffix in ["X", "Y", "Z"] {
            defaults.set(0.0, forKey: "mountMemoryQBV\(suffix)")
        }
        let loaded = MountMemoryDefaults.load(from: defaults).savedCalibration!.qCS
        XCTAssertEqual(loaded.w, calibration.qCS.w, accuracy: 1e-12)
        XCTAssertEqual(loaded.x, calibration.qCS.x, accuracy: 1e-12)
        XCTAssertEqual(loaded.y, calibration.qCS.y, accuracy: 1e-12)
        XCTAssertEqual(loaded.z, calibration.qCS.z, accuracy: 1e-12)

        MountMemoryDefaults.clearCalibration(from: defaults)
        XCTAssertNil(MountMemoryDefaults.load(from: defaults).savedCalibration)
        XCTAssertNil(defaults.object(forKey: "mountMemorySavedAt"))
        XCTAssertTrue(defaults.bool(forKey: "mountMemoryEnabled"))
        for prefix in ["mountMemoryQBV", "mountMemoryQCS"] {
            for suffix in ["W", "X", "Y", "Z"] {
                XCTAssertNil(defaults.object(forKey: "\(prefix)\(suffix)"))
            }
        }
    }

    func testMountMemoryStorePolicyIgnoresTinyChanges() {
        let previous = SavedMountCalibration(
            qCS: Quaternion(w: 1.0, x: 0.0, y: 0.0, z: 0.0),
            savedAt: Date()
        )!
        let tinyYaw = Quaternion(
            w: cos(0.001 * .pi / 180.0 / 2.0),
            x: 0.0,
            y: 0.0,
            z: sin(0.001 * .pi / 180.0 / 2.0)
        )
        let largerYaw = Quaternion(
            w: cos(1.0 * .pi / 180.0 / 2.0),
            x: 0.0,
            y: 0.0,
            z: sin(1.0 * .pi / 180.0 / 2.0)
        )

        XCTAssertFalse(MountMemoryPolicy.shouldStore(previous: previous, next: tinyYaw))
        XCTAssertTrue(MountMemoryPolicy.shouldStore(previous: previous, next: largerYaw))
    }

    func testMountMemoryStorePolicyRequiresSettledNavigationMount() {
        let initializedAt = Date(timeIntervalSince1970: 100.0)

        XCTAssertFalse(MountMemoryPolicy.canStoreSettledMount(initializedAt: nil, sampleDate: initializedAt))
        XCTAssertFalse(MountMemoryPolicy.canStoreSettledMount(
            initializedAt: initializedAt,
            sampleDate: initializedAt.addingTimeInterval(59.9)
        ))
        XCTAssertTrue(MountMemoryPolicy.canStoreSettledMount(
            initializedAt: initializedAt,
            sampleDate: initializedAt.addingTimeInterval(60.0)
        ))
    }

    func testMountMemoryPeriodicStorePolicyRateLimitsWrites() {
        let storedAt = Date(timeIntervalSince1970: 100.0)

        XCTAssertTrue(MountMemoryPolicy.canStorePeriodicMount(lastStoredAt: nil, sampleDate: storedAt))
        XCTAssertFalse(MountMemoryPolicy.canStorePeriodicMount(
            lastStoredAt: storedAt,
            sampleDate: storedAt.addingTimeInterval(29.9)
        ))
        XCTAssertTrue(MountMemoryPolicy.canStorePeriodicMount(
            lastStoredAt: storedAt,
            sampleDate: storedAt.addingTimeInterval(30.0)
        ))
    }

    func testMountMemoryTitlesDescribeFallbackAndSavedMode() {
        XCTAssertEqual(MountMemoryPolicy.activeModeTitle(MountMemorySettings()), "Auto Align")
        XCTAssertEqual(
            MountMemoryPolicy.activeModeTitle(MountMemorySettings(isEnabled: true, savedCalibration: nil)),
            "Auto Align, Saving Mount"
        )

        let saved = SavedMountCalibration(qCS: .identity, savedAt: Date())!
        XCTAssertEqual(
            MountMemoryPolicy.activeModeTitle(MountMemorySettings(isEnabled: true, savedCalibration: saved)),
            "Remembered Mount"
        )
    }
}
