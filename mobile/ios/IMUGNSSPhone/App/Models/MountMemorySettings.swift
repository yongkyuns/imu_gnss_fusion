import Foundation

struct SavedMountCalibration: Equatable, Sendable {
    var qCS: Quaternion
    var savedAt: Date

    init?(qCS: Quaternion, savedAt: Date) {
        guard let normalized = MountMemoryPolicy.validNormalizedQuaternion(qCS) else {
            return nil
        }
        self.qCS = normalized
        self.savedAt = savedAt
    }
}

struct MountMemorySettings: Equatable, Sendable {
    var isEnabled: Bool = false
    var savedCalibration: SavedMountCalibration?

    var canUseSavedMount: Bool {
        isEnabled && savedCalibration != nil
    }
}

enum MountMemoryPolicy {
    static let minimumStoreAngularDeltaDeg = 0.25
    static let minimumStoreSettlingDurationSec: TimeInterval = 60.0
    static let minimumPeriodicStoreIntervalSec: TimeInterval = 30.0

    static func validNormalizedQuaternion(_ q: Quaternion) -> Quaternion? {
        let norm = q.norm
        guard norm.isFinite, norm > 1e-6 else { return nil }
        let normalized = q.normalized
        guard normalized.w.isFinite,
              normalized.x.isFinite,
              normalized.y.isFinite,
              normalized.z.isFinite else {
            return nil
        }
        return normalized
    }

    static func shouldStore(previous: SavedMountCalibration?, next qCS: Quaternion) -> Bool {
        guard let next = validNormalizedQuaternion(qCS) else { return false }
        guard let previous else { return true }
        return angularDistanceDeg(previous.qCS, next) >= minimumStoreAngularDeltaDeg
    }

    static func canStoreSettledMount(initializedAt: Date?, sampleDate: Date) -> Bool {
        guard let initializedAt else { return false }
        return sampleDate.timeIntervalSince(initializedAt) >= minimumStoreSettlingDurationSec
    }

    static func canStorePeriodicMount(lastStoredAt: Date?, sampleDate: Date) -> Bool {
        guard let lastStoredAt else { return true }
        return sampleDate.timeIntervalSince(lastStoredAt) >= minimumPeriodicStoreIntervalSec
    }

    static func activeModeTitle(_ settings: MountMemorySettings) -> String {
        guard settings.isEnabled else { return "Auto Align" }
        return settings.savedCalibration == nil ? "Auto Align, Saving Mount" : "Remembered Mount"
    }

    static func savedMountTitle(_ settings: MountMemorySettings) -> String {
        guard let savedAt = settings.savedCalibration?.savedAt else { return "None" }
        return savedAt.formatted(date: .abbreviated, time: .shortened)
    }

    private static func angularDistanceDeg(_ lhs: Quaternion, _ rhs: Quaternion) -> Double {
        let a = lhs.normalized
        let b = rhs.normalized
        let dot = min(1.0, max(-1.0, abs(a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z)))
        return 2.0 * acos(dot) * 180.0 / .pi
    }
}

enum MountMemoryDefaults {
    private static let enabledKey = "mountMemoryEnabled"
    private static let savedAtKey = "mountMemorySavedAt"
    private static let qWKey = "mountMemoryQCSW"
    private static let qXKey = "mountMemoryQCSX"
    private static let qYKey = "mountMemoryQCSY"
    private static let qZKey = "mountMemoryQCSZ"
    private static let quaternionKeys = [qWKey, qXKey, qYKey, qZKey]
    private static let legacyQuaternionKeys = [
        "mountMemoryQBVW", "mountMemoryQBVX", "mountMemoryQBVY", "mountMemoryQBVZ"
    ]

    static func load(from defaults: UserDefaults = .standard) -> MountMemorySettings {
        let isEnabled = defaults.bool(forKey: enabledKey)
        let savedCalibration = loadCalibration(from: defaults)
        return MountMemorySettings(isEnabled: isEnabled, savedCalibration: savedCalibration)
    }

    static func saveEnabled(_ isEnabled: Bool, to defaults: UserDefaults = .standard) {
        defaults.set(isEnabled, forKey: enabledKey)
    }

    static func saveCalibration(_ calibration: SavedMountCalibration, to defaults: UserDefaults = .standard) {
        let q = calibration.qCS.normalized
        defaults.set(q.w, forKey: qWKey)
        defaults.set(q.x, forKey: qXKey)
        defaults.set(q.y, forKey: qYKey)
        defaults.set(q.z, forKey: qZKey)
        defaults.set(calibration.savedAt.timeIntervalSince1970, forKey: savedAtKey)
        legacyQuaternionKeys.forEach { defaults.removeObject(forKey: $0) }
    }

    static func clearCalibration(from defaults: UserDefaults = .standard) {
        ([savedAtKey] + quaternionKeys + legacyQuaternionKeys).forEach {
            defaults.removeObject(forKey: $0)
        }
    }

    private static func loadCalibration(from defaults: UserDefaults) -> SavedMountCalibration? {
        let savedAtSeconds = defaults.object(forKey: savedAtKey) == nil
            ? Date().timeIntervalSince1970
            : defaults.double(forKey: savedAtKey)
        guard savedAtSeconds.isFinite else { return nil }
        let savedAt = Date(timeIntervalSince1970: savedAtSeconds)
        if let qCS = loadQuaternion(for: quaternionKeys, from: defaults),
           let calibration = SavedMountCalibration(qCS: qCS, savedAt: savedAt) {
            return calibration
        }

        // Older versions stored the inverse, car-to-sensor rotation. Convert
        // once at the persistence boundary; live values always use sensor-to-car.
        guard let qBV = loadQuaternion(for: legacyQuaternionKeys, from: defaults),
              let calibration = SavedMountCalibration(qCS: qBV.conjugated, savedAt: savedAt) else {
            return nil
        }
        saveCalibration(calibration, to: defaults)
        return calibration
    }

    private static func loadQuaternion(for keys: [String], from defaults: UserDefaults) -> Quaternion? {
        guard keys.allSatisfy({ defaults.object(forKey: $0) != nil }) else { return nil }
        return Quaternion(
            w: defaults.double(forKey: keys[0]),
            x: defaults.double(forKey: keys[1]),
            y: defaults.double(forKey: keys[2]),
            z: defaults.double(forKey: keys[3])
        )
    }
}
