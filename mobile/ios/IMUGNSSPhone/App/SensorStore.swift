import CoreLocation
import CoreMotion
import Foundation

private let g0Mps2 = 9.80665

final class SensorStore: NSObject, ObservableObject {
    struct TimedVec3Sample {
        let tSec: Double
        let x: Double?
        let y: Double?
        let z: Double?
    }

    struct TimedCoordinateSample {
        let tSec: Double
        let coordinate: GeographicCoordinate
    }

    struct MotionSample {
        var ax: Double = .zero
        var ay: Double = .zero
        var az: Double = .zero
        var gx: Double = .zero
        var gy: Double = .zero
        var gz: Double = .zero
        var timestamp: Date = .now
    }

    enum StreamMode: String {
        case live = "Live"
        case playback = "Playback"
    }

    @Published var authorization: CLAuthorizationStatus = .notDetermined
    @Published var latitude: Double?
    @Published var longitude: Double?
    @Published var altitudeM: Double?
    @Published var posNorthM: Double?
    @Published var posEastM: Double?
    @Published var posDownM: Double?
    @Published var speedMps: Double?
    @Published var courseDeg: Double?
    @Published var velNorthMps: Double?
    @Published var velEastMps: Double?
    @Published var velDownMps: Double?
    @Published var horizontalAccuracyM: Double?
    @Published var verticalAccuracyM: Double?
    @Published var locationTimestamp: Date?
    @Published var motion: MotionSample = .init()
    @Published var gnssRouteHistory: [TimedVec3Sample] = []
    @Published var fusedRouteHistory: [TimedVec3Sample] = []
    @Published var nedPositionHistory: [TimedVec3Sample] = []
    @Published var nedVelocityHistory: [TimedVec3Sample] = []
    @Published var imuAccelHistory: [TimedVec3Sample] = []
    @Published var imuGyroHistory: [TimedVec3Sample] = []
    @Published var navigationVelocityHistory: [TimedVec3Sample] = []
    @Published var navigationEulerHistory: [TimedVec3Sample] = []
    @Published var navigationGyroBiasHistory: [TimedVec3Sample] = []
    @Published var navigationAccelBiasHistory: [TimedVec3Sample] = []
    @Published var fusedPositionHistory: [TimedVec3Sample] = []
    @Published var fusedRouteCoordinateHistory: [TimedCoordinateSample] = []
    @Published var vehicleMotionHistory: [TimedVec3Sample] = []
    @Published var navigationInitialized: Bool = false
    @Published var navigationMountReady: Bool = false
    @Published var fusedLatitude: Double?
    @Published var fusedLongitude: Double?
    @Published var fusedAltitudeM: Double?
    @Published var fusedPosNorthM: Double?
    @Published var fusedPosEastM: Double?
    @Published var fusedPosDownM: Double?
    @Published var vehicleForwardMps: Double?
    @Published var vehicleRightMps: Double?
    @Published var vehicleDownMps: Double?
    @Published var fusionHealth: FusionHealth = .notReady
    @Published var fusionConfidence: Double = 0.0
    @Published var alignProgress: AlignProgressSnapshot = .unavailable
    @Published var vehicleSegment: VehicleMotionDisplay.Segment?
    @Published var motionEvents: [MotionEvent] = []
    @Published var latestMotionEvent: MotionEvent?
    @Published var tripStatsSummary: TripStatsSummary = .empty
    @Published var streamMode: StreamMode = .live
    @Published var isRecording: Bool = false
    @Published var recordedSessions: [RawSessionSummary] = []
    @Published var activeSessionName: String?
    @Published var activeSessionID: UUID?
    @Published var replayProgress: Double = 0.0
    @Published var playbackSpeedMultiplier: Double = PlaybackSpeedPolicy.defaultMultiplier
    @Published var harshBehaviorPreset: HarshBehaviorPreset = HarshBehaviorPresetDefaults.load()
    @Published var eventAudioSettings: EventAudioSettings = EventAudioSettingsDefaults.load()
    @Published var mountMemorySettings: MountMemorySettings = MountMemoryDefaults.load()
    @Published var initialHeadingDegrees: Double?
    @Published var streamHealth: StreamHealth = .starting
    @Published var fusionProfiling: FusionProfilingSnapshot = .empty
    @Published var appResourceUsage: AppResourceUsageSnapshot = .empty
#if DEBUG
    @Published var iosAttitudeEulerDeg: TimedVec3Sample?
#endif

    let settingsControls = SettingsControlModel()

    private var isLiveSensorStreamRunning = false
    private let locationManager = CLLocationManager()
    private let motionManager = CMMotionManager()
    private let altimeter = CMAltimeter()
    private let fusionEngine = FusionEngine()
    private let rawSessionStore = RawSessionFileStore()
    private let rawLogLock = NSLock()
    private let streamGenerationLock = NSLock()
    private let resourceProfilerLock = NSLock()
    private let motionQueue = OperationQueue()
    private let fusionQueue = OperationQueue()
    private let barometerQueue = OperationQueue()
    private let recordingQueue = OperationQueue()
    private var nedReference: CLLocation?
    private var lastBarometerSample: (hM: Double, tS: TimeInterval)?
    private var filteredVerticalUpMps: Double?
    private var streamStartTime: Date?
    private var lastMotionPublishTS: TimeInterval?
    private var lastBaroPublishTS: TimeInterval?
    private var lastFusionUiPublishTS: TimeInterval?
    private var lastFusionProfilingPublishTS: TimeInterval?
    private var lastResourceUsagePublishTS: TimeInterval?
    private var lastFusionImuSampleDate: Date?
    private var lastRoadEventNavigationDate: Date?
    private var fusionImuHistory: [(date: Date, sample: RawMotionInput)] = []
    private var lastStreamHealthPublishTS: TimeInterval?
    private var lastTripStatsPublishTS: TimeInterval?
    private var lastImuUiSampleDate: Date?
    private var lastMotionErrorMessage: String?
    private var lastLocationErrorMessage: String?
    private var lastRecordingErrorMessage: String?
    private var activeRawLog: RawSessionLog?
    private var activeRawEvents: [RawSensorEventEnvelope] = []
    private var pendingRecordedSessions: [RawSessionSummary] = []
    private var recordedSessionStatusMessages: [UUID: String] = [:]
    private var recordedSessionDetailMessages: [UUID: String] = [:]
    private var playbackTask: Task<Void, Never>?
    private var streamHealthTask: Task<Void, Never>?
    private var rawImuSynchronizer = RawImuSynchronizer()
    private var lastRecordingCheckpointEventCount = 0
    private var lastRecordingCheckpointUptimeSec: TimeInterval = 0.0
    private var streamGeneration = 0
    private var roadEventStreamStartTime: Date?
    private var isForegroundForEventAudio = true
    private var latestMountQCS: Quaternion?
    private var fusionNavigationInitializedAt: Date?
    private var lastMountMemoryStoreDate: Date?
    private var fusionEngineConfigured = false
    private var fusionProfiler = FusionLoopProfiler()
    private var resourceProfiler = AppResourceUsageProfiler()
    private var motionEventDetector = MotionEventDetector()
    private let eventAudioNotifier = EventAudioNotifier()

    private struct RawMotionInput {
        let ax: Double
        let ay: Double
        let az: Double
        let gx: Double
        let gy: Double
        let gz: Double
    }

    private let motionPublishMinDtSec = 1.0 / 4.0
    private let baroPublishMinDtSec = 1.0 / 10.0
    private let fusionUiPublishMinDtSec = 1.0 / 4.0
    private let fusionProfilingPublishMinDtSec = 1.0
    private let resourceUsagePublishMinDtSec = 1.0
    private let streamHealthPublishMinDtSec = 0.5
    private let replayProgressPublishMinDtSec = 1.0 / 5.0
    private let tripStatsPublishMinDtSec = 1.0
    private let chartHistoryMaxCount = 240
    private let routeHistoryMaxCount = 21_600
    private let motionEventHistoryMaxCount = 80
    private let routeSampleMinDtSec = 1.0
    private let recordingCheckpointEventInterval = 5_000
    private let recordingCheckpointMinIntervalSec: TimeInterval = 30.0
    private let maximumPendingLiveFusionOperations = 50

    override init() {
        super.init()
        locationManager.delegate = self
        locationManager.desiredAccuracy = kCLLocationAccuracyBest
        locationManager.distanceFilter = kCLDistanceFilterNone
        locationManager.activityType = .otherNavigation
        locationManager.pausesLocationUpdatesAutomatically = false
        locationManager.allowsBackgroundLocationUpdates = true
        locationManager.showsBackgroundLocationIndicator = true
        authorization = locationManager.authorizationStatus

        motionQueue.name = "imu_gnss_phone.motion.queue"
        motionQueue.qualityOfService = .userInitiated
        motionQueue.maxConcurrentOperationCount = 1

        fusionQueue.name = "imu_gnss_phone.fusion.queue"
        fusionQueue.qualityOfService = .userInitiated
        fusionQueue.maxConcurrentOperationCount = 1

        barometerQueue.name = "imu_gnss_phone.barometer.queue"
        barometerQueue.qualityOfService = .userInitiated
        barometerQueue.maxConcurrentOperationCount = 1

        recordingQueue.name = "imu_gnss_phone.recording.queue"
        recordingQueue.qualityOfService = .utility
        recordingQueue.maxConcurrentOperationCount = 1

        resetFusionEngineState(using: mountMemorySettings, headingPriorRad: initialHeadingDegrees.map { $0 * .pi / 180.0 })
        fusionEngineConfigured = true
        fusionEngine.setHarshBehaviorPreset(harshBehaviorPreset)
        settingsControls.bind(sensorStore: self)
        publishSettingsState()
        loadRecordedSessions()
    }

    deinit {
        checkpointRecording()
        streamHealthTask?.cancel()
    }

    func start() {
        start(resetFusion: true)
    }

    private func start(resetFusion: Bool) {
        let generation = advanceStreamGeneration()
        playbackTask?.cancel()
        playbackTask = nil
        fusionQueue.cancelAllOperations()
        stopLiveMotionUpdates()
        streamMode = .live
        isLiveSensorStreamRunning = true
        activeSessionName = nil
        activeSessionID = nil
        replayProgress = 0.0
        startStreamHealthMonitor(generation: generation)
        nedReference = nil
        lastBarometerSample = nil
        filteredVerticalUpMps = nil
        streamStartTime = nil
        roadEventStreamStartTime = nil
        lastMotionPublishTS = nil
        lastBaroPublishTS = nil
        lastFusionUiPublishTS = nil
        lastFusionProfilingPublishTS = nil
        lastResourceUsagePublishTS = nil
        lastStreamHealthPublishTS = nil
        lastTripStatsPublishTS = nil
        lastImuUiSampleDate = nil
        lastMotionErrorMessage = nil
        lastLocationErrorMessage = nil
        lastRecordingErrorMessage = nil
        streamHealth = .starting
        rawImuSynchronizer.reset()
        gnssRouteHistory.removeAll(keepingCapacity: true)
        fusedRouteHistory.removeAll(keepingCapacity: true)
        nedPositionHistory.removeAll(keepingCapacity: true)
        nedVelocityHistory.removeAll(keepingCapacity: true)
        imuAccelHistory.removeAll(keepingCapacity: true)
        imuGyroHistory.removeAll(keepingCapacity: true)
        navigationVelocityHistory.removeAll(keepingCapacity: true)
        navigationEulerHistory.removeAll(keepingCapacity: true)
        navigationGyroBiasHistory.removeAll(keepingCapacity: true)
        navigationAccelBiasHistory.removeAll(keepingCapacity: true)
        fusedPositionHistory.removeAll(keepingCapacity: true)
        fusedRouteCoordinateHistory.removeAll(keepingCapacity: true)
        vehicleMotionHistory.removeAll(keepingCapacity: true)
        navigationInitialized = false
        navigationMountReady = false
        fusedLatitude = nil
        fusedLongitude = nil
        fusedAltitudeM = nil
        fusedPosNorthM = nil
        fusedPosEastM = nil
        fusedPosDownM = nil
        vehicleForwardMps = nil
        vehicleRightMps = nil
        vehicleDownMps = nil
        fusionConfidence = 0.0
        fusionProfiling = .empty
        appResourceUsage = .empty
        resetResourceProfiling()
        alignProgress = .unavailable
        vehicleSegment = nil
        motionEvents.removeAll(keepingCapacity: true)
        latestMotionEvent = nil
        tripStatsSummary = .empty
        latestMountQCS = nil
        fusionNavigationInitializedAt = nil
        lastMountMemoryStoreDate = nil
        motionEventDetector.reset()
        eventAudioNotifier.reset()
#if DEBUG
        iosAttitudeEulerDeg = nil
#endif
        if resetFusion || !fusionEngineConfigured {
            fusionEngineConfigured = true
            let mountSettings = mountMemorySettings
            let headingPriorRad = initialHeadingDegrees.map { $0 * .pi / 180.0 }
            fusionQueue.addOperation { [weak self] in
                guard let self, self.isCurrentGeneration(generation) else { return }
                self.resetFusionEngineState(using: mountSettings, headingPriorRad: headingPriorRad)
            }
        }

        if AppLaunchConfiguration.suppressesSensorHardware {
            publishSettingsState()
            updateStreamHealth(now: Date(), force: true)
            return
        }

        if authorization == .notDetermined {
            locationManager.requestWhenInUseAuthorization()
        } else if authorization == .authorizedWhenInUse {
            locationManager.requestAlwaysAuthorization()
        }
        if authorization == .authorizedWhenInUse || authorization == .authorizedAlways {
            locationManager.startUpdatingLocation()
            locationManager.startUpdatingHeading()
        }
        publishSettingsState()

        if motionManager.isAccelerometerAvailable && motionManager.isGyroAvailable {
            motionManager.accelerometerUpdateInterval = 1.0 / 100.0
            motionManager.gyroUpdateInterval = 1.0 / 100.0
            motionManager.startAccelerometerUpdates(to: motionQueue) { [weak self] data, error in
                guard let self, self.isCurrentGeneration(generation) else { return }
                if let error {
                    self.publishStreamError(channel: .motion, error: error)
                    return
                }
                guard let data else {
                    self.publishStreamError(channel: .motion, message: "Raw accelerometer sample was unavailable.")
                    return
                }
                let appleRawAccel = RawImuSynchronizer.VectorSample(
                    timestampSec: data.timestamp,
                    x: data.acceleration.x * g0Mps2,
                    y: data.acceleration.y * g0Mps2,
                    z: data.acceleration.z * g0Mps2
                )
                let accel = CoreMotionImuConvention.specificForceFromAppleRawAcceleration(appleRawAccel)
                if let sample = self.rawImuSynchronizer.pushAccel(accel) {
                    self.handleRawImuSample(sample, generation: generation)
                }
            }

            motionManager.startGyroUpdates(to: motionQueue) { [weak self] data, error in
                guard let self, self.isCurrentGeneration(generation) else { return }
                if let error {
                    self.publishStreamError(channel: .motion, error: error)
                    return
                }
                guard let data else {
                    self.publishStreamError(channel: .motion, message: "Raw gyroscope sample was unavailable.")
                    return
                }
                let gyro = RawImuSynchronizer.VectorSample(
                    timestampSec: data.timestamp,
                    x: data.rotationRate.x,
                    y: data.rotationRate.y,
                    z: data.rotationRate.z
                )
                if let sample = self.rawImuSynchronizer.pushGyro(gyro) {
                    self.handleRawImuSample(sample, generation: generation)
                }
            }
        } else {
            lastMotionErrorMessage = "Raw accelerometer or gyroscope data is unavailable on this device."
            updateStreamHealth(now: Date(), force: true)
        }

        if CMAltimeter.isRelativeAltitudeAvailable() {
            altimeter.startRelativeAltitudeUpdates(to: barometerQueue) { [weak self] data, error in
                guard let self, self.isCurrentGeneration(generation) else { return }
                if let error {
                    self.publishStreamError(channel: .barometer, error: error)
                    return
                }
                guard let data else { return }
                let hM = data.relativeAltitude.doubleValue
                let tS = data.timestamp

                var vDown: Double?
                if let prev = self.lastBarometerSample {
                    let dt = tS - prev.tS
                    if dt > 0.01 {
                        let vUp = (hM - prev.hM) / dt
                        let alpha = 0.20
                        let filteredUp = (self.filteredVerticalUpMps ?? vUp) + alpha * (vUp - (self.filteredVerticalUpMps ?? vUp))
                        self.filteredVerticalUpMps = filteredUp
                        vDown = -filteredUp
                    }
                }
                self.lastBarometerSample = (hM, tS)
                let sampleDate = self.dateFromMotionTimestamp(tS)
                self.recordBarometerSample(
                    sampleDate: sampleDate,
                    sourceUptimeSec: tS,
                    relativeAltitudeM: hM,
                    pressureKPa: data.pressure.doubleValue,
                    verticalDownVelocityMps: vDown
                )

                guard let vDown else { return }
                if let last = self.lastBaroPublishTS, (tS - last) < self.baroPublishMinDtSec {
                    return
                }
                self.lastBaroPublishTS = tS
                Task { @MainActor in
                    guard self.isCurrentGeneration(generation) else { return }
                    self.publishBarometerVelocity(vDown: vDown, sampleDate: sampleDate)
                }
            }
        } else {
            Task { @MainActor in
                self.velDownMps = nil
            }
        }
    }

    func stop() {
        persistSettledMountIfAvailable(forceCadence: true)
        fusionEngine.endTrip()
        _ = advanceStreamGeneration()
        finishRecordingIfNeeded()
        playbackTask?.cancel()
        playbackTask = nil
        streamHealthTask?.cancel()
        streamHealthTask = nil
        fusionQueue.cancelAllOperations()
        locationManager.stopUpdatingLocation()
        locationManager.stopUpdatingHeading()
        stopLiveMotionUpdates()
        altimeter.stopRelativeAltitudeUpdates()
        nedReference = nil
        lastBarometerSample = nil
        filteredVerticalUpMps = nil
        streamStartTime = nil
        roadEventStreamStartTime = nil
        lastMotionPublishTS = nil
        lastBaroPublishTS = nil
        lastFusionUiPublishTS = nil
        lastFusionProfilingPublishTS = nil
        lastResourceUsagePublishTS = nil
        lastStreamHealthPublishTS = nil
        lastTripStatsPublishTS = nil
        lastImuUiSampleDate = nil
        streamMode = .live
        isLiveSensorStreamRunning = false
        activeSessionName = nil
        activeSessionID = nil
        replayProgress = 0.0
        updateStreamHealth(now: Date(), force: true)
        publishSettingsState()
    }

    func startRecording() {
        guard streamMode == .live else { return }
        let log = RawSessionLog(
            name: "Drive \(Date().formatted(date: .abbreviated, time: .shortened))",
            startTime: Date()
        )
        rawLogLock.lock()
        activeRawLog = log
        activeRawEvents.removeAll(keepingCapacity: true)
        lastRecordingCheckpointEventCount = 0
        lastRecordingCheckpointUptimeSec = ProcessInfo.processInfo.systemUptime
        rawLogLock.unlock()
        isRecording = true
        activeSessionName = log.name
        activeSessionID = log.id
        recordedSessionStatusMessages.removeValue(forKey: log.id)
        recordedSessionDetailMessages.removeValue(forKey: log.id)
        upsertPendingRecordedSession(for: log, durationSec: 0.0)
        updateStreamHealth(now: Date(), force: true)
        publishSettingsState()
    }

    func stopRecording() {
        finishRecordingIfNeeded()
    }

    func prepareForForegroundTracking() {
        isForegroundForEventAudio = true
        guard !AppLaunchConfiguration.suppressesSensorHardware else { return }
        locationManager.allowsBackgroundLocationUpdates = true
        locationManager.showsBackgroundLocationIndicator = false
        if authorization == .authorizedWhenInUse {
            locationManager.requestAlwaysAuthorization()
        }
    }

    func prepareForBackgroundTracking() {
        isForegroundForEventAudio = false
        persistSettledMountIfAvailable(forceCadence: true)
        checkpointRecording()
        guard !AppLaunchConfiguration.suppressesSensorHardware else { return }
        locationManager.allowsBackgroundLocationUpdates = true
        locationManager.showsBackgroundLocationIndicator = true
        if authorization == .authorizedAlways {
            locationManager.startUpdatingLocation()
            locationManager.startUpdatingHeading()
        }
    }

    func applicationWillTerminate() {
        isForegroundForEventAudio = false
        persistSettledMountIfAvailable(forceCadence: true)
        checkpointRecording()
        recordingQueue.waitUntilAllOperationsAreFinished()
    }

    private func stopLiveMotionUpdates() {
        motionManager.stopDeviceMotionUpdates()
        motionManager.stopAccelerometerUpdates()
        motionManager.stopGyroUpdates()
        rawImuSynchronizer.reset()
    }

    func loadRecordedSessions() {
        recordingQueue.addOperation { [weak self] in
            guard let self else { return }
            do {
                let summaries = try self.rawSessionStore.summaries()
                Task { @MainActor in
                    self.recordedSessions = self.mergedRecordedSessions(with: summaries)
                    self.publishSettingsState()
                }
            } catch {
                print("Failed to load raw sessions: \(error)")
                Task { @MainActor in
                    self.recordedSessions = self.pendingRecordedSessions
                    self.publishSettingsState()
                }
            }
        }
    }

    func deleteSession(_ summary: RawSessionSummary) {
        guard summary.fileURL != nil else {
            pendingRecordedSessions.removeAll { $0.id == summary.id }
            recordedSessionStatusMessages.removeValue(forKey: summary.id)
            recordedSessionDetailMessages.removeValue(forKey: summary.id)
            recordedSessions = mergedRecordedSessions(with: recordedSessions.filter { !$0.isPendingSave })
            publishSettingsState()
            return
        }
        recordingQueue.addOperation { [weak self] in
            guard let self else { return }
            do {
                try self.rawSessionStore.delete(summary)
                let summaries = try self.rawSessionStore.summaries()
                Task { @MainActor in
                    self.pendingRecordedSessions.removeAll { $0.id == summary.id }
                    self.recordedSessionStatusMessages.removeValue(forKey: summary.id)
                    self.recordedSessionDetailMessages.removeValue(forKey: summary.id)
                    self.recordedSessions = self.mergedRecordedSessions(with: summaries)
                    self.publishSettingsState()
                }
            } catch {
                print("Failed to delete raw session: \(error)")
            }
        }
    }

    func recordedSessionStatusLabel(for summary: RawSessionSummary) -> String? {
        if let message = recordedSessionStatusMessages[summary.id] {
            return message
        }
        guard summary.isPendingSave else { return nil }
        if isRecording && activeSessionID == summary.id {
            return "Recording"
        }
        return "Saving"
    }

    func recordedSessionDetailMessage(for summary: RawSessionSummary) -> String? {
        recordedSessionDetailMessages[summary.id]
    }

    func setPlaybackSpeedMultiplier(_ speedMultiplier: Double) {
        playbackSpeedMultiplier = PlaybackSpeedPolicy.normalized(speedMultiplier)
        publishSettingsState()
    }

    func setHarshBehaviorPreset(_ preset: HarshBehaviorPreset) {
        guard harshBehaviorPreset != preset else { return }
        harshBehaviorPreset = preset
        HarshBehaviorPresetDefaults.save(preset)
        fusionQueue.addOperation { [weak self] in
            self?.fusionEngine.setHarshBehaviorPreset(preset)
        }
        publishSettingsState()
    }

    func setEventAudibleAlertMode(_ mode: EventAudibleAlertMode) {
        guard eventAudioSettings.mode != mode else { return }
        eventAudioSettings.mode = mode
        EventAudioSettingsDefaults.save(eventAudioSettings)
        publishSettingsState()
    }

    func setEventAlertsPlayInSilentMode(_ isEnabled: Bool) {
        guard eventAudioSettings.playDrivingAlertsInSilentMode != isEnabled else { return }
        eventAudioSettings.playDrivingAlertsInSilentMode = isEnabled
        EventAudioSettingsDefaults.save(eventAudioSettings)
        publishSettingsState()
    }

    func playTestEventAudioAlert() {
        let now = Date()
        let event = MotionEvent(
            kind: .harshBraking,
            timestamp: now,
            tSec: now.timeIntervalSinceReferenceDate
        )
        Task { @MainActor [eventAudioNotifier, eventAudioSettings] in
            eventAudioNotifier.notify(event, settings: eventAudioSettings)
        }
    }

    func setInitialHeadingDegrees(_ degrees: Double?) {
        if let degrees, !degrees.isFinite || !(0.0..<360.0).contains(degrees) { return }
        initialHeadingDegrees = degrees
        publishSettingsState()
    }

    func setMountMemoryEnabled(_ isEnabled: Bool) {
        guard mountMemorySettings.isEnabled != isEnabled else { return }
        mountMemorySettings.isEnabled = isEnabled
        MountMemoryDefaults.saveEnabled(isEnabled)
        if isEnabled,
           let latestMountQCS,
           MountMemoryPolicy.canStoreSettledMount(initializedAt: fusionNavigationInitializedAt, sampleDate: Date()) {
            storeRememberedMountIfNeeded(latestMountQCS)
        }
        publishSettingsState()
    }

    func clearRememberedMount() {
        MountMemoryDefaults.clearCalibration()
        mountMemorySettings.savedCalibration = nil
        publishSettingsState()
    }

    func replaySession(_ summary: RawSessionSummary, speedMultiplier: Double? = nil) {
        guard let fileURL = summary.fileURL else { return }
        if let speedMultiplier {
            setPlaybackSpeedMultiplier(speedMultiplier)
        }
        persistSettledMountIfAvailable(forceCadence: true)
        let generation = advanceStreamGeneration()
        finishRecordingIfNeeded()
        locationManager.stopUpdatingLocation()
        locationManager.stopUpdatingHeading()
        stopLiveMotionUpdates()
        altimeter.stopRelativeAltitudeUpdates()
        playbackTask?.cancel()
        streamHealthTask?.cancel()
        fusionQueue.cancelAllOperations()

        streamMode = .playback
        isLiveSensorStreamRunning = false
        activeSessionName = summary.name
        activeSessionID = summary.id
        replayProgress = 0.0
        resetRuntimeState(resetFusion: true)
        publishSettingsState()

        let rawSessionStore = rawSessionStore
        playbackTask = Task { [weak self] in
            guard let self else { return }
            do {
                let loadTask = Task.detached(priority: .userInitiated) {
                    let log = try rawSessionStore.load(from: fileURL)
                    try Task.checkCancellation()
                    let events = try RawSessionTimeline.events(for: log)
                    try Task.checkCancellation()
                    return (log, events)
                }

                let (log, events) = try await withTaskCancellationHandler {
                    try await loadTask.value
                } onCancel: {
                    loadTask.cancel()
                }
                try Task.checkCancellation()
                let duration = max(log.durationSec, 0.001)
                var eventIndex = 0
                var replayElapsed = ReplayBatchPolicy.initialElapsedSec(
                    firstEventElapsedSec: events.first?.elapsedSec,
                    durationSec: duration
                )
                var lastTickUptime = ProcessInfo.processInfo.systemUptime
                var lastProgressPublish = ProcessInfo.processInfo.systemUptime

                while eventIndex < events.count {
                    if Task.isCancelled { return }
                    let speed = await MainActor.run {
                        PlaybackSpeedPolicy.normalized(self.playbackSpeedMultiplier)
                    }
                    let now = ProcessInfo.processInfo.systemUptime
                    replayElapsed = ReplayBatchPolicy.advancedElapsedSec(
                        previousElapsedSec: replayElapsed,
                        wallDeltaSec: now - lastTickUptime,
                        speedMultiplier: speed,
                        durationSec: duration
                    )
                    lastTickUptime = now

                    var processedEventCount = 0
                    while eventIndex < events.count,
                          events[eventIndex].elapsedSec <= replayElapsed,
                          processedEventCount < ReplayBatchPolicy.maximumEventsPerBatch {
                        self.applyReplayEvent(events[eventIndex], sessionStart: log.startTime, generation: generation)
                        eventIndex += 1
                        processedEventCount += 1
                    }

                    if now - lastProgressPublish >= self.replayProgressPublishMinDtSec {
                        lastProgressPublish = now
                        let progress = min(max(replayElapsed / duration, 0.0), 1.0)
                        await MainActor.run {
                            guard self.isCurrentGeneration(generation) else { return }
                            self.replayProgress = progress
                            self.publishSettingsState()
                        }
                    }

                    if ReplayBatchPolicy.shouldSleepAfterBatch(processedEventCount: processedEventCount) {
                        try await Task.sleep(
                            nanoseconds: UInt64(ReplayBatchPolicy.defaultTickIntervalSec * 1_000_000_000.0)
                        )
                    } else {
                        await Task.yield()
                    }
                }
                await MainActor.run {
                    guard self.isCurrentGeneration(generation) else { return }
                    self.replayProgress = 1.0
                    self.publishSettingsState()
                }
            } catch is CancellationError {
                return
            } catch {
                print("Replay failed: \(error)")
                await MainActor.run {
                    guard self.isCurrentGeneration(generation) else { return }
                    self.streamMode = .live
                    self.isLiveSensorStreamRunning = false
                    self.activeSessionName = nil
                    self.activeSessionID = nil
                    self.replayProgress = 0.0
                    self.publishSettingsState()
                }
            }
        }
    }

    func stopPlayback() {
        persistSettledMountIfAvailable(forceCadence: true)
        _ = advanceStreamGeneration()
        playbackTask?.cancel()
        playbackTask = nil
        fusionQueue.cancelAllOperations()
        streamMode = .live
        isLiveSensorStreamRunning = false
        activeSessionName = nil
        activeSessionID = nil
        replayProgress = 0.0
        publishSettingsState()
        start(resetFusion: true)
    }

    private func resetRuntimeState(resetFusion: Bool = false) {
        nedReference = nil
        lastBarometerSample = nil
        filteredVerticalUpMps = nil
        streamStartTime = nil
        roadEventStreamStartTime = nil
        lastMotionPublishTS = nil
        lastBaroPublishTS = nil
        lastFusionUiPublishTS = nil
        lastFusionProfilingPublishTS = nil
        lastResourceUsagePublishTS = nil
        gnssRouteHistory.removeAll(keepingCapacity: true)
        fusedRouteHistory.removeAll(keepingCapacity: true)
        nedPositionHistory.removeAll(keepingCapacity: true)
        nedVelocityHistory.removeAll(keepingCapacity: true)
        imuAccelHistory.removeAll(keepingCapacity: true)
        imuGyroHistory.removeAll(keepingCapacity: true)
        navigationVelocityHistory.removeAll(keepingCapacity: true)
        navigationEulerHistory.removeAll(keepingCapacity: true)
        navigationGyroBiasHistory.removeAll(keepingCapacity: true)
        navigationAccelBiasHistory.removeAll(keepingCapacity: true)
        fusedPositionHistory.removeAll(keepingCapacity: true)
        fusedRouteCoordinateHistory.removeAll(keepingCapacity: true)
        vehicleMotionHistory.removeAll(keepingCapacity: true)
        navigationInitialized = false
        navigationMountReady = false
        latitude = nil
        longitude = nil
        altitudeM = nil
        posNorthM = nil
        posEastM = nil
        posDownM = nil
        speedMps = nil
        courseDeg = nil
        velNorthMps = nil
        velEastMps = nil
        velDownMps = nil
        horizontalAccuracyM = nil
        verticalAccuracyM = nil
        locationTimestamp = nil
        fusedLatitude = nil
        fusedLongitude = nil
        fusedAltitudeM = nil
        fusedPosNorthM = nil
        fusedPosEastM = nil
        fusedPosDownM = nil
        vehicleForwardMps = nil
        vehicleRightMps = nil
        vehicleDownMps = nil
        fusionConfidence = 0.0
        fusionProfiling = .empty
        appResourceUsage = .empty
        resetResourceProfiling()
        alignProgress = .unavailable
        vehicleSegment = nil
        motionEvents.removeAll(keepingCapacity: true)
        latestMotionEvent = nil
        tripStatsSummary = .empty
        latestMountQCS = nil
        fusionNavigationInitializedAt = nil
        lastMountMemoryStoreDate = nil
        motionEventDetector.reset()
        eventAudioNotifier.reset()
#if DEBUG
        iosAttitudeEulerDeg = nil
#endif
        fusionQueue.cancelAllOperations()
        if resetFusion {
            fusionEngineConfigured = true
            let generation = currentStreamGeneration()
            let mountSettings = mountMemorySettings
            let headingPriorRad = initialHeadingDegrees.map { $0 * .pi / 180.0 }
            fusionQueue.addOperation { [weak self] in
                guard let self, self.isCurrentGeneration(generation) else { return }
                self.resetFusionEngineState(using: mountSettings, headingPriorRad: headingPriorRad)
            }
        }
    }

    private func handleRawImuSample(_ sample: RawImuSynchronizer.FusedSample, generation: Int) {
        let timestampSec = sample.timestampSec
        let sampleDate = dateFromMotionTimestamp(timestampSec)
        recordResourceUsage { $0.recordImuCallback(now: ProcessInfo.processInfo.systemUptime) }
        let ax = sample.accel.x
        let ay = sample.accel.y
        let az = sample.accel.z
        let gx = sample.gyro.x
        let gy = sample.gyro.y
        let gz = sample.gyro.z

        recordImuSample(
            sampleDate: sampleDate,
            sourceUptimeSec: timestampSec,
            ax: ax,
            ay: ay,
            az: az,
            gx: gx,
            gy: gy,
            gz: gz,
            attitudeRollRad: nil,
            attitudePitchRad: nil,
            attitudeYawRad: nil
        )

        enqueueFusion(generation: generation, dropsWhenBacklogged: true) { store in
            store.runNavigationPredict(
                sampleDate: sampleDate,
                ax: ax,
                ay: ay,
                az: az,
                gx: gx,
                gy: gy,
                gz: gz,
                generation: generation
            )
        }

        if let last = lastMotionPublishTS, (timestampSec - last) < motionPublishMinDtSec {
            return
        }
        lastMotionPublishTS = timestampSec
        Task { @MainActor in
            guard self.isCurrentGeneration(generation) else { return }
            self.publishImuSample(ax: ax, ay: ay, az: az, gx: gx, gy: gy, gz: gz, sampleDate: sampleDate)
        }
    }

    private func recordImuSample(
        sampleDate: Date,
        sourceUptimeSec: Double,
        ax: Double,
        ay: Double,
        az: Double,
        gx: Double,
        gy: Double,
        gz: Double,
        attitudeRollRad: Double?,
        attitudePitchRad: Double?,
        attitudeYawRad: Double?
    ) {
        guard let elapsed = recordingElapsed(for: sampleDate) else { return }
        appendRawEvent(.imu(
            RawImuSample(
                sourceUptimeSec: sourceUptimeSec,
                accelXMps2: ax,
                accelYMps2: ay,
                accelZMps2: az,
                gyroXRadps: gx,
                gyroYRadps: gy,
                gyroZRadps: gz,
                attitudeReferenceFrame: CoreMotionImuConvention.sensorFusionSpecificForceFrame,
                attitudeRollRad: attitudeRollRad,
                attitudePitchRad: attitudePitchRad,
                attitudeYawRad: attitudeYawRad
            ),
            elapsedSec: elapsed,
            wallTime: sampleDate
        ))
    }

    private func recordGnssSample(
        sampleDate: Date,
        latitudeDeg: Double,
        longitudeDeg: Double,
        altitudeM: Double,
        horizontalAccuracyM: Double?,
        verticalAccuracyM: Double?,
        speedMps: Double?,
        courseDeg: Double?,
        speedAccuracyMps: Double?,
        courseAccuracyDeg: Double?,
        posN: Double?,
        posE: Double?,
        posD: Double?,
        velN: Double?,
        velE: Double?,
        velD: Double?
    ) {
        guard let elapsed = recordingElapsed(for: sampleDate) else { return }
        appendRawEvent(.gnss(
            RawGnssSample(
                latitudeDeg: latitudeDeg,
                longitudeDeg: longitudeDeg,
                altitudeM: altitudeM,
                horizontalAccuracyM: horizontalAccuracyM,
                verticalAccuracyM: verticalAccuracyM,
                speedMps: speedMps,
                courseDeg: courseDeg,
                speedAccuracyMps: speedAccuracyMps,
                courseAccuracyDeg: courseAccuracyDeg,
                positionNorthM: posN,
                positionEastM: posE,
                positionDownM: posD,
                velocityNorthMps: velN,
                velocityEastMps: velE,
                velocityDownMps: velD
            ),
            elapsedSec: elapsed,
            wallTime: sampleDate
        ))
    }

    private func recordBarometerSample(
        sampleDate: Date,
        sourceUptimeSec: Double,
        relativeAltitudeM: Double,
        pressureKPa: Double?,
        verticalDownVelocityMps: Double?
    ) {
        guard let elapsed = recordingElapsed(for: sampleDate) else { return }
        appendRawEvent(.barometer(
            RawBarometerSample(
                sourceUptimeSec: sourceUptimeSec,
                relativeAltitudeM: relativeAltitudeM,
                pressureKPa: pressureKPa,
                derivedVerticalVelocityDownMps: verticalDownVelocityMps
            ),
            elapsedSec: elapsed,
            wallTime: sampleDate
        ))
    }

    private func recordingElapsed(for date: Date) -> Double? {
        rawLogLock.lock()
        defer { rawLogLock.unlock() }
        guard let startTime = activeRawLog?.startTime else { return nil }
        return max(0.0, date.timeIntervalSince(startTime))
    }

    private func appendRawEvent(_ event: RawSensorEventEnvelope) {
        var checkpoint: RawSessionLog?
        rawLogLock.lock()
        if var log = activeRawLog {
            activeRawEvents.append(event)
            let eventCount = activeRawEvents.count
            let now = ProcessInfo.processInfo.systemUptime
            let hasEnoughEvents = eventCount - lastRecordingCheckpointEventCount >= recordingCheckpointEventInterval
            let hasEnoughTime = now - lastRecordingCheckpointUptimeSec >= recordingCheckpointMinIntervalSec
            if hasEnoughEvents && hasEnoughTime {
                lastRecordingCheckpointEventCount = eventCount
                lastRecordingCheckpointUptimeSec = now
                log.events = activeRawEvents
                checkpoint = log
            }
        }
        rawLogLock.unlock()

        if let checkpoint {
            saveRecordingCheckpoint(checkpoint)
        }
    }

    private func applyReplayEvent(_ event: RawReplayEvent, sessionStart: Date, generation: Int) {
        let sampleDate = sessionStart.addingTimeInterval(event.elapsedSec)

        switch event {
        case .imu(_, let sample):
            guard let accel = CoreMotionImuConvention.specificForceComponents(
                accelXMps2: sample.accelXMps2,
                accelYMps2: sample.accelYMps2,
                accelZMps2: sample.accelZMps2,
                attitudeReferenceFrame: sample.attitudeReferenceFrame
            ) else {
                publishStreamError(
                    channel: .motion,
                    message: "Recorded IMU sample uses unsupported acceleration convention: \(sample.attitudeReferenceFrame ?? "unknown")."
                )
                return
            }
            enqueueFusion(generation: generation) { store in
                store.runNavigationPredict(
                    sampleDate: sampleDate,
                    ax: accel.x,
                    ay: accel.y,
                    az: accel.z,
                    gx: sample.gyroXRadps,
                    gy: sample.gyroYRadps,
                    gz: sample.gyroZRadps,
                    generation: generation
                )
            }
            let shouldPublishMotionUi: Bool
            let now = ProcessInfo.processInfo.systemUptime
            if let last = lastMotionPublishTS, now - last < motionPublishMinDtSec {
                shouldPublishMotionUi = false
            } else {
                lastMotionPublishTS = now
                shouldPublishMotionUi = true
            }
            if shouldPublishMotionUi {
                Task { @MainActor in
                    guard self.isCurrentGeneration(generation) else { return }
                    self.publishImuSample(
                        ax: accel.x,
                        ay: accel.y,
                        az: accel.z,
                        gx: sample.gyroXRadps,
                        gy: sample.gyroYRadps,
                        gz: sample.gyroZRadps,
                        sampleDate: sampleDate
                    )
#if DEBUG
                    if let rollRad = sample.attitudeRollRad,
                       let pitchRad = sample.attitudePitchRad,
                       let yawRad = sample.attitudeYawRad {
                        self.publishIosAttitude(
                            rollRad: rollRad,
                            pitchRad: pitchRad,
                            yawRad: yawRad,
                            sampleDate: sampleDate
                        )
                    }
#endif
                }
            }

        case .gnss(_, let sample):
            let fallbackPosition = fallbackNedPosition(
                latitudeDeg: sample.latitudeDeg,
                longitudeDeg: sample.longitudeDeg,
                altitudeM: sample.altitudeM,
                horizontalAccuracyM: sample.horizontalAccuracyM,
                verticalAccuracyM: sample.verticalAccuracyM,
                sampleDate: sampleDate
            )
            let fallbackVelocity = fallbackNedVelocity(
                speedMps: sample.speedMps,
                courseDeg: sample.courseDeg,
                courseAccuracyDeg: sample.courseAccuracyDeg
            )
            let posN = sample.positionNorthM ?? fallbackPosition.n
            let posE = sample.positionEastM ?? fallbackPosition.e
            let posD = sample.positionDownM ?? fallbackPosition.d
            let velN = sample.velocityNorthMps ?? fallbackVelocity.n
            let velE = sample.velocityEastMps ?? fallbackVelocity.e
            let velD = sample.velocityDownMps ?? velDownMps
            let hAcc = sample.horizontalAccuracyM ?? 25.0
            let vAcc = sample.verticalAccuracyM ?? 50.0

            enqueueFusion(generation: generation) { store in
                store.runNavigationFuseGps(
                    sampleDate: sampleDate,
                    latitudeDeg: sample.latitudeDeg,
                    longitudeDeg: sample.longitudeDeg,
                    altitudeM: sample.altitudeM,
                    posN: posN,
                    posE: posE,
                    posD: posD,
                    velN: velN,
                    velE: velE,
                    velD: velD,
                    hAcc: hAcc,
                    vAcc: vAcc,
                    courseDeg: sample.courseDeg,
                    speedAccuracyMps: sample.speedAccuracyMps,
                    courseAccuracyDeg: sample.courseAccuracyDeg,
                    generation: generation
                )
            }
            Task { @MainActor in
                guard self.isCurrentGeneration(generation) else { return }
                self.publishGnssSample(
                    sampleDate: sampleDate,
                    latitudeDeg: sample.latitudeDeg,
                    longitudeDeg: sample.longitudeDeg,
                    altitudeM: sample.altitudeM,
                    posN: posN,
                    posE: posE,
                    posD: posD,
                    speedMps: sample.speedMps,
                    courseDeg: sample.courseDeg,
                    velN: velN,
                    velE: velE,
                    velD: velD,
                    horizontalAccuracyM: sample.horizontalAccuracyM,
                    verticalAccuracyM: sample.verticalAccuracyM
                )
            }

        case .barometer(_, let sample):
            guard let vDown = sample.derivedVerticalVelocityDownMps else { return }
            Task { @MainActor in
                guard self.isCurrentGeneration(generation) else { return }
                self.publishBarometerVelocity(vDown: vDown, sampleDate: sampleDate)
            }
        }
    }

    private func fallbackNedPosition(
        latitudeDeg: Double,
        longitudeDeg: Double,
        altitudeM: Double,
        horizontalAccuracyM: Double?,
        verticalAccuracyM: Double?,
        sampleDate: Date
    ) -> (n: Double?, e: Double?, d: Double?) {
        let coordinate = CLLocationCoordinate2D(latitude: latitudeDeg, longitude: longitudeDeg)
        guard CLLocationCoordinate2DIsValid(coordinate) else { return (nil, nil, nil) }
        let location = CLLocation(
            coordinate: coordinate,
            altitude: altitudeM,
            horizontalAccuracy: horizontalAccuracyM ?? 25.0,
            verticalAccuracy: verticalAccuracyM ?? 50.0,
            timestamp: sampleDate
        )
        return computeNEDPositionFromGnss(current: location)
    }

    private func fallbackNedVelocity(
        speedMps: Double?,
        courseDeg: Double?,
        courseAccuracyDeg: Double?
    ) -> (n: Double?, e: Double?) {
        guard let velocity = GnssVelocityResolver.horizontalVelocity(
            speedMps: speedMps,
            courseDeg: courseDeg,
            courseAccuracyDeg: courseAccuracyDeg
        ) else { return (nil, nil) }
        return (velocity.northMps, velocity.eastMps)
    }

    private func finishRecordingIfNeeded() {
        rawLogLock.lock()
        var log = activeRawLog
        if log != nil {
            log?.events = activeRawEvents
        }
        activeRawLog = nil
        activeRawEvents.removeAll(keepingCapacity: true)
        lastRecordingCheckpointEventCount = 0
        rawLogLock.unlock()

        guard let log else {
            isRecording = false
            if streamMode == .live {
                activeSessionName = nil
                activeSessionID = nil
            }
            publishSettingsState()
            return
        }
        guard !log.events.isEmpty else {
            upsertPendingRecordedSession(for: log, durationSec: max(0.0, Date().timeIntervalSince(log.startTime)))
            recordedSessionStatusMessages[log.id] = "No Data"
            recordedSessionDetailMessages[log.id] = "Recording stopped before any IMU, GNSS, or barometer sample was captured."
            recordedSessions = mergedRecordedSessions(with: recordedSessions.filter { !$0.isPendingSave })
            lastRecordingErrorMessage = "Recording stopped before any sensor samples were captured."
            updateStreamHealth(now: Date(), force: true)
            isRecording = false
            if streamMode == .live {
                activeSessionName = nil
                activeSessionID = nil
            }
            publishSettingsState()
            return
        }
        upsertPendingRecordedSession(for: log, durationSec: max(0.0, Date().timeIntervalSince(log.startTime)))
        recordingQueue.cancelAllOperations()
        saveRecording(log, reason: "save raw session", refreshSummaries: true)
        isRecording = false
        if streamMode == .live {
            activeSessionName = nil
            activeSessionID = nil
        }
        publishSettingsState()
    }

    func checkpointRecording() {
        rawLogLock.lock()
        var log = activeRawLog
        if log != nil {
            log?.events = activeRawEvents
        }
        lastRecordingCheckpointEventCount = activeRawEvents.count
        lastRecordingCheckpointUptimeSec = ProcessInfo.processInfo.systemUptime
        rawLogLock.unlock()

        guard let log, !log.events.isEmpty else { return }
        saveRecordingCheckpoint(log)
    }

    private func saveRecordingCheckpoint(_ log: RawSessionLog) {
        saveRecording(log, reason: "checkpoint raw session", refreshSummaries: false)
    }

    private func saveRecording(_ log: RawSessionLog, reason: String, refreshSummaries: Bool) {
        recordingQueue.addOperation { [weak self] in
            guard let self else { return }
            do {
                _ = try self.rawSessionStore.save(log)
                Task { @MainActor in
                    self.lastRecordingErrorMessage = nil
                    self.recordedSessionDetailMessages.removeValue(forKey: log.id)
                    self.updateStreamHealth(now: Date(), force: true)
                    self.publishSettingsState()
                }
                if refreshSummaries {
                    Task { @MainActor in
                        self.pendingRecordedSessions.removeAll { $0.id == log.id }
                        self.recordedSessionStatusMessages.removeValue(forKey: log.id)
                        self.recordedSessionDetailMessages.removeValue(forKey: log.id)
                        self.loadRecordedSessions()
                    }
                }
            } catch {
                let errorMessage = Self.recordingErrorMessage(error)
                print("Failed to \(reason): \(errorMessage)")
                self.rawSessionStore.writeSaveFailureDiagnostic(log: log, reason: reason, error: error)
                Task { @MainActor in
                    self.lastRecordingErrorMessage = errorMessage
                    if refreshSummaries {
                        self.recordedSessionStatusMessages[log.id] = "Save Failed"
                        self.recordedSessionDetailMessages[log.id] = errorMessage
                        self.recordedSessions = self.mergedRecordedSessions(
                            with: self.recordedSessions.filter { !$0.isPendingSave }
                        )
                    }
                    self.updateStreamHealth(now: Date(), force: true)
                    self.publishSettingsState()
                }
            }
        }
    }

    private static func recordingErrorMessage(_ error: Error) -> String {
        let localized = error.localizedDescription
        let reflected = String(reflecting: error)
        if reflected.isEmpty || reflected == localized {
            return localized
        }
        return "\(localized) (\(reflected))"
    }

    private func upsertPendingRecordedSession(for log: RawSessionLog, durationSec: Double) {
        let pendingSummary = RawSessionSummary(
            id: log.id,
            name: log.name,
            startTime: log.startTime,
            durationSec: durationSec,
            imuCount: log.imuCount,
            gnssCount: log.gnssCount,
            barometerCount: log.barometerCount,
            fileURL: nil
        )
        pendingRecordedSessions.removeAll { $0.id == pendingSummary.id }
        pendingRecordedSessions.insert(pendingSummary, at: 0)
        recordedSessions = mergedRecordedSessions(with: recordedSessions.filter { !$0.isPendingSave })
    }

    private func publishSettingsState() {
        settingsControls.update(
            SettingsControlState(
                authorization: authorization,
                streamMode: streamMode,
                isLiveSensorStreamRunning: isLiveSensorStreamRunning,
                activeSessionName: activeSessionName,
                replayProgress: replayProgress,
                playbackSpeedMultiplier: playbackSpeedMultiplier,
                harshBehaviorPreset: harshBehaviorPreset,
                eventAudioSettings: eventAudioSettings,
                mountMemorySettings: mountMemorySettings,
                initialHeadingDegrees: initialHeadingDegrees,
                isRecording: isRecording,
                savedSessionCount: recordedSessions.count
            )
        )
    }

    private func mergedRecordedSessions(with savedSummaries: [RawSessionSummary]) -> [RawSessionSummary] {
        let savedIDs = Set(savedSummaries.map(\.id))
        let pending = pendingRecordedSessions.filter { !savedIDs.contains($0.id) }
        return (pending + savedSummaries).sorted { lhs, rhs in
            lhs.startTime > rhs.startTime
        }
    }

    private enum StreamErrorChannel {
        case motion
        case barometer
        case location
    }

    private func advanceStreamGeneration() -> Int {
        streamGenerationLock.lock()
        streamGeneration += 1
        let generation = streamGeneration
        streamGenerationLock.unlock()
        return generation
    }

    private func currentStreamGeneration() -> Int {
        streamGenerationLock.lock()
        let generation = streamGeneration
        streamGenerationLock.unlock()
        return generation
    }

    private func isCurrentGeneration(_ generation: Int) -> Bool {
        streamGenerationLock.lock()
        let isCurrent = generation == streamGeneration
        streamGenerationLock.unlock()
        return isCurrent
    }

    private func enqueueFusion(
        generation: Int,
        dropsWhenBacklogged: Bool = false,
        _ operation: @escaping (SensorStore) -> Void
    ) {
        let pendingOperations = fusionQueue.operationCount
        if dropsWhenBacklogged, pendingOperations > maximumPendingLiveFusionOperations {
            AppPerformanceSignposts.event("Fusion Drop Backlog")
            recordResourceUsage { $0.recordFusionDrop(queueDepth: pendingOperations, now: ProcessInfo.processInfo.systemUptime) }
            return
        }
        recordResourceUsage { $0.recordFusionEnqueue(queueDepth: pendingOperations + 1, now: ProcessInfo.processInfo.systemUptime) }
        fusionQueue.addOperation { [weak self] in
            guard let self, self.isCurrentGeneration(generation) else { return }
            operation(self)
        }
    }

    private func startStreamHealthMonitor(generation: Int) {
        streamHealthTask?.cancel()
        streamHealthTask = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 500_000_000)
                guard let self else { return }
                await MainActor.run {
                    guard self.isCurrentGeneration(generation) else { return }
                    self.updateStreamHealth(now: Date(), force: true)
                }
            }
        }
    }

    private func updateStreamHealth(now: Date, force: Bool = false) {
        let uptime = ProcessInfo.processInfo.systemUptime
        if !force,
           let lastStreamHealthPublishTS,
           uptime - lastStreamHealthPublishTS < streamHealthPublishMinDtSec {
            return
        }
        lastStreamHealthPublishTS = uptime
        streamHealth = StreamHealth.evaluate(
            now: now,
            lastImuSampleDate: lastImuUiSampleDate,
            lastGnssSampleDate: locationTimestamp,
            motionError: lastMotionErrorMessage,
            locationError: lastLocationErrorMessage,
            recordingError: lastRecordingErrorMessage,
            isRecording: isRecording
        )
        if streamHealth.imu == .stale {
            fusionConfidence = min(fusionConfidence, 0.2)
        }
    }

    private func publishStreamError(channel: StreamErrorChannel, error: Error) {
        publishStreamError(channel: channel, message: error.localizedDescription)
    }

    private func publishStreamError(channel: StreamErrorChannel, message: String) {
        Task { @MainActor in
            switch channel {
            case .motion:
                self.lastMotionErrorMessage = message
            case .barometer:
                break
            case .location:
                self.lastLocationErrorMessage = message
            }
            self.updateStreamHealth(now: Date(), force: true)
        }
    }

    private func isUsableLiveLocation(_ location: CLLocation, now: Date = Date()) -> Bool {
        guard CLLocationCoordinate2DIsValid(location.coordinate) else { return false }
        guard location.horizontalAccuracy >= 0.0 else { return false }
        guard now.timeIntervalSince(location.timestamp) <= 5.0 else { return false }
        return true
    }
}

extension SensorStore: CLLocationManagerDelegate {
    func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        Task { @MainActor in
            self.authorization = manager.authorizationStatus
            if self.authorization == .authorizedWhenInUse {
                manager.requestAlwaysAuthorization()
            }
            if self.authorization == .authorizedWhenInUse || self.authorization == .authorizedAlways {
                manager.startUpdatingLocation()
                manager.startUpdatingHeading()
            }
            self.publishSettingsState()
        }
    }

    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        guard let loc = locations.last else { return }
        guard streamMode == .playback || isUsableLiveLocation(loc) else {
            publishStreamError(channel: .location, message: "Location sample was stale or invalid.")
            return
        }
        lastLocationErrorMessage = nil
        let generation = currentStreamGeneration()
        recordResourceUsage { $0.recordGnssCallback(now: ProcessInfo.processInfo.systemUptime) }
        let nedPosition = computeNEDPositionFromGnss(current: loc)
        let nedVelocity = computeNEDVelocityFromGnss(current: loc)

        let posN = nedPosition.n
        let posE = nedPosition.e
        let posD = nedPosition.d
        let velN = nedVelocity.n
        let velE = nedVelocity.e
        let velD = self.velDownMps
        let hAcc = loc.horizontalAccuracy
        let vAcc = loc.verticalAccuracy
        let latitudeDeg = loc.coordinate.latitude
        let longitudeDeg = loc.coordinate.longitude
        let altitudeM = loc.altitude
        let courseDeg = loc.course >= 0 ? loc.course : nil
        let speedMps = loc.speed >= 0 ? loc.speed : nil
        let speedAccuracyMps = loc.speedAccuracy >= 0 ? loc.speedAccuracy : nil
        let courseAccuracyDeg = loc.courseAccuracy >= 0 ? loc.courseAccuracy : nil
        recordGnssSample(
            sampleDate: loc.timestamp,
            latitudeDeg: latitudeDeg,
            longitudeDeg: longitudeDeg,
            altitudeM: altitudeM,
            horizontalAccuracyM: hAcc >= 0 ? hAcc : nil,
            verticalAccuracyM: vAcc >= 0 ? vAcc : nil,
            speedMps: speedMps,
            courseDeg: courseDeg,
            speedAccuracyMps: speedAccuracyMps,
            courseAccuracyDeg: courseAccuracyDeg,
            posN: posN,
            posE: posE,
            posD: posD,
            velN: velN,
            velE: velE,
            velD: velD
        )
        enqueueFusion(generation: generation) { store in
            store.runNavigationFuseGps(
                sampleDate: loc.timestamp,
                latitudeDeg: latitudeDeg,
                longitudeDeg: longitudeDeg,
                altitudeM: altitudeM,
                posN: posN,
                posE: posE,
                posD: posD,
                velN: velN,
                velE: velE,
                velD: velD,
                hAcc: hAcc,
                vAcc: vAcc,
                courseDeg: courseDeg,
                speedAccuracyMps: speedAccuracyMps,
                courseAccuracyDeg: courseAccuracyDeg,
                generation: generation
            )
        }

        Task { @MainActor in
            guard self.isCurrentGeneration(generation) else { return }
            self.publishGnssSample(
                sampleDate: loc.timestamp,
                latitudeDeg: latitudeDeg,
                longitudeDeg: longitudeDeg,
                altitudeM: altitudeM,
                posN: nedPosition.n,
                posE: nedPosition.e,
                posD: nedPosition.d,
                speedMps: speedMps,
                courseDeg: courseDeg,
                velN: nedVelocity.n,
                velE: nedVelocity.e,
                velD: self.velDownMps,
                horizontalAccuracyM: hAcc >= 0 ? hAcc : nil,
                verticalAccuracyM: vAcc >= 0 ? vAcc : nil
            )
        }
    }

    func locationManager(_ manager: CLLocationManager, didFailWithError error: Error) {
        print("Location error: \(error)")
        publishStreamError(channel: .location, error: error)
    }

    private func computeNEDVelocityFromGnss(current: CLLocation) -> (n: Double?, e: Double?, d: Double?) {
        guard let velocity = GnssVelocityResolver.horizontalVelocity(
            speedMps: current.speed,
            courseDeg: current.course,
            courseAccuracyDeg: current.courseAccuracy >= 0 ? current.courseAccuracy : nil
        ) else { return (nil, nil, nil) }
        // Vertical velocity is provided by barometer updates in this app.
        return (velocity.northMps, velocity.eastMps, nil)
    }

    private func computeNEDPositionFromGnss(current: CLLocation) -> (n: Double?, e: Double?, d: Double?) {
        if nedReference == nil {
            nedReference = current
            return (0.0, 0.0, 0.0)
        }

        guard let reference = nedReference else {
            return (nil, nil, nil)
        }

        let lat0Rad = reference.coordinate.latitude * .pi / 180.0
        let metersPerDegLat = 111_132.92
            - 559.82 * cos(2.0 * lat0Rad)
            + 1.175 * cos(4.0 * lat0Rad)
            - 0.0023 * cos(6.0 * lat0Rad)
        let metersPerDegLon = 111_412.84 * cos(lat0Rad)
            - 93.5 * cos(3.0 * lat0Rad)
            + 0.118 * cos(5.0 * lat0Rad)

        let dLatDeg = current.coordinate.latitude - reference.coordinate.latitude
        let dLonDeg = current.coordinate.longitude - reference.coordinate.longitude
        let dAltM = current.altitude - reference.altitude

        let n = dLatDeg * metersPerDegLat
        let e = dLonDeg * metersPerDegLon
        let d = -dAltM
        return (n, e, d)
    }

    private func runNavigationPredict(
        sampleDate: Date,
        ax: Double,
        ay: Double,
        az: Double,
        gx: Double,
        gy: Double,
        gz: Double,
        generation: Int
    ) {
        let fusionStartTS = ProcessInfo.processInfo.systemUptime
        let result = AppPerformanceSignposts.interval("Fusion IMU Update") {
            fusionEngine.processImu(
                sampleDate: sampleDate,
                accelMps2: (x: ax, y: ay, z: az),
                gyroRadps: (x: gx, y: gy, z: gz)
            )
        }
        recordFusionProfiling(
            loop: .imu,
            durationSec: ProcessInfo.processInfo.systemUptime - fusionStartTS,
            generation: generation
        )
        if result?.status.inputError == false {
            lastFusionImuSampleDate = sampleDate
            fusionImuHistory.append((sampleDate, RawMotionInput(ax: ax, ay: ay, az: az, gx: gx, gy: gy, gz: gz)))
            if fusionImuHistory.count > 128 {
                fusionImuHistory.removeFirst(fusionImuHistory.count - 128)
            }
        }
        if let snapshot = result?.snapshot,
           let raw = matchingImuSample(for: snapshot.sampleDate),
           snapshot.sampleDate != lastRoadEventNavigationDate,
           result?.status.navigationUsable == true {
            lastRoadEventNavigationDate = snapshot.sampleDate
            publishRoadEventsFromFusionSnapshot(
                snapshot,
                sampleDate: snapshot.sampleDate,
                ax: raw.ax, ay: raw.ay, az: raw.az,
                gx: raw.gx, gy: raw.gy, gz: raw.gz,
                generation: generation
            )
        }
        publishFusionResult(result, sampleDate: sampleDate)
    }

    private func runNavigationFuseGps(
        sampleDate: Date,
        latitudeDeg: Double,
        longitudeDeg: Double,
        altitudeM: Double,
        posN: Double?,
        posE: Double?,
        posD: Double?,
        velN: Double?,
        velE: Double?,
        velD: Double?,
        hAcc: Double,
        vAcc: Double,
        courseDeg: Double?,
        speedAccuracyMps: Double?,
        courseAccuracyDeg: Double?,
        generation: Int
    ) {
        _ = posN
        _ = posE
        _ = posD
        guard FusionTimingPolicy.hasFreshImu(
            for: sampleDate,
            lastImuSampleDate: lastFusionImuSampleDate
        ) else {
            return
        }
        guard let input = GnssFusionInput.make(
            latitudeDeg: latitudeDeg,
            longitudeDeg: longitudeDeg,
            altitudeM: altitudeM,
            velN: velN,
            velE: velE,
            hAcc: hAcc,
            vAcc: vAcc,
            speedAccuracyMps: speedAccuracyMps,
            courseAccuracyDeg: courseAccuracyDeg
        ) else {
            return
        }
        let fusionStartTS = ProcessInfo.processInfo.systemUptime
        let result = AppPerformanceSignposts.interval("Fusion GNSS Update") {
            fusionEngine.processGnss(
                sampleDate: sampleDate,
                latitudeDeg: latitudeDeg,
                longitudeDeg: longitudeDeg,
                altitudeM: altitudeM,
                positionStdM: (
                    n: input.positionStdM.north,
                    e: input.positionStdM.east,
                    d: input.positionStdM.down
                ),
                velocityNedMps: input.velocityNedMps,
                horizontalVelocityCovariance: input.horizontalVelocityCovariance
            )
        }
        recordFusionProfiling(
            loop: .gnss,
            durationSec: ProcessInfo.processInfo.systemUptime - fusionStartTS,
            generation: generation
        )
        publishFusionResult(result, sampleDate: sampleDate)
    }

    private func resetFusionEngineState(using mountSettings: MountMemorySettings, headingPriorRad: Double?) {
        lastFusionImuSampleDate = nil
        lastRoadEventNavigationDate = nil
        fusionImuHistory.removeAll(keepingCapacity: true)
        lastFusionProfilingPublishTS = nil
        fusionProfiler.reset()
        if let savedMount = mountSettings.savedCalibration, mountSettings.isEnabled {
            fusionEngine.resetNavigationManual(qCS: savedMount.qCS, headingPriorRad: headingPriorRad)
        } else {
            fusionEngine.resetNavigationAuto(headingPriorRad: headingPriorRad)
        }
    }

    private func matchingImuSample(for date: Date) -> RawMotionInput? {
        fusionImuHistory.last(where: { FusionTimingPolicy.isSamePhysicalEpoch($0.date, date) })?.sample
    }

    private func publishFusionResult(
        _ result: FusionResult?,
        sampleDate: Date
    ) {
        guard let result else { return }
        guard shouldPublishFusionUi(status: result.status) else { return }
        let stateDate = result.snapshot?.sampleDate ?? sampleDate
        let imuSample = result.snapshot.flatMap { matchingImuSample(for: $0.sampleDate) }
        recordResourceUsage { $0.recordFusionUiPublish(now: ProcessInfo.processInfo.systemUptime) }
        Task { @MainActor in
            AppPerformanceSignposts.interval("Publish Fusion UI") {
                let tSec = self.relativeTimeSeconds(for: stateDate)
                let health = result.health.withContext(
                    initialized: result.status.navigationUsable,
                    mountReady: result.status.mountReady,
                    gnssAccuracy: GnssAccuracy(
                        horizontalAccuracyM: self.horizontalAccuracyM,
                        verticalAccuracyM: self.verticalAccuracyM
                    )
                )
                self.applyFusionStatus(result.status, alignProgressStatus: result.alignProgress, health: health)
                if let snapshot = result.snapshot {
                    self.appendNavigationSamplesFromState(snapshot, tSec: tSec, sampleDate: stateDate, imuSample: imuSample, health: health)
                }
            }
        }
    }

    private func shouldPublishFusionUi(status: FusionStatus) -> Bool {
        let now = ProcessInfo.processInfo.systemUptime
        let isStateTransition = status.mountReadyChanged
            || status.navigationStarted
        if isStateTransition {
            lastFusionUiPublishTS = now
            return true
        }
        guard let lastFusionUiPublishTS else {
            self.lastFusionUiPublishTS = now
            return true
        }
        guard now - lastFusionUiPublishTS >= fusionUiPublishMinDtSec else {
            return false
        }
        self.lastFusionUiPublishTS = now
        return true
    }

    private func recordFusionProfiling(
        loop: FusionProfilingLoop,
        durationSec: TimeInterval,
        generation: Int
    ) {
        let snapshot = fusionProfiler.record(loop: loop, durationSec: durationSec)
        let now = ProcessInfo.processInfo.systemUptime
        if let lastFusionProfilingPublishTS,
           now - lastFusionProfilingPublishTS < fusionProfilingPublishMinDtSec {
            return
        }
        lastFusionProfilingPublishTS = now
        Task { @MainActor in
            guard self.isCurrentGeneration(generation) else { return }
            self.fusionProfiling = snapshot
        }
    }

    private func resetResourceProfiling() {
        resourceProfilerLock.lock()
        resourceProfiler.reset(now: ProcessInfo.processInfo.systemUptime)
        resourceProfilerLock.unlock()
    }

    private func recordResourceUsage(_ update: (inout AppResourceUsageProfiler) -> Void) {
        resourceProfilerLock.lock()
        update(&resourceProfiler)
        let now = ProcessInfo.processInfo.systemUptime
        if let lastResourceUsagePublishTS,
           now - lastResourceUsagePublishTS < resourceUsagePublishMinDtSec {
            resourceProfilerLock.unlock()
            return
        }
        lastResourceUsagePublishTS = now
        let snapshot = resourceProfiler.snapshot(
            now: now,
            residentMemoryMB: AppResourceUsageSampler.residentMemoryMB()
        )
        resourceProfilerLock.unlock()
        Task { @MainActor in
            self.appResourceUsage = snapshot
        }
    }

    @MainActor
    private func applyFusionStatus(
        _ status: FusionStatus,
        alignProgressStatus: AlignProgressStatus,
        health: FusionHealth
    ) {
        navigationInitialized = status.navigationUsable
        navigationMountReady = status.mountReady
        if let mountQCS = status.mountQCS {
            latestMountQCS = mountQCS
        }
        alignProgress = AlignProgressSnapshot(
            isValid: alignProgressStatus.isValid,
            coarseReady: alignProgressStatus.coarseReady,
            tiltReady: alignProgressStatus.tiltReady,
            yawReady: alignProgressStatus.yawReady,
            progress: alignProgressStatus.progress,
            rollSigmaDeg: alignProgressStatus.rollSigmaDeg,
            pitchSigmaDeg: alignProgressStatus.pitchSigmaDeg,
            yawSigmaDeg: alignProgressStatus.yawSigmaDeg
        )
        fusionHealth = health
        fusionConfidence = health.fusedConfidence
    }

    private func persistSettledMountIfAvailable(forceCadence: Bool = false) {
        let sampleDate = Date()
        guard let latestMountQCS,
              fusionHealth.stable,
              MountMemoryPolicy.canStoreSettledMount(
                  initializedAt: fusionNavigationInitializedAt,
                  sampleDate: sampleDate
              ),
              forceCadence || MountMemoryPolicy.canStorePeriodicMount(
                  lastStoredAt: lastMountMemoryStoreDate,
                  sampleDate: sampleDate
              ) else {
            return
        }
        storeRememberedMountIfNeeded(latestMountQCS, sampleDate: sampleDate)
    }

    private func storeRememberedMountIfNeeded(_ qCS: Quaternion, sampleDate: Date = Date()) {
        guard mountMemorySettings.isEnabled else { return }
        guard MountMemoryPolicy.shouldStore(previous: mountMemorySettings.savedCalibration, next: qCS) else {
            return
        }
        guard let calibration = SavedMountCalibration(qCS: qCS, savedAt: Date()) else { return }
        mountMemorySettings.savedCalibration = calibration
        lastMountMemoryStoreDate = sampleDate
        MountMemoryDefaults.saveCalibration(calibration)
        publishSettingsState()
    }

    @MainActor
    private func appendNavigationSamplesFromState(
        _ snapshot: FusionSnapshot,
        tSec: Double,
        sampleDate: Date,
        imuSample: RawMotionInput?,
        health: FusionHealth
    ) {
        navigationInitialized = snapshot.initialized
        navigationMountReady = snapshot.mountReady
        if let previous = navigationVelocityHistory.last, tSec <= previous.tSec { return }
        if snapshot.initialized {
            if fusionNavigationInitializedAt == nil {
                fusionNavigationInitializedAt = sampleDate
            }
            latestMountQCS = snapshot.mountQCS
            if snapshot.mountReady,
               health.stable,
               mountMemorySettings.isEnabled,
               MountMemoryPolicy.canStoreSettledMount(
                   initializedAt: fusionNavigationInitializedAt,
                   sampleDate: sampleDate
               ),
               MountMemoryPolicy.canStorePeriodicMount(
                   lastStoredAt: lastMountMemoryStoreDate,
                   sampleDate: sampleDate
               ) {
                storeRememberedMountIfNeeded(snapshot.mountQCS, sampleDate: sampleDate)
            }
        }
        fusedPosNorthM = snapshot.positionNedM.north
        fusedPosEastM = snapshot.positionNedM.east
        fusedPosDownM = snapshot.positionNedM.down
        if let coordinate = snapshot.coordinate {
            fusedLatitude = coordinate.latitudeDeg
            fusedLongitude = coordinate.longitudeDeg
            fusedAltitudeM = coordinate.altitudeM
        }

        let nedVelocity = NavigationVectorNED(
            north: snapshot.velocityNedMps.n,
            east: snapshot.velocityNedMps.e,
            down: snapshot.velocityNedMps.d
        )
        fusionHealth = health
        let vehicleGyro = imuSample.map {
            MotionKinematics.carFRDGyro(
                qCS: snapshot.mountQCS,
                sensorGyroRadps: (x: $0.gx, y: $0.gy, z: $0.gz),
                correctionRadps: snapshot.gyroCorrectionRadps
            )
        }
        let carSpecificForce = imuSample.map {
            MotionKinematics.carFRDSpecificForce(
                qCS: snapshot.mountQCS,
                sensorSpecificForceMps2: (x: $0.ax, y: $0.ay, z: $0.az),
                correctionMps2: snapshot.accelerometerCorrectionMps2
            )
        }
        let vehicleAccel = carSpecificForce.map {
            MotionKinematics.carFRDLinearAcceleration(
                qNC: snapshot.carAttitudeQNC,
                carSpecificForceMps2: $0
            )
        }
        let motionDisplay = VehicleMotionDisplay.make(
            nedVelocityMps: nedVelocity,
            carAttitudeQNC: snapshot.carAttitudeQNC,
            yawRateRadps: vehicleGyro?.down,
            longitudinalAccelerationMps2: vehicleAccel?.forward,
            verticalAccelerationMps2: vehicleAccel?.down,
            health: health
        )
        vehicleForwardMps = motionDisplay.vehicleVelocityFRDMps.forward
        vehicleRightMps = motionDisplay.vehicleVelocityFRDMps.right
        vehicleDownMps = motionDisplay.vehicleVelocityFRDMps.down
        vehicleSegment = motionDisplay.segment
        fusionConfidence = health.fusedConfidence
        let eventCoordinate = snapshot.coordinate ?? currentGnssCoordinate()
        let detectedEvents = motionEventDetector.updateSystemEvents(
            MotionEventSample(
                tSec: tSec,
                timestamp: sampleDate,
                coordinate: eventCoordinate,
                health: health,
                initialized: snapshot.initialized,
                mountReady: snapshot.mountReady
            )
        )
        appendDetectedMotionEvents(detectedEvents)

        appendSample(
            to: &fusedPositionHistory,
            sample: TimedVec3Sample(
                tSec: tSec,
                x: snapshot.positionNedM.north,
                y: snapshot.positionNedM.east,
                z: snapshot.positionNedM.down
            ),
            maxCount: chartHistoryMaxCount
        )
        appendRouteSample(
            to: &fusedRouteHistory,
            sample: TimedVec3Sample(
                tSec: tSec,
                x: snapshot.positionNedM.north,
                y: snapshot.positionNedM.east,
                z: snapshot.positionNedM.down
            ),
            minIntervalSec: routeSampleMinDtSec
        )
        if let coordinate = snapshot.coordinate, coordinate.isValidLatitudeLongitude {
            appendCoordinateRouteSample(
                to: &fusedRouteCoordinateHistory,
                sample: TimedCoordinateSample(tSec: tSec, coordinate: coordinate),
                minIntervalSec: routeSampleMinDtSec
            )
        }
        appendSample(
            to: &navigationVelocityHistory,
            sample: TimedVec3Sample(
                tSec: tSec,
                x: snapshot.velocityNedMps.n,
                y: snapshot.velocityNedMps.e,
                z: snapshot.velocityNedMps.d
            ),
            maxCount: chartHistoryMaxCount
        )
        appendSample(
            to: &navigationEulerHistory,
            sample: TimedVec3Sample(
                tSec: tSec,
                x: snapshot.eulerRad.roll * 180.0 / .pi,
                y: snapshot.eulerRad.pitch * 180.0 / .pi,
                z: snapshot.eulerRad.yaw * 180.0 / .pi
            ),
            maxCount: chartHistoryMaxCount
        )
        appendSample(
            to: &navigationGyroBiasHistory,
            sample: TimedVec3Sample(
                tSec: tSec,
                x: snapshot.gyroCorrectionRadps.x,
                y: snapshot.gyroCorrectionRadps.y,
                z: snapshot.gyroCorrectionRadps.z
            ),
            maxCount: chartHistoryMaxCount
        )
        appendSample(
            to: &navigationAccelBiasHistory,
            sample: TimedVec3Sample(
                tSec: tSec,
                x: snapshot.accelerometerCorrectionMps2.x,
                y: snapshot.accelerometerCorrectionMps2.y,
                z: snapshot.accelerometerCorrectionMps2.z
            ),
            maxCount: chartHistoryMaxCount
        )
        if snapshot.initialized,
           let vehicleAccel,
           let vehicleGyro {
            appendSample(
                to: &vehicleMotionHistory,
                sample: TimedVec3Sample(
                    tSec: tSec,
                    x: vehicleAccel.forward,
                    y: vehicleGyro.down * 180.0 / .pi,
                    z: nil
                ),
                maxCount: chartHistoryMaxCount
            )
        }
    }

    @MainActor
    private func publishImuSample(
        ax: Double,
        ay: Double,
        az: Double,
        gx: Double,
        gy: Double,
        gz: Double,
        sampleDate: Date
    ) {
        AppPerformanceSignposts.interval("Publish Motion UI") {
            recordResourceUsage { $0.recordMotionUiPublish(now: ProcessInfo.processInfo.systemUptime) }
            lastImuUiSampleDate = sampleDate
            lastMotionErrorMessage = nil
            motion = MotionSample(
                ax: ax,
                ay: ay,
                az: az,
                gx: gx,
                gy: gy,
                gz: gz,
                timestamp: sampleDate
            )
            let tSec = relativeTimeSeconds(for: sampleDate)
            appendSample(
                to: &imuAccelHistory,
                sample: TimedVec3Sample(
                    tSec: tSec,
                    x: ax,
                    y: ay,
                    z: az
                ),
                maxCount: chartHistoryMaxCount
            )
            appendSample(
                to: &imuGyroHistory,
                sample: TimedVec3Sample(
                    tSec: tSec,
                    x: gx,
                    y: gy,
                    z: gz
                ),
                maxCount: chartHistoryMaxCount
            )
            updateStreamHealth(now: Date(), force: false)
        }
    }

    @MainActor
    private func publishGnssSample(
        sampleDate: Date,
        latitudeDeg: Double,
        longitudeDeg: Double,
        altitudeM: Double,
        posN: Double?,
        posE: Double?,
        posD: Double?,
        speedMps: Double?,
        courseDeg: Double?,
        velN: Double?,
        velE: Double?,
        velD: Double?,
        horizontalAccuracyM: Double?,
        verticalAccuracyM: Double?
    ) {
        lastLocationErrorMessage = nil
        latitude = latitudeDeg
        longitude = longitudeDeg
        self.altitudeM = altitudeM
        posNorthM = posN
        posEastM = posE
        posDownM = posD
        self.speedMps = speedMps
        self.courseDeg = courseDeg
        velNorthMps = velN
        velEastMps = velE
        if let velD {
            velDownMps = velD
        }
        self.horizontalAccuracyM = horizontalAccuracyM
        self.verticalAccuracyM = verticalAccuracyM
        locationTimestamp = sampleDate

        let tSec = relativeTimeSeconds(for: sampleDate)
        appendSample(
            to: &nedPositionHistory,
            sample: TimedVec3Sample(
                tSec: tSec,
                x: posN,
                y: posE,
                z: posD
            ),
            maxCount: chartHistoryMaxCount
        )
        appendRouteSample(
            to: &gnssRouteHistory,
            sample: TimedVec3Sample(
                tSec: tSec,
                x: posN,
                y: posE,
                z: posD
            )
        )
        appendSample(
            to: &nedVelocityHistory,
            sample: TimedVec3Sample(
                tSec: tSec,
                x: velN,
                y: velE,
                z: velDownMps
            ),
            maxCount: chartHistoryMaxCount
        )
        updateStreamHealth(now: Date(), force: false)
    }

    @MainActor
    private func publishBarometerVelocity(vDown: Double, sampleDate: Date) {
        velDownMps = vDown
        let tSec = relativeTimeSeconds(for: sampleDate)
        appendSample(
            to: &nedVelocityHistory,
            sample: TimedVec3Sample(
                tSec: tSec,
                x: velNorthMps,
                y: velEastMps,
                z: velDownMps
            ),
            maxCount: chartHistoryMaxCount
        )
    }

#if DEBUG
    @MainActor
    private func publishIosAttitude(
        rollRad: Double,
        pitchRad: Double,
        yawRad: Double,
        sampleDate: Date
    ) {
        iosAttitudeEulerDeg = TimedVec3Sample(
            tSec: relativeTimeSeconds(for: sampleDate),
            x: rollRad * 180.0 / .pi,
            y: pitchRad * 180.0 / .pi,
            z: yawRad * 180.0 / .pi
        )
    }
#endif

    private func dateFromMotionTimestamp(_ timestampSec: TimeInterval) -> Date {
        let uptimeDelta = timestampSec - ProcessInfo.processInfo.systemUptime
        return Date(timeIntervalSinceNow: uptimeDelta)
    }

    private func relativeTimeSeconds(for date: Date) -> Double {
        if streamStartTime == nil {
            streamStartTime = date
        }
        guard let start = streamStartTime else { return 0.0 }
        return date.timeIntervalSince(start)
    }

    private func appendSample(
        to buffer: inout [TimedVec3Sample],
        sample: TimedVec3Sample,
        maxCount: Int
    ) {
        buffer.append(sample)
        if buffer.count > maxCount {
            buffer.removeFirst(buffer.count - maxCount)
        }
    }

    private func appendRouteSample(
        to buffer: inout [TimedVec3Sample],
        sample: TimedVec3Sample,
        minIntervalSec: Double? = nil
    ) {
        if let minIntervalSec,
           let previous = buffer.last,
           sample.tSec - previous.tSec < minIntervalSec {
            return
        }
        appendSample(to: &buffer, sample: sample, maxCount: routeHistoryMaxCount)
    }

    private func appendCoordinateRouteSample(
        to buffer: inout [TimedCoordinateSample],
        sample: TimedCoordinateSample,
        minIntervalSec: Double? = nil
    ) {
        if let minIntervalSec,
           let previous = buffer.last,
           sample.tSec - previous.tSec < minIntervalSec {
            return
        }
        buffer.append(sample)
        if buffer.count > routeHistoryMaxCount {
            buffer.removeFirst(buffer.count - routeHistoryMaxCount)
        }
    }

    private func publishRoadEventsFromFusionSnapshot(
        _ snapshot: FusionSnapshot,
        sampleDate: Date,
        ax: Double,
        ay: Double,
        az: Double,
        gx: Double,
        gy: Double,
        gz: Double,
        generation: Int
    ) {
        guard snapshot.initialized else { return }
        recordResourceUsage { $0.recordRoadEventUpdate(now: ProcessInfo.processInfo.systemUptime) }
        let tSec = roadEventRelativeTimeSeconds(for: sampleDate)
        let nedVelocity = NavigationVectorNED(
            north: snapshot.velocityNedMps.n,
            east: snapshot.velocityNedMps.e,
            down: snapshot.velocityNedMps.d
        )
        let vehicleVelocity = MotionKinematics.carFRDVelocity(
            qNC: snapshot.carAttitudeQNC,
            nedVelocityMps: nedVelocity
        )
        let vehicleGyro = MotionKinematics.carFRDGyro(
            qCS: snapshot.mountQCS,
            sensorGyroRadps: (x: gx, y: gy, z: gz),
            correctionRadps: snapshot.gyroCorrectionRadps
        )
        let carSpecificForce = MotionKinematics.carFRDSpecificForce(
            qCS: snapshot.mountQCS,
            sensorSpecificForceMps2: (x: ax, y: ay, z: az),
            correctionMps2: snapshot.accelerometerCorrectionMps2
        )
        let vehicleAccel = MotionKinematics.carFRDLinearAcceleration(
            qNC: snapshot.carAttitudeQNC,
            carSpecificForceMps2: carSpecificForce
        )
        let detections = AppPerformanceSignposts.interval("Road Event Update") {
            fusionEngine.processRoadEventMotion(
                tSec: tSec,
                forwardVelocityMps: vehicleVelocity.forward,
                groundSpeedMps: MotionKinematics.groundSpeed(nedVelocity),
                longitudinalAccelMps2: vehicleAccel.forward,
                yawRateRadps: vehicleGyro.down,
                pitchDeg: snapshot.eulerRad.pitch * 180.0 / .pi,
                lateralAccelMps2: carSpecificForce.right,
                verticalAccelerationMps2: vehicleAccel.down
            )
        }
        let events = detections.map { detection in
            MotionEvent(
                roadEvent: detection,
                sampleTimestamp: sampleDate,
                currentTSec: tSec,
                coordinate: snapshot.coordinate
            )
        }
        let summary = shouldPublishTripStats() ? fusionEngine.tripSummary() : nil
        guard !events.isEmpty || summary != nil else { return }
        Task { @MainActor in
            guard self.isCurrentGeneration(generation) else { return }
            if let summary {
                self.tripStatsSummary = summary
            }
            if !events.isEmpty {
                self.appendDetectedMotionEvents(events)
            }
        }
    }

    private func shouldPublishTripStats() -> Bool {
        let now = ProcessInfo.processInfo.systemUptime
        guard let lastTripStatsPublishTS else {
            self.lastTripStatsPublishTS = now
            return true
        }
        guard now - lastTripStatsPublishTS >= tripStatsPublishMinDtSec else {
            return false
        }
        self.lastTripStatsPublishTS = now
        return true
    }

    private func roadEventRelativeTimeSeconds(for date: Date) -> Double {
        if roadEventStreamStartTime == nil {
            roadEventStreamStartTime = date
        }
        guard let roadEventStreamStartTime else { return 0.0 }
        return max(0.0, date.timeIntervalSince(roadEventStreamStartTime))
    }

    @MainActor
    private func appendDetectedMotionEvents(_ events: [MotionEvent]) {
        guard !events.isEmpty else { return }
        motionEvents.append(contentsOf: events)
        if motionEvents.count > motionEventHistoryMaxCount {
            motionEvents.removeFirst(motionEvents.count - motionEventHistoryMaxCount)
        }
        latestMotionEvent = events.last
        if EventAudioPolicy.shouldDeliverAlert(
            isForeground: isForegroundForEventAudio,
            settings: eventAudioSettings
        ) {
            events.forEach { eventAudioNotifier.notify($0, settings: eventAudioSettings) }
        }
    }

    @MainActor
    private func currentGnssCoordinate() -> GeographicCoordinate? {
        guard let latitude, let longitude else { return nil }
        return GeographicCoordinate(latitudeDeg: latitude, longitudeDeg: longitude, altitudeM: altitudeM)
    }

}
