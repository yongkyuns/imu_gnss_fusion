# Streaming timing, lifecycle and persistence

`SensorFusion` adapts timestamped streams to the physical intervals consumed by
`NavigationFilter`. Keep one instance for one continuous sensor installation and
input timeline. It retains navigation state, covariance, calibration estimates,
startup information and pending measurements.

Three questions remain separate throughout its lifetime: has a navigation state
been initialized, has mounting alignment met its criteria, and is the current
output usable? This page explains how timing and errors affect each one. See
[initialization](algorithms/initialization.md) for the startup mathematics and
[navigation diagnostics](navigation-diagnostics.md) for interpreting reports.

## Physical epochs and latency

An `ImuSample.t_s` marks the **end** of the physical interval whose force and
angular-rate means it contains. A `GnssSample.t_s` marks receiver acquisition.
Both use continuous seconds on the agreed time scale; network or driver arrival
time is a separate property.

For the estimated GNSS-to-IMU offset $\hat\tau$, the physical measurement epoch is

$$
t_m = t_g - \hat\tau.
$$

A positive offset places the measurement earlier than its GNSS timestamp. The
streaming wrapper holds raw intervals long enough for the corresponding fix to
arrive. On an IMU call, the processing watermark is

$$
t_{\mathrm{watermark}} = t_{\mathrm{latest\ IMU}} - L,
$$

where $L$ is `Config.timing.buffer_latency_s`. Complete intervals ending at or
before this watermark can be processed. After initialization, `process_gnss()`
queues a fix; a following IMU call or `end_trip()` performs the eligible update.
An output's `epoch_s` identifies the actual processed time.

For example, with a 100 Hz IMU and the default 0.1 s buffering latency, a regular
stream normally reports a state about ten input intervals behind the newest
sample. This is intentional waiting for input. The filter does not extrapolate
that result to packet arrival time.

Choose latency to cover expected packet lateness and positive time offset while
remaining within the queue capacity at the actual sensor rate. The model uses
acquisition epochs; increasing the queue does not enable replay of arbitrary
already-consumed observations.

### Bounded storage

| Stored item | Capacity or bound | Purpose |
| --- | --- | --- |
| Raw IMU intervals | 64 | Retain unconsumed physical inputs. |
| GNSS observations | 8 | Wait for association with an unconsumed IMU interval. |
| Completed startup gravity windows | 65 | Select a quiet window by physical epoch, including delayed startup fixes. |
| Motion alignment | Fixed preintegration and endpoint storage | Preserve startup uncertainty without an ever-growing trajectory. |

A completed gravity window stores force and gyro means, its actual duration and
end epoch. Before a navigation prior exists, the raw startup history can replace
its oldest entry when full. Once navigation has started, a full IMU queue returns
`BufferFull` rather than discarding an unprocessed interval. All of this storage
is fixed. The [embedded qualification guide](development/embedded-performance.md)
describes how to measure object and stack usage on a target.

### One fix per aperture

The core accepts one receiver position/velocity solution per physical IMU
aperture. Position contributes three rows. Velocity contributes three rows, two
horizontal rows or no rows according to the receiver's availability. A missing
component contributes no observation. The selected receiver rows retain any
supplied covariance between them.

If a clock correction would move a fix into another aperture, the core retries
the same prediction from the original prior without that receiver observation.
`StepReport.timing_rejected` identifies this outcome. Other accepted constraints
can still contribute. The receiver fix is consumed by that attempt; it is not
conditioned again at a different time.

### Constraint cadence

Prediction consumes every valid IMU interval. The core separately schedules
rear-axle and gyro-turn observations using
`Config.filter.pseudo_measurement_stride`, a `NonZeroU16` whose default is 10.
The first opportunity is the tenth successfully consumed interval, followed by
every tenth interval. At a regular 100 Hz input rate, that gives 10 constraint
opportunities per second. Buffering changes when those intervals are processed,
not which ones are selected. A failed core step advances neither the schedule
nor its stored eligible durations.

Both families share that schedule, but each accumulates its own contiguous
eligible duration $T$. An interval that invalidates one family clears only that
family's accumulated duration. At each scheduled opportunity, both durations
are cleared after the successful step, including when a block fails its gate.
Between opportunities, the core evaluates no constraint residual or Jacobian.
GNSS processing continues in its own aperture throughout.

When a family is due and eligible, its model uses the current interval of duration
$h$. The independent constraint covariance is $\mathcal R h^2/T$, where
$\mathcal R$ is that family's configured spectral density. The skipped intervals
supply eligible duration, not stored residuals or Jacobians. This is a sparse
representative approximation; it is not an exact average of their observations.
The physical IMU, prior, latent-drive and receiver factors keep their original
scaling. See the [navigation formulation](algorithms/navigation-filter.md) for
the derivation and limits. Setting the stride to one selects every eligible
interval and gives $T=h$.

## Invalid input and rejected likelihoods

A *likelihood* is the information supplied by one measurement together with its
uncertainty model. An input error and a rejected likelihood have different
consequences:

| Outcome | Result and response |
| --- | --- |
| `InvalidInput` or `NonMonotonicInput` before queuing | The packet is rejected without advancing that input's accepted timestamp. Correct the source or packet; valid later input can continue. |
| `BufferFull` at admission | The new packet is not consumed. Resolve the backlog or configuration before retrying it. |
| `ObservationTooLate` | The fix cannot be placed in retained input history. It supplies no arrival-time substitute. A queued fix found too late is removed and reported. |
| `MultipleFixesInAperture` | Two queued fixes map to one interval. The later conflicting fix is removed and reported; subsequent calls can process the retained first fix. |
| An observation exceeds its innovation gate | That physical block is rejected. Prediction and other accepted blocks can proceed normally. |
| Core epoch, model or numerical failure | The core step leaves its prior unchanged. In the streaming wrapper, the original error stops further interval processing. |
| `ImuGap` after initialization | The missing interval is outside the supported model. The wrapper stops processing and requires a new justified initialization. |

`NavigationFilter::step()` commits the state, covariance, epoch and cadence
bookkeeping only after all calculations succeed. A `SensorFusion` call may
drain several buffered intervals before encountering an error, so **a failed
wrapper call does not imply that no earlier interval was committed**. Inspect `Update.error` and the
retained result's epoch together.

### Recoverable packet errors and a stopped stream

Malformed packets, stale fixes and admission failures do not by themselves stop
an otherwise valid stream. A failed core step or an unsupported IMU gap is
latched: later valid input and flushing return that original failure, and
`navigation_usable` becomes false. The last valid state and covariance remain
available for inspection.

Construct a new `SensorFusion` with an appropriate startup path or a validated
joint prior before continuing after such a failure. A new GNSS fix alone does
not resume the stopped object. The public label `AwaitingGnssReseed` identifies
this state, but the current API requires explicit reconstruction; it does not
perform an automatic reseed.

The core returns numerical failures rather than adding arbitrary covariance
floors or repairing eigenvalues. Investigate the model, inputs and covariance
that caused the failure before retrying a calculation with the direct core API.

## Startup and coarse alignment

There are three ways to establish a local navigation state:

| Entry path | Required information |
| --- | --- |
| Automatic acquisition | Qualified stationary gravity followed by informative matched IMU/GNSS motion. Gravity supplies the initial tilt; velocity change supplies the missing yaw information. |
| Manual mounting with stationary heading | A supplied sensor-to-car mounting and independent car heading or justified heading prior, plus the qualified stationary inputs. |
| `SensorFusion::from_prior()` | A valid nominal state, complete joint covariance and exact epoch. The caller owns the prior's physical justification. |

Motion acquisition transports the original gravity and correction uncertainty.
It does not reinterpret an old gravity direction as a new stationary
measurement while the vehicle moves. If the motion cannot support the initial
yaw, the local navigation state remains unavailable. A GNSS course at rest is
not an independent heading measurement.

After initialization, coarse alignment continues with the same core state and
covariance. All accepted observations still update the complete estimated state.
Gravity is an initialization input; turn and rear-axle models provide the
subsequent motion information under their stated applicability conditions.

The two current readiness criteria are independent:

| Criterion | Default requirement |
| --- | --- |
| `tilt_ready` | Accepted gyro-turn excitation reaches 0.35 rad, and both mounting tilt error standard deviations are at most 5 degrees. |
| `yaw_ready` | The mounting yaw error standard deviation is at most 8 degrees. |
| `coarse_ready()` | Both criteria hold at the same epoch. |

Eligible gyro-turn intervals accumulate pending turn angle. That angle counts
toward readiness only when the next scheduled gyro-turn block is accepted.
Invalidation or rejection clears the pending credit. A non-due interval can
therefore contribute pending excitation without producing a gyro-turn
diagnostic. The pending angle alone does not change readiness before acceptance.

The uncertainty thresholds use mounting-error coordinates in car axes, as defined in
[frames and notation](algorithms/frames.md); they are not Euler-angle errors.
`alignment_readiness()` reports the current tests. `mount_ready()` reports the
latched transition from `CoarseAlignment` to `Navigation`, which occurs once
both tests have held together. Later uncertainty can increase without reversing
that phase label. The phase transition does not reset the state or change which
states an observation can correct.

## Health

Read `navigation_usable` as the current usability decision and inspect
`reason_mask` for its causes. Phase, input errors, GNSS freshness and calibration
qualification are separate from that decision.

| State | Meaning in this implementation |
| --- | --- |
| `NotReady` | No initialized navigation state and no IMU input yet. |
| `Initializing` | Startup is gathering information, or usable navigation has fresh clean GNSS while coarse alignment remains incomplete. |
| `Running` | Navigation is usable, GNSS is fresh and clean, and the coarse phase has completed. |
| `DegradedDeadReckoning` | GNSS is stale while the retained state remains usable under the configured uncertainty limits. |
| `Degraded` | Receiver rejection or uncertainty/numerical health requires attention. Inspect `navigation_usable`; the label alone does not determine usability. |
| `AwaitingGnssReseed` | A gap or failed interval has stopped processing. Explicit new initialization is required. |

`FusionHealth.stable` is always false in the current implementation. The public
`Stable` enum value and tail-calibration metric fields do not establish a
supported automatic calibration-save policy. Small covariance alone does not
prove that mounting or bias estimates can safely be reused on another trip.

The attitude limit applies to the **reported car attitude** in the fixed NED
frame. Its uncertainty includes sensor attitude, mounting and their
cross-covariance. The mounting limit used for coarse readiness is a different
quantity. A shared sensor/mount rotation error can cancel in derived car
attitude while mounting itself remains uncertain.

Receiver rejection health persists between fixes. Accepted velocity does not
hide rejected position from the same fix, and an IMU-only step does not clear
the warning. A later clean receiver result clears it. These health decisions
report the estimator's condition; they do not change its gates or covariance.

## Ending a stream and restoring state

Once a state exists, call `end_trip()` after input has ended to drain the remaining
physical IMU intervals. This removes the intentional waiting latency. It adds no
stationary observations, extrapolates no unmeasured interval and does not
authorize a later sensor gap as known motion. The normal constraint schedule
continues during draining; flushing does not force an extra constraint update
for an unfinished cadence period.

If startup never completed, pending input can make `end_trip()` report
`RequiresInitialization`. The [replay example](api-and-conventions.md#handle-updates-and-finish-a-stream)
handles that case before flushing.

Continuing with the same object is valid only for a continuous supported input
timeline and the same rigid installation. A new recording, a different sensor
source or a remount needs an appropriate new initialization. Saving only
`q_cs` loses its uncertainty and its correlations with attitude, corrections and
geometry. A restored prior must preserve or deliberately reconstruct those
relationships before it is supplied to `from_prior()`.

Complete serialized filter snapshots and automatic calibration qualification
are not supplied by the current runtime. The demo's saved layout preferences
and replay configuration are separate from navigation-state persistence.

Implementation and regression sources:
[`fusion.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/fusion.rs),
[`fusion_types.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/fusion_types.rs),
[`filter.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/filter.rs)
and the regressions in
[`streaming_navigation.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/tests/streaming_navigation.rs)
and [`pseudo_cadence.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/tests/pseudo_cadence.rs).
