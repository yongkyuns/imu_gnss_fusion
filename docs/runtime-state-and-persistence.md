# Streaming timing, lifecycle and persistence

`SensorFusion` owns a bounded physical-epoch queue around the same
`NavigationFilter` used by direct callers. Keeping one object preserves its
state, covariance, mounting, corrections and pending observations. It does not
supply a motion model for missing IMU data.

## Physical epochs and latency

The queue has capacity for 64 IMU intervals and eight GNSS observations. The
construction profile specifies fixed buffering latency. Intervals are processed
only after the stream watermark passes their end; GNSS is associated using
$t_g-\hat\tau$. `NavigationSolution.epoch_s` reports the resulting lag.

Before initialization, 65 completed gravity windows retain their means, actual
durations and end epochs for delayed-epoch selection. This capacity follows from
the 64 retained raw apertures plus one preceding window; each completed window
consumes at least one aperture. Each record includes both the force and gyro
means. A pending motion alignment additionally retains a fixed-size
preintegration factor and a bounded set of endpoint inputs; it does not retain
an ever-growing trajectory. The main navigation state remains 21-dimensional,
and no queue allocates memory. Current object sizes are reported in
[](development/embedded-performance.md).

Select latency to cover expected packet lateness and positive clock offset while
remaining within queue capacity at the actual sensor rate. Capacity and lateness
failures are explicit. Increasing latency does not create a general
out-of-sequence smoother.

The current core supports one receiver PVT solution per physical IMU aperture.
Its three position rows and available velocity rows remain a correlated
observation when their covariance contains cross-blocks. Velocity contributes
three, two or zero rows according to the receiver's actual availability.
Duplicate or nonmonotonic input cannot add another update.

If an estimated delay correction would move a receiver observation to another
aperture, the core recomputes the same prior without that receiver block and
reports `timing_rejected`. It does not reassociate a previously consumed sample
or repeatedly condition on the same likelihood. General retrospective
trajectory relinearization remains outside this runtime.

## Invalid input and rejected likelihoods

| Outcome | Behavior |
| --- | --- |
| Non-finite input or invalid covariance | Explicit input/configuration/numerical error. |
| Nonmonotonic timestamps | Rejected input; no duplicate information. |
| Core noncontiguous or oversized interval | Core prior remains unchanged. |
| Too-late GNSS | Explicit `ObservationTooLate`; no arrival-time substitution. |
| Queue exhaustion | Explicit `BufferFull`; no hidden queue growth. |
| Two fixes in one aperture | Explicit `MultipleFixesInAperture`; no independent reuse of the same aperture. |
| Statistically rejected observation block | That block contributes no correction; prediction and other valid blocks can proceed. |
| Invalid or unrepresentable covariance calculation | Explicit numerical failure; no diagonal loading or eigenvalue repair. |

A core step commits state, covariance and epoch only after successful
calculation. A facade call may drain several already-buffered intervals; inspect
its output epoch and returned error rather than assuming one API call always
corresponds to one committed interval.

An unsupported IMU gap or a failure while processing a core aperture stops the
stream. The facade retains its last valid state and covariance, reports
`navigation_usable = false`, and returns the original failure on subsequent
valid input or flushing. Construct a new object with a justified prior before
continuing; the failed physical interval is never silently skipped. A malformed
packet rejected before queuing does not stop an otherwise valid stream and
does not clear an existing processing failure.

## Startup and coarse alignment

`SensorFusion::from_prior` accepts the caller's valid local state and joint prior
at an exact epoch. Automatic bootstrap first determines tilt from stationary
gravity and then determines yaw from matched IMU/GNSS velocity increments.
Subsequent motion transports the gravity and correction uncertainty; it does
not treat an old gravity direction as a new stationary observation. Insufficient
motion information keeps the local navigation state unavailable. A known
mounting and independent heading can instead refine a supplied local prior
while stationary. Both paths create one joint covariance, retaining shared
IMU, receiver, geometry and timing noise. Explicitly considered calibration
means retain their supplied values.

Coarse alignment uses the same state, covariance and full accepted joint gain
as navigation. Tilt readiness (accepted turn excitation and mounting roll/pitch
standard deviations at most 5 degrees by default) and yaw readiness (mounting
yaw standard deviation at most 8 degrees by default) must both hold at the
same epoch. These criteria do not select which states may receive an
observation's information. `alignment_readiness()` reports the two current
criteria; `mount_ready` identifies the latched phase change. Neither delays
filter startup, and the phase change does not reset the state or covariance.
It is not a global orientation guarantee or evidence that bank has been separated
from mounting.

## Health

Use `navigation_usable` and `Update.error` directly. The lifecycle label and
mounting phase describe different aspects of readiness; coarse alignment can
have a propagated state whose usability is governed by the configured
uncertainty limits.

The attitude limit and `attitude_sigma_max_deg` refer to the reported car
attitude in the fixed local NED frame. Its covariance includes both sensor and
mounting uncertainty and their cross covariance. A shared sensor/mount rotation
can cancel in car attitude; independent mounting uncertainty cannot be omitted.

| State | Meaning in the current runtime |
| --- | --- |
| `NotReady` | No initialized navigation state. |
| `Initializing` | Startup or coarse alignment is in progress. |
| `Running` | Navigation is usable, GNSS is fresh, its last result has no rejected blocks and coarse criteria are met. |
| `DegradedDeadReckoning` | GNSS is stale while the retained navigation uncertainty remains usable. |
| `Degraded` | A receiver block is rejected, or uncertainty/numerical criteria do not support usable navigation. Inspect the reason mask and `navigation_usable` separately. |
| `AwaitingGnssReseed` | An unsupported IMU gap or failed core aperture prevents continued processing. A fresh validated initialization is required. |

The public `Stable` enum value is retained for interface continuity, but this
baseline does not issue a qualified calibration-persistence verdict:
`FusionHealth.stable` remains false. Small covariance alone cannot justify saving
mounting or bias estimates as a known calibration.

Receiver rejection health persists between fixes. An accepted velocity block
does not hide a rejected position block, and IMU-only updates do not clear the
warning. A subsequent clean receiver result clears it. This health reporting
does not reset the filter, loosen innovation gates or change uncertainty.

## Ending a stream and restoring state

`end_trip()` flushes buffered physical intervals. It adds no fictional stationary
measurements and does not mark a subsequent unmeasured gap as known stationary
motion. An unsupported IMU gap is explicit; construct a fresh prior before
continuing that source.

A new recording, different sensor source or physical remount needs an appropriate
new initialization. Persisting a mounting quaternion alone does not preserve
its uncertainty, correlations or the rest of the navigation state. Restored
parameters require justified covariance and timing assumptions before use with
`from_prior`. Complete serialized filter snapshots and automatic calibration
qualification are not provided by this baseline.
