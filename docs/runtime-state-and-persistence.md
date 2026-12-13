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

## Startup and coarse alignment

`SensorFusion::from_prior` accepts the caller's valid local state and joint prior
at an exact epoch. The convenience bootstrap instead requires a qualified
stationary gravity window and an independent heading or explicit heading prior.
It refines one joint startup distribution, including correction uncertainty.
Moving startup requires a supplied prior; an old gravity window is not reused
after detected motion while waiting for course.

Coarse alignment uses the same state, covariance and full accepted joint gain
as navigation. The configured turn excitation and tilt uncertainty criteria
control the lifecycle designation; they do not select which states may receive
an observation's information. `mount_ready` identifies that phase change.
It is not a global orientation guarantee or evidence that bank has been separated
from mounting.

## Health

Use `navigation_usable` and `Update.error` directly. The lifecycle label and
mounting phase describe different aspects of readiness; coarse alignment can
have a propagated state whose usability is governed by the configured
uncertainty limits.

| State | Meaning in the current runtime |
| --- | --- |
| `NotReady` | No initialized navigation state. |
| `Initializing` | Startup or coarse alignment is in progress. |
| `Running` | Navigation is usable, GNSS is fresh and coarse criteria are met. |
| `DegradedDeadReckoning` | GNSS is stale while the retained navigation uncertainty remains usable. |
| `Degraded` | The configured uncertainty or numerical criteria do not support usable navigation. |
| `AwaitingGnssReseed` | An unsupported IMU gap prevents continued propagation. A fresh validated initialization is required. |

The public `Stable` enum value is retained for interface continuity, but this
baseline does not issue a qualified calibration-persistence verdict:
`FusionHealth.stable` remains false. Small covariance alone cannot justify saving
mounting or bias estimates as a known calibration.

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
