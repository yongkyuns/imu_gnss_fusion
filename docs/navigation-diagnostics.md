# Navigation diagnostics

Diagnostics answer three different questions: whether an input was processed,
which measurements contributed, and whether the resulting navigation estimate
is usable. Check them in that order when a replay stops, a GNSS point is rejected
or mounting alignment takes longer than expected.

`NavigationFilter::step()` returns a `StepReport` for one successful core
interval. `SensorFusion::diagnostics()` exposes the latest such report;
`Update` and `health()` add the streaming result and current usability. These
records describe the estimator. They are not additional aiding measurements.

## Start with time and processing status

| Inspect | What it tells you |
| --- | --- |
| `Update.error` | A packet admission, timing, model or numerical error. Ordinary innovation rejection is reported separately. |
| `NavigationMotion.epoch_s` or `NavigationSolution.epoch_s` | The actual state epoch after buffering and processing. Use this time on plots and map comparisons. |
| `StepReport.epoch_s` | The endpoint of the interval represented by that report. |
| `StepReport.timing_rejected` | A proposed clock correction would move the GNSS fix outside its associated interval; the core recomputed from the same prior without it. |

A wrapper call can drain more than one interval. The returned report is the
latest successful one, not a list of every step taken by that call. If a later
interval fails, earlier successful intervals remain committed. Record output
epochs as well as error values when diagnosing this sequence.

An error before queuing a packet can be recoverable. An IMU gap or failed core
interval stops further processing in that object and retains its original
cause. See [timing and lifecycle](runtime-state-and-persistence.md#invalid-input-and-rejected-likelihoods)
for the recovery contract.

## Read the physical-block results

`StepReport.diagnostics.blocks` uses this fixed order:

| Index | `MeasurementKind` | Dimension when present | Physical meaning |
| --- | --- | --- | --- |
| 0 | `GnssPosition` | 3 | Antenna position at the corrected receiver epoch. |
| 1 | `GnssVelocity` | 3 or 2 | Full antenna velocity, or the two measured horizontal components. |
| 2 | `RearAxleVelocity` | 2 | Lateral and vertical velocity at the rear-axle reference point. |
| 3 | `GyroTurn` | 2 | Transverse car angular rate under the turn-model assumptions. |

Each `BlockDiagnostic` contains `present`, `accepted`, `dimension` and
`normalized_innovation_squared`. Read `present` first. An absent GNSS velocity,
inapplicable constraint or constraint that is not yet due has no statistical
result; its default numeric fields do not mean that a zero residual was measured.

| Example result | Interpretation |
| --- | --- |
| `present = false` | No likelihood was supplied for that block in this interval. |
| `present = true`, `accepted = true` | The physical block passed its gate and its scalar rows contributed. |
| `present = true`, `accepted = false` | The block exceeded its gate. Prediction and other accepted blocks can still proceed. |

With the default stride of ten, constraints are absent on the nine intervening
intervals even when their applicability conditions hold. `present = false`
alone cannot distinguish that schedule from inapplicability. Each family's
eligible duration is tracked internally and affects its next scheduled block;
the report does not expose that accumulator. GNSS presence follows receiver
availability in the current aperture. See [constraint cadence](runtime-state-and-persistence.md#constraint-cadence).

`accepted_rows` counts scalar rows from all accepted physical blocks. It does
not count represented IMU intervals, states, noise columns or matrix-update
calls. `accepted_mask()` and `rejected_mask()` use the block indices above as
bit positions.

### Normalized innovation squared

The innovation is the difference between a measured value and its model
prediction. Normalized innovation squared (NIS) compares that difference with
its expected covariance. For one physical block,

$$
\mathrm{NIS} = \Delta\mathbf y^{\mathsf T}
\mathbf S^{-1}\Delta\mathbf y.
$$

Here $\mathbf S$ includes predicted-state uncertainty and all noise sources
represented by the block's common factor. The implementation computes this
quantity through the factored covariance, with explicit treatment of singular
or invalid numerical inputs. For a scheduled constraint, the independent error
term uses its represented eligible duration; the shared physical noise terms
are unchanged. A gate result therefore belongs to that scheduled observation,
not to a separate test of every skipped interval.

Each block is tested in its original common-noise coordinates, before applying
previous accepted scalar innovations. The default chi-square thresholds
correspond to probability 0.999: approximately 16.266 for a three-coordinate
block and 13.816 for a two-coordinate block. Horizontal GNSS velocity uses its
dedicated two-dimensional gate. See `InnovationGates` in the
[configuration source](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/config.rs)
for exact values and ownership.

A passed gate establishes consistency with the assumed uncertainty for that
sample. It does not establish that a slipping vehicle obeys the rear-axle
constraint, or that a banked turn meets the gyro-turn assumptions. Applicability
must be established separately; [observability and assumptions](algorithms/observability.md)
explains those limits.

## Interpret the applied correction

`StepReport.correction` contains the actual 21-coordinate correction applied to
the predicted nominal state. Its block order is the local error order defined
by `ErrorIndex` in `navigation/state.rs`; it is not the 23-scalar serialized
nominal-state order. See [state and notation](algorithms/frames.md).

All accepted observations contribute through the full joint covariance. A state
can receive a correction even if a particular observation has zero direct
Jacobian sensitivity to it. An explicitly considered calibration parameter has
zero mean correction while retaining its uncertainty and the cross-covariances
of the applied estimator.

The attitude and mounting correction blocks are left rotation vectors, in ECEF
and car axes respectively. They should not be plotted or interpreted as changes
to independent Euler roll, pitch and yaw coordinates.

## Inspect uncertainty in the right coordinates

| Quantity | Meaning |
| --- | --- |
| `navigation().covariance().variances()` | Marginal variances of the core's 21 local error coordinates. |
| UDU diagonal entries | Factor pivots. They are generally different from the marginal state variances. |
| `solution().covariance` | The full covariance projected to the fixed NED reporting coordinates, including derived car attitude. |
| `FusionHealthMetrics.attitude_sigma_max_deg` | Largest reported car-attitude error standard deviation. It includes mounting uncertainty and sensor/mount cross-covariance. |
| `FusionHealthMetrics.mount_sigma_max_deg` | Largest standard deviation of the three mounting error coordinates. |

The position and velocity reporting blocks are rotated from ECEF to the fixed
NED anchor. Car attitude is derived from sensor attitude and inverse mounting,
so its covariance needs both rotation errors and their cross-covariance.
Taking only the sensor-attitude marginal would omit part of the reported
attitude's uncertainty.

Small covariance is conditional on the selected model, inputs and priors. It
does not by itself establish that the installation is calibrated or that an
unmodeled source of error is absent.

## Combine health and alignment readiness

`alignment_readiness()` reports the **current** independent tilt and yaw tests.
`mount_ready()` is the **latched** coarse-alignment phase. `navigation_usable`
reports whether uncertainty and processing status meet the configured health
limits now. These fields can legitimately differ.

For example, a newly initialized state can provide usable motion while mounting
alignment is incomplete. Conversely, a filter that previously completed
alignment can later become unusable during an extended outage. Use the
[readiness definitions](runtime-state-and-persistence.md#startup-and-coarse-alignment)
when interpreting either case.

Common `FusionHealth.reason_mask` flags include:

| Flag suffix | Meaning |
| --- | --- |
| `NOT_INITIALIZED` | A local navigation prior is not yet available. |
| `MOUNT_NOT_READY` | Coarse alignment has not latched complete. |
| `GNSS_STALE` | The last accepted receiver contribution is too old, or none has been accepted. |
| `GNSS_REJECTING` | The latest receiver result rejected a block or failed timing association. |
| `COVARIANCE_HIGH` | A configured position, velocity or car-attitude uncertainty limit is exceeded. |
| `NUMERIC_INVALID` | A numerical/model processing failure or invalid uncertainty prevents a usable result. |
| `SLEEP_GAP` | An unsupported IMU gap stopped the stream. |
| `NAV_UNUSABLE` | The current state cannot be used under the runtime's health decision. |

The constants begin with `FUSION_HEALTH_REASON_`. The
[`diagnostics.rs` source](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/diagnostics.rs)
defines their numeric values; [`fusion.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/fusion.rs)
defines which conditions set them.

Receiver rejection health persists between fixes. The next IMU-only report may
contain no GNSS block while `GNSS_REJECTING` remains set from the last receiver
result. `Update.gnss_event_mask` reflects the latest step report; use
`FusionHealth` for the persistent receiver warning. In the current runtime,
`recent_gnss_issue_count` is 0 or 1 for that warning, not a historical rejection
count. Tail-drift and stability fields remain at their defaults, and `stable`
is false; they are not a calibration-persistence verdict.

## A practical inspection sequence

1. Check `Update.error` and the output epoch to establish whether processing
   advanced to the time being inspected.
2. Check `timing_rejected` and each block's presence before interpreting its NIS.
3. Inspect accepted/rejected results and the actual velocity dimension.
4. Compare uncertainty with `Config.health` and check the reason mask.
5. Check current tilt and yaw readiness separately from the latched phase.
6. If the discrepancy remains, reproduce it with the same inputs and profile,
   then use the owning model or streaming regression in [testing](testing.md).

The [demo guide](tools/visualizer.md) explains how to align plots, map markers and
inspection time while reviewing a recording.
