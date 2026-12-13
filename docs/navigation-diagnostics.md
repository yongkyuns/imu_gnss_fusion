# Navigation diagnostics

`NavigationFilter::step` returns a `StepReport` containing the output epoch,
applied correction, physical-block editing diagnostics and timing-rejection
status. These are estimator observations, not additional aiding measurements.

| Diagnostic | Meaning |
| --- | --- |
| Block present / accepted | Whether GNSS position, GNSS velocity, rear-axle velocity or gyro-turn contributed. |
| Block dimension and normalized innovation squared | The original semantic block's marginal statistical test. |
| Applied correction | The actual 21-coordinate joint correction after any explicit considered-parameter policy. |
| `timing_rejected` | The receiver block would change aperture association and was omitted from a fixed-prior retry. |
| Covariance variances | Marginal uncertainty, computed from the stored UDU factor. |
| UDU pivots | Diagonal factor entries; these are not marginal state variances. |

`Update.error` reports streaming or core failure separately from ordinary
statistical rejection. Input errors and a statistically rejected receiver block
must not be conflated: the latter can leave prediction and valid constraints
active.

A failure while processing an aperture is sticky: later calls retain its root
cause and navigation is unusable until explicitly reconstructed from a valid
prior. Invalid packets rejected before queuing remain recoverable input errors.

GNSS velocity has dimension three for a full receiver velocity and dimension two
for a horizontal observation. When velocity is unavailable, its block is absent,
not rejected. Inspect the reported dimension together with the appropriate
configured gate; an omitted vertical component has no residual or innovation
statistic.

A presentation snapshot provides local NED position, velocity and car attitude,
sensor-to-car mounting and the transformed covariance. Inspect the solution's
actual epoch when plotting delayed output. A numerically small covariance is
conditional on the model and does not establish physical calibration quality.
The health attitude standard deviation uses this same reported car-attitude
uncertainty, including sensor/mount cross covariance.

See [](runtime-state-and-persistence.md), [](algorithms/observability.md) and
[](testing.md).
