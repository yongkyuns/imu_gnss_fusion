# Navigation algorithms

IMU measurements describe how the sensor moves between GNSS fixes. GNSS limits
the resulting position and velocity drift. When vehicle motion supports them,
rear-axle velocity and gyro-turn constraints add information about the car's
motion and the sensor's mounting. One filter combines those observations and
retains the uncertainty shared by them.

The state describes the IMU in Earth-centred, Earth-fixed coordinates. It also
estimates sensor-to-car mounting, additive IMU corrections, a residual clock
offset, antenna height and rear-axle distance. Initialization creates a local
joint prior; coarse alignment and subsequent navigation use the same state and
covariance.

## Follow the formulation

| Read in this order | What it establishes |
| --- | --- |
| [Frames and notation](algorithms/frames.md) | Rotation direction, sensor/car axes, correction signs and the notation shared with the paper. |
| [Navigation filter](algorithms/navigation-filter.md) | State, prediction, physical observations, shared noise and the scalar implementation of one joint correction. |
| [Initialization](algorithms/initialization.md) | How gravity and informative motion produce a prior, and how tilt and yaw readiness differ. |
| [Observability](algorithms/observability.md) | What the available motion can reveal, and which assumptions require qualification. |

The {download}`mathematical formulation PDF <navigation-filter-formulation.pdf>`
and {download}`LaTeX source <navigation-filter-formulation.tex>` contain the
per-interval reference derivations. The pages above connect those equations to
the code and explain the current default
[sparse constraint schedule](algorithms/navigation-filter.md#constraint-cadence).
Every raw IMU interval predicts the state and covariance; valid vehicle
constraints are evaluated every ten consumed intervals by default. Their
representative weighting is an approximation to the per-interval likelihood.
GNSS keeps its own acquisition timing. No external reference repository is
needed to follow the formulation.

## Connect the model to an application

| Reader's task | Reference |
| --- | --- |
| Supply correctly timed IMU/GNSS input and choose an entry point | [](api-and-conventions.md) |
| Understand buffering, output epochs and failure handling | [](runtime-state-and-persistence.md) |
| Inspect uncertainty, rejected observations and readiness | [](navigation-diagnostics.md) |
| Find the module that owns a model or numerical operation | [](codebase-guide.md) |
| Review independent mathematical and recorded-data checks | [](testing.md) |

The baseline has 21 local error coordinates. Mounting and installed lengths are
uncertain constants; additive corrections and clock offset use the configured
random-walk model. Scale factors, persistent constraint-error states and the
paper's conditional Gauss–Markov alternative are outside this implementation.
Gravity provides initial tilt. Subsequent mounting refinement uses the accepted
navigation observations, including qualified gyro turns; there is no recurring
gravity-leveling or zero-roll measurement.
