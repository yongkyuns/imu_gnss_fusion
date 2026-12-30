# Algebra and typed quantities

Navigation equations are easier to inspect when a value states its shape and
coordinate frame. `sensor_fusion` uses fixed-size types from `stack-algebra` for
that purpose, while keeping physical models, timing and estimator decisions in
the navigation crate. This page explains the boundary and the storage choices
behind the current implementation.

## Ownership

| Operation | Owner |
| --- | --- |
| Fixed matrices/vectors, ordinary operators, named components and borrowed blocks | `stack-algebra` core. |
| Checked normalization, matrix solves and inversion | `stack-algebra` core. |
| Factor storage, UDU factorization, covariance projections, marginal statistics and scalar numerical conditioning | `stack-algebra::covariance`. |
| Quaternion algebra, unit rotations, framed vectors/points and rotation derivatives | `stack-algebra::robotics` and geometry exports. |
| Meaning of ECEF, NED, sensor and car frames; WGS84 conversion | `sensor_fusion::navigation::geodetic`. |
| Gravity orientation seed and refinement of a local prior | `sensor_fusion::navigation::initialization`. |
| State/error order, mechanization, noise units and observation Jacobians | Navigation state, prediction, configuration and measurement modules. |
| Constraint cadence, physical-block gates, considered parameters, timing retries, diagnostics and state commits | Navigation estimation/filter and the streaming wrapper. |

`navigation::covariance` re-exports `Factor`, `Udu` and `NumericalError`.
`navigation::geodetic` owns the application frame names and WGS84 conversions.
It also re-exports shared algebra types for consumers. The implementation imports
reusable numerical operations directly from `stack-algebra`. Independent reference
calculations remain separate so a test cannot pass by comparing a function with itself.

The dependency uses `default-features = false` and explicitly enables
`robotics`. The navigation crate forwards its chosen math feature. The exact
library revision is pinned in the manifests and lockfiles; this is an
implementation dependency, not another navigation reference model.

## Mathematical values in the public API

For example, an angular rate starts in sensor axes and can be rotated into car
axes with the installed sensor-to-car mounting:

```rust
use sensor_fusion::navigation::geodetic::{Car, Rotation, Sensor, Vector3};

let angular_rate_s = Vector3::<Sensor>::new(0.01, -0.02, 0.3);
let q_cs = Rotation::<Car, Sensor>::from_euler_zyx(0.0, 0.0, 0.1).unwrap();
let angular_rate_c = q_cs * angular_rate_s;
let turn_rate = angular_rate_c.z;
```

`Rotation<To, From>` maps coordinates from the second frame into the first.
This matches $\mathbf C_{ab}$ in the [notation reference](algorithms/frames.md).
In production, `q_cs` contains the computed mounting
$\mathbf C_{\tilde c s}$; `q_es` contains the computed sensor attitude
$\mathbf C_{\tilde e s}$. The type names identify the frame relationship, while
the estimator determines the accuracy of the rotation.

| Quantity | Type and frame |
| --- | --- |
| ECEF IMU position | `Position<Ecef>`, a double-precision point. |
| IMU input and additive correction | `Vector3<Sensor>`, in fixed-calibrated sensor axes. |
| Core velocity | `Vector3<Ecef>`. |
| Streaming receiver velocity | `Vector3<Ned>` at the fix location, with an explicit availability mode. |
| Installed lever vector | `Vector3<Car>`, in forward/right/down coordinates. |
| Sensor attitude and mounting | `Rotation<Ecef, Sensor>` and `Rotation<Car, Sensor>`. |
| Local error or prior standard deviations | `Vector<21>`, with the documented block order. |
| Covariance and Jacobian | Fixed `Matrix` or `Factor` values with dimensions in the type. |

A point plus a displacement produces a point. A difference between points
produces a displacement. Multiplication checks that a rotation's input frame
matches the vector, and composing rotations checks the intermediate frame.
A type cannot prove that external numbers were labeled correctly: the adapter
still has to convert its actual sensor axes, units and timestamps.

Cached transforms can use `RotationMatrix<To, From>`. For instance,
`c_ce = c_cs * c_es.inverse()` retains the ECEF-to-car relationship, and
`velocity_c = c_ce * velocity_e` checks that relationship. `as_matrix()` exposes
the coefficients when assembling a Jacobian whose columns are local error
coordinates rather than a single physical frame.

## Quaternion work and validation

A raw `Quaternion` uses the Hamilton product and preserves magnitude during
multiplication. `Rotation` holds a finite unit quaternion: construction validates
and normalizes it, and composition maintains the unit invariant. Its inverse,
vector rotation and matrix conversion can then use that known invariant.
Rotation coefficients are read-only; arbitrary quaternion and vector
coefficients can be modified.

The serialization conventions are distinct:

| Value | Array order |
| --- | --- |
| Quaternion | `[w, x, y, z]`, scalar first. |
| Four-component vector | `[x, y, z, w]`. |

Named fields refer to the corresponding stored element. They do not change the
underlying representation. `UnitQuaternion` is the library's unframed rotation
alias; navigation uses explicitly framed `Rotation` values at its physical
boundaries.

Prediction still normalizes its numerical integration stages at the specified
points. The shared raw-quaternion matrix expression and derivative do not add a
second normalization into that derivative. Both attitude and mounting use left
rotation corrections, with error reset in their destination-frame coordinates.
See [prediction and correction](algorithms/navigation-filter.md) for the
mathematical reason.

## Compile-time and runtime checks

Fixed-size storage provides useful checks before code runs:

| Operation | Check |
| --- | --- |
| Matrix multiplication | Inner dimensions and scalar types must match. |
| Framed arithmetic | Source, destination and intermediate frames must match. |
| Named vector components | The requested component must exist. |
| `at::<ROW, COL>()` and `at_mut` | Constant coordinates must fit the matrix. |
| `block_at::<ROWS, COLS, ROW, COL>()` and `block_mut_at` | Constant block size and position must fit. |
| `segment_at::<LEN, START>()` and `segment_mut_at` | The requested fixed vector segment must fit. |

The constant-coordinate forms need no runtime bounds check. Dynamic row counts,
external buffers and input values still require validation. A valid matrix shape
cannot establish finite numbers, a nonzero quaternion or a positive-semidefinite
covariance. Numerical errors remain explicit results.

Normal arithmetic uses expressions such as `a * b`, `a + b`, `a.T()` and named
components. `stack_algebra::eye!(3)` constructs a literal identity, and
`stack_algebra::diag![variance; 3]` constructs a diagonal with repeated values.
Borrowed views avoid copying a block just to read or update it.
`mul_into` writes a product into existing storage; in-place small transforms
serve covariance blocks whose destination is already allocated. These choices
control temporary storage without giving callers unchecked dynamic indexing.

Arrays remain appropriate at serialization and external data boundaries.
Adapters can construct values with `Vector::from_array`, `Matrix::from_rows`,
`Vector3::from_array` and checked `Rotation::new`; they can export through
`into_array`, `to_rows` and `rotation.quaternion().into_array()`. Quaternion
convention, height datum and coordinate frame still belong to that adapter's
contract.

## Compact prediction and observation work

The Heun RK2 transition has known zero and identity blocks. `Prediction` stores
only the computed nonzero parts:

| Output error | Stored block | Input columns |
| --- | --- | --- |
| Position | 3 by 12 | Position, velocity, sensor attitude and accelerometer correction. |
| Velocity | 3 by 15 | The preceding columns plus gyro correction. |
| Sensor attitude | 3 by 6 | Sensor attitude and gyro correction. |
| Remaining twelve coordinates | Implicit identity | Their matching input coordinates. |

These are structural properties of the selected integration map. Position has
no gyro-correction sensitivity in this two-stage method because its second-stage
velocity uses first-stage acceleration. Attitude has no position, velocity or
accelerometer-correction sensitivity. The sampled-input Jacobian reuses the
matching correction columns.

The three stored blocks contain 99 `f32` coefficients, or 396 bytes. That is a
coefficient count, not a whole-object, peak-stack or timing measurement. Runtime
products retain every prior covariance cross-block, including correlations with
calibration parameters, while skipping the absent transition blocks.
`Prediction::transition()` and `input_jacobian()` materialize the full matrices
for inspection; `DensePrediction` provides the same methods at an offset within
the physical interval. Construct it through `Prediction::dense(offset)`; its
compact derivative storage is private.

Observation models have a different representation. `Model<M>` carries the
predicted values, `h: Matrix<M, 21>` and `d: Matrix<M, 6>`. The physical model's
Jacobians are still small fixed dense matrices. They feed a common-noise
observation factor only when the corresponding model is needed.

## Scalar conditioning with physical-block gates

The runtime stores at most three raw rows in any `ObservationBlock<C, M>`:
three for GNSS position or full velocity, and two for rear-axle velocity or
gyro-turn. `MAX_BLOCK_ROWS = 3` bounds a **physical gate**. The dense joint
conditioner supports up to ten accepted observation rows.

Constraint blocks are generated only when their family is eligible and the
configured cadence is due; intervening intervals still run prediction. Each
participating block is statistically tested in its original common-noise
coordinates. If accepted, its rows are consumed as scalar innovations.
The dense conditioner retains the accepted row sensitivities and assembles
one joint lower triangle for navigation and accepted residuals. Each scalar
innovation updates the remaining conditional moments, preserving shared IMU
noise and correlated GNSS position/velocity errors across blocks.

The runtime order is GNSS velocity, GNSS position, gyro-turn, then rear-axle
velocity, skipping unavailable, inapplicable or unscheduled blocks. Within each
block it consumes rows in reverse order. The gate remains a test of the original
physical block; this numerical order does not turn it into a set of independent
one-dimensional acceptance tests.

`DenseConditioner` accumulates the actual 21-coordinate correction and updates
the joint triangle. A considered calibration parameter receives zero mean
correction while retaining its uncertainty and cross-covariances. `finish()`
resets both rotation-error blocks on the symmetric covariance. The optional
considered turn-axis model applies the same scalar gains and reset to its two
cross-covariance columns. `NavigationFilter` injects the correction once.
The runtime stores a dense covariance, while UDU remains supported at the
prior and inspection interfaces.

The common-source width is separate from physical row count:

| Source | Columns without GNSS | Maximum with GNSS |
| --- | ---: | ---: |
| Previous joint state uncertainty | 21 | 21 |
| Physical IMU mean noise | 6 | 6 |
| Continuous correction/clock drives | 14 | 28 |
| Independent constraint errors | Up to 4 | Up to 4 |
| Receiver errors | 0 | 6 |
| Workspace capacity | **45** | **65** |

The receiver case can split continuous-drive quadrature around an interior
observation epoch, which accounts for its larger source capacity. These are
prior-sensitivity and independent noise columns, rather than extra navigation
states or observation rows.
Constraint cadence changes the scale of the independent constraint columns:
for selected interval duration $h$ and represented eligible duration $T$, their
factor is $\sqrt{h}\sqrt{h/T}\sqrt{\mathcal R}$. The prior, physical IMU,
latent-drive and receiver columns retain their usual scaling. Skipped intervals
add no constraint rows or factor columns; see [constraint cadence](runtime-state-and-persistence.md#constraint-cadence).

The public `JointFactor<C, M>` inspection workspace takes both source-column
capacity `C` and observation-row capacity `M`. Its `condition` helper permits
up to `M` rows in one measurement kind and can return the dense gain. The
three-row bound applies to production physical blocks, not this general helper.
Startup gravity also uses the shared numerical operations with its own small
likelihood. These inspection and initialization paths do not impose an additional
row limit on the streamed runtime.

## Math implementation

The navigation crate is written as `no_std`, with an optional standard-library
math path enabled by default. Storage and math implementation are separate
choices: enabling `std` does not add dynamic storage to the filter.

| Build choice | Behavior |
| --- | --- |
| Default `std` | Calls Rust's standard target floating-point methods. Compiler instructions and linked platform math follow that target. |
| `default-features = false`, `features = ["portable-math"]` | Explicitly permits the portable software math implementation for a target without standard math. |
| Both features | `std` takes precedence. |
| Neither feature | Compile-time error, so a software fallback is not selected silently. |
| Bare `wasm32-unknown-unknown` with `std` | Also requires `portable-math` to permit software transcendentals while retaining standard WebAssembly square-root instructions. |

The checked-in Pages build enables the tools' `portable-math` feature for this
WebAssembly requirement. Host and mobile builds use their standard target path.
The local floating-point wrapper has been removed. Production code calls methods
such as `.sqrt()` and `.sin_cos()` directly. Without `std`, the affected modules
import `stack_algebra::Float` so the same expressions use the selected portable
implementation. Reusable rotation and covariance operations come directly from
the shared library.

Selecting the target math implementation does not promise a hardware instruction
for every operation. Capabilities and code generation depend on the target,
compiler and platform library. The [embedded performance guide](development/embedded-performance.md)
explains the recorded build configurations and how to interpret their results.

## Migration and verification

For callers adapting older array-based inputs, replace mathematical arrays at
the boundary with the typed constructors above. The API changes are explicit:

| Previous use | Current use |
| --- | --- |
| Frame types and conversions under `navigation::math` | Import them from `navigation::geodetic`; the former module is removed. |
| `math::gravity_alignment` | `navigation::initialization::gravity_alignment`. |
| Local `IDENTITY3` constant | `stack_algebra::eye!(3)`. |
| Public prediction matrix fields | `transition()` and `input_jacobian()` methods. |
| External `DensePrediction` struct literals | `Prediction::dense(offset)`, which supplies the state and private derivative storage. |
| A one-parameter `JointFactor<C>` | `JointFactor<C, M>`, with an explicit observation-row capacity. |

Use the owning physical model and scalar conditioning path when extending the
filter. A larger combined observation buffer is not required by the current
runtime design.

The algebra cleanup preserves the mathematical value fields at the iOS C ABI.
The separate readiness change adds `tilt_ready` and `yaw_ready` to alignment
progress; Rust, C and Swift consumers must use matching definitions.

The [algebra cleanup measurements](algebra-api-performance.md) report the matched
linked-size and object-layout comparison against the streamed runtime, with
earlier timing and function-frame evidence labeled separately. The
[typed-migration measurements](algebra-migration-performance.md) and
[replay measurements](development/replay-performance.md) retain their own
historical revisions, compiler settings and workloads. Fixed storage, static
bounds checks and compact coefficients do not by themselves establish
whole-application execution time or maximum active stack.

Source map:
[`Cargo.toml`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/Cargo.toml),
[`geodetic.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/geodetic.rs),
[`initialization.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/initialization.rs),
[`prediction.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/prediction.rs),
[`estimation.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/estimation.rs)
and [`filter.rs`](https://github.com/yongkyuns/imu_gnss_fusion/blob/main/sensor_fusion/src/navigation/filter.rs).
