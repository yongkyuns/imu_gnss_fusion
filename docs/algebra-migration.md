# Algebra dependency and typed API

`sensor_fusion` uses `stack-algebra` with `default-features = false` and the
optional `robotics` feature. The navigation crate forwards its default `std`
feature or explicitly selected `portable-math` feature to that dependency, so
both use the same math implementation. The dependency owns reusable numerical
operations;
the navigation crate owns physical models, sensor conventions, timing, and
estimator policy. Both use fixed storage and support builds without an allocator.

## Ownership

| Operation | Owner |
| --- | --- |
| Fixed matrices/vectors, operators, named components, constant-coordinate and block access | `stack-algebra` core |
| Checked normalization, square-system solves and inversion, including numerical failure detection | `stack-algebra` core |
| Common-noise factor storage and compression, UDU factorization, triangular solves, semidefinite distances, marginalization, projected covariance, numerical conditioning | `stack-algebra::covariance` |
| Quaternion algebra, unit rotations, frame-aware vectors/points, skew, Euler conversion/Jacobians, rotation derivatives, two-vector attitude alignment | `stack-algebra::robotics` and geometry exports |
| Meaning of ECEF, NED, sensor and car frames; WGS84 conversion | `navigation::geodetic` |
| Gravity orientation seed | `navigation::initialization` |
| State/error ordering, mechanization, noise units, Jacobians of physical observations | Navigation state, prediction, config and measurement modules |
| Observation gates, considered-parameter selection, diagnostics, aperture retries and state commits | Navigation estimation/filter and streaming facade |

`navigation::covariance` is a compatibility re-export of the shared numerical
types. `navigation::geodetic` owns the application frame names and WGS84 conversions.
Shared algebra operations are imported directly in the implementation; the module
also re-exports shared types for consumers. Use `eye!(3)` for a literal identity
and `diag![variance; 3]` for a diagonal of repeated values. There is no second quaternion, matrix multiply, or UDU algorithm
in the production navigation implementation. Independent test calculations
remain separate so regressions cannot pass by comparing a function with itself.

## Mathematical values in the public API

```rust
use sensor_fusion::navigation::geodetic::{Car, Rotation, Sensor, Vector3};

let angular_rate_s = Vector3::<Sensor>::new(0.01, -0.02, 0.3);
let q_cs = Rotation::<Car, Sensor>::from_euler_zyx(0.0, 0.0, 0.1).unwrap();
let angular_rate_c = q_cs * angular_rate_s;
let turn_rate = angular_rate_c.z;
```

`Rotation<To, From>` maps source coordinates into destination coordinates.
`q_es` and `q_cs` keep their existing meanings. Points and vectors carry their
frame in the type, and ordinary addition/multiplication checks that frames
match. A point plus a displacement is a point; adding two points is rejected.

Cached observation rotations use `RotationMatrix<To, From>` as well. For
example, `c_ce = c_cs * c_es.inverse()` retains the ECEF-to-car frame relation,
and `velocity_c = c_ce * velocity_e` checks the input frame. The matrices store
the same nine scalars as before. Jacobian assembly uses `as_matrix()` at the
explicit boundary between framed physical quantities and error coordinates.

IMU values and corrections are sensor-frame vectors. Receiver velocity is NED
at the facade and ECEF in the core. Installed lever arms use car-frame vectors.
ECEF position remains a double-precision point; local errors, rotations,
Jacobians and covariance remain single precision. This migration does not
change the state ordering, quaternion convention, physical noise units, or
filter equations.

Prior standard deviations and error corrections use fixed `Vector` values;
covariance and Jacobians use fixed `Matrix` values. Typical code uses `.x`,
`.y`, `.z`, `a * b`, `a + b`, `a.T()`, and borrowed constant-size blocks.
Large factor products write into destination blocks to control temporary
storage. Raw arrays remain at explicit CSV, configuration, state serialization,
LLA and C ABI boundaries. The algebra cleanup preserves the mathematical value
fields in the iOS C ABI. The separately integrated coarse-alignment readiness
update adds `tilt_ready` and `yaw_ready` to alignment progress, with matching
Rust, C, and Swift definitions.

## Quaternion work and validation

Raw `Quaternion` multiplication is the Hamilton product and preserves
magnitude. `Rotation` stores a validated unit quaternion; construction and
composition maintain that invariant. Rotation, inverse and matrix conversion
therefore do not normalize it again. `UnitQuaternion` is an alias for the same
rotation implementation with unspecified frames.

The numerical integration stages still normalize at their original explicit
points. The homogeneous raw-quaternion matrix expression and its derivative
are shared library operations, so the derivative does not accidentally include
an extra normalization. Left corrections and reset Jacobians keep their
original destination-frame convention.

Quaternion arrays are `[w, x, y, z]`. A core four-component vector is
`[x, y, z, w]`. Named fields refer directly to the appropriate stored element.
Rotation coefficients are read-only to preserve the unit invariant; raw
quaternion and vector coefficients remain writable.

`to_rotation_matrix()` preserves the rotation's frames and computes only its
matrix coefficients. Lever-arm and gravity observations retain those types
through physical arithmetic. GNSS input conversion reuses its NED-to-ECEF
matrix for both velocity and uncertainty, without rebuilding it from the
quaternion for the velocity operation.

## Compile-time and runtime checks

Fixed matrix multiplication dimensions, incompatible frames, missing vector
components, and invalid constant coordinates fail at compile time.
`at::<ROW, COL>()` and `at_mut` have no runtime bounds check.
`block_at::<ROWS, COLS, ROW, COL>()` and `block_mut_at` establish a constant
block extent at compile time.

Dynamic observation counts, selected rows and external values still require
validation. Numerical kernels borrow validated active slices and iterate them
where possible, avoiding repeated coefficient checks without exposing unsafe
dynamic indexing. Valid shapes cannot prove that a covariance is positive
semidefinite or a quaternion is finite; those numerical checks remain explicit.

The initialization fixed-point Jacobian calls `Matrix::try_inverse()`. Shared
algebra checks finite input, factorization and result, and rejects exact zero
pivots. Initialization still treats a failed inverse as an unavailable
candidate. No conditioning threshold, regularization, or gate was added.

Fixed vector slices now use `segment_at::<LEN, START>()` and
`segment_mut_at`, which borrow the existing `Vector` storage directly. Prediction,
state correction, and measurement assembly use these fixed-size references in
place of column-vector block copies where the receiving operation can borrow.
Small local values remain where the Cortex-M measurement showed better inlining.
Framed coordinate casts preserve their frame, and vector/point updates use the
matching assignment operators.

Innovation gating calls `Marginal::mahalanobis_squared` with residuals compacted
into the selected row order. The marginal owns its active size and passes it to
the shared numerical kernel. Full-capacity covariance construction infers the
factor's column count, while constant square-root placement checks its output
extent during compilation. This API cleanup keeps the filter equations,
normalization stages, noise settings, and gates unchanged.

If an input violates more than one numerical requirement, the first reported
error can differ from the old implementation because shared conditioning owns
its validation. Invalid updates still leave persistent filter state unchanged.

## Migration and verification

Consumers replace mathematical arrays with `Vector::from_array`,
`Matrix::from_rows`, `Vector3::from_array`, and checked `Rotation::new` at their
input boundaries. Output adapters use `into_array`, `to_rows`, or
`rotation.quaternion().into_array()`. Manual mounting configuration now accepts
a validated `Rotation<Car, Sensor>`.

The source change deliberately consumes the library's `0.4` API, including the
optional `robotics` feature. The dependency revision and lockfiles identify the
exact implementation. The symbolic references, test tolerances, recorded-data
expectations and independent dense covariance calculations are retained.

See the [current algebra cleanup measurements](algebra-api-performance.md) for
linked Cortex-M code, compiler stack frames, host timing, and the limits of
those measurements. The [earlier typed migration results](algebra-migration-performance.md)
document the preceding migration. Fixed storage and zero-cost field access do
not by themselves establish whole-application execution time or peak stack usage.

## Compact prediction and observation work

The deterministic prediction stores three fixed-size blocks of the Heun RK2
error Jacobian: position (3 by 12), velocity (3 by 15), and attitude (3 by 6,
packed attitude and gyro-correction columns). Position has no gyro-correction
sensitivity in this two-stage integration; attitude has no position, velocity,
or accelerometer-correction sensitivity. The remaining twelve state rows are
identity. These are structural zeros, not a magnitude threshold. The sampled
IMU-input Jacobian reuses the correction columns.

`Prediction::transition()` and `input_jacobian()` (also on
`DensePrediction`) materialize the full matrices for reference tests and
inspection. Callers replace the former public matrix fields with these methods.
Construct dense predictions through `Prediction::dense(offset)`; their compact
storage is private, so external `DensePrediction` struct literals are no longer
supported. Runtime products skip absent blocks and preserve all prior factor
columns, including correlations with calibration states. The stored Jacobian
coefficients decrease from 2,268 to 396 bytes (99 single-precision values);
the intermediate dense 9-by-15 representation would use 540 bytes. This
arithmetic comparison is not a measured peak stack or cycle reduction.

Every accepted observation is consumed as a scalar innovation. The physical
block exists only for its chi-square gate: at most three rows for GNSS
position or velocity, and two for rear-axle velocity or gyro turn. There is
no joint observation row capacity in the runtime. Each block is generated
and gated in its original common-noise coordinates, then its scalar rows
are conditioned in reverse order, matching the previous reference.
The prepared orthogonal scalar directions from earlier accepted blocks
remain available to project later rows and their residuals. This preserves
shared IMU and receiver noise correlations; treating the blocks as
independent updates would change the estimator. The state factor is
compressed once, after all accepted innovations and the coordinate reset.

The source-factor capacity is independent of the measurement row count.
IMU-only intervals reserve up to 45 source columns; receiver intervals
reserve up to 65. Gravity initialization uses its three physical rows.
The raw measurement factors are per-block (two or three rows), with
previous accepted blocks retained as innovation directions until the final
correlated update. This change removes the combined observation matrix and
aggregate row-capacity constant; it is not a claim that the worst-case
combined history occupies only three scalar rows.

The dense/reference `JointFactor<C, M>` takes both its source-column capacity
and observation-row capacity explicitly. Callers supply the row count in place
of the former aggregate capacity constant. The streamed runtime does not use
that combined reference workspace.

GNSS observation transport uses one product for both the dynamic error and
shared sample-noise derivatives. Process-noise quadrature retains one source
response at a time and preserves the original node-major output column order.

Matrix-view products use the shared `mul_into` API, with ordinary operators
where an owned result is useful and in-place small transforms where the
source and destination share a covariance block. The existing numerical
reference fixtures and tolerances remain unchanged.

The streaming queue/lifecycle layout, health and diagnostics compatibility,
and constraint update cadence are separate from this mathematical cleanup.
A lower constraint update rate changes measurement information and shared
noise correlations and requires separate numerical and device validation.
