# Initialization

The streaming estimator needs a sensor-to-car mounting and a GNSS fix with
sufficient horizontal speed before it can produce a navigation state. It
starts from the same nominal state and diagonal covariance in both modes.

## Known and unknown mounting

| Mounting mode | Startup inputs |
| --- | --- |
| Unknown (default, `MountMode::Auto`) | A stationary gravity average followed by two informative motion spans that agree on the forward axis. |
| Known (`MountMode::Manual(q_cs)`) | The supplied sensor-to-car rotation. A qualified GNSS fix can start navigation without a stationary period. |

```{figure} ../_static/diagrams/navigation-startup.svg
:target: ../_static/diagrams/navigation-startup.svg
:alt: Known mounting and a coarse mount found from sensor means meet at the same speed check and GNSS state seed.
:class: framed
```

### Qualify an unknown mount

The initializer averages specific force from timestamped IMU samples during a
quiet stop. Receiver speed, gyro magnitude and the magnitude of specific force
qualify this window. The negative direction of the mean provides a coarse car
down axis. This assumes a rigid mount and an approximately level stop. Vehicle
bank and sensor mounting tilt are indistinguishable from gravity alone.

For a bounded span between GNSS fixes, the initializer integrates the IMU
interval means and projects the result onto the plane perpendicular to down.
It compares this horizontal impulse with the GNSS horizontal velocity change
expressed along and across the travel direction. A span needs sufficient
velocity change relative to receiver uncertainty and agreement in impulse
magnitude. Spans with large course changes are rejected. The configured
forward or reverse assumption gives the direction of the car's forward axis.
The search evaluates overlapping candidate spans so a manoeuvre can cross a
window boundary. Two non-overlapping IMU spans must agree on the axis before
the initializer accepts the mount. Until then, the runtime exposes initialization status.

### Seed the filter

Both modes wait for a GNSS fix meeting `min_start_speed_mps`. The default is
**20 km/h**, approximately 5.56 m/s.
The receiver position and velocity supply the nominal position and velocity
at the fix epoch. Horizontal-only measurements seed vertical velocity at
zero with its configured prior variance. Vehicle roll and pitch start at
zero, and the receiver's horizontal motion gives yaw under the configured
travel-direction assumption. A genuinely independent receiver heading can
supply yaw instead. The mount maps vehicle attitude into sensor attitude.

The initial bias corrections are zero. Timestamp offset, antenna height and
rear-axle distance take their configured means. The diagonal entries are
`prior_std²` in the filter's error coordinates. The seed treats the antenna as
co-located with the IMU. Subsequent measurements still use configured geometry.
The variance settings should reflect expected seed errors, including road bank
and approximate heading. The seed fix is used once, before ordinary updates
begin. The estimator retains physical IMU intervals for normal propagation.

`alignment_readiness()` reports whether the startup tilt and yaw of the mount
are available. A known mount supplies both at construction. A qualified
mount can be ready while the runtime is waiting for GNSS speed.
`navigation_usable` uses the navigation health limits after startup.
`SensorFusion::from_prior` resumes an existing externally supplied estimate
at its exact epoch.

## Stationary refinement of a supplied local prior

A supplied local prior can use one independent stationary gravity observation:

$$
\mathbf0=\mathbf g^e(\tilde{\mathbf x}^e)
+\mathbf C_{\tilde e s}
 (\bar{\tilde{\mathbf f}}_s+\hat{\mathbf b}_f)
+\text{errors}.
$$

Its nonzero state blocks are

$$
\mathbf H_x=\mathbf\Gamma,\qquad
\mathbf H_{\psi_{e\tilde e}}
=-[\mathbf C_{\tilde e s}\hat{\mathbf f}_s\times],\qquad
\mathbf H_{b_f}=\mathbf C_{\tilde e s}.
$$

The direct mean-force noise map is $\mathbf C_{\tilde e s}$.
Sensor-window noise and declared residual physical acceleration belong in the
observation covariance. Correction uncertainty already present in the joint
prior is retained there and is not added again as independent sensor noise.

`refine_gravity_prior` returns the updated nominal state and UDU covariance.
`refine_gravity_prior_with_policy` also honors explicit considered calibration
parameters. The stationary facade path uses the policy-aware helper, so a held
mounting or correction mean remains held from the first observation. Its
uncertainty and measurement sensitivity remain in the calculation.

The helper requires a window independent of propagation inputs. Reusing an
already propagated window requires shared noise factors and cannot be represented
as another independent call to this helper.

## Find the implementation

- `mount_alignment.rs` owns bounded coarse mount acquisition.
- `fusion.rs` owns timing, the shared GNSS seed, and navigation health.
- `navigation/initialization.rs` provides explicit gravity refinement of a
  caller-owned prior.
