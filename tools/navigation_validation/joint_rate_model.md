# Joint angular-rate reference

This host experiment is based on commit
`ca69e9a6aad56aa64f11b4b2eb384d260e49882d`. The embedded navigation filter and
its defaults remain unchanged.

## Stochastic model

The 21 navigation errors are augmented by three noiseless raw gyro rates `u`.
The existing gyro correction `b` has the opposite sign to physical additive
sensor bias, so corrected inertial rate in sensor axes is `u + b`. Earth
rotation remains in the production mechanization and receiver equations.

The initial physical rate has independent zero mean and covariance `I` in
`(rad/s)^2`. Its raw-coordinate representation is `u_mean = -b_mean`,
`P_xu = -P_xb`, `P_uu = I + P_bb`. Raw rate and bias are correlated.

The discrete motion and sensor models are

    u_k = u_(k-1) + w_k,  Cov(w_k) = q_rate * dt * I
    gyro_k = u_k + n_k,   Cov(n_k) = Q_gyro / dt.

The process increment occurs before the current gyro likelihood. That
likelihood conditions all 24 coordinates once. The conditional rate drives
the existing Heun mechanization and receiver geometry. Gyro white noise is
not also added as an independent propagation source. Receiver updates change
navigation and rate together. Reset uses `diag(J_navigation, I_3)`, including
the navigation/rate cross covariance. One accelerometer aperture noise source
is shared by the endpoint prediction and the earlier receiver observation.

The reference rejects nonzero bias/clock diffusion, vehicle pseudo
observations and accelerometer/gyro white-noise cross correlation. This first
model holds rate within each aperture; it is not an exact continuous-time
bridge between aperture mean and instantaneous rate. The truth stays
continuous, so this approximation remains under test.

The first-order joint Gaussian filter does not integrate nonlinear products
or rotations exactly. Rate/geometry product uncertainty, rotation curvature
and motion-prior mismatch remain separate questions.

## Interpretation and tests

`q_rate` describes changes in physical angular rate. It is different from gyro
white-noise density. Reducing it reduces sensitivity to sample noise but also
restricts expected motion. The discovery sweep uses the same physical sensor
draws for every density, and requires more than an improved height estimate.

The saved protocol specifies 32 paired seeds, 600 s planar and 3D maneuvers,
100 Hz IMU, 2 Hz GNSS and three densities. The initial-prior amendment predates
candidate runs. Another scenario is quiet for 120 s, ramps into 3D motion over
30 s, moves for 300 s, stops over 30 s, and stays quiet for 120 s. Its analytic
time warp transforms all translation and rotation derivatives together.

Reports separate signed bias, centered spread, RMS error, RMS predicted
uncertainty, marginal coverage and block/full NEES. Height learning is paired
against initial errors and the baseline. Each checkpoint has one sample per
independent seed. Failed runs and omitted fixes stay visible. Thirty-two
discovery runs cannot qualify 95% coverage. Deterministic maneuvers test
conditional robustness, not a matched stochastic motion-prior ensemble.

## Storage and reproduction

A persistent rate needs 63 navigation/rate covariance entries, six independent
rate covariance entries, and three means: 72 extra scalars, or 288 bytes in
packed `f32`. A dense 3×3 rate block makes 300 bytes. These algebraic counts
exclude scratch, configuration and alignment; they are not measured embedded
costs of the host implementation.

Build the native visualizer with locked dependencies and use
`run_joint_rate_discovery.py`. It records exact arguments, executable/protocol
hashes, timing and failure populations, and refuses to overwrite evidence.
Direct headless invocations need `--profile-only`. A complete report followed
by a GUI launch failure is distinct from an incomplete experiment.

Deployment requires independent validation after model selection, transition
and rate/aperture tests, complete state and innovation checks, and embedded
memory/runtime measurements. The experiment introduces no covariance
inflation or arbitrary calibration gain mask.
