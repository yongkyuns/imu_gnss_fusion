# Generated EKF Model Code

This page explains the generated EKF model boundary. Normal Rust builds do not
run SymPy; the checked-in Rust fragments are part of the source tree. The Python
generator is used only when the mathematical structure of the EKF changes.

```{figure} ../_static/diagrams/sympy-generation-architecture-orthogonal.svg
:alt: SymPy generation architecture from formulation.py through generated Rust fragments and EKF runtime wrappers.
:class: framed

`formulation.py` is the symbolic source. The checked-in generated fragments are
normal Rust inputs to the EKF runtime.
```

## Why SymPy Is Used

The EKF combines quaternion perturbations, sensor-frame correction offsets, residual mount
states, local-level inertial propagation, and scalar vehicle/GNSS observations.
Those equations are easy to get subtly wrong by hand. The project keeps the
symbolic model in Python so the linearization is explicit and reviewable, while
the runtime stays small and deterministic:

- `formulation.py` defines the nominal state, 18-dimensional error state, 15
  process-noise inputs, perturbation/injection convention, propagation graph,
  reset block, and scalar observation functions.
- SymPy differentiates the perturb-propagate-linearize construction to produce
  discrete `F`, `G`, observation rows `H`, scalar gains `K`, and innovation
  variances `S`.
- Common-subexpression elimination keeps generated Rust snippets compact enough
  for `no_std` and embedded targets.
- `sensor_fusion/src/ekf/generated.rs` is the hand-written boundary that turns
  include-file assignments into typed Rust functions consumed by
  `sensor_fusion/src/ekf/mod.rs`.

PX4 EKF2 is a useful external reference for the same general idea of keeping
generated estimator algebra behind a hand-written runtime boundary, though its
state and sensor suite are aimed at flight control rather than ground-vehicle
mount estimation. See [](../reference/prior-work.md).

The checked-in generated Rust fragments live under:

```text
sensor_fusion/src/ekf/generated/
```

The symbolic source of truth is:

```text
sensor_fusion/src/ekf/formulation.py
```

## Model ABI

The nominal state is:

$$
z=\operatorname{col}(x^n,v^n,q_{ns},b_f,b_\omega,q_{cs}).
$$

The error-state order is:

$$
\begin{aligned}
0{:}2&:\delta x^n,&3{:}5&:\delta v^n,&6{:}8&:\psi_{n\tilde n},\\
9{:}11&:\delta b_f,&12{:}14&:\delta b_\omega,&15{:}17&:\psi_{c\tilde c}.
\end{aligned}
$$

The process-noise order is three axes each of:

$$
\operatorname{col}(\nu_{\Delta f_s},\nu_{\Delta\alpha_s},
\nu_{b_f},\nu_{b_\omega},\nu_{\psi_c}).
$$

Both rotations use left errors in their destination frames. Sensor offsets
are added to the measured increments. Mounting enters car observations,
while sensor attitude propagates directly from sensor increments.

This ordering is shared by `formulation.py`, generated fragments,
`generated.rs`, `ekf/types.rs`, and the runtime index constants.
`state_ops.rs` delegates to the authoritative production state operations;
prediction tests exercise the generated propagator.

## What The Generator Emits

The generator emits only algebra that follows directly from the symbolic model.
It does not encode runtime policy.

| Generator source | Generated fragment | Wrapper boundary | Runtime consumer |
| --- | --- | --- | --- |
| `emit_nominal_prediction_rust()` | `nominal_prediction_generated.rs` | `predict_nominal_with_gravity()` | `Filter::predict()` |
| `derive_error_dynamics()` | `error_transition_generated.rs`, `error_noise_input_generated.rs` | `error_transition_with_gravity()` | covariance prediction |
| `emit_matrix_supports()` | `error_transition_support_generated.rs` | constants included by `generated.rs` | sparse covariance prediction |
| `build_symbolic_model()` reset block | `attitude_reset_jacobian_generated.rs` | `attitude_reset_jacobian()` | left sensor-attitude and mounting reset |
| `derive_measurement_model()` | `gps_*_generated.rs` | `gps_*_observation()` | standalone GNSS scalar rows |
| `derive_measurement_model()` | `car_vel_*_generated.rs` | `car_vel_*_observation()` | vehicle speed, NHC Y/Z, GNSS/NHC batch |
| `derive_measurement_model()` | `car_roll_prior_generated.rs` | `car_roll_prior_observation()` | flat-road car-roll prior row |

Each generated scalar observation file computes the linearized row $H$, scalar
Kalman gain $K = PH^T / S$, and innovation variance $S = HPH^T + R$ for the
current covariance. The runtime still supplies the physical innovation
$z - h(x_\mathrm{nom})$. That split is important: generated code knows the local
linearization; `ekf/mod.rs` decides whether a measurement is valid, how it is
gated, whether it is batched with other rows, and when the accumulated error is
injected into the nominal state.

The GNSS/NHC batch path does not call the generated `gps_*_observation()`
wrappers. It constructs the equivalent direct position/velocity unit rows by
hand so GNSS rows and NHC rows share one pre-update linearization point.

## Generated/Runtime Boundary

```{figure} ../_static/diagrams/sympy-update-boundary-orthogonal.svg
:alt: Dataflow from symbolic EKF formulation through generated fragments, Rust wrappers, runtime policy, and semantic checks.
:class: framed

The generated files carry algebra. The hand-written Rust layers carry policy:
measurement validity, batching, covariance update strategy, diagnostics, and
public API behavior.
```

Regenerate EKF fragments only when changing the estimator model:

```bash
python sensor_fusion/src/ekf/formulation.py --emit-rust
```

Changes usually fall into four categories:

| Change type | Primary files | What must stay consistent |
| --- | --- | --- |
| Propagation or noise change | `propagate_nominal()`, `inject_true_state()`, `extract_error_state()`, `derive_error_dynamics()` | nominal propagation, perturbation side, $F$, $G$, support metadata, runtime $Q$ scaling |
| State or ABI change | `build_symbolic_model()`, `generated.rs`, `ekf/types.rs` | nominal/error/noise ordering and wrapper argument bindings |
| New or changed scalar observation | `derive_measurement_model()`, `write_observation_equations()` | predicted scalar, variance symbol, generated $H/K/S$, runtime residual sign |
| New generated function boundary | `generated.rs`, sometimes `mod.rs` | wrapper inputs, variance symbol, scalar residual sign, gravity/local-frame arguments |
| Runtime policy change | `mod.rs`, `fusion.rs` | gating, batching, covariance update form, diagnostics, public event/state reporting |

The most important semantic check is whether a generated diff is explainable
from the intended model change. For example:

- a propagation change should alter `nominal_prediction`, $F$, and often $G$;
- a noise-input change should alter $G$, support metadata, and runtime $Q$
  construction;
- an observation change should alter one scalar `H/K/S` family and the runtime
  residual should keep the same sign convention;
- a pure gating or scheduling change should not modify generated algebra.

## Implementation Checks

- State ordering in `formulation.py`, `generated.rs`, and `ekf/types.rs` must
  agree. Treat `state_ops.rs` as helper/test infrastructure unless a runtime
  caller explicitly uses it.
- The nominal/error convention must match [](../algorithms/frames.md): EKF
  sensor attitude and mounting both use left injection in their destination frames.
- Covariance reset applies to both quaternion blocks and their cross terms.
  Both use the same generated positive-skew left-reset block.
- `F` and `G` are discrete matrices for one IMU increment; runtime process
  noise scaling must match the powers of `dt` already present in generated `G`.
- Generated row-support tables must include all nonzero entries used by sparse
  covariance prediction.
- Scalar observation wrappers expose `H`, `K`, and `S`; runtime code still owns
  innovation construction and measurement acceptance.
- Runtime EKF docs should describe behavior at the algorithm level, while this
  page explains why generated fragments changed.

## Verification Commands

For broad EKF formulation changes, the useful evidence is not just that Rust
compiles; it is that generated algebra, wrapper boundaries, and runtime policy
still agree. A typical verification set is:

```bash
cargo fmt --all -- --check
cargo test -p sensor_fusion --test ekf_state_ops --locked
cargo test -p sensor_fusion --test ekf_nhc_jacobian --locked
cargo test -p sensor_fusion --test ekf_update_diag --locked
cargo test -p sensor_fusion --locked
cargo check -p fusion_tools --bin visualizer --locked
. .venv-docs/bin/activate
sphinx-build -W --keep-going -b html docs target/docs-html
```
