# Sources and further reading

The [navigation formulation](../algorithms/navigation-filter.md),
[coordinate conventions](../algorithms/frames.md), and
[implementation guide](../codebase-guide.md) define this project without
requiring another repository. The
{download}`mathematical reference <../navigation-filter-formulation.pdf>` and
its {download}`TeX source <../navigation-filter-formulation.tex>` contain the
full derivations and bibliography.

## Primary references

These sources explain the established methods behind the formulation. Their
notation, assumptions, or tuning choices are not substitutes for this runtime's
[input contract](../api-and-conventions.md).

| Source | Useful background | Corresponding project reference |
| --- | --- | --- |
| Fedor Baklanov, *Loosely coupled INS/GNSS algorithm description*, revision 0.3, 2022. [Mathematical description](https://github.com/fedorbaklanov/open-aided-navigation/blob/0d33f229a0abbefeee084cc4306bdc3a47d5862f/demo/insGnssLoose/Documentation_InsGnssFilterLoose.pdf) | ECEF mechanization, sensor/car frame notation, destination-source rotations, and additive IMU corrections. | [Frames and notation](../algorithms/frames.md); [prediction and observations](../algorithms/navigation-filter.md). |
| J. Russell Carpenter and Christopher N. D'Souza, editors, *Navigation Filter Best Practices*, second edition, March 2025. [NASA report](https://ntrs.nasa.gov/citations/20250002787) | Process-noise discretization, measurement timing, considered parameters, innovation editing, and covariance factorization. | [Joint correction](../algorithms/navigation-filter.md#joint-correction); [timing](../runtime-state-and-persistence.md); [validation](../testing.md). |
| Jay A. Farrell and colleagues, *Inertial Measurement Unit Error Modeling Tutorial: Inertial Navigation System State Estimation with Real-Time Sensor Calibration*, 2022. [Article](https://doi.org/10.1109/MCS.2022.3209059) | IMU stochastic error models, their parameters, and their relationship to navigation estimation. | [Noise and rate semantics](../algorithms/navigation-filter.md#noise-and-rate-semantics); [recorded noise profile](../development/recorded-noise-profile.md). |
| NIST, *Handbook of Frequency Stability Analysis*, Special Publication 1065, 2008. [Handbook](https://www.nist.gov/publications/handbook-frequency-stability-analysis) | Allan statistics and the distinction between white noise, bias instability, and random walk. | [Noise characterization](../development/recorded-noise-profile.md). |

The mathematical reference also cites numerical implementations. The equations
and runtime guides specify the state layout, noise factors and update sequence.

## Model choices and qualification limits

The implemented baseline uses random-walk IMU correction and clock models,
uncertain constant mounting and lengths, Heun prediction, and physical
measurement epochs. Each accepted observation shares the relevant input-noise
coordinates with prediction. The full joint correction preserves those
correlations. The paper's conditional Gauss–Markov model is an explicit
alternative, not an option that the current runtime silently enables.

Physical parameters still require sensor and vehicle characterization. A
reference does not determine receiver error, sideslip, suspension motion,
clock stability, or the excitation needed for calibration. See
[observability and motion assumptions](../algorithms/observability.md) before
interpreting a reduced covariance as evidence of accuracy.

The [mixed-precision implementation](../architecture.md#numerical-and-model-responsibilities)
uses double precision for global position and absolute epochs, and single
precision for local state errors and covariance arithmetic. This balances
numerical accuracy and embedded computation cost.
[Mathematical checks](../development/symbolic-validation.md),
[recorded comparisons](../testing.md), and
[embedded qualification guide](../development/embedded-performance.md) describe what
has been checked and what still depends on a deployment.
