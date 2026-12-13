# Formulation references and attribution

The {download}`self-contained formulation <../navigation-filter-formulation.pdf>`
and its {download}`LaTeX source <../navigation-filter-formulation.tex>` cite the
foundational navigation references alongside the IMU-noise references. The
equations in the paper define the implemented model; the sources below identify
which conventions, numerical methods and design guidance informed it.

## Primary references

1. **Fedor Baklanov, _Loosely coupled INS/GNSS algorithm description
   (InsGnssFilterLoose)_, Open Aided Navigation Project, revision 0.3,
   24 January 2022.** [Formulation PDF](https://github.com/fedorbaklanov/open-aided-navigation/blob/0d33f229a0abbefeee084cc4306bdc3a47d5862f/demo/insGnssLoose/Documentation_InsGnssFilterLoose.pdf),
   [OAN repository](https://github.com/fedorbaklanov/open-aided-navigation).

2. **Jan Zwiener, _INSLIB: A Portable C Library for 3D Navigation State
   Estimation_, version 1.5.0, 12 December 2026.**
   [Repository](https://github.com/jnz/INSLIB),
   [Software Architecture and Mathematical Models manual](https://github.com/jnz/INSLIB/blob/1ade619ed3391476a7eb48952078ccdaa009b1ef/doc/INSLIB_manual.tex),
   [author and release metadata](https://github.com/jnz/INSLIB/blob/1ade619ed3391476a7eb48952078ccdaa009b1ef/CITATION.cff).

3. **J. Russell Carpenter and Christopher N. D’Souza, editors,
   _Navigation Filter Best Practices_, second edition,
   NASA/TP–2018–219822/Revision, March 2025.**
   [Canonical NASA NTRS record, document 20250002787](https://ntrs.nasa.gov/citations/20250002787),
   [report PDF](https://ntrs.nasa.gov/api/citations/20250002787/downloads/20250002787.pdf).
   The report identifier retains “2018”; the cited revision was published in
   March 2025. The NTRS record is the persistent reference, rather than an
   expiring storage URL.

## Role of each source

OAN supplies the ECEF sensor-attitude foundation, sensor/car frame notation,
destination-source rotations, scalar-first Hamilton product, left error
coordinates, additive IMU corrections and automotive observation structure
(Sections 2.1–2.7 and 3). The present paper explicitly derives its 21-coordinate
augmentation, timing, lever geometry and integrated gyro-turn constraint.

INSLIB is an independent embedded and factorized-covariance implementation
reference. Its manual describes Bierman/Thornton UDU methods and decorrelation
of vector measurements. Its nominal-minus-true error convention and local-NED
mechanization differ from this design. Its Jacobian signs, measurement policies
and tuning parameters are not transplanted into the OAN convention.

NASA supplies engineering guidance for navigation filtering. The relevant
sections and their relationship to this design are:

| NASA section | Guidance used here |
| --- | --- |
| 3.2.3, Process Noise Covariance | Discretize physical driving intensities through the dynamics; distinguish a sample covariance from a continuous intensity when changing intervals. |
| 3.3.2, Use of Consider States | Preserve considered-parameter covariance and cross-covariance when an explicit policy holds their means fixed. |
| 4.1–4.3, Measurement Latency, Order of Processing and Vector Measurements | Evaluate at acquisition epochs, retain one nominal linearization for a joint update, and retain supplied measurement correlations. |
| 4.4, Filter Cascades | Upstream filtered PVT can have temporally correlated errors; per-fix accuracy values alone do not establish independence. |
| 5.1, Minimum-mean-square affine estimation | The joint state–residual covariance determines the full gain, including updates to indirectly correlated state coordinates. |
| 6.2.4 and 6.2.7, Bias Models | Distinguish finite-correlation bias models from random walks and account for the implications of a mean-reverting bias estimate. |
| 7.2, Units and Precision; Chapter 8, Factorization Methods | Check numerical range and roundoff; use factorized covariance. NASA prefers double precision where possible, even with factorization. |
| 10.1, Editing | Use model-based innovation tests together with physical measurement validity. |

## Model choices and qualification limits

The selected baseline uses random-walk correction and clock models, uncertain
constant mounting and lengths, Heun prediction, physical acquisition epochs,
shared input-noise columns and the full accepted joint gain. The conditional
Gauss–Markov model remains an explicit alternative. Selecting these models
requires sensor and motion characterization; a citation does not determine
their parameters.

The runtime factors its joint residual-error matrix directly using positive
UDU arithmetic. This is the numerical realization of the paper's common-factor
model, rather than a claim to implement INSLIB's scalar update unchanged.
The single-precision local state and covariance, with double-precision global
position and epochs, is a resource choice that differs from NASA's general
precision preference. Its numerical bounds need independent verification for
the supported operating range.

NASA's handbook addresses spacecraft navigation and includes other topics such
as nonlinear measurement underweighting and recovery strategies. The present
local-prior automotive filter does not implement the handbook as a complete
package. Its gyro-turn and rear-axle assumptions, held-input approximation,
receiver-error independence and convergence basin require application-specific
validation. UDU factorization protects covariance arithmetic; it cannot make an
invalid likelihood or unobservable calibration problem valid.

See [](../algorithms/observability.md), [](../development/symbolic-validation.md)
and [](../development/embedded-performance.md) for the supported assumptions and
the distinction between mathematical checks, recorded comparisons and deployment
qualification.
