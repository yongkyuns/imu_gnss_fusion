# Formulation references

The navigation formulation uses the frame and correction conventions of
[Open Aided Navigation](https://github.com/fedorbaklanov/open-aided-navigation).
The implementation specification is the repository's
{download}`self-contained paper <../navigation-filter-formulation.tex>`.

The OAN convention comparison uses its
[automotive formulation, revision 0.3](https://github.com/fedorbaklanov/open-aided-navigation/blob/0d33f229a0abbefeee084cc4306bdc3a47d5862f/demo/insGnssLoose/Documentation_InsGnssFilterLoose.pdf).
Its sensor/car frame names, destination-source rotations, scalar-first Hamilton
product, left destination-frame errors and additive correction signs remain
the convention contract. The implemented ECEF state and numerical update are
specified by this repository's paper.

| Reference | Use in this project |
| --- | --- |
| [Open Aided Navigation](https://github.com/fedorbaklanov/open-aided-navigation) | ECEF sensor-attitude mechanization, sensor/car notation, additive IMU corrections and car-motion observation structure. |
| [INSLIB](https://github.com/jnz/INSLIB) | Inertial-navigation formulation reference and independent comparison context. |
| [NASA navigation-filter recommendations](https://ntrs.nasa.gov/citations/20250002787) | Numerical robustness and explicit treatment of uncertainty, observations and model limitations. |

The repository's model choices are explicit: no online IMU scale states;
constant installed mounting and lengths; random-walk correction and clock
models; two-stage prediction; antenna and rear-axle lever geometry; physical
acquisition epochs; shared noise; and a full accepted joint observation gain.
The runtime uses positive UDU factors and independently checks its analytic
Jacobians with SymPy.

When comparing another formulation, first identify its state coordinates,
rotation direction, attitude-error side, IMU correction sign, observation point,
noise convention and physical assumptions. Matching the term NHC alone does
not establish identical Jacobians or observability. See
[](../algorithms/frames.md) and [](../algorithms/observability.md).
