# Navigation algorithms

The runtime uses one navigation filter from coarse alignment through normal
navigation. It propagates sensor attitude, ECEF IMU velocity and position, then
uses antenna GNSS and qualified car-motion observations to refine a joint state.

The mathematical specification is available as the
{download}`complete paper <navigation-filter-formulation.pdf>` and its
{download}`LaTeX source <navigation-filter-formulation.tex>`.

| Reference | Contents |
| --- | --- |
| [](algorithms/navigation-filter.md) | State, RK2, physical observation models, common noise, UDU covariance and the full joint gain. |
| [](algorithms/frames.md) | OAN frame notation, scalar-first Hamilton quaternions, additive corrections and left errors. |
| [](algorithms/initialization.md) | Global gravity/motion acquisition, supplied local priors and alignment readiness. |
| [](algorithms/observability.md) | Motion assumptions and ambiguity in mounting, geometry and timing. |
| [](api-and-conventions.md) | Construction, typed input/output and precision contract. |
| [](runtime-state-and-persistence.md) | Bounded buffering, solution epochs and failure handling. |
| [](navigation-diagnostics.md) | Block innovations, uncertainty and numerical outcomes. |

The baseline estimates 21 local coordinates. It has no IMU scale states,
persistent constraint-discrepancy states or recurring zero-roll observation.
The underlying assumptions and optional models in the paper remain explicit;
the runtime does not activate them through undocumented tuning rules.
