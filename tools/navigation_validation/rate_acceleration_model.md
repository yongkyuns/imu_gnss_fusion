# Joint angular rate and acceleration reference

This host reference couples a continuous angular-motion model to the existing
21 navigation errors, adding three endpoint rate errors and three acceleration
errors. Production behavior and default selection remain unchanged. The
formulation and protocol describe an experiment, not deployment qualification.

## Motivation and coordinates

The preceding held-rate random-walk reference reduced some noise-dependent
height learning but introduced rate lag during smooth motion. Its independent
linear audit explained more than 99.8% of the **squared ensemble-mean rate-error
pattern** in the examined populations. This concerns the systematic mean
pattern, not 99.8% of individual trajectory error or all navigation error.

Acceleration changes the conditional motion mean: a nonzero derivative can
persist and be estimated, instead of requiring a large random rate increment
to follow each maneuver. This is a dynamics hypothesis to test. Nonlinear
rate/lever products, mounting uncertainty and timing remain separate issues.

Let \(\omega\) be corrected sensor angular rate relative to inertial space,
expressed in sensor axes, and \(\alpha\) the derivative of those three components.
The filter adds gyro correction \(b_\omega\) to raw rate, so physical sensor bias
is \(-b_\omega\). Store noiseless raw rate \(u=\omega-b_\omega\). With constant
uncertain bias,

\[
du=\alpha\,dt,\qquad d\alpha=\sqrt{q_j}\,dW.
\]

The reference uses independent, identical jerk intensity on the three axes.
\(q_j\) has units rad²/s⁵, distinct from gyro white intensity \(Q_g\), rad²/s,
and the previous rate random-walk intensity, rad²/s³. This nonstationary local
model gives unobserved acceleration variance \(q_jT\) and rate process variance
\(q_jT^3/3\). There is no restoring force toward zero rate.

## Exact endpoint and aperture functionals

For one aperture of duration \(T\), conditional on \((u_0,\alpha_0)\), the means of
endpoint rate, endpoint acceleration and average rate are

\[
E\begin{bmatrix}u_T\\\alpha_T\\\bar u\end{bmatrix}
=\begin{bmatrix}u_0+T\alpha_0\\\alpha_0\\u_0+T\alpha_0/2\end{bmatrix}.
\]

Their process parts integrate the **same** Brownian source with kernels
\(T-s\), \(1\), and \((T-s)^2/(2T)\). Kernel products give

\[
Q_Y=q_j\begin{bmatrix}
T^3/3&T^2/2&T^3/8\\
T^2/2&T&T^2/6\\
T^3/8&T^2/6&T^3/20
\end{bmatrix}.
\]

For a random initial state, add \(AP_0A^T\), where
\(A=[(1,T);(0,1);(1,T/2)]\), and retain navigation cross-covariance. The process
matrix alone is not the complete prior. Three independent standard normals
per axis give the exact shared factor:

\[
\begin{aligned}
\eta_\alpha&=\sqrt{q_jT}\,z_0,\\
\eta_u&=\sqrt{q_jT^3}(z_0/2+z_1/\sqrt{12}),\\
\eta_{\bar u}&=\sqrt{q_jT^3}
(z_0/6+z_1/\sqrt{48}+z_2/\sqrt{720}).
\end{aligned}
\]

The mean is not an endpoint average. Even conditional on the initial state
and both endpoint rate and acceleration,

\[
E[\bar u\mid u_0,\alpha_0,u_T,\alpha_T]
=\frac{u_0+u_T}{2}+\frac{T}{12}(\alpha_0-\alpha_T),
\qquad \operatorname{Var}(\bar u\mid\cdot)=\frac{q_jT^3}{720}.
\]

For an interior epoch \(0<\tau<T\), conditioning additionally on the full
aperture mean still leaves rate bridge variance

\[
\operatorname{Var}(u_\tau\mid u_0,\alpha_0,u_T,\alpha_T,\bar u)
=\frac{q_j\tau^3(T-\tau)^3(4T^2-15T\tau+15\tau^2)}{12T^5}>0.
\]

Exact endpoint duplicates are handled directly, without diagonal jitter.
`rate_acceleration_aperture.py` derives the complete endpoint/mean/interior
covariance and initial-state map.

The one physical gyro likelihood is

\[
g=\bar u+n_g,\qquad n_g\sim N(0,Q_g/T).
\]

For \(F=[(1,T);(0,1)]\) and \(H=[1,T/2]\),

\[
S_g=HP_0H^T+q_jT^3/20+Q_g/T,\qquad
C_{\mathrm{end},g}=FP_0H^T+
q_j\begin{bmatrix}T^3/8\\T^2/6\end{bmatrix}.
\]

The process cross term is required. Conditioning only the initial rate and
then adding an independent unconditioned endpoint jerk increment is a different
model. Adding independent gyro white noise to attitude after this likelihood
would count the same physical measurement noise twice.

## Joint prior and navigation window

Initial corrected rate and acceleration have independent zero-mean Gaussian
priors with standard deviations 1 rad/s and 1 rad/s², independent of navigation.
These are broad study priors, not fitted driving statistics. In raw coordinates,

\[
\hat u_0=-\hat b_\omega,\qquad P_{xu}=-P_{xb_\omega},\qquad
P_{uu}=I+P_{b_\omega b_\omega}.
\]

Acceleration initially has covariance \(I\) and zero cross-covariance. Making
raw rate independent of uncertain bias would violate this physical prior.
Neither truth nor the first measurement initializes the motion means.

Persistent order is `[navigation21, raw endpoint rate3, alpha3]`. A temporary
33-coordinate aperture window adds a raw-rate integral and one accelerometer
aperture-error vector. The integral starts at zero; the accelerometer latent
is true force minus measured aperture force, with covariance \(Q_a/T\), shared
across every substep. Its prior is independent of navigation and future jerk.

Fixed mechanization subdivisions are split again at the nominal corrected
GNSS acquisition epoch. On a segment of length \(h\), production `Prediction`
uses mean raw rate \(u+h\alpha/2\). With predictor input Jacobians \(B_g,B_a\),
navigation sensitivity to initial segment rate, acceleration and common
accelerometer error is \(B_g\), \(hB_g/2\), and \(B_a\). The exact segment-mean
jerk factor enters navigation through \(B_g\), the integral through \(h\), and
endpoint rate/acceleration through their correlated factors. Disjoint segment
jerk increments are independent. Sensor noise is never redrawn at substeps.

Retain the receiver-time 27-coordinate clone, its covariance and its cross
with the moving 33-coordinate endpoint. Later segment transitions transport
that cross; their future jerk is independent of the retained clone. A receiver
at an aperture endpoint is an ordinary copy, not a singular bridge inversion.

At the aperture end, condition the integral divided by \(T\) on the gyro once.
Endpoint, clone and their cross update together. Correct the frozen receiver
residual by \(\nu_z\leftarrow\nu_z-H_z\delta x_{\mathrm{clone},g}\), then condition
on GNSS. One endpoint injection/reset applies the total correction. Discard
the transient integral, accelerometer error and clone after retaining the
persistent marginal and mean.

Both observations use one forecast tangent and linearization. Existing
considered coordinates retain zero gains, with the full arbitrary-gain Joseph
covariance and cross update:

\[
P^+=P-KC^T-CK^T+KSK^T.
\]

Both rotation reset blocks act on every navigation/rate/acceleration cross.
This model adds no calibration gain mask, covariance inflation or scoring
jitter. The 27-state NEES uses its complete joint covariance, not a sum of
navigation and motion marginal scores.

## Receiver timing and error coordinates

GNSS uses the instantaneous interior rate, rather than substituting endpoint
rate or aperture mean. Let \(C\) map sensor to ECEF axes, \(\Omega_e\) be Earth
rate, and \(\ell_e\) the antenna lever. The Earth-relative ECEF rate and its
derivative are

\[
\omega_e=C\omega-\Omega_e,\qquad
\dot\omega_e=C\alpha+\omega_e\times\Omega_e.
\]

Thus antenna acceleration contains

\[
a_A=a_I+(C\alpha+\omega_e\times\Omega_e)\times\ell_e
       +\omega_e\times(\omega_e\times\ell_e).
\]

With acquisition time equal to stamp minus estimated delay, clock columns
are \(-v_A\) and \(-a_A\). The implementation obtains the native instantaneous
measurement map and production continuous nominal derivative at the clone,
and uses

\[
H_{\mathrm{delay}}=-\left(H_{\mathrm{nav}}f_{\mathrm{nav}}
                  +D_{\mathrm{gyro}}\alpha\right).
\]

The acceleration term cannot be omitted or replaced by an Earth-relative
car-frame angular acceleration with a different definition. Bias and other
calibration states are constant in this first model.

A gyro observation can change the delay estimate through prior cross-covariance.
Injecting that change and reusing the old clone as though it belonged to the
new physical time would omit a time shift. The frozen-map residual correction
above includes this shift in the same linearization. If the gyro-only or final
receiver correction places acquisition outside the aperture, the receiver is
dropped and the complete gyro-conditioned forecast is retained. The rejection
is recorded. This is a local aperture-association check, not a validated
streaming arrival-time or startup algorithm.

Scoring uses true-minus-estimate errors. Navigation rotations use the existing
left SO(3) errors in ECEF for sensor attitude and car axes for mounting. Motion
errors are physical inertial sensor **endpoint** rate and component acceleration.
For raw covariance coordinates, rate error is transformed as
\(e_u=e_\omega-e_{b_\omega}\). `motion_joint_nees` applies this transform and a
diagonally scaled full27 Cholesky, with no jitter. The matched report exports
the exact f64 navigation, physical-motion and cross blocks so an independent
analysis can reconstruct the same quadratic form. The production snapshot's
f32 conversion is not used for that reconstruction.

## Independent matched truth and numerical limits

`rate_acceleration_truth.rs` does not call production prediction or candidate
process code. It samples true navigation around one fixed nominal reference,
using the declared local Gaussian prior and exact left rotation injection.
Initial physical rate and acceleration are independent N(0,I), independent
of navigation. A deterministic sensor-frame force command is selected once
from the fixed reference before any prior draws; it never tracks sampled truth
or the filter estimate.

The truth generator independently samples exact Gaussian rate, acceleration
and rate-integral functionals on a fine physical mesh. Macro-aperture gyro
truth is the sum of exact microcell integrals divided by aperture duration.
GNSS lever motion uses the instantaneous rate and acceleration at its physical
epoch. Receiver stamp is that epoch plus the sampled constant true delay;
the harness does not clamp it to the estimated clock association.

Navigation truth uses independent f64 RK4 for
\(\dot C=-[\Omega_e]_\times C+C[\omega]_\times\), with gravity and Coriolis
in the translation dynamics. Within each microcell it uses the conditional-mean
quartic rate bridge matching both endpoint rates/accelerations and the exact
integral. Residual Brownian bridge fluctuations within that microcell are
omitted. Paired coarse/fine integrations use the same underlying endpoint and
integral draws, and compare navigation and antenna kinematics at the same
epochs. This measures observed mesh sensitivity; it is not an analytic bound
on every omitted continuous stochastic bridge fluctuation. Changing the
configured truth mesh in a separate invocation draws a different path, so it
is not the paired refinement comparison.

The candidate's exact linear motion factors do not make its navigation
integration exact. Mapping each segment mean through native predictor
Jacobians is a held-subsegment approximation. Noncommuting rotations mean
that an integrated rate vector is not generally an exact rotation vector.
Rate/lever products, rotation curvature and uncertain acquisition time also
remain nonlinear. Mechanization refinement must therefore check covariance
as well as nominal pose; acceptable position error alone is insufficient.

The matched runner fixes physical and assumed IMU intensities at the previous
study's scale two: nominal accelerometer intensity 0.0004 m²/s³ and gyro
intensity 0.0000004 rad²/s. GNSS nominal standard deviations are
[0.8,0.8,1.2] m and [0.05,0.05,0.08] m/s in ECEF. Physical sensor draws use the
actual supplied f32 covariance values. Separate fixed seed streams generate
navigation prior, physical motion, IMU noise and GNSS noise. Estimator
subdivisions enter none of these streams. Initial, every-second and final
checkpoints retain all covariance blocks; short matched trials retain raw
gyro/GNSS innovations as well as per-seed moments and lag summaries.

## Frozen protocols and qualification sequence

The scalar reference protocol is `rate_acceleration_protocol.json`; the full
host protocol is `rate_acceleration_host_protocol.json`. Their fixed grid is
\(q_j=[10^{-4},0.0031622776601683794,10^{-1}]\) rad²/s⁵, spanning three decades.
Corresponding one-second acceleration-increment standard deviations are
[0.01,0.05623,0.31623] rad/s². Motion density is not sensor-noise tuning.

Before long campaigns, the host protocol requires paired 2/4/8-substep checks
at both extreme densities, eight fixed seeds and five seconds. A candidate
subdivision count must meet both the maximum state-change criterion of
0.02 reported standard deviations and the whitened covariance-change spectral
norm criterion of 0.01 against eight subdivisions. The smallest passing count
of two or four is selected; if neither passes, investigate before selection.
Paired truth refinement also has predefined position, velocity, rotation and
receiver-acceleration tolerances. Preserve all failures and numerical evidence.

### Numerical resolution finding and declared extension

The original six eight-seed populations all completed without timing rejection,
but neither two nor four substeps met the unchanged state-change gate against
eight. The largest component differences, in the reference standard deviation,
were:

| Jerk density, rad²/s⁵ | Two versus eight | Four versus eight |
| ---: | ---: | ---: |
| 0.0001 | 0.14614 | 0.03038 |
| 0.1 | 0.10927 | 0.02317 |

All four maxima occurred at seed 51006, five seconds, in the first ECEF sensor
attitude coordinate. The four-versus-eight differences were approximately
89 and 71 microradians. Covariance-change and truth-refinement gates passed;
the original nominal-resolution gate remains a recorded failure. The roughly
fivefold reduction between these two comparisons is consistent with a leading
second-order error, since
\((2^{-2}-8^{-2})/(4^{-2}-8^{-2})=5\). It does not alone prove convergence or
identify every contribution to the remaining error.

Before further trials, `rate_acceleration_refinement_extension.json` froze an
8/16/32 comparison on the same seeds, motion densities, physical truth and
sensor streams, with the original thresholds unchanged. This extension passed
for those eight seeds and provisionally selected eight substeps. Against 32,
the worst eight-substep component
change was 0.007655 standard deviations and the largest whitened covariance
change was 0.00015684. The receipt is
`target/rate-acceleration-study/numerical-extension-gate-v1.json`.

This changes numerical resolution only. It creates no additional physical
measurements, redraws no sensor noise, and changes neither jerk intensity,
initial priors nor confidence criteria. The small population's pass was not a
global numerical qualification; the subsequent population extension below
failed the same criterion. Existing eight-substep campaign results remain
evidence at that explicitly reported resolution.

### Broader population refinement failure

The 128-seed matched trials exercised a broader range of physical motion than
the initial eight-seed pilot. A further protocol, frozen before its new
32-substep trials, compared **every original seed** at both extreme jerk
densities, preserving the original truth, measurements and thresholds. Of
1,536 paired seed/checkpoint comparisons, 30 exceeded the 0.02-sigma state
criterion. The largest change was **0.058159 sigma**, at high density, seed
51023, five seconds. The largest component in each failed comparison was an
attitude coordinate; four comparisons also exceeded the criterion in clock
offset. The maximum whitened covariance change was 0.0018431, below its 0.01
limit. There were no missing populations or changed physical truth paths.
The complete receipt is
`target/rate-acceleration-study/numerical-population-extension-gate-v1.json`.

Consequently **eight substeps are not numerically qualified for the complete
matched population**. Thirty-two is the comparison reference, not an
automatically qualified alternative: this experiment does not establish its
convergence against a still finer solution. All 384 original matched trials
passed the independent physical-truth mesh checks, but that fact does not
remove the estimator-resolution failure. Physical-truth refinement, estimator
refinement and statistical calibration test different assumptions.

The paired reports also isolate one marginal statistical finding. At four
seconds and high jerk density, height coverage remained **110/128 (85.94%)**
with eight and 32 substeps; the pointwise Wilson interval was 78.86–90.92%.
No seed changed its covered/uncovered classification. The mean change in
truth-minus-estimate height error was -0.421 micrometres, and the largest
individual change was 0.00314 of its finer-resolution height sigma. The
height normalized second moment changed from 1.40936 to 1.40917. Thus this
particular flag was not removed by the observed refinement, despite the
separate attitude/clock resolution failures. It is a checkpoint finding with
multiple-comparison exposure, not proof of one universal height defect.
Neither resolution nor a favorable aggregate NEES substitutes for an
independent-seed replication. These comparisons are retained in
`target/rate-acceleration-study/matched-refinement-statistics-v1/summary.json`.

The separately frozen replication used 500 fresh seeds starting at 57001,
high jerk density and 32 substeps. At its prespecified four-second checkpoint,
height coverage was **472/500 (94.4%)**, with Wilson interval 92.03–96.10%,
and the normalized second moment was 1.00077. All 500 runs completed with no
timing rejection and passed their physical-truth refinement checks. Thus the
original four-second height-undercoverage flag was not reproduced on these
fresh seeds at the finer resolution. The earlier 110/128 result remains
recorded; this replication neither makes 32 substeps globally qualified nor
establishes simultaneous calibration at other coordinates or epochs. Every
checkpoint, including less favorable results, is preserved in
`target/rate-acceleration-study/matched-height-replication-analysis-v1/summary.json`.

The matched-law stage uses 128 independent seeds and five-second trials.
It matches the continuous linear motion law, sensor intensities and declared
initial priors, while leaving nonlinear EKF and truth approximations under
test. It is not an exact Gaussian nonlinear null. Fixed planar, 3D and
quiet/moving transition maneuvers form a separate 600-second motion-prior
stress population. Their coverage and innovation color can diagnose mismatch;
they are not draws from the stochastic prior merely because sensor Q matches.

Discovery uses 32 fixed independent seeds and the predefined failure guards
and rate-MSE ranking in the host protocol. Inconclusive intervals must remain
labeled inconclusive. If every candidate fails the guards, select none.
A provisional choice requires fresh held-out seeds without retuning. All
intervals are pointwise; axes, timestamps and paired methods are not additional
independent trials. Numerical failures, missing checkpoints, timing rejections
and invalid covariance are retained. Neither successful subsets nor a single
aggregate NEES establish unconditional, all-state calibration.

## Exact-likelihood control for a wrong motion prior

The separate `rate_height_likelihood_check.py` experiment asks whether a wrong
motion population can cause false height learning even when its likelihood is
integrated without an EKF. It draws one height from N(1.4,0.2²) per seed and
uses 1,200 independent scalar rates. Gyro variance is 4e-7/0.01 and receiver
velocity standard deviation is 0.08 m/s. Three assumed rate-to-gyro standard
deviation ratios, [0.25,0.5,1], and 500 seeds starting at 58001 were fixed
before the study draws. Matched physical rates, identically zero physical
rates with the same nonzero assumed prior, and a correct zero-rate-prior
control share paired height and sensor-noise draws.

For assumed rate variance S, define
\(K=S/(S+R_g)\) and \(P_r=SR_g/(S+R_g)\). Analytic rate marginalization gives

\[
v\mid g,h\sim N(hKg,\ R_v+h^2P_r).
\]

Scalar quadrature integrates the remaining height posterior, using the full
likelihood through \(\sum v^2,\sum gv,\sum g^2\). When physical rate is exactly
zero, the expected conditional log-likelihood derivative is

\[
E\!\left[\frac{\partial\log L(h)}{\partial h}\right]
=-\frac{Nh(K^2R_gR_v+h^2P_r^2)}{(R_v+h^2P_r)^2}.
\]

For positive h and positive assumed S this is negative: the wrong nonzero
motion prior can favor smaller height under the **exact conditional
likelihood**. The numerical populations showed the corresponding effect:

| Assumed rate/gyro sigma ratio | Zero-motion mean induced error, mm (95% interval) | Matched-motion coverage | Zero-motion coverage |
| ---: | ---: | ---: | ---: |
| 0.25 | 1.520 [0.964,2.076] | 479/500 | 479/500 |
| 0.5 | 16.906 [15.042,18.769] | 476/500 | 475/500 |
| 1 | 98.137 [93.770,102.504] | 477/500 | 440/500 |

Induced error is final truth-minus-estimate error minus its initial value,
so a positive value means a decreasing posterior height estimate. At ratio
one, zero-motion actual RMS error was 0.23240 m while posterior RMS sigma was
0.19287 m. The correct zero-rate prior retained the height prior exactly and
covered 477/500 truths. All seven populations passed the frozen coarse/fine
grid and wider-range checks, with no coverage classification flips. The
protocol, frozen source, per-seed sufficient statistics, summaries and hashes
are retained in `target/rate-acceleration-study/rate-height-likelihood-v1`.

This is evidence for a motion-prior mismatch mechanism, not a quantitative
explanation of the navigation candidate. Independent rates are different from
a persistent white-jerk process, and this control has no mounting, attitude,
bias, clock or propagated navigation uncertainty. Its correct-zero control
assumes known physical zero motion; it does not validate a raw-rate threshold
or a zero-motion prior during arbitrary driving. A temporal model must still
represent the relevant motion population and pass its own navigation tests.

## Scope, storage and reproduction

The host reference currently requires constant uncertain sensor biases and
clock, independent accelerometer/gyro white noise blocks, and no vehicle
pseudo observations. Unsupported diffusion, cross-noise and pseudo modes fail
explicitly. A bias-diffusion extension needs its own endpoint/aperture factors;
it cannot reuse the constant-bias transformation without additional terms.
The existing production filter remains the default and supplies a baseline.

Relative to packed21 covariance, a packed27 covariance adds 126 navigation/
motion cross entries and 21 motion entries. Six means give **153 additional
f32 scalars, or 612 bytes**, as an algebraic persistent-storage count. This is
not a measured embedded implementation: the host stores dense f64 covariance,
temporary33 windows, clones, transition maps and update scratch. Neither its
stack/storage peak nor embedded runtime has been qualified.

The symbolic factors and independent two-state checks can be reproduced with:

```bash
python3 tools/navigation_validation/rate_acceleration_aperture.py \
  --output target/rate-acceleration-study/aperture-check.json
python3 tools/navigation_validation/rate_acceleration_reference.py --self-test
python3 tools/navigation_validation/rate_height_likelihood_check.py --self-test
cargo test -p fusion_tools --release --lib rate_acceleration --locked --offline
cargo test -p fusion_tools --release --lib motion_innovations --locked --offline
cargo build -p fusion_tools --release --bin rate_acceleration_validation --locked --offline
```

For the predefined numerical subdivision population:

```bash
python3 tools/navigation_validation/run_rate_acceleration.py \
  --binary target/release/rate_acceleration_validation \
  --protocol tools/navigation_validation/rate_acceleration_host_protocol.json \
  --mode matched --densities 0.0001 0.1 --substeps 2 4 8 \
  --runs 8 --seed 51001 --duration 5 --imu-hz 100 --truth-hz 4000 \
  --phase 0.0025 --output target/rate-acceleration-study/numerical-example
```

Use a fresh output directory. The wrapper records exact commands and binary/
protocol hashes; each run writes `report.json` without overwriting earlier
evidence. Statistical run failures and process exit status are separate
records. The scalar script also accepts `--protocol` and a fresh `--output`.
Frozen source, protocol and executable hashes should accompany published
results, including any later reporting-only amendments.

Figures use saved analysis summaries without rerunning an estimator or treating
time samples as independent trials. For example, the original matched
population and independent height replication can be rendered together with
their numerical limitation attached:

```bash
python3 tools/navigation_validation/plot_rate_acceleration.py \
  --summary target/rate-acceleration-study/matched-analysis-v3/summary.json \
  --summary target/rate-acceleration-study/matched-height-replication-analysis-v3/summary.json \
  --numerical-gate target/rate-acceleration-study/numerical-population-extension-gate-v1.json \
  --whitening-epoch 4 \
  --output target/rate-acceleration-study/figures-final/matched
```

The outputs include PNG, SVG and `figure_sources.json` containing input and
plot-source hashes. Numerical scope is printed on each figure. Discovery and
held-out stress populations should be rendered into separate directories, with
their seed counts visible. The height checkpoint figure retains intermediate
undercoverage flags that a final-only summary could conceal.

The independent exact-likelihood controls have their own figure, preserving
the distinction from the navigation experiment:

```bash
python3 tools/navigation_validation/plot_rate_height_likelihood.py \
  --summary target/rate-acceleration-study/rate-height-likelihood-v1/summary.json \
  --output target/rate-acceleration-study/figures-final/rate-height-likelihood
```
