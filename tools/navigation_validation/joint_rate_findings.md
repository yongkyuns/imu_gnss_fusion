# Joint angular-rate covariance study

**15 December 2026 — completed model investigation; host candidate not qualified for deployment.**

Frozen navigation baseline: `ca69e9a6aad56aa64f11b4b2eb384d260e49882d`.

## Finding

Representing uncertain angular rate as a joint latent state substantially reduces the antenna-height false learning in the existing filter. It does not make the complete covariance statistically consistent. The added rate state's remaining systematic error is explained almost exactly by the tracking lag of its first-order random-walk motion model.

These are two related modeling issues. The original receiver geometry uses a noisy angular-rate regressor in a nonlinear rate/lever product. Its existing first-order common-noise treatment does not remove the resulting gain/residual dependence. The joint candidate gives that uncertain regressor a finite, persistent prior. However, its conditional mean assumes zero rate change between gyro observations. That assumption produces coherent lag during smooth angular acceleration. Increasing its process intensity trades this lag against the original geometry problem.

The evidence supports rate-plus-angular-acceleration dynamics as the next bounded host experiment, with a single latent trajectory shared by gyro averaging, navigation propagation and receiver geometry. It does not establish that this next model will remove all height or mounting bias.

**Height means installed GNSS antenna height above the IMU in car coordinates**, the `height_m` calibration state. It is distinct from navigation altitude. Signed errors are truth minus estimate.

### How a noisy regressor produces false learning

A scalar illustration is `z = omega*h + v`. Let true rate be zero, measured gyro be `g=n`, height prior mean/variance be `m,p`, gyro variance be `q`, and receiver variance be `R`. A first-order uncertain-input update can use `S=p*g^2+m^2*q+R` and `K=p*g/S`. Its residual is `v-m*g`. Even with the gyro contribution in `S`,

$$E[\Delta h\mid g]=-\frac{p m g^2}{S},\qquad P_h^+=p-\frac{p^2g^2}{S}.$$

For positive `m`, the mean is pulled downward while covariance shrinks, although true zero rate supplies no height sensitivity in this observation. The random regressor appears in both gain and residual. This illustrates the mechanism; it is not an exact reduction of the entire navigation filter. Earlier receiver-only truth-rate controls and the new joint-rate intervention supply the full-filter evidence. Multiplying the final covariance cannot remove this mean-update defect.

## Implemented candidate

The existing 21 navigation errors are augmented with three noiseless raw angular rates, giving a 24-dimensional joint covariance. With noiseless raw rate `u` and the existing additive gyro correction `b`, corrected physical inertial rate is `u + b`.

$$
u_k=u_{k-1}+w_k,\quad \operatorname{Cov}(w_k)=q_rTI,\qquad
g_k=u_k+n_k,\quad \operatorname{Cov}(n_k)=Q_g/T.
$$

The initial physical rate is independent of navigation, with zero mean and unit covariance in `(rad/s)^2`. In raw coordinates, `u_mean=-b_mean`, `P_xu=-P_xb`, and `P_uu=I+P_bb`. These cross terms are required by that prior.

Each gyro likelihood conditions the full joint state once. The conditional rate drives the existing mechanization and receiver equations. Gyro white noise is not added again as an independent propagation source. GNSS updates change navigation, rate and their cross covariance. Rotation reset acts on every joint cross block. One accelerometer aperture-noise source is shared between endpoint propagation and an interior receiver fix.

The dense `f64` reference in `tools/src/eval/joint_rate.rs` is selected only with `--consistency-joint-rate-density`. The embedded `sensor_fusion` source and defaults have no changes. Unsupported bias/clock diffusion, accelerometer/gyro white-noise correlation, vehicle pseudo observations and startup through the augmented path are rejected.

This is a first-order Gaussian model with rate held within an aperture. It is not an exact nonlinear posterior or a continuous-time aperture bridge. Correct algebra does not remove these model approximations.

## Experimental design

All long runs last 600 s. Main comparisons use 100 Hz IMU, 2 Hz GNSS and a fixed physical GNSS phase of 2.5 ms. Physical and assumed IMU noise agree: gyro intensity is `4e-7 rad^2/s` and accelerometer intensity is `4e-4 m^2/s^3` per axis. Biases are constant; pseudo observations are absent. Known navigation-prior errors are drawn by independent seed. Strong 3D motion has roll/pitch amplitudes 0.30/0.45 rad. Analytic rigid-body truth is independent of the filter's propagation equations.

| Campaign | Seeds | Methods and cases | Long runs |
| --- | --- | --- | ---: |
| Discovery | 46001–46032 | Existing filter and three densities; planar and 3D | 256 |
| Held-out validation | 47001–47500 | Existing filter and fixed candidate; planar and 3D | 2,000 |
| Transitions | 48001–48100 | Both methods; quiet/move/quiet | 200 |
| Cadence controls | 49001–49064 | Candidate at 50 and 200 Hz; planar and 3D | 256 |

The 2,712 runs are paired within comparisons, not 2,712 independent experiments. Reusing seeds across methods/cases/rates does not increase the independent seed count. Different sample rates do not share an exactly coupled continuous white-noise path.

Discovery used `q_r=1e-6,1e-4,1e-2 rad^2/s^3`. The middle value was selected before validation and retained throughout subsequent campaigns. This is angular-motion intensity, distinct from gyro sensor-noise intensity. No tuning used held-out outcomes.

The physical-rate initialization amendment predates all candidate runs. Later changes add diagnostics, equivalent sparse reset arithmetic, tests and explicit scope checks. Exact executed source and binaries remain separately frozen. Commands preserve executable/protocol hashes. The default route reproduced an archived two-case control report exactly. One early discovery process completed its reports before a headless GUI-launch error; its receipt records that distinction. Subsequent campaigns use `--profile-only`.

All long populations completed with zero numerical failures or timing rejections. Missing/failed populations would suppress inferential intervals. From held-out validation onward, full joint NEES uses a scaled Cholesky solve without jitter at every scored checkpoint. The original discovery reports predate these augmented-state diagnostics.

## Held-out antenna-height results

Each row uses 500 independent seeds at 600 s. Reported RMS sigma is `sqrt(mean(P_height,height))`.

| Motion and method | Signed mean, m | RMS error, m | RMS sigma, m | 95% coverage |
| --- | ---: | ---: | ---: | ---: |
| Planar, existing filter | +0.68236 | 0.69741 | 0.13576 | 0.2% |
| Planar, joint rate | +0.00689 | 0.20272 | 0.18653 | 93.6% |
| Strong 3D, existing filter | +0.02153 | 0.03277 | 0.02429 | 85.6% |
| Strong 3D, joint rate | +0.00876 | 0.02629 | 0.02429 | 94.6% |

Paired candidate/baseline MSE ratios are **0.08449 [0.07441,0.09518]** planar and **0.64358 [0.61157,0.67702]** in 3D (bootstrap 95% intervals). This is approximately 91.6% and 35.6% lower MSE.

The planar final/prior MSE ratio is **0.94238 [0.88588,1.00191]**: the candidate largely retains weakly excited height uncertainty. However, the initial cohort mean is −13.579 mm, so its final mean is different from induced error. Final-minus-initial mean error is **+20.469 mm [14.074,26.864]**. The frozen ±20 mm equivalence criterion is **inconclusive**, not passed. Its positive mean change is resolved. Final signed mean is +6.890 mm, interval [−10.929,24.710].

Planar coverage **93.6% [91.10%,95.43%]** is inconclusive against the declared 92–98% engineering range. Strong-3D coverage **94.6% [92.26%,96.26%]** passes that marginal criterion. Coverage intervals are Wilson intervals.

Strong 3D retains useful learning: final/prior height MSE is **0.01585 [0.01332,0.01894]**. Yet final height mean is **+8.762 mm [6.582,10.942]**, a resolved residual bias. Passing marginal coverage does not establish zero bias or complete consistency.

## State-wise and joint consistency

For a `d`-dimensional block, NEES is `e^T P^-1 e`. Its normalized ensemble mean divides by `d` and has a calibrated-Gaussian reference `chi_square(N*d)/(N*d)` for `N` independent trials at one epoch. Checkpoints within a run are correlated. References are pointwise, not simultaneous across all states and times.

| Final candidate statistic | Planar | Strong 3D | 500-run 95% reference |
| --- | ---: | ---: | --- |
| Height NEES | 1.18493 | 1.16882 | [0.87987,1.12770] |
| Velocity NEES / 3 | 0.89503 | 0.88223 | [0.92970,1.07282] |
| Navigation NEES / 21 | 0.99286 | 0.99071 | [0.97313,1.02723] |
| Corrected-rate NEES / 3 | 0.71286 | 0.85095 | [0.92970,1.07282] |
| Full joint NEES / 24 | 0.95611 | 0.97166 | [0.97486,1.02546] |

Near-unit navigation NEES hides height overconfidence and conservative velocity uncertainty. Final navigation/car marginal coverage assessments avoid a failure classification, but several remain inconclusive. Separate bias and NEES tests expose residual defects. The unexcited rear-distance prior remains unchanged; learning is not claimed.

At the fixed **20 s strong-3D checkpoint**, sensor-z physical-rate mean error is **+0.005833 rad/s [0.005680,0.005986]** and nominal 95% coverage is only **26.8% [23.1%,30.8%]**. Over the fixed checkpoint sequence, strong-3D rate NEES/3 reaches **2.71860** and full joint NEES/24 **1.21609**, both at 140 s. Planar maxima are **2.38584** and **1.18738** at 570 s. Maxima describe correlated checkpoints and are not independent post-selection tests. The full covariance remains unqualified.

## Transitions and cadence

The transition is quiet until 120 s, ramps into 3D motion over 30 s, moves until 450 s, stops over 30 s and remains quiet to 600 s. One smooth time warp consistently transforms translation, rotation and their first two derivatives.

| Transition, 100 seeds | Existing filter | Joint rate |
| --- | ---: | ---: |
| Final height RMS error | 52.049 mm | 33.448 mm |
| Final RMS sigma | 32.533 mm | 32.688 mm |
| Height 95% coverage | 74% | 93% |
| Mean height-error change during final quiet 480–600 s | +6.752 mm | +0.178 mm |

Quiet-period mean-change intervals are **[6.228,7.276] mm** and **[−0.206,0.562] mm**, respectively. The candidate prevents the resolved late quiet drift. Its final mean is still **+11.735 mm [5.488,17.981]**.

During motion, sensor-z rate coverage falls to **35% at 170 s** and **49% at 350 s**. At 350 s, rate NEES/3 is **2.68719**, joint NEES/24 **1.20161**. Final quiet rate NEES/3 is **0.53842**: maneuver overconfidence is followed by conservative quiet uncertainty.

At 50/200 Hz, all four candidate-only 64-seed populations complete without retuning. Strong-3D final height RMS/sigma is **25.555/24.294 mm** and **24.453/24.296 mm**. Rate NEES/3 still reaches **2.53469** and **2.93814**. Neither cadence establishes planar ±20 mm induced-error equivalence. These sensitivity controls have no production counterpart at their respective rates.

## Independent explanation of rate error

A separate Python calculation reconstructs analytic motion, Earth rotation, mounting and Simpson aperture means. It runs only a scalar gyro random-walk filter with the already fixed `q_r=1e-4`, `Q_g=4e-7`. It calls no navigation code and omits GNSS feedback. No amplitude, time shift or covariance parameter is fitted.

$$
P_k^-=P_{k-1}+q_rT,\quad R=Q_g/T,\quad
K_k=\frac{P_k^-}{P_k^-+R},\quad
\bar u_k=\bar u_{k-1}+K_k(u_{k,\mathrm{true}}-\bar u_{k-1}).
$$

The predicted mean error is `u_true-mean_u`. Its exact counterpart in the full candidate is corrected-rate mean error minus gyro-correction mean error.

| 500-run population | Raw-rate ensemble-mean RMS | Residual after fixed prediction | Squared mean-error energy explained |
| --- | ---: | ---: | ---: |
| Planar | 0.00190408 rad/s | 0.000080571 rad/s | 99.821% |
| Strong 3D | 0.00213611 rad/s | 0.000080637 rad/s | 99.857% |

Fixed-template amplitude projections are **0.99936 [0.99024,1.00847]** and **0.99720 [0.98835,1.00604]**. They are diagnostics and never rescale the prediction. Residual mean RMS is about 1.015 times the independent gyro-only Monte Carlo sampling scale. Cadence and transition populations agree within their larger sampling uncertainty.

These percentages concern **ensemble-mean rate-error energy**, not individual-trial MSE, covariance error or height error. Similarity between observed physical-rate NEES and reduced raw-rate predictions is corroboration, not an identity between covariance blocks.

At 100 Hz the steady scalar gain is **0.146107**. A sustained linear angular-rate ramp produces mean error

$$e_u=\frac{T(1-K)}K\,\dot u.$$

The effective ramp delay is **58.44 ms**, and remains about 54–61 ms across 50–200 Hz at fixed continuous intensities. The audit uses the exact recurrence, not this explanatory ramp approximation. The missing conditional rate derivative explains the coherent maneuver lag.

For truly constant rate, actual filtered-noise variance satisfies `V_next=(1-K)^2*V+K^2*R`, so

$$V=\frac{KR}{2-K},\qquad P=KR,\qquad V/P=0.539406.$$

The transition's quiet rate NEES/3 averages are **0.5762 before motion** and **0.5199 after stopping**. The random-walk prior allows motion absent from constant truth. A missing or duplicated sensor-noise factor is unnecessary to explain this conservatism.

Per-trial bias histories were unavailable. The audit therefore uses conservative approximate Bonferroni/Student-t intervals for rate-minus-bias means. Projection intervals retain whole rate histories by seed and use a Minkowski bound for unavailable bias-history covariance. Neither rate/bias nor checkpoint independence is assumed. Source/input hashes and 1,260 checkpoint/axis rows are retained.

## Proper next model

The next candidate should carry a local angular-acceleration estimate. An explicit law per sensor axis, under constant bias, is

$$du=\alpha\,dt,\qquad d\alpha=\sqrt{q_j}\,dW.$$

Its endpoint transition/covariance are

$$
F(T)=\begin{bmatrix}1&T\\0&1\end{bmatrix},\qquad
Q(T)=q_j\begin{bmatrix}T^3/3&T^2/2\\T^2/2&T\end{bmatrix}.
$$

Here `q_j` has units `rad^2/s^5`: locally constant angular acceleration driven by white angular jerk. A finite-correlation acceleration model is an alternative if supported by motion data. Neither is implemented or qualified in the full filter, and no `q_j` has been selected.

The standard linear-SDE covariance integral gives endpoint and integrated-observation moments jointly; see Särkkä and Solin, *Applied Stochastic Differential Equations* (2019), §6.1, equations 6.8–6.11: <https://users.aalto.fi/~ssarkka/pub/sde_book.pdf>.

The gyro measures an aperture average. Over `[0,T]`, mean raw rate has conditional mean `u0+alpha0*T/2`. The shared angular-jerk covariance of `[u(T),alpha(T),mean_u]` is

$$
q_j\begin{bmatrix}T^3/3&T^2/2&T^3/8\\T^2/2&T&T^2/6\\T^3/8&T^2/6&T^3/20\end{bmatrix}.
$$

Sensor variance `Q_g/T` is added to the average measurement only. Endpoint, interval-average and interior-GNSS rates cannot be interchanged or assigned independent copies of shared process noise. Exact linear moments do not make nonlinear rotation integration exact. The archived proposed-model derivation independently checks these kernel integrals.

The receiver timing derivative must change with the motion model as well. With corrected inertial sensor rate `omega`, its sensor-component derivative `alpha`, sensor-to-ECEF rotation `C`, Earth rate `Omega_e`, and `omega_e=C*omega-Omega_e`, the ECEF derivative is `C*alpha + omega_e cross Omega_e`. Receiver acceleration and the clock-offset Jacobian therefore need the corresponding angular-acceleration lever term. Retaining the held-input timing derivative would omit part of the proposed model.

Three axes would add six motion errors to navigation, giving 27 joint dimensions. This carries a learned derivative without requiring a large rate random walk. Sensor `Q_g` stays tied to sensor characterization. Motion `q_j` and any acceleration correlation time should be selected from discovery motion information, frozen and tested on fresh populations.

Before deployment the next model needs:

1. Independent matched stochastic truth from its declared motion law and priors. Current deterministic maneuvers are conditional stress tests, not that matched population.
2. Fresh quiet, constant-turn, rate-ramp, reversal and stop/start tests, plus cadence and interior GNSS-phase controls.
3. Time-resolved bias, marginal/block/full-joint NEES, coverage, innovation NIS and whiteness. Final height coverage alone is insufficient.
4. Separate evaluation of nonlinear rate/lever moments, mounting curvature, bias drift and pseudo-observation correlation. The residual 8.8 mm 3D height bias is not attributed wholly to rate lag.
5. Embedded RAM, stack and runtime measurements after model qualification.

Discovery illustrates why increasing `q_r` alone is not the remedy: at `1e-6`, 3D height mean error was 0.810 m; at `1e-2`, planar mean error was 0.446 m. The middle setting improved both but failed rate consistency. These are exploratory 32-run comparisons.

## Verification, cost and evidence

Focused Rust checks cover initialization, gyro conditioning, sequential/batch conditioning, arbitrary-gain Joseph covariance, joint rotation reset, shared accelerometer noise, rate/bias derivative cancellation, once-only gyro noise and unsupported inputs. From held-out validation onward, full joint solves verify positive definiteness at scored checkpoints. A per-step finite/diagonal check alone is not presented as a full definiteness proof.

Independent checks cover linear joint conditioning, Gaussian rate/lever moments, analytic motion derivatives and the scalar lag law. Product-moment corrections are verified mathematically but not added to this candidate. Final test/build logs and verification metadata are in the archive.

Final verification: **162 tools-library tests passed, four ignored**, including the ten focused joint-rate tests. The explicit startup-rejection regression passed after the final test-style cleanup. Clippy passed with warnings denied; formatting and whitespace checks passed. The ignored tests are not counted as passed.

The dense host covariance alone is **4,608 bytes** (24×24×8). A packed `f32` rate augmentation would add 63 navigation/rate covariance entries, six rate-covariance entries and three means: **288 bytes**, or 300 bytes with a dense rate block. The proposed six-motion-state version would add 153 packed scalars including means, or 612 bytes. These are algebraic counts excluding scratch/configuration/alignment, not measured embedded costs.

`imu_gnss_joint_rate_covariance_study.zip` contains buildable source, the change patch, frozen protocols/commands/source/binaries, raw reports, statistical summaries, PNG/SVG figures, independent checks, proposed acceleration/aperture derivation, verification logs and a SHA-256 manifest. Reproduction instructions are in its README.

Earlier causal controls remain in `imu_gnss_angular_rate_covariance_study.zip`, SHA-256 `1a4051c67c7be7d01edf01a5ece0c21921935a5dd145b0a0e18a7c1de8cd7e46`. Those trials are not counted again here.

This study supplies a reproducible explanation and a substantially improved host candidate with a demonstrated remaining model defect. Production qualification requires the additional model and population checks above.
