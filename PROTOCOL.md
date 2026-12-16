# Experimental protocol and validation

The archived run is in `results/`. Use `--results-only` to check numbers quoted
in the paper. Compare the underlying CSV values before rounding. PDF metadata,
fonts, solver termination and wall times can vary across systems.

## Adaptive recentering

The 45 random Garnet cases cross three branching factors (3, 6, 15), three
discounts and five evaluation seeds (7210–7214). Calibration uses seeds
7110–7111. Machine replacement, portfolio and Frozen Lake contribute six cases
each. Their fixed models are also used for tuning. Each case has two methods
and three initializations, giving 378 trajectories. The levels `original`,
`early` and `target_seeking` correspond to no warm start and center targets
of α and 0.1α.

The 52,000-evaluation allowance includes warm preparation and restarts.
At each budget the plot uses the latest available full average in transformed
coordinates. A trajectory without an estimate yet counts as unsuccessful.
Average the success fractions of the four families with equal weights. For
Q-error at most 0.001 the tight target gives 95.3% for both methods. The raw
count is 61 of 63 for both. The original center gives 9.2% for OE and 9.7% for MP.

## Value spread

For seeds 7310–7339, each base model has 50 states and four actions. The six
ratios d/α are 0, 4, 8, 16, 24 and 32. The reward shift preserves transition
probabilities and optimal policies. The driver checks these properties against
an independent RVI solution. Each oracle evaluation covers 200 state-action pairs.

- OE starts at the reward midpoint. Each Phase I attempt targets a center
  certificate of 0.1α, with at most 4,200 evaluations and 120 seconds. If the
  best bound exceeds 0.125α, the algorithm may retry with a larger log-step cap.
  The two attempts share 5,200 evaluations. The retry rule and acceptance threshold
  were chosen empirically using the largest spreads. The optional calibration
  reruns the scalar and diagonal Phase I searches on separate models while
  retaining these choices and the fixed Phase II steps.
- OE and MP receive the same lifted point, and RVI receives its recovered action
  values. Average the last quarter of OE updates or the last half of MP predictors
  in lifted coordinates before taking the logarithm. Charge the setup and explicit
  residual checks, one evaluation per OE or RVI update and two per MP update.
  The adaptive run is capped at 8,000 evaluations and 180 seconds including Phase I.
- Clarabel uses a 45-second limit and internal feasibility and gap tolerances of
  1e-8. The common external certificate is the sup norm of the Q-Bellman residual
  divided by 1 − γ. It must be at most 0.001. The `*_e_Q` fields measure error
  against the reference solution. Use `*_q_bound` for certification. Missing
  solutions count as failures. Median errors use finite, in-budget estimates.
  The field prefix `row_local` denotes the local offset.

The archived pooled medians from the shared OE starting point are 33 RVI,
241 OE and 396 MP evaluations. The fixed midpoint yielded 28 finite solutions
at spread 16 and zero at spread 32. At spread 32, the global and local offsets
gave median reference errors of 0.868 and 4.4e-7.

### Why there are two ways to rerun this experiment

| Check across 180 cases | Archived run | Replay of archived Phase I points | Fresh run from seeds |
| --- | ---: | ---: | ---: |
| Phase I bound at most 0.1α | 179 | 179 supplied | 180 |
| Certified local-offset Clarabel | 180 | 180 | 179 |
| Certified OE / MP | 180 / 180 | 180 / 180 | 180 / 180 |
| Median RVI / OE / MP counts | 33 / 241 / 396 | 33 / 241 / 396 | 33 / 241 / 396 |

In the reported run, seed 7320 at spread 32 used a retained center with relative
bound 0.119905. The saved-point replay reproduced all three Clarabel error columns
and the three refinement counts case by case. It uses the original Phase I work
and time when computing the remaining budget.

In an independent fresh run, seed 7320 met the strict Phase I target. At seed
7322 and spread 32, local-offset Clarabel returned `InsufficientProgress` with
Q-error 0.04033 and bound 0.07394. The cause of the different Phase I trajectories
has not been isolated. Inspect `validation/fresh_spread_cases.csv` and
`validation/fresh_spread_summary.csv` for this second run. Neither file is read by
the experiment or used to draw the reported figures.

## Random Garnet timing

The three panels share a central setting, giving 17 distinct settings, 30 seeds
(12601–12630) and three methods. Development seeds are 12501–12506. RVI produces
a common center. Budget search tests the recovered action values after every
OE or MP update and at successive Clarabel iteration limits. A fresh timed
solve uses the first qualifying budget. Timings include the starting test,
setup, updates, recovery and final check. They exclude center construction,
budget discovery, calibration and subsequent independent audits.

Archived measurements used an Apple M2 Pro, six synchronized single-threaded
workers, C++17 with `-O3` and Clarabel 0.11.1 with automatic solver selection.
The primal-dual and conic measurements are collected in separate sessions.
Fresh runs record system and compiler information in `timing/environment.json`
and the actual linear solver in the case records. The time unit in CSV is ms.
Of 510 cases per method, 506 OE, 508 MP and 510 Clarabel results passed.
Medians use successful runs. At 6,400 state-action pairs, center tolerance
0.1α and target 0.001, archived medians in seconds were 1.660, 1.615 and 5.753,
respectively. Check certificates, coverage and backend before comparing times.

## Sampled refinement

Both experiments use five budgets per state-action pair, from 2^12 to 2^20
in factors of four. Paired methods consume the same sample prefixes. The
budget charges both MP batches and the VR-DR-Q reference batches. Sampled MP
uses the full predictor average. The following Q-errors are endpoint medians.

| Population | Sampled MP | DR-Q | VR-DR-Q |
| --- | ---: | ---: | ---: |
| Six-successor Garnet | 0.0010581 | 0.0011827 | 0.0010418 |
| Crew-constrained maintenance | 0.0003458 | 0.0004771 | 0.0002711 |

For each Garnet branching factor (3, 6, 15), the three development models
1310–1312 use streams 19200–19201 for screening and 19210–19211 for confirmation.
The evaluation crosses five models (1410–1414) with five streams (19300–19304).
These are 25 paired observations per method and branching factor with five
independent models. The common initialization uses population information.
A verification run reproduced the paired prefixes at all 1,125 recorded
checkpoints. Maximum absolute differences in Q-error and policy loss were
below 7e-15 on that run.

The maintenance model has 32 states and four actions. The crew cap of four binds
in 17 states of the reference policy. Pilot seed 190011 supplies 256 transitions
per pair, excluded from the refinement budgets. Fresh runs regenerate the pilot.
The archived start and its audit are supplied for comparison. Three development
stages use six streams each beginning at 211010, 212010 and 213010. Evaluation
uses 12 new streams (214010–214021). The 216 records include initialization and
five subsequent checkpoints for each method and stream. A verification run
reproduced all 216 Q-errors exactly.
