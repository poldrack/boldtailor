# RT models and CV HRF selection: revised simulation plan

Status: approved direction, 2026-11-28. Supersedes the estimator comparison in
[plan.md](plan.md); signal generation, noise calibration and the expanded case
grid are unchanged unless stated below. Earlier results (CV + three REML
variants, lateral occipital) are archived in
`archive/2026-11-reml-cv-lateraloccipital/` and are not mixed with new outputs.

## Question

How does the RT model used during cross-validated HRF selection, together with
the mechanism by which RT actually shapes neural activity, change **which HRF
is selected**? REML is out of scope: in the archived run, CV recovered HRFs
better than every REML variant (core mean curve RMSE .150 vs .216–.228).

User decisions (2026-11-28): drop iid, AR(1) and known-rho REML; fix the
package's event scaling (below) and use the package CV selector only; cover
all three ROIs; archive the old results.

## Package prerequisite: time-on-task event scaling

Until now the package rescaled every event so its predicted response peaked at
one. With variable durations (RTDur) that silently assumed equal peak BOLD per
event, so the package's RTDur did not match the simulated RT-duration
mechanism (archived matched-model peak bias 1.28 s vs 0.01–0.13 s for the other
mechanisms). Package changes, implemented test-first on branch
`time-on-task-scaling`:

- **Default `event_scaling="time_on_task"`** for condition-level task columns:
  one scale per candidate HRF, chosen so an event of the reference duration
  peaks at one. Longer events give proportionally larger responses. Betas are
  the peak response to a reference-duration event, so percent signal change is
  `100 × beta / baseline` for that event length.
- **Reference duration**: explicit `reference_duration` when durations vary
  (error otherwise); designs whose events share one duration use it
  automatically, so fixed-duration betas match the old ones up to Nilearn's
  oversampled-grid discretization. Resolved once across all runs of a call
  and recorded in provenance.
- **`event_scaling="peak"`** keeps the old per-event behaviour.
- **Single-trial (beta-series) columns keep per-trial peak scaling.** Each
  trial has its own column, so OLS fits are unaffected and each trial beta
  stays that trial's peak response; ridge/REML shrinkage is unchanged.
- **Duration modulators**: `Modulator(column, kind="duration")` adds a column
  of unit-height events whose duration is the column's value (e.g. RT). This
  expresses ConsDurRTDur, so all four Mumford models are package selection
  models.

## Selection models

All four, via `select_hrfs(method="cv")`:

| Model | Package TaskModel | Matched mechanism |
| --- | --- | --- |
| ConsDurNoRT | task + trial type, fixed duration | none |
| RTDur | task + trial type, duration = RT, reference = stimulus duration | duration |
| ConsDurRTMod | + numeric RT modulator | amplitude |
| ConsDurRTDur | + RT duration modulator | additive_duration |

RTDur and ConsDurRTDur use the stimulus duration (3 s in NSD) or 0.1 s, matching
the case's convention, as reference duration, so betas stay on one scale
across models. With time-on-task scaling, each mechanism now has an exactly
matched selection model. A noiseless matched-model test enforces this.

## Grid and data

- Keep the `expanded` stage (12,020 datasets, 20 paired replicates, same case
  IDs and seeds) for each ROI: fusiform, lateraloccipital, inferiortemporal.
- Keep white, AR(1) and spectral noise generators (they describe the data).
- Keep the run-variation block; it tests CV's pooled fixed-amplitude
  assumption.
- New tags `h5-<roi>-cv-v1`, with fresh calibrations (~3 min each).
- ROIs share truths and timing and differ only in calibrated noise/SNR, so they
  are noise replications, not anatomical claims about HRFs.

## Fitted quantities per case

For each selection model × duration convention × split (full, half1, half2):
selected candidate and library parameters; curve RMSE, correlation,
signed/absolute peak-time error, excess over library floor; **new** FWHM,
onset (10% of peak) and undershoot-depth biases; best and canonical held-out
CV R²; crossed contrast evaluation (selection × four evaluation models).

## Analyses (report tables and notebook)

1. **Selection bias matrix**: mechanism × selection model per convention;
   RMSE, signed peak/FWHM/onset bias, failure rate, MCSE; stratify by truth
   and noise, never pool blocks.
2. **Cost of misspecification**: paired within-case differences from the
   matched model, especially ignoring RT (ConsDurNoRT) minus matched.
3. **Selection agreement**: how often two RT models pick the same candidate,
   and the shape distance between their picks.
4. **Can CV identify the RT model?** Confusion matrix of generating mechanism
   × model with the highest held-out R². Amplitude and duration may be nearly
   indistinguishable; report that as a result.
5. **Dose response**: RT-strength (γ .25/.5/1) and matched-RT-RMS blocks.
6. **Downstream contrasts**: does selecting under the wrong RT model bias the
   condition contrast beyond the known-HRF benchmark?
7. Moderators: convention, truth, SNR quantile, noise family, ROI.

## Implementation steps (failing tests committed first)

1. **Package change** (above), with docs and provenance updates; full test
   suite plus experiment checks.
2. **Remove REML from the simulations**: `fit` loses `noise_mode`, `method`
   and `oracle_rho`; runner emits CV rows only; rho estimation leaves the
   fitting path (`boldtailor.ar1` stays in calibration, which drives the noise
   generator); reporting, `results.py`, CLI smoke and tests lose REML/AR(1)
   estimator columns; fingerprint drops REML-only modules.
3. **Four selection models**: add ConsDurRTDur to `selection_inputs` and pass
   the convention's duration as reference. Tests: matched noiseless recovery
   for every mechanism; fixed-duration models select as before.
4. **Metrics and reports**: shape descriptors, paired-model differences,
   agreement, identification confusion table (failures kept in denominators),
   dose response; rewrite `results.py` around analyses 1–7.
5. **Profile and launch**: time 15 cases per ROI in a job, size
   `run_shards.sbatch`, calibrate, submit shards plus dependent sweep per ROI
   after user approval.
6. **Docs**: README fitting/reporting sections; mark plan.md's estimator
   comparison as superseded.

## Interpretation limits

- Time-on-task is the matched model here because the simulator generates
  that way; empirical data do not settle which neural model is right.
- Held-out R² comparisons across RT models are model selection on one
  participant's timing; replicates are not independent subjects.
- Off-library truths keep a nonzero library floor; report excess error.
- Results stay within sub-07's RT distribution and NSD's 3 s stimuli.
