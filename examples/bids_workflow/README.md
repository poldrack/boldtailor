# BIDS workflow examples (NSD fMRIPrep data)

These notebooks demonstrate the **BIDS + fMRIPrep** path, the same one the
`boldtailor run` command uses: raw BIDS events plus fMRIPrep fsLR 91k CIFTI
time series and confounds. They use the Natural Scenes Dataset's fMRIPrep
outputs as the example dataset. Start with the [full workflow notebook](nsd_workflow.py);
the other two notebooks reuse or extend its results. The workflow notebook spells
out the analysis stages behind the
[`boldtailor run` command](#command-line-interface), using the underlying functions
and keeping intermediate results available for inspection.

The NSD replication experiments are separate. They live in
[`experiments/nsd_replication/`](../../experiments/nsd_replication/README.md),
read only the NSD team's preprocessed CIFTI files (`derivatives/nsdpreproc`),
and never use fMRIPrep CIFTI files.

| Notebook | What you get |
| --- | --- |
| [Full workflow](nsd_workflow.py) | Matched canonical and optimized-HRF GLMs (task, RT, trial type) with contrast, R², and optimized-minus-canonical R² maps; per-grayordinate HRFs with odd/even reliability; OLS, fixed-ridge, or ridge-CV beta series; RT correlations; activation maps |
| [Session HRF reliability](nsd_session_hrf_reliability.py) | HRFs selected separately per session, with across-session curve agreement and parameter variability |
| [Multi-session comparison](nsd_multisession.py) | Fits missing sessions with the full workflow, then summarizes paired optimized-minus-canonical changes across sessions |

See the project [user guide](../../docs/user-guide.md) for the underlying models
and the [API reference](../../docs/api.md) for using arrays directly.

The notebooks are stored as [jupytext](https://jupytext.readthedocs.io)
py:percent scripts; only the `.py` files are tracked, and `.ipynb` files are
gitignored so outputs stay out of git. `uv sync --group dev` installs jupytext.
In Jupyter, open a `.py` file as a notebook, or create the paired notebook
with `uv run jupytext --to ipynb examples/bids_workflow/nsd_workflow.py`. The repository's
`jupytext.toml` pairs every notebook with its script, so saving in Jupyter
(with jupytext installed in the server environment) updates the `.py` as well.
Editors that do not run jupytext, such as VS Code, need
`uv run jupytext --sync <notebook>` after editing to update the `.py`.

## Data needed

The notebooks expect BIDS event tables and matching fMRIPrep files for every run:

- `*_space-fsLR_den-91k_bold.dtseries.nii` and BOLD JSON sidecars.
- Confound TSV and JSON files.
- Event onsets, durations, and `response_time` for the RT analyses.

All runs need the same CIFTI spatial axis. The fMRIPrep directory must be
inside the BIDS root. Event durations and acquisition offsets are read from
the inputs; onsets are not rounded to whole volumes.

The shared settings defaults analyze `sub-07/ses-nsd10`, read the BIDS root's single
`derivatives/fmriprep*` directory, and write to
`derivatives/boldtailor_hrf-<library>_ridge-<mode>` (for the defaults,
`boldtailor_hrf-default512s0_ridge-fractionalcv`) under the selected BIDS root.
The full notebook overrides the output location as described below. That session
has 12 runs, 750 trials, and 91,282 grayordinates. The data are not included in
this repository.

## Full workflow notebook

Open [nsd_workflow.py](nsd_workflow.py) as a notebook after running
`uv sync --group dev` (see the jupytext note above), and select the checkout's
`.venv` Python kernel.
The full notebook defaults to `/Volumes/extdata1/NSD/BIDS`. Override `NSD_BIDS_ROOT`
before starting the notebook kernel if needed, then edit the
`config` in the first code cell and run all cells. Every key is a
`WorkflowSettings` field (`src/boldtailor/workflow/settings.py`), with
`bids_root`, `fmriprep_root`, and `output_root` accepted for `bids_dir`,
`fmriprep_dir`, and `output_dir`; [nsd_settings.py](nsd_settings.py) builds the
settings, defaulting the task to `nsdcore`. For example:

```bash
export NSD_BIDS_ROOT=/path/to/NSD/BIDS
```

Alternatively, add a cell before setup defining
`NSD_CONFIG = {"bids_root": "/path/to/NSD/BIDS"}`. The session-reliability
notebook uses `HRF_RELIABILITY_CONFIG` instead. Both accept `fmriprep_root`
and `output_root` explicitly, or through `NSD_FMRIPREP_ROOT` and
`NSD_OUTPUT_ROOT`. Explicit dictionary paths override environment values;
The full notebook supplies local BIDS and output defaults; in the other notebooks,
derivative defaults follow the BIDS root and missing BIDS configuration raises
an actionable error. The helpers do not read `.env` files.

The full notebook defaults to 128 grayordinates, four workers, and a block size of
128, exercising every stage with all runs. Outputs go to the checkout's ignored
`results/nsd_workflow_explicit/` directory (or `NSD_OUTPUT_ROOT`), isolating worktree results.
For a full spatial analysis, set `max_grayordinates=None`, `block_size=4096`, and a
new `output_root`. `NSD_CONFIG` overrides these defaults. The other notebooks
retain their existing spatial and derivative defaults. To reuse this notebook's
outputs in the companion notebooks, set `NSD_OUTPUT_ROOT` to this checkout's
absolute `results/nsd_workflow_explicit` path for all notebooks (and use matching model
settings). This full walkthrough assumes all four workflow stages are enabled.

Before fitting, the notebook calls `describe_inputs` to show the discovered runs,
task model, library size, and validation problems. After fitting, it displays the
saved diagnostics, reads named CIFTI R² maps, aligns per-run beta rows to trial
metadata by trial ID, and provides a link to the HTML report.

To execute from the checkout root without opening Jupyter:

```bash
uv run jupytext --to ipynb --execute examples/bids_workflow/nsd_workflow.py
```

The generated `.ipynb` retains figures and tables locally; the tracked `.py`
contains inputs only. A second execution stops at preflight when outputs exist;
choose a new output directory or explicitly set `existing_results="overwrite"`.

The HRF reliability stages require at least two odd and two even runs;
optimized-HRF ridge CV needs at least three in each half. This
notebook requires matching nuisance column names and order after trimming;
it rejects mismatches before fitting.

The notebook executes these stages in separate cells, with explanations and
intermediate tables/figures before publication:

1. `inputs.load_session` loads events/confounds/timing; `detect_task_model` resolves
   task regressors, and `inputs.make_blocks` defines the spatial subsets.
2. `select_hrfs` selects all-run HRFs; two explicit `evaluate_hrf_split` calls
   select on odd/even runs and predict the other half.
3. `ModelSpec`, `fit`, and `task_delta_r2` fit canonical and optimized conventional
   GLMs block by block, extract contrasts, and retain design matrices.
4. `curve_correlations` and parameter-agreement plots compare half-session HRFs.
5. Two `analysis.fit_beta_series` calls fit canonical and optimized OLS trial
   models; this adapter handles spatial blocks around the single-trial APIs.
6. `fit_cv_beta_series` tunes each HRF model separately. The notebook explains
   its inner candidate scoring, independent outer evaluations, and final refit,
   and displays each kind of result separately. Fixed ridge/off remain supported.
7. `one_sample_t`, RT diagnostics, and optional surface rendering summarize fits.
8. `workflow_artifacts`, `render_report`, and `publish_workflow` serialize and
   publish the already computed results. These calls perform no model fitting.

HRF selection and conventional GLMs use explicit per-block worker functions in the
notebook, dispatched through `map_blocks`. `n_jobs` now controls all fitting stages,
including beta series and CV. Each process handles a spatial block across all runs;
BLAS/OpenMP threads are limited to one per worker. Only the notebook process
assembles maps and prints progress, in spatial-block order. The 128-grayordinate
smoke configuration uses blocks of 32 so its four workers have independent work.
For full-brain fitting, start with `block_size=4096` and choose `n_jobs` to fit the
available RAM; one block can use only one worker. The notebook prints the number
of available blocks and effective workers before fitting. Set `n_jobs=1` for serial
execution of the same worker functions. The namespace retains `runs`,
`task_model`, `library`, `selections`, `glms`, `ols_fits`, `cv_results`, and
`activation` so readers can inspect or adapt each stage. The notebook does not
call `run_workflow` or `fit_beta_models`.

The full workflow notebook sets `rt_model="ConsDurRTDur"` (Mumford et al. 2024):
`response_time` enters as an RT-duration regressor `response_time_duration`
(unit-height events at the trial onsets lasting each trial's RT) instead of the
amplitude modulator below, in HRF selection and in both GLMs. Set
`rt_model="ConsDurRTMod"`, or remove the key, for the detected model described
next. The multi-session notebook also sets `rt_model="ConsDurRTDur"`; the
session HRF reliability notebook uses the detected model.

The task model is detected from the event columns; for NSD the conventional GLMs fit these predictors jointly, without
orthogonalization:

- `task`: unit amplitude for every presentation.
- `response_time`: positive finite seconds, uncentered; unavailable RTs receive
  zero modulation.
- `trial_type[1]`: reference-coded indicator for the binary `trial_type` events
  column (0 is the reference level); the coefficient is type 1 minus type 0,
  controlling for RT, and the task coefficient is the response on
  trial_type 0 trials.
- `missing_response_time`: one for nonfinite or nonpositive RT, zero otherwise;
  included only in runs with unavailable RTs and convolved with the same HRF.

All presentations remain in the task and trial-type regressors. The extra
indicator allows the mean response on unavailable-RT trials to differ; the
task coefficient is the response on trial_type 0 trials at zero RT
modulation (modulators are uncentered). Runs with no observed RT cannot estimate an RT effect
and are rejected. Complete runs retain their original three-predictor design.
The indicator is saved in the event tables and design matrices; contrast maps
remain task, RT, and `trial_type[1]`. Conventional task ΔR² includes the indicator's
contribution. HRF selection and beta estimation retain all trials; RT scoring
continues to exclude unavailable RTs.

By default (`hrf_library="default"`), the notebook uses canonical SPM, 512
timing-space Sobol candidates (seed 0) sampled over realized peak time,
response width, trough time, undershoot width, and trough depth, and GLMsingle's
20 empirical HRFs: 533 HRFs in total, with 36-second custom curves.
`hrf_library="sobol"` gives the earlier library: canonical SPM plus 512 Sobol
samples over the original grid's gamma-parameter ranges. Sampling balances
coverage, but different candidates can still produce similar HRF shapes.
Set `hrf_n_samples` to a power of two and `hrf_seed` to a nonnegative integer.
The workflow saves a plot of every HRF, colored by time to peak
(`desc-Library_plot.png`), which the notebook shows in section 4.

For the previous grid, set `hrf_library="expanded"`; `"canonical"` uses SPM
alone. The metadata JSON saves these settings; the library TSV and NPZ save the
exact parameter values and curves used. When changing libraries, rerun
selection and all subsequent models with a new output root: HRF IDs are only
meaningful together with their original library.

Both GLMs use the same scans, motion/aCompCor/cosine columns, run intercepts,
and OLS settings. The notebook removes leading flagged nonsteady volumes
from every analysis and keeps original acquisition times and event onsets.

Results use `desc-<Name>` filenames under the chosen derivative root. Set
`existing_results` in the configuration:

- `"error"` (default): stop before fitting if this session's outputs exist.
- `"overwrite"`: refit, replace this session's outputs in one publication, and
  remove earlier files of this subject/session/task that the new set lacks.

Saved results are not reloaded; to inspect earlier results, open the report or
read the files directly.

Each conventional `stat-rsquared.dscalar.nii` contains three maps: full R²,
confounds-only R², and task-added ΔR². The
`desc-GLMComparison_stat-deltarsquared.dscalar.nii` map contains
optimized minus canonical full R². This is a descriptive comparison using
the fitted data; independent half-session prediction scores are saved separately.

The notebook also saves contrast effects/variances/t/z, all/odd/even HRF
parameters and indices, the complete HRF library with time to peak, per-run
beta series, trial tables, grouped designs, scan times, provenance, and plots.
The report links each output to its provenance record.
The reliability stage also compares full HRF curves at each grayordinate: odd versus even,
odd versus canonical SPM, and even versus canonical SPM. These are Pearson
correlations across the library's complete 0.1-second time grid, including
the undershoot, without shifting curves to align peaks. The canonical
comparisons provide a baseline for shared HRF shape. The three correlations
are saved in `desc-HRFReliability_stat-curvecorrelation.dscalar.nii`.
The plots use the same grayordinates for every comparison, requiring both
half-session HRFs to be defined. The odd/even HRF outputs are written only
when the reliability stage ran.

Spatially unprocessed or undefined grayordinates remain NaN on the original
CIFTI axis. Beta-series RT plots are descriptive; all-run optimized HRFs use
both halves of the session.
See the [notebook validation record](../../docs/validation/nsd-notebook.md)
for the fixture and real-data checks.

### Example helpers and the core library

File discovery, settings, fitting stages, artifact writers, surfaces, plots,
and the report live in the installed `boldtailor.workflow` package. Only the
notebook configuration helper (`nsd_settings.py`) and the session-reliability
and multi-session helpers (`session_hrf*.py`, `multisession_*.py`) stay under
`examples/bids_workflow/`; run these notebooks from a repository checkout with the
development dependencies. Generic helpers live in the package: `boldtailor.cifti`
(dense-scalar export and checked reloads, cortical projection, feature
identity), `boldtailor.diagnostics` (one-sample t maps, RT correlations),
`boldtailor.reliability` (HRF curve agreement), and `boldtailor.parallel`
(bounded process batches).
The core accepts arrays and scientific model specifications, independently
of the dataset and imaging format.

`boldtailor.workflow.plots` and `session_hrf_plots.py` handle figure details
from already computed results; they return figures without fitting,
displaying, or writing files. `nsd_paths` in `nsd_settings.py` supplies local
paths. Package tests cover the workflow stages, while opt-in notebook
execution tests (`--run-notebooks`) exercise the notebooks on synthetic CIFTI data.

### Cortical surface figures

The workflow notebook shows left/right lateral and medial views of full-model
BOLD R² for conventional GLMs and task ΔR² (full minus confound-only R²) for
beta-series models, plus signed beta–RT
correlations across all runs. A further figure shows optimized minus canonical
task ΔR² for the GLM pair and each fitted beta-series estimator on one shared
symmetric red–blue scale, so the spatial pattern of the HRF-optimization gain
is visible for every estimator. Both R²
components pool errors across runs using the same within-run total variance.
Task ΔR² measures the additional variance explained by trial regressors beyond
confounds; it is an in-sample measure, distinct from the held-out
trial-encoding score. RT correlations center betas and RT within each run and
remain descriptive, particularly when RT helped tune ridge strength.

By default, the notebook uses the subject's `space-fsLR_den-32k_midthickness`
surfaces from fMRIPrep. Set `surface_meshes={"left": path, "right": path}` in
the settings to use another matching fsLR mesh, such as an inflated surface.
Native FreeSurfer and fsaverage meshes are not interchangeable with fsLR.
Multiple anatomical matches require explicit paths; a `desc-preproc` copy that
fMRIPrep 25 writes beside the plain mesh is ignored in favor of the plain one.
No template is downloaded.
Set `surface_maps=False` to disable the figures; if neither matching bilateral
surface pair nor explicit paths are available, plotting is skipped with a message.

Values are placed using the CIFTI vertex IDs. Missing/unprocessed vertices and
triangles touching them are gray, including the medial wall; subcortical values
are omitted. R² and ΔR² use a common 0–1 range, extended below zero if needed.
ΔR² uses a black–red–orange–yellow–white heat scale with a square-root color
progression to emphasize smaller values; colorbar
ticks remain in original ΔR² units. RT uses a
shared symmetric range across the displayed models. No significance threshold
is applied. The workflow writes `desc-GLMR2Surface_plot.png`,
`desc-DeltaR2DifferenceSurface_plot.png`, `desc-BetaR2Surface_plot.png`,
`desc-BetaActivationSurface_plot.png`, and `desc-RTSurface_plot.png` beside the
CIFTI outputs.

### Descriptive beta-series activation maps

The summaries stage tests the mean trial beta against zero at every grayordinate for
each fitted beta-series model, including OLS and the selected ridge mode.
It pools finite trials across runs with equal weight per trial, without
within-run centering, and computes `t = mean / (sample_sd / sqrt(n))` with
`n - 1` degrees of freedom. **Trial betas are assumed independent.** This is
a descriptive activation-style summary relative to the fitted model baseline,
not an explicit task-versus-rest contrast. It ignores covariance among trial
estimates, shrinkage, and HRF/ridge selection uncertainty.

The workflow plots t histograms and, when matching surfaces are available,
signed cortical t maps using a shared −10 to +10 scale, with values outside that
range shown in the endpoint colors. No significance threshold
is applied. For each model, `desc-<model>_stat-activation.dscalar.nii`
contains `mean_beta`, `t`, `p_uncorrected` (two-sided), `n_trials`, and `df`.
Fewer than two finite trials or zero sample variance gives NaN t/p; no finite
trials gives NaN in all maps. The metadata records these assumptions and that
no multiple-comparison correction is applied.
See the [activation-map validation record](../../docs/validation/nsd-beta-activation-2026-09-28.md)
for numerical and notebook execution checks.

### Ridge selection and held-out encoding

The notebook defaults to `ridge_mode="fractional_cv"`, with candidate fractions
0.1 through 1. Each grayordinate selects the fraction maximizing its own pooled
held-out encoding R². Ties favor the larger fraction. The encoding model uses
separate training-run intercepts and shared binary-trial-type and RT slopes;
no repeated images are needed. The default `encoding_mode="within_run"` removes
each held-out run/feature mean residual for scoring only. Set
`NSD_CONFIG["encoding_mode"] = "absolute"` to reproduce shared-intercept fitting
and uncentered scoring. Inner and outer evaluations use the same mode.
HRFs are selected on the training runs within each fold using task-model
prediction, with the same selection model as the all-run HRFs (the full task
model, or without RT when `hrf_selection_rt=False`). Training betas use the candidate fraction; validation targets are fixed OLS
betas under the training-selected HRFs.

Set `hrf_selection_rt=False` in the notebook settings to select HRFs without
the RT regressor. Selection then scores task and uncentered trial type only,
while the GLM still fits task, RT, and trial type; the selected-HRF fit accepts
this because the selection task model is a subset of the GLM's. The exported
`hrf_selection` metadata string and the session HRF cache identity record
which model selected the HRFs; session HRF estimates with a different setting
are refitted rather than reused.

A fraction of 1 gives OLS. Smaller fractions shrink the coefficient norm in the
raw trial-coefficient basis after nuisance projection. Confounds remain unpenalized,
and the exported betas retain native units. The chosen fraction is fixed across
runs, while the corresponding alpha is computed per run and grayordinate.
OLS estimates define both the fraction reference and the validation targets.

Odd-run tuning evaluates on even runs, then the roles reverse. Separate all-run
tuning supplies the final beta images. Canonical and optimized HRF models tune
independently. Missing predictors exclude encoding rows only. Locations need
finite scores for every candidate; undefined locations remain NaN.

Use `ridge_fractions` to change the candidate grid. `ridge_percentile` controls
a descriptive summary curve and does not select the fractions. The workflow
also plots the counts of grayordinates choosing each fraction.

The older modes remain available:

- `ridge_mode="cv"`: choose one shared alpha using the spatial percentile;
  `ridge_alphas` defaults to `[0, .001, .01, .1, 1, 10, 100]`.
- `ridge_mode="fixed"`: use a positive `ridge_alpha`.
- `ridge_mode="off"`: OLS alone.

Set `ridge_mode` explicitly: `ridge_alpha` or `ridge_alphas` alone no longer
imply a mode.

Fractional beta files use `desc-CanonicalTrialFractionalCV` and
`desc-OptimizedTrialFractionalCV`. Tuning and outer-evaluation descriptors
contain `CanonicalFractionalCV` or `OptimizedFractionalCV`, followed by `Odd`,
`Even`, `All`, `OddToEven`, or `EvenToOdd`. Shared-alpha outputs retain `RidgeCV`.

| File suffix | Contents |
| --- | --- |
| `_scores.tsv` | Candidate fractions, descriptive percentile R², and counts selected |
| `_stat-ridgefraction.dscalar.nii` | Selected fraction per grayordinate, for tuning scopes and outer/final fits |
| `_stat-ridgealpha.dscalar.nii` | One implied-alpha map per run for outer/final fits |
| `_stat-encodingcvr2.dscalar.nii` | One inner-CV encoding R² map per candidate |
| `_stat-selectedencodingr2.dscalar.nii` | Each grayordinate's selected inner-CV score |
| `_stat-scoringmask.dscalar.nii` | Common eligibility mask across candidates |
| `_stat-foldhrfindex.dscalar.nii`, `_folds.npz` | Inner-training HRFs and validation SSE/SST |
| `_stat-encodingpredictionr2.dscalar.nii` | Independent outer-test encoding R² |
| `_stat-coefficients.dscalar.nii` | Training reference level (`task`), trial-type, and RT effects |
| `_predictions.dscalar.nii`, `_targets.dscalar.nii` | Original-order training-reference predictions (without scoring offsets) and OLS scoring targets (regularized targets for shared-alpha CV) |
| `_loss.npz` | SSE/SST, training-run intercepts and predictor means, scoring offsets, and ordered run labels |
| `_metadata.json`, `_provenance.json` | Run splits, transforms, norm definitions, sources and linked tuning identities |

`desc-<model>_predictors.tsv` (for example
`desc-OptimizedTrialFractionalCV_predictors.tsv`) saves exact predictors,
original trial IDs and excluded rows. `desc-RidgeTuning_plot.png` saves the
descriptive score curves. The complete HRF library is saved with the outputs.
In Python,
candidate scores expose `grid` and `regularization`; beta results expose
designs through `design.matrices` (canonical) or `design.rebuild_matrix(run, hrf)`
(selected HRFs). Saved artifact keys remain unchanged; see
the [result migration guide](../../docs/result-migration.md).

RT and trial type help choose shrinkage, so final all-run RT correlations are
descriptive. Outer fractional scores assess prediction of noisy OLS beta targets fixed
across fractions within each split and HRF model. Targets can differ between
canonical and optimized HRFs or between splits. These scores do not measure
recovery of unobserved ground-truth responses. Conventional GLMs and the
across-session HRF reliability notebook are unchanged.

See the [fractional-ridge validation record](../../docs/validation/nsd-fractional-ridge.md)
for automated tests and the bounded real-data audit.

## HRF reliability across sessions

For combined HRF **and beta-series** comparisons, use
[nsd_multisession.py](nsd_multisession.py). It defaults to `sub-07`, sessions
10–19, and canonical versus optimized OLS and fractional-CV models. Set paths in
`NSD_MULTI_CONFIG` or the same `NSD_BIDS_ROOT` environment variable used above.
The notebook automatically runs `run_workflow` for missing sessions,
sequentially, with `existing_results="overwrite"` and surface figures off.
Completed sessions are reused;
each new session is saved before the next begins. This can be a long computation
with the default 533-HRF library and fractional CV. Set `fit_missing=False` to require
existing results instead. `analysis_config` supplies fitting overrides; otherwise
scientific settings inherit from the first completed session. Conflicting
settings, axes, or libraries fail explicitly rather than mixing analyses.
Sessions fitted on another machine load: library identity is parameter-based,
saved curves are compared with a small tolerance, and the older curve-byte
fingerprint in existing metadata is still accepted.

Every session uses `rt_model="ConsDurRTDur"` (set `rt_model="ConsDurRTMod"` for
RT amplitude modulation, or `None` to inherit the completed sessions' model).
`rt_model`, `event_scaling`, and `reference_duration` are inherited and checked
like the other scientific settings, so sessions saved with another RT model, or
before `rt_model` existed, stop the notebook rather than being refitted or
pooled: use a separate `output_root` for the new analysis. `ConsDurNoRT`
outputs have no RT effect to pair and are rejected on loading.

The notebook compares full HRF curves, without temporal shifts, for every session
pair at each grayordinate. It also computes **within-session optimized-minus-
canonical differences** in mean trial beta, descriptive task t, task-added ΔR²,
signed within-run beta–RT r, and absolute beta–RT r. Aggregate means give each
session equal weight and require two matched finite session values. Exported
maps include the number of contributing sessions, SD of changes, and fraction
with positive changes. A configurable grayordinate view (by default, the cortical
location passing the task-response filter in the most sessions with the highest
median task ΔR², plus the strongest such location in prefrontal cortex from the
subject's FreeSurfer `aparc` labels) shows its full HRFs and
canonical/optimized metric trajectories across sessions.

`min_task_delta_r2` (default 0.025) limits all cross-session summaries to
estimates with a minimal task response: at each grayordinate, a session's HRF,
beta, and GLM estimates count only where its optimized-HRF GLM task ΔR² (full
minus confound-only R², from `desc-OptimizedGLM_stat-rsquared`) exceeds the
threshold. `None` keeps every session. Session counts in the outputs reflect
this filter, and `desc-multisessionResponse_stat-sessions.dscalar.nii` stores the
number of passing sessions. Selection on the optimized model's own fit favors
optimized over canonical in paired comparisons.

Section 3's cortical HRF map shows the mean **between-session correlation minus
matched canonical baseline**, with a zero-centered diverging scale. Each pair's
baseline averages its two session-to-canonical correlations. Positive values
indicate shape consistency above that baseline, not improved BOLD prediction.

Section 3a maps **mean HRF time-to-peak in seconds**, averaging valid selected-HRF
peak times equally across sessions (including canonical selections). Peak times
come from the full library curves, not their response-delay parameters or the
peak of a mean curve. One valid session is sufficient; no valid sessions gives
NaN. The sequential cortical map is saved as a PNG, and
`desc-multisessionHRF_stat-peaktime.dscalar.nii` stores both the mean and count.

Section 3b loads saved conventional GLM effect maps to show **mean task amplitude**
and the **mean RT effect** across sessions, pairing `task` with the RT regressor
the sessions fitted: the `response_time_duration` response under ConsDurRTDur
(figure `GLMResponseTimeDuration`) or the `response_time` slope under
ConsDurRTMod (figure `GLMResponseTime`). Each figure contains canonical, optimized,
and optimized-minus-canonical maps on a shared signed scale. Both models use the
same finite sessions at each location, with at least two required. Task and
RT-duration effects are in native signal units for an event of the reference
duration, and RT slopes in native signal units per second;
these are descriptive coefficients, not t statistics. The corresponding means,
deltas, SDs, positive fractions, and session counts are exported as
`desc-multisessionGLM_stat-...` CIFTIs. Loading also validates the GLM scalar names
and spatial axes and includes those input maps in the source-file hashes.

OLS isolates HRF changes from ridge regularization; fractional-CV differences
also reflect separately selected penalties. RT contributes to tuning, so larger
RT associations are descriptive rather than independent evidence of improved
prediction. Mean-beta changes retain native units and can reflect session signal
scaling. Differences of descriptive t statistics are not themselves t tests.
Aggregate CIFTIs, TSVs, figures, and JSON source hashes use
`sub-07/func/*desc-multisession*`; reruns replace only these aggregate files.

For the smaller **HRF-only** workflow:

Use [nsd_session_hrf_reliability.py](nsd_session_hrf_reliability.py) to
compare independently estimated HRFs for `sub-07`, `ses-nsd10` through
`ses-nsd19`. All sessions use the same 513-candidate Sobol library by default.
The notebook fits only HRF selection, using all runs within each session and
the same confounds and nonsteady-volume trimming as the full workflow.
By default this notebook selects HRFs with the full task model (task with
uncentered RT and trial-type modulators); set `hrf_selection_rt=False` for stimulus-timing-only
selection. Trials with missing reaction times are retained.

Completed session estimates are saved immediately under each session's `func`
directory. Reruns reuse them when the input identities, library, settings,
coverage, software versions, and spatial axis match. Full-workflow outputs
can be reused only when they were fitted with the same library
(`hrf_library="sobol"` with the same `hrf_n_samples` and `hrf_seed`); add their
derivative roots to `reuse_roots`. Outputs from the default 533-HRF library
never match. Older grid estimates are refitted separately. A
changed input or library receives a new cache name, and damaged caches are
recomputed. Source identity uses file paths, sizes, and modification times,
plus the prepared event/confound/timing values; it does not hash every BOLD
file's contents.

The primary outputs are full-HRF Pearson correlations at each grayordinate:
45 session-pair maps and 10 session-to-canonical maps. Each pair's canonical
baseline is the mean of its two session-to-SPM correlations. Summary maps
contain mean pairwise correlation, mean matched canonical baseline, their
mean difference, and the contributing session/pair counts. The notebook also
saves sample SD maps for the six varied HRF parameters and full-HRF time to
peak. Missing estimates remain NaN; counts indicate available data. These
are descriptive shape and parameter comparisons, not ICCs or tests treating
the 45 overlapping session pairs as independent observations.

Across-session CIFTIs, tables, figures, and metadata go under `sub-07/func/`
with `desc-sessionHRFReliability...` names. Per-session caches use
`desc-sessionHRF...` names and contain the exact library and selection
provenance. Sessions run sequentially, with `n_jobs` parallel blocks within
each session. Set `max_grayordinates=128` for a check across all ten sessions;
use `None` for the full spatial axis. This notebook does not fit beta series
or depend on ridge tuning.

## Run the notebooks

From the repository root, install the example dependencies:

```bash
uv sync --group dev
export NSD_BIDS_ROOT=/path/to/NSD/BIDS
```

Then open a notebook and select the checkout's `.venv` kernel. To run the
workflow notebook non-interactively, read `nsd_workflow.py` with
`jupytext.read(path, fmt="py:percent")`, insert a code cell defining
`NSD_CONFIG` before the setup cell, and execute it with `nbclient`, as
`test_nsd_notebooks.py` does. Keys are `WorkflowSettings` fields;
`nsd_settings(NSD_CONFIG)` returns the settings the notebook runs:

| Setting | Default | Use |
| --- | --- | --- |
| `bids_root` | `NSD_BIDS_ROOT` | Raw BIDS directory (required) |
| `fmriprep_root` | `NSD_FMRIPREP_ROOT`, else `<bids_root>/derivatives/fmriprep*` | Preprocessed inputs |
| `output_root` | `NSD_OUTPUT_ROOT`, else `<bids_root>/derivatives/boldtailor_hrf-..._ridge-...` | Results directory |
| `subject`, `session` | `sub-07`, `ses-nsd10` | Select the session |
| `block_size`, `max_grayordinates` | `4096`, `None` | Grayordinates processed together; optional spatial subset |
| `n_jobs` | `4` | Worker processes for feature blocks |
| `ridge_mode` | `fractional_cv` | `fractional_cv`, `cv` (global alpha), `fixed` (`ridge_alpha`), or `off` |
| `hrf_library` | `default` | `default` or `sobol` (`hrf_n_samples`, `hrf_seed`), `expanded`, or `canonical` |
| `stages` | all | Subset of `glms`, `reliability`, `betas`, `summaries` |
| `existing_results` | `error` | `error` or `overwrite` |

More workers trade memory for speed. A four-worker benchmark on this dataset
was about 2.5 times faster than serial fitting for 16,384 grayordinates, using
about 12.8 GB summed process memory. This is a measured example, not a memory
limit; details are in the [validation record](../../docs/validation/nsd-session.md#parallel-fitting-benchmark).
Use fewer workers or a smaller block size if memory is limited.

## Model settings

Every model includes the same nuisance regressors, selected separately per run:

- 24 motion columns: six rigid-body parameters, derivatives, squares, and squared derivatives.
- The six retained combined-mask aCompCor components with the largest explained variance.
- All fMRIPrep cosine high-pass columns.
- A run intercept.

Leading volumes flagged as non-steady-state are removed rather than modeled.
The cosine columns provide high-pass adjustment in the model. The notebooks do
not additionally smooth, rescale, or filter the signals. They use the CIFTI TR
and each BOLD JSON's `StartTime`. Only missing first-volume motion derivatives
are replaced with zero; other missing selected confounds are errors.

Single-trial models fit one amplitude per event row. RT and image IDs are
retained as metadata. Missing RT does not remove a trial from the model. OLS
is always fitted; `ridge_mode` adds fixed, alpha-CV, or fractional-CV ridge
fits. Nuisance coefficients are unpenalized and betas retain the input signal
scale.

## How optimized HRFs are selected

The expanded library has 649 candidates: canonical SPM plus 648 double-gamma
HRFs varying in delay, dispersion, undershoot, and onset. Kernels are stored
at unit peak, and condition columns use time-on-task scaling: one amplitude per
HRF makes an event of the reference duration (here NSD's shared 3-second image
duration) peak at one. A beta is therefore the peak BOLD response to a
presentation in signal units, independent of TR and oversampling, and
comparable across grayordinates with different selected HRFs. With one shared
duration this matches GLMsingle's convention. Nilearn derivative and FIR bases and
user-supplied kernels are passed to Nilearn unchanged and keep its
sum-to-one scaling. Canonical and optimized betas therefore share a scale. Selection predicts each held-out run's task-model response
(task with uncentered RT and trial-type modulators) from the other runs; final beta estimation allows every trial its own amplitude.

Three selections serve different purposes:

| Selection | Runs used | Purpose |
| --- | --- | --- |
| All-run HRF | Leave-one-run-out CV across the whole session | Optimized GLM and final beta series |
| Odd-run HRF | CV within odd-numbered runs | Independent prediction on even runs; reliability comparison |
| Even-run HRF | CV within even-numbered runs | Independent prediction on odd runs; reliability comparison |

Within each selection, prediction errors are summed across folds before
choosing one HRF per grayordinate. Parameter maps contain that winner's
parameters, not averages of parameters across held-out runs. The all-run HRF
uses information from every run and is not independent of the final beta fits.

For each independent prediction score (odd to even, even to odd), both the HRF
and mean amplitude are learned from the training half and held fixed. Odd/even reliability selections use
only their own half's BOLD, while sharing timing/confound eligibility checks
across all runs. At least two runs are needed within a selection set. Unavailable
splits and undefined grayordinates have NaN outputs and recorded reasons.

## Finding your results

Outputs are placed in `<output_root>/<subject>/<session>/func/` with
`desc-<Name>` descriptors; the report,
`<subject>_<session>_task-<task>_report.html`, is at `<output_root>`. The table omits the common
subject/session/task/spatial prefixes. All `stat-*` entries are `.dscalar.nii`
files on the original CIFTI axis; undefined grayordinates are NaN.

| Descriptor / suffix | Contents |
| --- | --- |
| `CanonicalGLM`, `OptimizedGLM` `_stat-effects`, `_stat-variances`, `_stat-t`, `_stat-z` | Task, RT, and trial-type contrast maps |
| `<model>_stat-rsquared` | Full, confounds-only, and task-added R² (GLMs and beta-series models) |
| `GLMComparison_stat-deltarsquared` | Optimized minus canonical full R² |
| `HRFAll`, `HRFOdd`, `HRFEven` `_stat-selection`, `_stat-hrfparameters` | Selected HRF IDs and CV scores; selected-HRF parameters including `peak_time` |
| `HRFOddToEven`, `HRFEvenToOdd` `_stat-prediction` | Independent selected, canonical, and Δ test R² (reliability stage) |
| `HRFReliability_stat-curvecorrelation` | Odd/even and half/canonical full-curve correlations (reliability stage) |
| `HRF_library.tsv`, `HRF_library.npz`, `HRF_provenance.json` | Exact library parameters and curves; selection records |
| `run-XX_..._<model>_betas` | One map per event, with trial IDs as map names |
| `<model>_trials.tsv`, `<model>_stat-rtcorrelation`, `<model>_stat-activation` | Trial table; all/odd/even RT correlations; one-sample t maps |
| `<model>_designs.npz`, `<model>_provenance.json` | Design matrices with column names and frame times, per run and HRF; fit records |
| `boldtailor_runs.tsv`, `run-XX_..._boldtailor_events.tsv`, `run-XX_..._boldtailor_confounds.tsv` | Run summary, expanded events, and retained confounds with original frame indices |
| `boldtailor_metadata.json`, `<figure>_plot.png` | Settings, model definitions, skipped stages, and figures |

Parameter maps contain eight named maps: response delay, undershoot delay,
response dispersion, undershoot dispersion, response/undershoot ratio, onset
delay, duration, and `peak_time`. Peak time uses the maximum of the full HRF on
its saved 0.1-second grid, including the onset delay and undershoot. The
numeric HRF IDs are categorical labels; use the library table to interpret them.
Grayordinates that select a GLMsingle HRF have NaN in the seven SPM-parameter
maps; `peak_time` stays defined, and the library table's `source_index`
identifies the kernel.

Beta-series models are `CanonicalTrialOLS` and `OptimizedTrialOLS`, plus
`...TrialRidge`, `...TrialRidgeCV`, or `...TrialFractionalCV` for the chosen
`ridge_mode`. Ridge-CV tuning outputs are described in
[ridge selection](#ridge-selection-and-held-out-encoding). Session reliability
and multi-session outputs are described in
[HRF reliability across sessions](#hrf-reliability-across-sessions).

## Command-line interface

The earlier NSD command-line scripts are retired. The same analysis as the
workflow notebook runs from the shell with `boldtailor run`:

```bash
uv run boldtailor run --bids-dir /path/to/NSD/BIDS \
  --subject sub-07 --session ses-nsd10 --task nsdcore
```

Each `WorkflowSettings` field has a flag (for example `--max-grayordinates`,
`--ridge-mode`, `--hrf-library`, `--skip-stage`, `--existing-results`); see
`boldtailor run --help`. `--dry-run` prints the runs, task model, library size,
and output directory without fitting. The report records the command that
reproduces each run.

## Interpreting the diagnostics

Full-model R² pools residual and total sums of squares across independently
fitted runs. Its denominator is the sum of within-run signal variance.
Task-added ΔR² measures extra variance explained beyond confounds.
`GLMComparison_stat-deltarsquared` compares optimized and canonical HRFs in
the same GLM. Positive values favor the optimized fit; negative values are
retained. These are all in-sample diagnostics.

The selection and independent-test scores instead measure prediction of the
task-model response after nuisance adjustment. They have a different
denominator from full-model R². The winning selection-CV score was used to
choose among HRFs; use the separate test maps for independent prediction.

RT correlations use finite betas and positive, finite RTs, centered within each
run. The RT plot's grayordinate is selected using canonical-OLS odd-run
correlations; the scatterplots show even-run trials at that location. All-run
RT maps are descriptive. No p-values are reported. With
`hrf_selection_rt=True`, RT enters HRF selection as a task-model regressor;
the encoding CV options use RT and trial type to tune ridge, with separate
outer-test evaluation.

Measured results, numerical audits, and timings for the development session
are in [NSD validation](../../docs/validation/nsd-session.md). Development and
testing instructions are in the [developer guide](../../docs/development.md).
