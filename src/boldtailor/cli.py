"""Command line: `boldtailor run` executes the workflow on one BIDS subject's sessions."""

import argparse
import json
import logging
import sys
from pathlib import Path

from boldtailor.model import EVENT_SCALINGS
from boldtailor.task_detection import RT_MODELS
from boldtailor.workflow.settings import (
    ENCODING_MODES,
    EXISTING_RESULTS,
    HRF_LIBRARIES,
    RIDGE_MODES,
    STAGE_REQUIRES,
    SUPPORTED_SPACES,
    WorkflowSettings,
    parse_modulator,
)

_SKIPPABLE = ("reliability", "betas", "summaries")
_RIDGE_FRACTIONS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
_RIDGE_ALPHAS = [0.0, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0]


class _OneLineParser(argparse.ArgumentParser):
    """Usage errors are one stderr line and exit status 1."""

    def error(self, message):
        print(f"{self.prog}: error: {message}", file=sys.stderr)
        raise SystemExit(1)


def _mesh(text):
    side, _, path = text.partition("=")
    if side not in ("left", "right") or not path:
        raise argparse.ArgumentTypeError("surface mesh must be left=PATH or right=PATH")
    return side, Path(path)


def _choice(group, flag, choices, default, **kwargs):
    # validated by WorkflowSettings, so a bad value is a one-line settings error
    group.add_argument(
        flag,
        default=default,
        metavar="{" + "|".join(choices) + "}",
        **kwargs,
    )


def _add_inputs(run):
    group = run.add_argument_group("inputs")
    group.add_argument("--bids-dir", type=Path, required=True)
    group.add_argument("--subject", required=True)
    group.add_argument(
        "--session",
        required=True,
        nargs="+",
        metavar="SESSION",
        help="one or more sessions; each is run separately, in sorted order",
    )
    group.add_argument("--task", required=True)
    group.add_argument("--fmriprep-dir", type=Path)
    group.add_argument("--output-dir", type=Path)
    _choice(group, "--space", SUPPORTED_SPACES, "fsLR-91k")
    exclusive = group.add_mutually_exclusive_group()
    exclusive.add_argument(
        "--modulator",
        action="append",
        type=parse_modulator,
        metavar="COLUMN[:OPTIONS]",
        help="task modulator; OPTIONS is a comma list of indicator, categorical, "
        "duration, reference=LEVEL; repeat to list all; default detects "
        "response_time and a categorical trial_type",
    )
    exclusive.add_argument(
        "--rt-model",
        choices=RT_MODELS,
        help="how response_time enters the detected task model (Mumford et al. "
        "2024): not at all, as an amplitude modulator (the default detection), "
        "or as an RT-duration regressor",
    )
    exclusive.add_argument(
        "--no-modulators",
        action="store_true",
        help="fit the task regressor alone",
    )


def _add_hrf(run):
    group = run.add_argument_group("HRF selection")
    _choice(group, "--hrf-method", ("cv", "reml"), "cv")
    group.add_argument("--reml-rho", type=float)
    group.add_argument("--reml-reference-hrf-id", type=int)
    _choice(group, "--hrf-library", HRF_LIBRARIES, "default")
    group.add_argument("--hrf-n-samples", type=int, default=512)
    group.add_argument("--hrf-seed", type=int, default=0)
    group.add_argument("--no-rt-in-hrf-selection", action="store_true")
    _choice(group, "--event-scaling", EVENT_SCALINGS, "time_on_task")
    group.add_argument(
        "--reference-duration",
        type=float,
        help="event length (s) whose response peaks at one; required when "
        "event durations vary under time_on_task scaling",
    )


def _add_ridge(run):
    group = run.add_argument_group("beta series")
    _choice(group, "--ridge-mode", RIDGE_MODES, "fractional_cv")
    group.add_argument("--ridge-alpha", type=float, default=0.1)
    group.add_argument(
        "--ridge-fractions", type=float, nargs="+", default=_RIDGE_FRACTIONS
    )
    group.add_argument("--ridge-alphas", type=float, nargs="+", default=_RIDGE_ALPHAS)
    group.add_argument("--ridge-percentile", type=float, default=90.0)
    _choice(group, "--encoding-mode", ENCODING_MODES, "within_run")


def _add_stages(run):
    group = run.add_argument_group("stages and figures")
    group.add_argument("--skip-stage", action="append", choices=_SKIPPABLE, default=[])
    group.add_argument("--no-surface-maps", action="store_true")
    group.add_argument(
        "--surface-mesh", action="append", type=_mesh, metavar="left=PATH|right=PATH"
    )


def _add_execution(run):
    group = run.add_argument_group("execution")
    group.add_argument("--n-jobs", type=int, default=4)
    group.add_argument("--block-size", type=int, default=4096)
    group.add_argument("--max-grayordinates", type=int)
    _choice(group, "--existing-results", EXISTING_RESULTS, "error")
    group.add_argument(
        "--dry-run", action="store_true", help="print the resolved plan and exit"
    )
    group.add_argument(
        "--quiet", action="store_true", help="log warnings only, not progress"
    )


def build_parser():
    parser = _OneLineParser(
        prog="boldtailor", description="First-level fMRI modelling with tailored HRFs."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser(
        "run", help="run the full workflow on one subject's sessions, one at a time"
    )
    for add in (_add_inputs, _add_hrf, _add_ridge, _add_stages, _add_execution):
        add(run)
    return parser


def _stages(skipped):
    """Enabled stages; skipping a stage also skips every stage that requires it."""
    stages = {"glms", *_SKIPPABLE} - set(skipped)
    while dropped := {s for s in stages if STAGE_REQUIRES.get(s, s) not in stages}:
        stages -= dropped
    return frozenset(stages)


def _modulators(args):
    if args.no_modulators:
        return ()
    return tuple(args.modulator) if args.modulator else None


def sessions_from_args(args):
    """The requested sessions in run (sorted) order; a repeat is an error."""
    repeated = sorted({s for s in args.session if args.session.count(s) > 1})
    if repeated:
        raise ValueError(f"session {', '.join(repeated)} given more than once")
    return tuple(sorted(args.session))


def _only_session(args):
    sessions = sessions_from_args(args)
    if len(sessions) != 1:
        raise ValueError(f"several sessions given ({', '.join(sessions)}); pick one")
    return sessions[0]


def settings_from_args(args, session=None):
    """Settings for one session: ``session``, or the only one requested."""
    meshes = dict(args.surface_mesh) if args.surface_mesh else None
    return WorkflowSettings(
        bids_dir=args.bids_dir,
        subject=args.subject,
        session=session or _only_session(args),
        task=args.task,
        fmriprep_dir=args.fmriprep_dir,
        output_dir=args.output_dir,
        space=args.space,
        modulators=_modulators(args),
        rt_model=args.rt_model,
        hrf_method=args.hrf_method,
        reml_rho=args.reml_rho,
        reml_reference_hrf_id=args.reml_reference_hrf_id,
        hrf_library=args.hrf_library,
        hrf_n_samples=args.hrf_n_samples,
        hrf_seed=args.hrf_seed,
        hrf_selection_rt=not args.no_rt_in_hrf_selection,
        event_scaling=args.event_scaling,
        reference_duration=args.reference_duration,
        ridge_mode=args.ridge_mode,
        ridge_alpha=args.ridge_alpha,
        ridge_fractions=tuple(args.ridge_fractions),
        ridge_alphas=tuple(args.ridge_alphas),
        ridge_percentile=args.ridge_percentile,
        encoding_mode=args.encoding_mode,
        stages=_stages(args.skip_stage),
        surface_maps=not args.no_surface_maps,
        surface_meshes=meshes,
        n_jobs=args.n_jobs,
        block_size=args.block_size,
        max_grayordinates=args.max_grayordinates,
        existing_results=args.existing_results,
    )


def _configure_logging(quiet):
    """Workflow progress to stderr; package events stay at warnings only."""
    level = logging.WARNING if quiet else logging.INFO
    logging.basicConfig(
        level=logging.WARNING, stream=sys.stderr, format="%(asctime)s %(message)s"
    )
    logging.getLogger("boldtailor.workflow").setLevel(level)


def _plan(settings):
    from boldtailor.workflow import run as workflow_run

    return dict(
        session=settings.session,
        settings=settings.to_dict(),
        **workflow_run.describe_inputs(settings),
    )


def _print_plans(plans):
    print(json.dumps(plans[0] if len(plans) == 1 else plans, indent=2))


def _run_session(settings):
    from boldtailor.workflow import run as workflow_run

    result = workflow_run.run_workflow(settings)
    print(
        f"{settings.session}: wrote {len(result.paths)} files under "
        f"{settings.output_dir}; report: {result.report_path}"
    )


def _summary(sessions):
    first, names = sessions[0], ", ".join(s.session for s in sessions)
    noun = "session" if len(sessions) == 1 else "sessions"
    return f"ran {len(sessions)} {noun} of {first.subject} task-{first.task}: {names}"


def _run(args, sessions):
    """Check every session before fitting any, then run them one at a time."""
    _configure_logging(args.quiet)
    plans = [_plan(settings) for settings in sessions]
    if args.dry_run:
        _print_plans(plans)
    status = _plan_status(plans)
    if args.dry_run or status:
        return status
    for settings in sessions:
        _run_session(settings)
    print(_summary(sessions))
    return 0


def _plan_status(plans):
    """Report the plans' problems and exit as the real run would (in run order)."""
    problems = [(p["session"], problem) for p in plans for problem in p["problems"]]
    for session, problem in problems:
        prefix = "input error" if problem["kind"] == "input" else "error"
        print(f"{prefix}: {session}: {problem['message']}", file=sys.stderr)
    if not problems:
        return 0
    return 2 if problems[0][1]["kind"] == "input" else 1


def _fail(message, code):
    print(message, file=sys.stderr)
    return code


def _execute(args):
    """Settings and existing outputs exit 1, inputs exit 2; fitting errors propagate."""
    from boldtailor.workflow.inputs import InputError

    try:
        sessions = [settings_from_args(args, s) for s in sessions_from_args(args)]
    except ValueError as error:
        return _fail(f"error: {error}", 1)
    try:
        return _run(args, sessions)
    except (InputError, FileNotFoundError) as error:
        return _fail(f"input error: {error}", 2)
    except FileExistsError as error:
        return _fail(f"error: {error}", 1)


def main(argv=None):
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as exit_request:
        return exit_request.code or 0
    return _execute(args)
