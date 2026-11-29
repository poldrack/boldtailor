"""boldtailor run: argument parsing, dry run, exit codes."""

import json
import logging
import shlex

import pytest

from boldtailor import cli
from boldtailor.model import Modulator
from boldtailor.workflow import report


def _argv(root, *extra):
    return [
        "run",
        "--bids-dir",
        str(root),
        "--subject",
        "sub-07",
        "--session",
        "ses-nsd10",
        "--task",
        "nsdcore",
        *extra,
    ]


def test_parser_builds_settings_with_defaults_and_overrides(four_runs):
    """Verify parser builds settings with defaults and overrides."""
    root, _ = four_runs
    args = cli.build_parser().parse_args(
        _argv(
            root,
            "--modulator",
            "response_time:indicator",
            "--modulator",
            "trial_type",
            "--ridge-mode",
            "cv",
            "--ridge-alphas",
            "0",
            "1",
            "--skip-stage",
            "reliability",
            "--n-jobs",
            "2",
            "--no-surface-maps",
            "--hrf-library",
            "sobol",
            "--hrf-n-samples",
            "8",
        )
    )
    settings = cli.settings_from_args(args)
    assert settings.modulators == (
        Modulator("response_time", missing="indicator"),
        Modulator("trial_type"),
    )
    assert settings.ridge_mode == "cv" and settings.ridge_alphas == (0.0, 1.0)
    assert settings.stages == frozenset({"glms", "betas", "summaries"})
    assert settings.n_jobs == 2 and settings.surface_maps is False
    assert (
        settings.output_dir == root / "derivatives" / "boldtailor_hrf-sobol8s0_ridge-cv"
    )


def test_dry_run_prints_the_plan_and_exits_zero(four_runs, capsys):
    """Verify dry run prints the plan and exits zero."""
    root, _ = four_runs
    argv = _argv(root, "--dry-run", "--hrf-library", "canonical", "--ridge-mode", "off")
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    assert (
        "run-04" in out
        and "response_time" in out
        and "boldtailor_hrf-canonical_ridge-off" in out
    )


def test_dry_run_exits_with_the_code_the_run_would(four_runs, tmp_path, capsys):
    """Verify dry run exits with the code the run would."""
    root, _ = four_runs
    # four runs: two odd and two even, too few for the default ridge CV
    assert cli.main(_argv(root, "--dry-run", "--hrf-library", "canonical")) == 2
    captured = capsys.readouterr()
    plan = json.loads(captured.out)
    assert "three odd and three even" in plan["problems"][0]["message"]
    assert "three odd and three even" in captured.err
    assert cli.main(_quick(root, tmp_path, "--skip-stage", "betas")) == 0
    capsys.readouterr()
    assert cli.main(_quick(root, tmp_path, "--dry-run")) == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out)["problems"][0]["kind"] == "existing_results"
    assert "existing_results" in captured.err


def test_settings_errors_exit_one_with_one_line(four_runs, capsys):
    """Verify settings errors exit one with one line."""
    root, _ = four_runs
    assert cli.main(_argv(root, "--ridge-mode", "lasso")) == 1
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "ridge_mode" in err[0]
    assert cli.main(_argv(root, "--surface-mesh", "left=a.gii")) == 1


def test_input_errors_exit_two_and_name_what_is_missing(four_runs, capsys):
    """Verify input errors exit two and name what is missing."""
    root, _ = four_runs
    assert cli.main(_argv(root, "--task", "other", "--dry-run")) == 2
    assert "task-other" in capsys.readouterr().err
    assert cli.main(_argv(root, "--modulator", "stimulus_id", "--dry-run")) == 2
    assert "stimulus_id" in capsys.readouterr().err


def test_run_writes_the_derivative_and_a_second_run_exits_one(
    four_runs, tmp_path, capsys
):
    """Verify run writes the derivative and a second run exits one."""
    root, _ = four_runs
    argv = _argv(
        root,
        "--output-dir",
        str(tmp_path / "out"),
        "--hrf-library",
        "canonical",
        "--ridge-mode",
        "off",
        "--skip-stage",
        "reliability",
        "--skip-stage",
        "betas",
        "--skip-stage",
        "summaries",
        "--n-jobs",
        "1",
        "--block-size",
        "2",
        "--no-surface-maps",
    )
    assert cli.main(argv) == 0
    assert (tmp_path / "out" / "sub-07_ses-nsd10_task-nsdcore_report.html").exists()
    assert cli.main(argv) == 1
    assert "existing_results" in capsys.readouterr().err
    assert cli.main([*argv, "--existing-results", "overwrite"]) == 0


def test_skip_stage_cannot_remove_glms(four_runs):
    """Verify skip stage cannot remove GLMs."""
    root, _ = four_runs
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(_argv(root, "--skip-stage", "glms"))


def test_help_exits_zero(capsys):
    """Print CLI usage and exit successfully when help is requested."""
    assert cli.main(["run", "--help"]) == 0
    assert "--bids-dir" in capsys.readouterr().out


def test_usage_error_exits_one_with_one_stderr_line(four_runs, capsys):
    """Verify usage error exits one with one stderr line."""
    root, _ = four_runs
    argv = [
        "run",
        "--bids-dir",
        str(root),
        "--subject",
        "sub-07",
        "--session",
        "ses-nsd10",
    ]
    assert cli.main(argv) == 1
    assert len(capsys.readouterr().err.strip().splitlines()) == 1


def test_report_command_line_round_trips_through_the_parser(four_runs, tmp_path):
    """Verify report command line round trips through the parser."""
    root, _ = four_runs
    args = cli.build_parser().parse_args(
        _argv(
            root,
            *("--modulator", "response_time:indicator", "--modulator", "trial_type"),
            *("--modulator", "trial_type:categorical,reference=house"),
            *("--output-dir", str(tmp_path / "o"), "--hrf-library", "sobol"),
            *("--hrf-n-samples", "8", "--hrf-seed", "3"),
            *("--ridge-mode", "fixed", "--ridge-alpha", "0.5"),
            *("--ridge-alphas", "0", "2.5", "--ridge-fractions", "0.5", "1"),
            *("--ridge-percentile", "80", "--encoding-mode", "absolute"),
            *("--skip-stage", "reliability", "--no-surface-maps"),
            *("--no-rt-in-hrf-selection", "--n-jobs", "2", "--block-size", "64"),
            *("--max-grayordinates", "100", "--existing-results", "overwrite"),
            *("--surface-mesh", "left=l.gii", "--surface-mesh", "right=r.gii"),
        )
    )
    settings = cli.settings_from_args(args)
    tokens = shlex.split(report.command_line(settings))
    assert tokens[:2] == ["boldtailor", "run"]
    again = cli.settings_from_args(cli.build_parser().parse_args(tokens[1:]))
    assert again == settings


def test_categorical_modulator_flag_round_trips(four_runs):
    """Verify categorical modulator flag round trips."""
    root, _ = four_runs
    args = cli.build_parser().parse_args(
        _argv(root, "--modulator", "trial_type:categorical,reference=1,indicator")
    )
    settings = cli.settings_from_args(args)
    assert settings.modulators == (
        Modulator("trial_type", kind="categorical", reference="1", missing="indicator"),
    )
    again = cli.settings_from_args(
        cli.build_parser().parse_args(shlex.split(report.command_line(settings))[1:])
    )
    assert again == settings


def test_skipping_a_stage_also_skips_the_stages_that_require_it(four_runs):
    """Verify skipping a stage also skips the stages that require it."""
    root, _ = four_runs
    args = cli.build_parser().parse_args(_argv(root, "--skip-stage", "betas"))
    assert cli.settings_from_args(args).stages == frozenset({"glms", "reliability"})


def test_settings_stay_strict_about_stage_requirements(four_runs):
    """Verify settings stay strict about stage requirements."""
    from boldtailor.workflow.settings import WorkflowSettings

    root, _ = four_runs
    with pytest.raises(ValueError, match="summaries requires stage betas"):
        WorkflowSettings(
            bids_dir=root,
            subject="sub-07",
            session="ses-nsd10",
            task="nsdcore",
            stages=frozenset({"glms", "summaries"}),
        )


def test_overwrite_into_the_fmriprep_directory_is_refused(four_runs, capsys):
    """Verify overwrite into the fmriprep directory is refused."""
    root, prep = four_runs
    bold = sorted(prep.rglob("*_bold.dtseries.nii"))
    argv = _argv(root, "--output-dir", str(prep), "--existing-results", "overwrite")
    assert cli.main([*argv, "--hrf-library", "canonical", "--ridge-mode", "off"]) == 1
    assert "output_dir" in capsys.readouterr().err
    assert bold and all(p.exists() for p in bold)


def test_dry_run_with_string_trial_type_expands_indicators(four_runs, capsys):
    """Verify dry run with string trial type expands indicators."""
    from tests.workflow.synthetic_bids import face_house_events, rewrite_events

    root, _ = four_runs
    rewrite_events(root, face_house_events)
    argv = _argv(root, "--dry-run", "--hrf-library", "canonical", "--ridge-mode", "off")
    assert cli.main(argv) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["task_model"]["regressors"][-1:] == ["trial_type[house]"]
    assert plan["task_model"]["modulators"][0]["levels"] == ["face", "house"]
    assert "trial_type is not binary 0/1; not used as a modulator" not in plan["notes"]


def test_no_modulators_fits_a_task_only_model(four_runs, capsys):
    """Verify no modulators fits a task only model."""
    root, _ = four_runs
    argv = _argv(root, "--dry-run", "--hrf-library", "canonical", "--ridge-mode", "off")
    assert cli.main([*argv, "--no-modulators"]) == 0
    assert json.loads(capsys.readouterr().out)["task_model"]["regressors"] == ["task"]
    args = cli.build_parser().parse_args(_argv(root, "--no-modulators"))
    settings = cli.settings_from_args(args)
    assert settings.modulators == ()
    tokens = shlex.split(report.command_line(settings))
    assert "--no-modulators" in tokens
    assert cli.settings_from_args(cli.build_parser().parse_args(tokens[1:])) == settings


def test_no_modulators_excludes_modulator(four_runs, capsys):
    """Verify no modulators excludes modulator."""
    root, _ = four_runs
    argv = _argv(root, "--no-modulators", "--modulator", "trial_type", "--dry-run")
    assert cli.main(argv) == 1
    assert len(capsys.readouterr().err.strip().splitlines()) == 1


def _quick(root, tmp_path, *extra):
    return _argv(
        root,
        *("--output-dir", str(tmp_path / "out"), "--hrf-library", "canonical"),
        *("--ridge-mode", "off", "--n-jobs", "1", "--block-size", "2"),
        "--no-surface-maps",
        *extra,
    )


def test_malformed_confounds_exit_two(four_runs, tmp_path, capsys):
    """Verify malformed confounds exit two."""
    import pandas as pd

    root, prep = four_runs
    path = next(prep.rglob("*run-02*confounds_timeseries.tsv"))
    pd.read_csv(path, sep="\t").drop(columns="cosine00").to_csv(
        path, sep="\t", index=False
    )
    assert cli.main(_quick(root, tmp_path, "--dry-run")) == 2
    assert "cosine" in capsys.readouterr().err
    assert cli.main(_quick(root, tmp_path)) == 2
    assert "cosine" in capsys.readouterr().err


def test_errors_during_fitting_propagate_with_a_traceback(
    four_runs, tmp_path, monkeypatch
):
    """Verify errors during fitting propagate with a traceback."""
    from boldtailor.workflow import run as workflow_run

    def fail(*args, **kwargs):
        raise ValueError("numerical failure inside fitting")

    monkeypatch.setattr(workflow_run.analysis, "fit_glms", fail)
    with pytest.raises(ValueError, match="numerical failure inside fitting"):
        cli.main(_quick(root=four_runs[0], tmp_path=tmp_path))


def _boldtailor_info(caplog):
    return [
        r
        for r in caplog.records
        if r.name.startswith("boldtailor") and r.levelno == logging.INFO
    ]


def test_run_logs_progress_unless_quiet(four_runs, tmp_path, caplog):
    """Verify run logs progress unless quiet."""
    root, _ = four_runs
    assert cli.main(_quick(root, tmp_path, "--skip-stage", "betas")) == 0
    assert _boldtailor_info(caplog)
    caplog.clear()
    quiet = _quick(root, tmp_path, "--skip-stage", "betas", "--quiet")
    assert cli.main([*quiet, "--existing-results", "overwrite"]) == 0
    assert not _boldtailor_info(caplog)


def test_missing_surface_mesh_exits_two(four_runs, tmp_path, capsys):
    """Verify missing surface mesh exits two."""
    root, _ = four_runs
    argv = [a for a in _quick(root, tmp_path) if a != "--no-surface-maps"]
    mesh = ("--surface-mesh", f"left={tmp_path / 'l.gii'}")
    assert cli.main([*argv, *mesh, "--surface-mesh", f"right={tmp_path}/r.gii"]) == 2
    assert "l.gii" in capsys.readouterr().err


@pytest.fixture
def two_sessions(four_runs):
    from tests.workflow.synthetic_bids import copy_session

    root, prep = four_runs
    copy_session(root, prep, "ses-nsd11")
    return root, prep


def _sessions_argv(root, tmp_path, sessions, *extra):
    argv = _quick(root, tmp_path, "--skip-stage", "betas", *extra)
    at = argv.index("--session")
    return [*argv[:at], "--session", *sessions, *argv[at + 2 :]]


def _report(tmp_path, session):
    return tmp_path / "out" / f"sub-07_{session}_task-nsdcore_report.html"


def test_session_flag_takes_several_sessions_in_sorted_order(two_sessions, tmp_path):
    """Verify session flag takes several sessions in sorted order."""
    root, _ = two_sessions
    argv = _sessions_argv(root, tmp_path, ["ses-nsd11", "ses-nsd10"])
    args = cli.build_parser().parse_args(argv)
    assert cli.sessions_from_args(args) == ("ses-nsd10", "ses-nsd11")
    assert cli.settings_from_args(args, "ses-nsd11").session == "ses-nsd11"


def test_one_session_still_builds_its_settings(four_runs):
    """Verify one session still builds its settings."""
    root, _ = four_runs
    args = cli.build_parser().parse_args(_argv(root))
    assert cli.sessions_from_args(args) == ("ses-nsd10",)
    assert cli.settings_from_args(args).session == "ses-nsd10"


def test_repeated_session_exits_one(two_sessions, tmp_path, capsys):
    """Verify repeated session exits one."""
    root, _ = two_sessions
    argv = _sessions_argv(root, tmp_path, ["ses-nsd10", "ses-nsd10"])
    assert cli.main(argv) == 1
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "ses-nsd10" in err[0] and "more than once" in err[0]


def test_each_session_runs_separately(two_sessions, tmp_path, capsys):
    """Verify each session runs separately."""
    root, _ = two_sessions
    assert cli.main(_sessions_argv(root, tmp_path, ["ses-nsd11", "ses-nsd10"])) == 0
    for session in ("ses-nsd10", "ses-nsd11"):
        assert _report(tmp_path, session).is_file()
        assert (tmp_path / "out" / "sub-07" / session / "func").is_dir()
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0].startswith("ses-nsd10: wrote ")
    assert lines[0].endswith(str(_report(tmp_path, "ses-nsd10")))
    assert lines[1].startswith("ses-nsd11: wrote ")
    assert lines[-1] == "ran 2 sessions of sub-07 task-nsdcore: ses-nsd10, ses-nsd11"


def test_each_report_names_only_its_own_session(two_sessions, tmp_path):
    """Verify each report names only its own session."""
    root, _ = two_sessions
    assert cli.main(_sessions_argv(root, tmp_path, ["ses-nsd10", "ses-nsd11"])) == 0
    page = _report(tmp_path, "ses-nsd11").read_text()
    assert "sub-07 ses-nsd11 task-nsdcore" in page
    assert "ses-nsd10" not in page


def test_input_problem_in_any_session_stops_before_fitting(
    two_sessions, tmp_path, capsys
):
    """Verify input problem in any session stops before fitting."""
    import pandas as pd

    root, prep = two_sessions
    path = next((prep / "sub-07/ses-nsd11").rglob("*run-02*confounds_timeseries.tsv"))
    pd.read_csv(path, sep="\t").drop(columns="cosine00").to_csv(
        path, sep="\t", index=False
    )
    assert cli.main(_sessions_argv(root, tmp_path, ["ses-nsd10", "ses-nsd11"])) == 2
    err = capsys.readouterr().err
    assert "ses-nsd11" in err and "cosine" in err
    assert not _report(tmp_path, "ses-nsd10").exists()


def test_unknown_session_exits_two_before_fitting(two_sessions, tmp_path, capsys):
    """Verify unknown session exits two before fitting."""
    root, _ = two_sessions
    assert cli.main(_sessions_argv(root, tmp_path, ["ses-nsd10", "ses-nsd99"])) == 2
    assert "ses-nsd99" in capsys.readouterr().err
    assert not _report(tmp_path, "ses-nsd10").exists()


def test_existing_outputs_in_any_session_stop_before_fitting(
    two_sessions, tmp_path, capsys
):
    """Verify existing outputs in any session stop before fitting."""
    root, _ = two_sessions
    assert cli.main(_sessions_argv(root, tmp_path, ["ses-nsd11"])) == 0
    capsys.readouterr()
    assert cli.main(_sessions_argv(root, tmp_path, ["ses-nsd10", "ses-nsd11"])) == 1
    err = capsys.readouterr().err
    assert "ses-nsd11" in err and "existing_results" in err
    assert not _report(tmp_path, "ses-nsd10").exists()


def test_dry_run_prints_a_plan_per_session(two_sessions, tmp_path, capsys):
    """Verify dry run prints a plan per session."""
    root, _ = two_sessions
    argv = _sessions_argv(root, tmp_path, ["ses-nsd11", "ses-nsd10"], "--dry-run")
    assert cli.main(argv) == 0
    plans = json.loads(capsys.readouterr().out)
    assert [p["session"] for p in plans] == ["ses-nsd10", "ses-nsd11"]
    assert all(p["problems"] == [] and "run-04" in p["runs"] for p in plans)
    assert not _report(tmp_path, "ses-nsd10").exists()


def test_dry_run_reports_a_later_sessions_problem(two_sessions, tmp_path, capsys):
    """Verify dry run reports a later sessions problem."""
    root, _ = two_sessions
    assert cli.main(_sessions_argv(root, tmp_path, ["ses-nsd11"])) == 0
    capsys.readouterr()
    argv = _sessions_argv(root, tmp_path, ["ses-nsd10", "ses-nsd11"], "--dry-run")
    assert cli.main(argv) == 1
    captured = capsys.readouterr()
    plans = json.loads(captured.out)
    assert plans[0]["problems"] == []
    assert plans[1]["problems"][0]["kind"] == "existing_results"
    assert "ses-nsd11" in captured.err


def test_event_scaling_options_reach_settings(four_runs):
    """--event-scaling and --reference-duration become workflow settings."""
    root, _ = four_runs
    defaults = cli.settings_from_args(cli.build_parser().parse_args(_argv(root)))
    assert (defaults.event_scaling, defaults.reference_duration) == (
        "time_on_task",
        None,
    )
    args = cli.build_parser().parse_args(_argv(root, "--reference-duration", "1.5"))
    assert cli.settings_from_args(args).reference_duration == 1.5
    args = cli.build_parser().parse_args(_argv(root, "--event-scaling", "peak"))
    assert cli.settings_from_args(args).event_scaling == "peak"


@pytest.mark.parametrize("rt_model", ["ConsDurNoRT", "ConsDurRTMod", "ConsDurRTDur"])
def test_rt_model_flag_round_trips_through_the_command_line(four_runs, rt_model):
    """Verify --rt-model sets the RT model and the reported command restores it."""
    root, _ = four_runs
    args = cli.build_parser().parse_args(_argv(root, "--rt-model", rt_model))
    settings = cli.settings_from_args(args)
    assert settings.rt_model == rt_model and settings.modulators is None
    tokens = shlex.split(report.command_line(settings))
    assert tokens[tokens.index("--rt-model") + 1] == rt_model
    again = cli.settings_from_args(cli.build_parser().parse_args(tokens[1:]))
    assert again == settings


def test_default_command_line_has_no_rt_model_flag(four_runs):
    """Verify the reported command omits --rt-model when detection is automatic."""
    root, _ = four_runs
    settings = cli.settings_from_args(cli.build_parser().parse_args(_argv(root)))
    assert "--rt-model" not in shlex.split(report.command_line(settings))


@pytest.mark.parametrize("extra", [("--modulator", "trial_type"), ("--no-modulators",)])
def test_rt_model_flag_excludes_explicit_modulators(four_runs, capsys, extra):
    """Verify --rt-model cannot be combined with --modulator or --no-modulators."""
    root, _ = four_runs
    argv = _argv(root, "--rt-model", "ConsDurRTDur", *extra, "--dry-run")
    assert cli.main(argv) == 1
    assert "not allowed with" in capsys.readouterr().err


def test_duration_modulator_flag_round_trips(four_runs):
    """Verify a duration modulator survives the parser and the reported command."""
    root, _ = four_runs
    args = cli.build_parser().parse_args(
        _argv(root, "--modulator", "response_time:duration,indicator")
    )
    settings = cli.settings_from_args(args)
    assert settings.modulators == (
        Modulator("response_time", kind="duration", missing="indicator"),
    )
    tokens = shlex.split(report.command_line(settings))
    again = cli.settings_from_args(cli.build_parser().parse_args(tokens[1:]))
    assert again == settings
