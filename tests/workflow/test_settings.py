"""WorkflowSettings: defaults, derived paths, validation, round trip."""

from pathlib import Path

import pytest

from boldtailor.hrf_library import default_hrf_library
from boldtailor.model import Modulator
from boldtailor.workflow.report import modulator_text
from boldtailor.workflow.settings import (
    WorkflowSettings,
    parse_modulator,
    resolve_fmriprep_dir,
)


@pytest.fixture
def bids(tmp_path):
    root = tmp_path / "bids"
    (root / "derivatives" / "fmriprep-25.2.5").mkdir(parents=True)
    return root


def required(bids, **kwargs):
    identity = dict(subject="sub-07", session="ses-nsd10", task="nsdcore")
    return WorkflowSettings(bids_dir=bids, **{**identity, **kwargs})


def test_defaults_derive_fmriprep_and_output_directories(bids):
    """Verify defaults derive fmriprep and output directories."""
    settings = required(bids)
    assert settings.fmriprep_dir == bids / "derivatives" / "fmriprep-25.2.5"
    assert settings.output_name() == "boldtailor_hrf-default512s0_ridge-fractionalcv"
    assert settings.output_dir == bids / "derivatives" / settings.output_name()
    assert settings.stem == "sub-07/ses-nsd10/func/sub-07_ses-nsd10_task-nsdcore"
    assert settings.space_entity == "space-fsLR_den-91k"
    assert settings.stages == frozenset({"glms", "reliability", "betas", "summaries"})


@pytest.mark.parametrize(
    "kwargs, name",
    [
        (
            dict(hrf_library="sobol", hrf_n_samples=8, hrf_seed=3, ridge_mode="cv"),
            "boldtailor_hrf-sobol8s3_ridge-cv",
        ),
        (
            dict(hrf_library="expanded", ridge_mode="fixed", ridge_alpha=0.1),
            "boldtailor_hrf-expanded_ridge-fixed0.1",
        ),
        (
            dict(hrf_library="canonical", ridge_mode="off"),
            "boldtailor_hrf-canonical_ridge-off",
        ),
    ],
)
def test_output_name_encodes_library_and_ridge_mode(bids, kwargs, name):
    """Verify output name encodes library and ridge mode."""
    assert required(bids, **kwargs).output_name() == name


def test_explicit_paths_are_expanded_and_kept(bids, tmp_path, monkeypatch):
    """Expand tilde-prefixed directory and surface-mesh paths to absolute paths."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    settings = required(
        Path("~/bids"),
        fmriprep_dir=Path("~/bids/derivatives/fmriprep-25.2.5"),
        output_dir=Path("~/elsewhere"),
        surface_meshes={
            "left": Path("~/meshes/L.surf.gii"),
            "right": Path("~/meshes/R.surf.gii"),
        },
    )
    assert settings.bids_dir == bids
    assert settings.fmriprep_dir == bids / "derivatives" / "fmriprep-25.2.5"
    assert settings.output_dir == tmp_path / "elsewhere"
    assert settings.surface_meshes == {
        "left": tmp_path / "meshes" / "L.surf.gii",
        "right": tmp_path / "meshes" / "R.surf.gii",
    }


def test_fmriprep_resolution_requires_a_unique_directory(tmp_path):
    """Verify fmriprep resolution requires a unique directory."""
    root = tmp_path / "bids"
    (root / "derivatives").mkdir(parents=True)
    with pytest.raises(ValueError, match="no derivatives/fmriprep"):
        resolve_fmriprep_dir(root)
    (root / "derivatives" / "fmriprep-24.0").mkdir()
    assert resolve_fmriprep_dir(root) == root / "derivatives" / "fmriprep-24.0"
    (root / "derivatives" / "fmriprep-25.2.5").mkdir()
    with pytest.raises(ValueError, match="fmriprep-24.0.*fmriprep-25.2.5"):
        resolve_fmriprep_dir(root)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(space="MNI152NLin2009cAsym"), "space"),
        (dict(hrf_library="grid"), "hrf_library"),
        (dict(ridge_mode="lasso"), "ridge_mode"),
        (dict(ridge_mode="fixed", ridge_alpha=0.0), "ridge_alpha"),
        (dict(ridge_percentile=101), "ridge_percentile"),
        (dict(encoding_mode="pooled"), "encoding_mode"),
        (dict(stages=frozenset({"betas"})), "betas.*glms"),
        (dict(stages=frozenset({"glms", "summaries"})), "summaries.*betas"),
        (dict(stages=frozenset({"plots"})), "stages"),
        (dict(n_jobs=0), "n_jobs"),
        (dict(block_size=0), "block_size"),
        (dict(max_grayordinates=0), "max_grayordinates"),
        (dict(existing_results="reuse"), "existing_results"),
        (dict(hrf_n_samples=12), "power of two"),
        (dict(subject="07"), "subject"),
        (dict(session="nsd10"), "session"),
        (dict(task="nsd core"), "task"),
    ],
)
def test_invalid_settings_name_the_field(bids, kwargs, message):
    """Verify invalid settings name the field."""
    with pytest.raises(ValueError, match=message):
        required(bids, **kwargs)


def test_missing_bids_dir_is_an_error(tmp_path):
    """Verify missing BIDS dir is an error."""
    with pytest.raises(ValueError, match="bids_dir"):
        WorkflowSettings(
            bids_dir=tmp_path / "nope", subject="sub-01", session="ses-01", task="t"
        )


@pytest.mark.parametrize(
    "text, expected",
    [
        ("trial_type", Modulator("trial_type")),
        ("response_time:indicator", Modulator("response_time", missing="indicator")),
        ("trial_type:categorical", Modulator("trial_type", kind="categorical")),
        (
            "trial_type:categorical,reference=face",
            Modulator("trial_type", kind="categorical", reference="face"),
        ),
        (
            "c:categorical,reference=a=b",
            Modulator("c", kind="categorical", reference="a=b"),
        ),
        (
            "cond:indicator,categorical",
            Modulator("cond", kind="categorical", missing="indicator"),
        ),
        ("response_time:duration", Modulator("response_time", kind="duration")),
        (
            "response_time:duration,indicator",
            Modulator("response_time", kind="duration", missing="indicator"),
        ),
    ],
)
def test_parse_modulator_options(text, expected):
    """Verify parse modulator options."""
    assert parse_modulator(text) == expected


@pytest.mark.parametrize(
    "bad",
    [
        "",
        ":indicator",
        "rt:centered",
        "rt:indicator,indicator",
        "rt:reference=a",
        "rt:categorical,reference=",
        "rt:a:b",
        "rt:indicator,",
        "rt:duration,categorical",
        "rt:duration=1",
    ],
)
def test_parse_modulator_rejects_bad_options(bad):
    """Verify parse modulator rejects bad options."""
    with pytest.raises(ValueError, match="modulator"):
        parse_modulator(bad)


@pytest.mark.parametrize("level", ["a,b", "a:b"])
def test_modulator_text_rejects_unexpressible_reference(level):
    """Verify modulator text rejects unexpressible reference."""
    mod = Modulator("cond", kind="categorical", reference=level)
    with pytest.raises(ValueError, match="modulator reference"):
        modulator_text(mod)


@pytest.mark.parametrize(
    "mod",
    [
        Modulator("c", kind="categorical", reference="a,b"),
        Modulator("c", kind="categorical", reference="a:b"),
        Modulator("a:b"),
    ],
)
def test_settings_reject_unexpressible_modulators(bids, mod):
    """Verify settings reject modulators the CLI cannot express."""
    with pytest.raises(ValueError, match="modulators"):
        required(bids, modulators=(mod,))


@pytest.mark.parametrize(
    "mod",
    [
        Modulator("rt"),
        Modulator("rt", missing="indicator"),
        Modulator("cond", kind="categorical", reference="face", missing="indicator"),
        Modulator("rt", kind="duration"),
        Modulator("rt", kind="duration", missing="indicator"),
    ],
)
def test_modulator_text_inverts_parse_modulator(mod):
    """Verify modulator text inverts parse modulator."""
    assert parse_modulator(modulator_text(mod)) == mod


def test_round_trip_through_dict_and_library_builder(bids):
    """Verify round trip through dict and library builder."""
    settings = required(
        bids,
        modulators=(Modulator("response_time", missing="indicator"),),
        hrf_n_samples=8,
        stages=frozenset({"glms"}),
    )
    values = settings.to_dict()
    assert values["modulators"] == [
        {"column": "response_time", "missing": "indicator", "kind": "numeric"}
    ]
    assert values["stages"] == ["glms"]
    assert WorkflowSettings.from_dict(values) == settings
    assert (
        settings.build_library().fingerprint
        == default_hrf_library(8, seed=0).fingerprint
    )
    assert len(required(bids, hrf_library="canonical").build_library().candidates) == 1


@pytest.mark.parametrize(
    "where",
    [
        lambda bids, prep: prep,
        lambda bids, prep: prep / "boldtailor",
        lambda bids, prep: bids / "derivatives",
        lambda bids, prep: bids,
    ],
    ids=["fmriprep", "inside-fmriprep", "contains-fmriprep", "bids"],
)
def test_output_dir_may_not_overlap_the_inputs(bids, where):
    """Verify output dir may not overlap the inputs."""
    prep = bids / "derivatives" / "fmriprep-25.2.5"
    with pytest.raises(ValueError, match="output_dir"):
        required(bids, output_dir=where(bids, prep))


def test_output_dir_overlap_is_checked_on_resolved_paths(bids):
    """Verify output dir overlap is checked on resolved paths."""
    alias = bids.parent / "alias"
    alias.symlink_to(bids / "derivatives" / "fmriprep-25.2.5")
    with pytest.raises(ValueError, match="output_dir"):
        required(bids, output_dir=alias)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(ridge_fractions=()),
        dict(ridge_fractions=(0.5, 0.5)),
        dict(ridge_fractions=(0.0, 1.0)),
        dict(ridge_fractions=(0.5, 1.5)),
        dict(ridge_fractions=(float("nan"),)),
        dict(ridge_alphas=()),
        dict(ridge_alphas=(1.0, 1.0)),
        dict(ridge_alphas=(-1.0, 1.0)),
        dict(ridge_alphas=(float("inf"),)),
    ],
)
def test_ridge_grids_are_validated(bids, kwargs):
    """Verify ridge grids are validated."""
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        required(bids, **kwargs)


def test_settings_reject_resolved_categorical_modulators(bids):
    """Verify settings reject resolved categorical modulators."""
    mod = Modulator("cond", kind="categorical", levels=("a", "b"))
    with pytest.raises(ValueError, match="modulators.*levels.*events"):
        required(bids, modulators=(mod,))


def test_event_scaling_validation_and_to_dict(bids_settings):
    """Scaling settings are checked like the task model and kept in to_dict."""
    assert bids_settings.event_scaling == "time_on_task"
    assert bids_settings.reference_duration is None
    changed = bids_settings.replace(reference_duration=2.0)
    assert changed.to_dict()["reference_duration"] == 2.0
    assert changed != bids_settings
    with pytest.raises(ValueError, match="event_scaling"):
        bids_settings.replace(event_scaling="area")
    with pytest.raises(ValueError, match="time_on_task"):
        bids_settings.replace(event_scaling="peak", reference_duration=2.0)


def test_detect_task_model_carries_scaling():
    """Task detection builds its model with the requested event scaling."""
    import pandas as pd

    from boldtailor.task_detection import detect_task_model

    events = [pd.DataFrame(dict(onset=[1.0, 9.0], duration=[0.4, 1.1]))]
    model = detect_task_model(
        events, event_scaling="time_on_task", reference_duration=1.0
    )
    assert (model.event_scaling, model.reference_duration) == ("time_on_task", 1.0)
    assert detect_task_model(events, event_scaling="peak").event_scaling == "peak"


@pytest.mark.parametrize("rt_model", ["ConsDurNoRT", "ConsDurRTMod", "ConsDurRTDur"])
def test_rt_model_round_trips_and_feeds_task_detection(bids, rt_model):
    """A Mumford RT model name is kept, serialized, and passed to task detection."""
    settings = required(bids, rt_model=rt_model, reference_duration=3.0)
    assert settings.rt_model == rt_model
    assert settings.to_dict()["rt_model"] == rt_model
    assert WorkflowSettings.from_dict(settings.to_dict()) == settings
    assert settings.task_model_options() == dict(
        rt_model=rt_model, event_scaling="time_on_task", reference_duration=3.0
    )


@pytest.mark.parametrize("rt_model", ["RTDur", "duration", 3])
def test_settings_reject_unknown_rt_models(bids, rt_model):
    """Verify settings reject RT model names the workflow does not support."""
    with pytest.raises(ValueError, match="rt_model must be one of"):
        required(bids, rt_model=rt_model)


@pytest.mark.parametrize("modulators", [(), (Modulator("response_time"),)])
def test_settings_reject_rt_model_with_modulators(bids, modulators):
    """Verify an RT model cannot be combined with an explicit modulator list."""
    with pytest.raises(ValueError, match="rt_model.*modulators"):
        required(bids, rt_model="ConsDurRTDur", modulators=modulators)


def test_rt_duration_rejects_peak_scaling(bids):
    """Verify ConsDurRTDur is refused under peak scaling before any data are read."""
    with pytest.raises(ValueError, match="time_on_task"):
        required(bids, rt_model="ConsDurRTDur", event_scaling="peak")
