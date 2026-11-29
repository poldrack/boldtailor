"""Task-model detection from event tables, independent of the BIDS workflow."""

import subprocess
import sys

import pandas as pd
import pytest

from boldtailor.model import Modulator, TaskModel
from boldtailor.task_detection import (
    TRIAL_TYPE_NOTE,
    detect_task_model,
    task_model_notes,
)

TT = Modulator("trial_type", kind="categorical", levels=("0", "1"))


@pytest.fixture
def events():
    return pd.DataFrame(
        {
            "onset": [8.0, 22.0, 38.0, 60.0, 90.0, 112.0],
            "duration": [3.0] * 6,
            "trial_type": [0, 1, 0, 1, 1, 0],
            "response_time": [0.5, 1.0, 2.5, 1.5, 3.0, 0.5],
        }
    )


def test_detection_uses_rt_and_categorical_trial_type(events):
    """Verify detection uses response-time and categorical trial type."""
    model = detect_task_model([events, events])
    assert model == TaskModel((Modulator("response_time", missing="indicator"), TT))
    assert model.regressor_names == ("task", "response_time", "trial_type[1]")
    without_rt = detect_task_model([events.drop(columns="response_time"), events])
    assert without_rt == TaskModel((TT,))
    assert detect_task_model([events[["onset", "duration"]]]) == TaskModel()


def test_string_and_mixed_dtype_trial_types_become_one_level_set(events):
    """Verify string and mixed dtype trial types become one level set."""
    words = events.assign(trial_type=["face", "house", "scrambled"] * 2)
    model = detect_task_model([words, words])
    assert model.regressor_names[-2:] == ("trial_type[house]", "trial_type[scrambled]")
    as_text = events.assign(trial_type=events.trial_type.astype(str))
    assert detect_task_model([events, as_text]).regressor_names[-1] == "trial_type[1]"


def test_single_level_trial_type_is_left_out_with_a_note(events):
    """Verify single level trial type is left out with a note."""
    flat = events.assign(trial_type="face")
    assert detect_task_model([flat]).regressor_names == ("task", "response_time")
    assert task_model_notes([flat]) == [TRIAL_TYPE_NOTE]


def test_explicit_categorical_resolves_levels_and_checks_reference(events):
    """Verify explicit categorical resolves levels and checks reference."""
    wanted = (Modulator("trial_type", kind="categorical", reference="1"),)
    assert detect_task_model([events, events], wanted).regressor_names == (
        "task",
        "trial_type[0]",
    )
    bad = (Modulator("trial_type", kind="categorical", reference="7"),)
    with pytest.raises(ValueError, match="trial_type.*7"):
        detect_task_model([events], bad)


def test_explicit_modulators_must_exist_in_every_run(events):
    """Verify explicit modulators must exist in every run."""
    wanted = (Modulator("stimulus_id"),)
    with pytest.raises(ValueError, match="run 2.*stimulus_id"):
        detect_task_model([events.assign(stimulus_id=1), events], wanted)
    assert detect_task_model([events.assign(stimulus_id=1)] * 2, wanted) == TaskModel(
        wanted
    )


def test_explicit_modulator_errors_name_the_labelled_run(events):
    """Verify explicit modulator errors name the labelled run."""
    wanted = (Modulator("stimulus_id"),)
    with pytest.raises(ValueError, match="run-02.*stimulus_id"):
        detect_task_model(
            [events.assign(stimulus_id=1), events], wanted, labels=["run-01", "run-02"]
        )


def test_detection_takes_any_multilevel_trial_type_without_a_note(events):
    """Verify detection takes any multilevel trial type without a note."""
    for values in (["face", "house"] * 3, [0, 1, 2, 0, 1, 2]):
        tables = [events, events.assign(trial_type=values)]
        assert detect_task_model(tables).modulators[-1].kind == "categorical"
        assert task_model_notes(tables) == []


def test_detection_keeps_binary_trial_type_written_as_text(events):
    """Verify detection keeps binary trial type written as text."""
    text = events.assign(trial_type=events.trial_type.astype(str))
    assert TT in detect_task_model([text]).modulators
    assert task_model_notes([text]) == []


def test_notes_are_only_for_automatic_detection(events):
    """Verify notes are only for automatic detection."""
    strings = events.assign(trial_type=["face", "house"] * 3)
    assert task_model_notes([strings], modulators=()) == []
    assert task_model_notes([strings], modulators=(Modulator("x"),)) == []


def test_no_modulators_means_a_task_only_model(events):
    """Verify no modulators means a task only model."""
    assert detect_task_model([events], ()) == TaskModel()


def test_core_detection_does_not_import_the_workflow():
    """Verify core detection does not import the workflow."""
    code = (
        "import sys, boldtailor.task_detection; "
        "sys.exit(any(m.startswith('boldtailor.workflow') for m in sys.modules))"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


RT_INDICATOR = dict(missing="indicator")


@pytest.mark.parametrize(
    "rt_model, rt_modulators",
    [
        ("ConsDurNoRT", ()),
        ("ConsDurRTMod", (Modulator("response_time", **RT_INDICATOR),)),
        (
            "ConsDurRTDur",
            (Modulator("response_time", kind="duration", **RT_INDICATOR),),
        ),
    ],
)
def test_rt_model_names_choose_how_response_time_enters(
    events, rt_model, rt_modulators
):
    """Each Mumford RT model gives its RT modulator and keeps the detected trial type."""
    model = detect_task_model([events, events], rt_model=rt_model)
    assert model == TaskModel((*rt_modulators, TT))


def test_rt_duration_model_adds_the_duration_regressor(events):
    """ConsDurRTDur names an RT-duration regressor beside the constant-duration task."""
    model = detect_task_model([events], rt_model="ConsDurRTDur")
    assert model.regressor_names == ("task", "response_time_duration", "trial_type[1]")


@pytest.mark.parametrize("rt_model", ["ConsDurRTMod", "ConsDurRTDur"])
def test_rt_models_need_response_time_in_every_run(events, rt_model):
    """An RT model without response_time in some run is an error, not a silent drop."""
    tables = [events, events.drop(columns="response_time")]
    with pytest.raises(ValueError, match="response_time"):
        detect_task_model(tables, rt_model=rt_model)


def test_rt_model_without_rt_ignores_a_missing_response_time_column(events):
    """ConsDurNoRT never reads response_time, so the column may be absent."""
    model = detect_task_model(
        [events.drop(columns="response_time")], rt_model="ConsDurNoRT"
    )
    assert model == TaskModel((TT,))


@pytest.mark.parametrize("rt_model", ["RTDur", "duration", "consdurrtdur", 1])
def test_unknown_rt_model_names_are_rejected(events, rt_model):
    """Only the supported Mumford names are accepted; RTDur is not a workflow model."""
    with pytest.raises(ValueError, match="rt_model must be one of"):
        detect_task_model([events], rt_model=rt_model)


@pytest.mark.parametrize("modulators", [(), (Modulator("response_time"),)])
def test_rt_model_and_explicit_modulators_are_exclusive(events, modulators):
    """An RT model replaces detection, so it cannot be combined with explicit modulators."""
    with pytest.raises(ValueError, match="rt_model.*modulators"):
        detect_task_model([events], modulators, rt_model="ConsDurRTDur")


def test_rt_duration_model_requires_time_on_task_scaling(events):
    """Duration modulators need time-on-task scaling, so peak scaling is refused."""
    with pytest.raises(ValueError, match="time_on_task"):
        detect_task_model([events], rt_model="ConsDurRTDur", event_scaling="peak")
