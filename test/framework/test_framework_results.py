from __future__ import annotations

import copy

import pandas as pd
import pytest

opensim = pytest.importorskip("opensim")

from opensim_frameworks import Framework

from test_framework_couplings import make_pair


def recorded_pair(count: int = 4) -> Framework:
    framework = make_pair()
    for index in range(count):
        framework.record_state(0.1 * index)
    return framework


def table(count: int = 4) -> pd.DataFrame:
    return pd.DataFrame({"time_s": [0.1 * i for i in range(count)], "value": [i / 3 for i in range(count)]})


def test_result_tables_start_empty():
    framework = recorded_pair()
    assert framework.forces is None
    assert framework.muscle_activations is None


def test_result_tables_are_validated_and_stored_as_copies():
    framework = recorded_pair()
    framework.forces = table()
    stored = framework.forces
    stored.loc[0, "value"] = 99.0
    assert framework.forces.loc[0, "value"] == 0.0
    with pytest.raises(ValueError, match="one row per recorded state"):
        framework.forces = table(3)
    with pytest.raises(TypeError):
        framework.muscle_activations = [1, 2, 3, 4]
    framework.forces = None
    assert framework.forces is None


def test_result_tables_follow_copies_and_are_dropped_with_the_states():
    framework = recorded_pair()
    framework.forces = table()
    framework.muscle_activations = table()
    assert copy.copy(framework).forces.equals(framework.forces)
    assert copy.deepcopy(framework).muscle_activations.equals(framework.muscle_activations)
    framework.set_gravity((0.0, -1.0, 0.0))  # rebuilds the snapshot: no states left
    assert framework.forces is None and framework.muscle_activations is None


def test_result_tables_are_saved_in_and_loaded_from_the_osf(tmp_path):
    framework = recorded_pair()
    framework.forces = table()
    framework.muscle_activations = table().assign(extra=1.5)
    destination = framework.to_osf(tmp_path / "results.osf")

    loaded = Framework.from_osf(destination)
    pd.testing.assert_frame_equal(loaded.forces, framework.forces)
    pd.testing.assert_frame_equal(loaded.muscle_activations, framework.muscle_activations)

    plain = recorded_pair()
    loaded_plain = Framework.from_osf(plain.to_osf(tmp_path / "plain.osf"))
    assert loaded_plain.forces is None and loaded_plain.muscle_activations is None


def test_framework_clear_states_drops_states_and_result_tables():
    framework = recorded_pair()
    framework.forces = table()
    framework.clear_states()
    assert framework.state_times == ()
    assert framework.forces is None and framework.muscle_activations is None
    assert all(t.getSize() == 0 for t in framework.states_trajectories.values())
    assert set(framework) == {"a", "b"}  # the models are kept
    framework.record_state(0.0)  # and it can record again
    assert framework.state_times == (0.0,)


def test_model_clear_states_resets_the_state_and_the_attached_trajectory():
    framework = make_pair()
    model = framework.a
    coordinate = model.getCoordinateSet().get("a_q")
    coordinate.setValue(model.state, 0.5)
    object.__setattr__(model, "_osf_trajectory", opensim.StatesTrajectory())
    model.clear_states()
    assert model._osf_trajectory is None
    assert coordinate.getValue(model.state) == pytest.approx(coordinate.getDefaultValue())
