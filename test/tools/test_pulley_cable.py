import pytest

from opensim_frameworks import Cable, Pulley, Tool
from opensim_frameworks.tools.cable import DEFAULT_CABLE_STIFFNESS_N_M, opensim


def test_tool_is_package_level_abstraction_not_an_opensim_model():
    assert Tool.__module__ == "opensim_frameworks.tools.tool"
    assert not issubclass(Tool, opensim.Model)
    assert Cable.__module__ == "opensim_frameworks.tools.cable"
    assert Pulley.__module__ == "opensim_frameworks.tools.pulley"


def test_pulley_is_tool_and_cable_builds_elastic_wrapped_path():
    model = opensim.Model()
    pulley = Pulley(
        radius_m=0.05,
        width_m=0.02,
        cable_in_deg=135,
        cable_out_deg=45,
        name="pulley",
    )
    assert isinstance(pulley, Tool)
    pulley.add_to_model(model)

    cable = Cable(
        "cable",
        model.getGround(),
        (-0.2, 0.03, 0),
        model.getGround(),
        (0.2, 0.03, 0),
        (pulley,),
    )
    spring = cable.add_to_model(model)
    state = model.initSystem()
    model.realizePosition(state)

    assert spring.getStiffness() == DEFAULT_CABLE_STIFFNESS_N_M
    assert cable.resting_length_m == pytest.approx(spring.getLength(state))
    entry, exit = cable.get_pulley_contact_points(pulley, state)
    assert len(entry) == len(exit) == 3
    assert pulley.cable_in_point == pytest.approx(entry)
    assert pulley.cable_out_point == pytest.approx(exit)

    cable.resting_length_m -= 0.0001
    state = model.initSystem()
    model.realizeDynamics(state)
    assert cable.get_tension(state) == pytest.approx(1_000)


def test_cable_rejects_nonzero_mass_and_invalid_stiffness():
    ground = opensim.Model().getGround()
    with pytest.raises(ValueError, match="massless"):
        Cable(
            "cable",
            ground,
            (0, 0, 0),
            ground,
            (1, 0, 0),
            (),
            mass_kg=0.1,
        )
    with pytest.raises(ValueError, match="stiffness_n_m"):
        Cable(
            "cable",
            ground,
            (0, 0, 0),
            ground,
            (1, 0, 0),
            (),
            stiffness_n_m=0,
        )


def test_pulley_validates_dimensions_and_wrap_angles():
    with pytest.raises(ValueError, match="radius_m"):
        Pulley(radius_m=0, width_m=0.02)
    with pytest.raises(ValueError, match="cable_in_deg"):
        Pulley(radius_m=0.05, width_m=0.02, cable_in_deg=float("nan"))


def test_cable_reports_contacts_for_multiple_pulleys():
    model = opensim.Model()
    pulleys = (
        Pulley(
            radius_m=0.2,
            width_m=0.05,
            cable_in_deg=135,
            cable_out_deg=45,
            location_m=(-0.4, 0, 0),
            name="left_pulley",
        ),
        Pulley(
            radius_m=0.2,
            width_m=0.05,
            cable_in_deg=135,
            cable_out_deg=45,
            location_m=(0.4, 0, 0),
            name="right_pulley",
        ),
    )
    for pulley in pulleys:
        pulley.add_to_model(model)

    cable = Cable(
        "multi_pulley_cable",
        model.getGround(),
        (-1, 0.1, 0),
        model.getGround(),
        (1, 0.1, 0),
        pulleys,
    )
    cable.add_to_model(model)
    state = model.initSystem()
    for pulley in pulleys:
        entry, exit = cable.get_pulley_contact_points(pulley, state)
        assert entry[1] > 0
        assert exit[1] > 0
