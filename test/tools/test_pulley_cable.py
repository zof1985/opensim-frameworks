import pytest

from opensim_frameworks import Cable, Equipment, Pulley, Tool
from opensim_frameworks.tools.cable import DEFAULT_CABLE_STIFFNESS_N_M, opensim


class CableEquipment(Equipment):
    def __init__(self):
        opensim.Model.__init__(self)
        self.setName("cable_equipment")
        self.state = self.initSystem()

    def _build(self):
        pass

    def fit_user(self, *args, **kwargs):
        pass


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


def test_pulley_and_cable_explicit_setters_and_copies():
    model = opensim.Model()
    pulley = Pulley(radius_m=0.05, width_m=0.02, name="setter_pulley")
    pulley.set_name("updated_pulley")
    pulley.set_radius_m(0.06)
    pulley.set_width_m(0.03)
    pulley.set_cable_in_deg(120)
    pulley.set_cable_out_deg(20)
    pulley.set_density_kg_m3(1000)
    pulley.set_location_m((0.1, 0.2, 0.3))
    pulley.set_orientation_rad((0.0, 0.0, 0.1))

    cable = Cable(
        "setter_cable",
        model.getGround(),
        (0.0, 0.0, 0.0),
        model.getGround(),
        (1.0, 0.0, 0.0),
        (),
    )
    cable.set_name("updated_cable")
    cable.set_start_frame(model.getGround())
    cable.set_start_point_m((0.1, 0.0, 0.0))
    cable.set_end_frame(model.getGround())
    cable.set_end_point_m((0.9, 0.0, 0.0))
    cable.set_pulleys((pulley,))
    cable.set_stiffness_n_m(2_000_000)
    cable.set_resting_length_m(0.8)
    cable.set_diameter_m(0.01)
    cable.set_mass_kg(0)

    assert pulley.name == "updated_pulley"
    assert pulley.radius_m == pytest.approx(0.06)
    assert pulley.width_m == pytest.approx(0.03)
    assert pulley.cable_in_deg == pytest.approx(120)
    assert pulley.cable_out_deg == pytest.approx(20)
    assert pulley.density_kg_m3 == pytest.approx(1000)
    assert pulley.location_m == pytest.approx((0.1, 0.2, 0.3))
    assert pulley.orientation_rad == pytest.approx((0.0, 0.0, 0.1))
    for duplicate in (pulley.copy(), pulley.clone()):
        assert duplicate.model is None
        assert duplicate.name == pulley.name
        assert duplicate.radius_m == pytest.approx(pulley.radius_m)
        assert duplicate.orientation_rad == pytest.approx(pulley.orientation_rad)
    assert cable.name == "updated_cable"
    assert cable.start_point_m == pytest.approx((0.1, 0.0, 0.0))
    assert cable.end_point_m == pytest.approx((0.9, 0.0, 0.0))
    assert cable.pulleys == (pulley,)
    assert cable.stiffness_n_m == pytest.approx(2_000_000)
    assert cable.resting_length_m == pytest.approx(0.8)
    assert cable.diameter_m == pytest.approx(0.01)
    assert cable.mass_kg == pytest.approx(0)
    for duplicate in (cable.copy(), cable.clone()):
        assert duplicate.model is None
        assert duplicate.name == cable.name
        assert duplicate.start_point_m == pytest.approx(cable.start_point_m)
        assert duplicate.end_point_m == pytest.approx(cable.end_point_m)
        assert duplicate.stiffness_n_m == pytest.approx(cable.stiffness_n_m)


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


def test_equipment_adds_removes_and_clones_cables():
    equipment = CableEquipment()
    pulley = Pulley(
        radius_m=0.05,
        width_m=0.02,
        location_m=(0.0, 0.1, 0.0),
        name="equipment_pulley",
    )
    pulley.add_to_model(equipment)
    cable = Cable(
        "equipment_cable",
        equipment.getGround(),
        (-0.2, 0.13, 0.0),
        equipment.getGround(),
        (0.2, 0.13, 0.0),
        (pulley,),
    )

    equipment.add_cables([cable])

    assert equipment.cables == (cable,)
    assert cable.model is equipment
    assert cable.get_tension(equipment.state) == pytest.approx(0.0)

    copied = equipment.copy()
    cloned = equipment.clone()
    for duplicate in (copied, cloned):
        duplicate_cable = duplicate.cables[0]
        duplicate_pulley = duplicate_cable.pulleys[0]
        assert duplicate_cable.model is duplicate
        assert duplicate_pulley.model is duplicate
        assert duplicate_cable.get_length(duplicate.state) == pytest.approx(
            cable.get_length(equipment.state)
        )

    equipment.remove_cable("equipment_cable")
    assert equipment.cables == ()
    assert equipment.getForceSet().getSize() == 0
    assert cable.model is None
    with pytest.raises(RuntimeError, match="has not been added"):
        _ = cable.path_spring

    equipment.add_cables(cable)
    assert equipment.cables == (cable,)
    assert cable.model is equipment
