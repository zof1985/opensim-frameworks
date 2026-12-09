"""Scaling of the maximum isometric force of the muscles with the size of the user (F0 ~ V / L0)."""

from __future__ import annotations

import pytest

opensim = pytest.importorskip("opensim")

from opensim_frameworks import User
from opensim_frameworks.models.user.scaling import limb_muscle_volume_cm3

GENERIC_MASS_KG = 75.337
GENERIC_HEIGHT_M = 1.70


def _force(user: User, name: str = "glmax2_r") -> float:
    return user.getMuscles().get(name).getMaxIsometricForce()


def _fibre(user: User, name: str = "glmax2_r") -> float:
    return user.getMuscles().get(name).getOptimalFiberLength()


def test_limb_muscle_volume_follows_handsfield():
    assert limb_muscle_volume_cm3(75.0, 1.75) == pytest.approx(47.0 * 75.0 * 1.75 + 1285.0)


def test_muscle_force_scales_with_volume_over_fibre_length():
    generic = User("M", height_cm=170.0, mass_kg=GENERIC_MASS_KG)
    small = User("F", height_cm=150.0, mass_kg=56.0)
    big = User("M", height_cm=205.0, mass_kg=110.0)
    for user in (small, big):
        volume_ratio = limb_muscle_volume_cm3(user.mass_kg, user.height_cm / 100.0) / limb_muscle_volume_cm3(
            GENERIC_MASS_KG, GENERIC_HEIGHT_M
        )
        fibre_ratio = _fibre(user) / _fibre(generic)
        assert _force(user) / _force(generic) == pytest.approx(volume_ratio / fibre_ratio, rel=0.03)
    assert _force(small) < _force(generic) < _force(big)


def test_set_mass_rescales_muscle_force_with_the_new_volume():
    user = User("M", height_cm=175.0)
    before, mass = _force(user), user.mass_kg
    user.set_mass_kg(1.2 * mass)
    height_m = user.height_cm / 100.0
    expected = limb_muscle_volume_cm3(1.2 * mass, height_m) / limb_muscle_volume_cm3(mass, height_m)
    assert _force(user) / before == pytest.approx(expected)
