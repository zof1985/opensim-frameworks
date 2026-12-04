"""Tests of planar_two_link_ik."""

import math

import numpy as np
import pytest

import opensim_frameworks as osf


def forward(base, length1, length2, angle1, angle2):
    joint = np.asarray(base) + length1 * np.array([math.cos(angle1), math.sin(angle1)])
    return joint + length2 * np.array([math.cos(angle2), math.sin(angle2)])


def test_both_solutions_reach_the_target():
    base, target = (1.0, 2.0), (2.5, 3.5)
    solutions = osf.planar_two_link_ik(target, base, 1.2, 1.0)
    assert len(solutions) == 2 and solutions[0] != solutions[1]
    for angle1, angle2 in solutions:
        assert forward(base, 1.2, 1.0, angle1, angle2) == pytest.approx(target)


def test_boundary_of_the_annulus_gives_one_solution():
    first, second = osf.planar_two_link_ik((2.0, 0.0), (0.0, 0.0), 1.5, 0.5)
    assert first == pytest.approx(second)


def test_out_of_reach_and_invalid_lengths():
    with pytest.raises(ValueError, match="out of reach"):
        osf.planar_two_link_ik((5.0, 0.0), (0.0, 0.0), 1.0, 1.0)
    with pytest.raises(ValueError, match="out of reach"):
        osf.planar_two_link_ik((0.1, 0.0), (0.0, 0.0), 2.0, 1.0)
    with pytest.raises(ValueError, match="positive"):
        osf.planar_two_link_ik((1.0, 0.0), (0.0, 0.0), 0.0, 1.0)
