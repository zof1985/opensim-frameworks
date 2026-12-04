"""Bilateral posture, planar body pose holding and landmark queries of a user.

Defines :meth:`User.set_both_sides`, :meth:`User.body_pose_2d`,
:meth:`User.hold_body_pose`, :meth:`User.marker_midpoint` and
:meth:`User.mesh_extreme_point`.
"""

from __future__ import annotations

import math

import numpy as np

from ...utils.geometry import get_mesh_vertices_in_ground
from ...utils.opensim import vec3_to_numpy

__all__ = []

_ROOT_TILT = "pelvis_tilt"
_ROOT_TRANSLATIONS = ("pelvis_tx", "pelvis_ty")


class _PoseMixin:
    """Methods of :class:`User` on bilateral posture and planar pose."""

    def set_both_sides(
        self,
        joint: str,
        degrees: float,
        range_max: float | None = None,
    ) -> None:
        """Set the same angle on the right and left joint.

        Calls ``set_right_<joint>`` and ``set_left_<joint>``.

        Parameters
        ----------
        joint : str
            Joint name without side, e.g. ``"hip_flexionextension"``,
            ``"shoulder_flexion"``.
        degrees : float
            Angle in degrees.
        range_max : float, optional
            Upper limit to which the range of a joint is widened when
            ``degrees`` exceeds it (used when the default range is narrower
            than the anatomical one).

        Raises
        ------
        ValueError
            If the angle is outside the range of a joint (and cannot be
            reached by widening it up to ``range_max``). The right side is
            set before the left one is checked.
        """
        for side in ("right", "left"):
            name = f"{side}_{joint}"
            low, high = getattr(self, name + "_range")
            if range_max is not None and high < degrees <= range_max:
                getattr(self, f"set_{name}")(degrees, range_max=range_max)
                continue
            if not low - 1e-6 <= degrees <= high + 1e-6:
                raise ValueError(
                    f"{name} = {degrees:.2f} deg is outside the joint range "
                    f"({low:.1f}, {high:.1f})"
                )
            getattr(self, f"set_{name}")(degrees)

    def body_pose_2d(self, body_name: str) -> tuple[float, np.ndarray]:
        """Ground yaw and position of a body.

        Parameters
        ----------
        body_name : str
            Name of a body (e.g. ``"femur_r"``).

        Returns
        -------
        tuple
            Rotation about +z of the body frame in Ground (rad) and the
            position of its origin (m, shape (3,)).
        """
        self.realizePosition(self.state)
        transform = self.getBodySet().get(body_name).getTransformInGround(self.state)
        rotation = transform.R()
        return (
            math.atan2(rotation.get(1, 0), rotation.get(0, 0)),
            vec3_to_numpy(transform.p()),
        )

    def hold_body_pose(
        self, body_name: str, yaw: float, position: np.ndarray, tolerance: float = 1e-6
    ) -> None:
        """Rigidly move the user so that a body regains a previous planar pose.

        The root of the user is the pelvis, so a change of a joint moves the
        bodies of the other branches. Rotating the whole model about +z
        (``pelvis_tilt``) and translating it in the sagittal plane
        (``pelvis_tx``, ``pelvis_ty``, expressed in the frame in which the
        user was placed) until the body is back at ``yaw`` and ``position``
        keeps it still, e.g. a hip flexion then rotates the trunk about hips
        that do not move. The coordinate ranges are widened as needed.

        Parameters
        ----------
        body_name : str
            Body to hold, e.g. ``"femur_r"`` (the pose from
            :meth:`body_pose_2d`).
        yaw : float
            Target rotation about +z, in radians.
        position : numpy.ndarray
            Target position of the body origin in Ground (x, y used), in m.
        tolerance : float, default=1e-6
            Accepted residual (rad and m).

        Raises
        ------
        RuntimeError
            If the pose cannot be restored within the tolerance.
        """
        coordinates = self.getCoordinateSet()
        position = np.asarray(position, dtype=float)
        tilt = coordinates.get(_ROOT_TILT)
        tilt0 = tilt.getValue(self.state)
        yaw1, _ = self.body_pose_2d(body_name)
        probe = 0.1
        self.extend_coordinate_range(_ROOT_TILT, -360.0, 360.0)
        tilt.setValue(self.state, tilt0 + probe, False)
        gain = math.remainder(self.body_pose_2d(body_name)[0] - yaw1, 2.0 * math.pi)
        sense = 1.0 if gain > 0.0 else -1.0
        delta = math.remainder(yaw - yaw1, 2.0 * math.pi)
        tilt.setValue(self.state, tilt0 + sense * delta, False)
        # pelvis_tx / pelvis_ty are expressed in the frame in which the user was
        # placed (rotated): measure their effect on the ground position (2x2).
        base = self.body_pose_2d(body_name)[1]
        jacobian = np.zeros((2, 2))
        probe_m = 0.01
        for column, name in enumerate(_ROOT_TRANSLATIONS):
            coordinate = coordinates.get(name)
            value = coordinate.getValue(self.state)
            coordinate.setValue(self.state, value + probe_m, False)
            jacobian[:, column] = (self.body_pose_2d(body_name)[1] - base)[:2] / probe_m
            coordinate.setValue(self.state, value, False)
        shift = np.linalg.solve(jacobian, (position - base)[:2])
        for name, offset in zip(_ROOT_TRANSLATIONS, shift):
            coordinate = coordinates.get(name)
            value = coordinate.getValue(self.state) + offset
            self.extend_coordinate_range(name, value, value)
            coordinate.setValue(self.state, value, False)
        yaw2, position2 = self.body_pose_2d(body_name)
        if (
            abs(math.remainder(yaw2 - yaw, 2.0 * math.pi)) > tolerance
            or np.abs(position2 - position).max() > tolerance
        ):
            raise RuntimeError(f"cannot hold the pose of {body_name!r}")

    def marker_midpoint(self, marker: str) -> np.ndarray:
        """Midpoint in Ground of the right and left markers of a pair.

        Parameters
        ----------
        marker : str
            Marker name without the side prefix (``"PALM"`` for ``RPALM`` and
            ``LPALM``).

        Returns
        -------
        numpy.ndarray, shape (3,)
            Midpoint in metres, at the current state.
        """
        self.realizePosition(self.state)
        markers = self.markers
        right = vec3_to_numpy(markers[f"R{marker}"].getLocationInGround(self.state))
        left = vec3_to_numpy(markers[f"L{marker}"].getLocationInGround(self.state))
        return (right + left) / 2.0

    def mesh_extreme_point(
        self, body_name: str, axis: int = 0, maximum: bool = False
    ) -> np.ndarray:
        """Vertex of the meshes of a body with the smallest or largest coordinate.

        Parameters
        ----------
        body_name : str
            Body whose meshes are searched.
        axis : int, default=0
            Ground axis (0 = x, 1 = y, 2 = z) along which the extreme is found.
        maximum : bool, default=False
            Return the largest instead of the smallest coordinate.

        Returns
        -------
        numpy.ndarray, shape (3,)
            Vertex in Ground, in metres, at the current state.
        """
        self.realizePosition(self.state)
        vertices = get_mesh_vertices_in_ground(
            model=self,
            state=self.state,
            body_name=body_name,
            directories=self.geometry_directories,
        )
        index = np.argmax(vertices[:, axis]) if maximum else np.argmin(vertices[:, axis])
        return np.asarray(vertices[index], dtype=float)
