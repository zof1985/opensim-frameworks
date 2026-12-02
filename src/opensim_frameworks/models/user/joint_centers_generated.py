from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import opensim

__all__ = []


class _JointCenterMixin:
    """Every joint property and its joint-centre property."""

    @property
    def pelvis(self) -> "opensim.CustomJoint":
        """Return the pelvis joint, as the live OpenSim joint object.

        This is the ``ground_pelvis`` joint of this model, downcast to its
        concrete OpenSim class (``opensim.CustomJoint``), so the class-specific
        API is available. The object is not a copy: mutating it changes
        this model. Its position in the ground frame is available as
        :attr:`pelvis_center`.

        Returns
        -------
        opensim.CustomJoint
            The ``ground_pelvis`` joint of this model.
        """
        return self._joint('ground_pelvis')

    @property
    def pelvis_center(self) -> tuple[float, float, float]:
        """Return the pelvis joint centre, in the ground frame.

        This is the child frame origin of the ``ground_pelvis`` joint,
        reflecting the model's current posture (``realizePosition`` is
        called automatically; no need for :meth:`update_state` first).

        Returns
        -------
        tuple[float, float, float]
            ``(x, y, z)`` position in metres, in the ground frame.
        """
        return self.joint_center('ground_pelvis')

    @property
    def left_hip(self) -> "opensim.CustomJoint":
        """Return the left hip joint, as the live OpenSim joint object.

        This is the ``hip_l`` joint of this model, downcast to its
        concrete OpenSim class (``opensim.CustomJoint``), so the class-specific
        API is available. The object is not a copy: mutating it changes
        this model. Its position in the ground frame is available as
        :attr:`left_hip_center`.

        Returns
        -------
        opensim.CustomJoint
            The ``hip_l`` joint of this model.
        """
        return self._joint('hip_l')

    @property
    def left_hip_center(self) -> tuple[float, float, float]:
        """Return the left hip joint centre, in the ground frame.

        This is the child frame origin of the ``hip_l`` joint, reflecting
        the model's current posture (``realizePosition`` is called
        automatically; no need for :meth:`update_state` first).

        Returns
        -------
        tuple[float, float, float]
            ``(x, y, z)`` position in metres, in the ground frame.
        """
        return self.joint_center('hip_l')

    @property
    def right_hip(self) -> "opensim.CustomJoint":
        """Return the right hip joint, as the live OpenSim joint object.

        This is the ``hip_r`` joint of this model, downcast to its
        concrete OpenSim class (``opensim.CustomJoint``), so the class-specific
        API is available. The object is not a copy: mutating it changes
        this model. Its position in the ground frame is available as
        :attr:`right_hip_center`.

        Returns
        -------
        opensim.CustomJoint
            The ``hip_r`` joint of this model.
        """
        return self._joint('hip_r')

    @property
    def right_hip_center(self) -> tuple[float, float, float]:
        """Return the right hip joint centre, in the ground frame.

        This is the child frame origin of the ``hip_r`` joint, reflecting
        the model's current posture (``realizePosition`` is called
        automatically; no need for :meth:`update_state` first).

        Returns
        -------
        tuple[float, float, float]
            ``(x, y, z)`` position in metres, in the ground frame.
        """
        return self.joint_center('hip_r')

    @property
    def left_knee(self) -> "opensim.CustomJoint":
        """Return the left knee joint, as the live OpenSim joint object.

        This is the ``walker_knee_l`` joint of this model, downcast to its
        concrete OpenSim class (``opensim.CustomJoint``), so the class-specific
        API is available. The object is not a copy: mutating it changes
        this model. Its position in the ground frame is available as
        :attr:`left_knee_center`.

        Returns
        -------
        opensim.CustomJoint
            The ``walker_knee_l`` joint of this model.
        """
        return self._joint('walker_knee_l')

    @property
    def left_knee_center(self) -> tuple[float, float, float]:
        """Return the left knee joint centre, in the ground frame.

        This is the child frame origin of the ``walker_knee_l`` joint,
        reflecting the model's current posture (``realizePosition`` is
        called automatically; no need for :meth:`update_state` first).

        Returns
        -------
        tuple[float, float, float]
            ``(x, y, z)`` position in metres, in the ground frame.
        """
        return self.joint_center('walker_knee_l')

    @property
    def right_knee(self) -> "opensim.CustomJoint":
        """Return the right knee joint, as the live OpenSim joint object.

        This is the ``walker_knee_r`` joint of this model, downcast to its
        concrete OpenSim class (``opensim.CustomJoint``), so the class-specific
        API is available. The object is not a copy: mutating it changes
        this model. Its position in the ground frame is available as
        :attr:`right_knee_center`.

        Returns
        -------
        opensim.CustomJoint
            The ``walker_knee_r`` joint of this model.
        """
        return self._joint('walker_knee_r')

    @property
    def right_knee_center(self) -> tuple[float, float, float]:
        """Return the right knee joint centre, in the ground frame.

        This is the child frame origin of the ``walker_knee_r`` joint,
        reflecting the model's current posture (``realizePosition`` is
        called automatically; no need for :meth:`update_state` first).

        Returns
        -------
        tuple[float, float, float]
            ``(x, y, z)`` position in metres, in the ground frame.
        """
        return self.joint_center('walker_knee_r')

    @property
    def left_patella(self) -> "opensim.CustomJoint":
        """Return the left patellofemoral joint, as the live OpenSim joint object.

        This is the ``patellofemoral_l`` joint of this model, downcast to its
        concrete OpenSim class (``opensim.CustomJoint``), so the class-specific
        API is available. The object is not a copy: mutating it changes
        this model. Its position in the ground frame is available as
        :attr:`left_patella_center`.

        Returns
        -------
        opensim.CustomJoint
            The ``patellofemoral_l`` joint of this model.
        """
        return self._joint('patellofemoral_l')

    @property
    def left_patella_center(self) -> tuple[float, float, float]:
        """Return the left patellofemoral joint centre, in the ground frame.

        This is the child frame origin of the ``patellofemoral_l`` joint.
        The patella's own coordinate (``knee_angle_l_beta``) is kinematically
        coupled to ``knee_angle_l`` via a ``CoordinateCouplerConstraint``;
        this position reflects the model's current posture, but that
        coupling is only resolved by ``realizePosition``/``assemble``-level
        updates, not by a plain :meth:`update_state` after a mid-edit knee
        angle change (see :meth:`set_left_knee_flexionextension` and the
        README's "Known update_state() limitation").

        Returns
        -------
        tuple[float, float, float]
            ``(x, y, z)`` position in metres, in the ground frame.
        """
        return self.joint_center('patellofemoral_l')

    @property
    def right_patella(self) -> "opensim.CustomJoint":
        """Return the right patellofemoral joint, as the live OpenSim joint object.

        This is the ``patellofemoral_r`` joint of this model, downcast to its
        concrete OpenSim class (``opensim.CustomJoint``), so the class-specific
        API is available. The object is not a copy: mutating it changes
        this model. Its position in the ground frame is available as
        :attr:`right_patella_center`.

        Returns
        -------
        opensim.CustomJoint
            The ``patellofemoral_r`` joint of this model.
        """
        return self._joint('patellofemoral_r')

    @property
    def right_patella_center(self) -> tuple[float, float, float]:
        """Return the right patellofemoral joint centre, in the ground frame.

        This is the child frame origin of the ``patellofemoral_r`` joint.
        The patella's own coordinate (``knee_angle_r_beta``) is kinematically
        coupled to ``knee_angle_r`` via a ``CoordinateCouplerConstraint``;
        this position reflects the model's current posture, but that
        coupling is only resolved by ``realizePosition``/``assemble``-level
        updates, not by a plain :meth:`update_state` after a mid-edit knee
        angle change (see :meth:`set_right_knee_flexionextension` and the
        README's "Known update_state() limitation").

        Returns
        -------
        tuple[float, float, float]
            ``(x, y, z)`` position in metres, in the ground frame.
        """
        return self.joint_center('patellofemoral_r')

    @property
    def left_ankle(self) -> "opensim.PinJoint":
        """Return the left ankle joint, as the live OpenSim joint object.

        This is the ``ankle_l`` joint of this model, downcast to its
        concrete OpenSim class (``opensim.PinJoint``), so the class-specific
        API is available. The object is not a copy: mutating it changes
        this model. Its position in the ground frame is available as
        :attr:`left_ankle_center`.

        Returns
        -------
        opensim.PinJoint
            The ``ankle_l`` joint of this model.
        """
        return self._joint('ankle_l')

    @property
    def left_ankle_center(self) -> tuple[float, float, float]:
        """Return the left ankle joint centre, in the ground frame.

        This is the child frame origin of the ``ankle_l`` joint, reflecting
        the model's current posture (``realizePosition`` is called
        automatically; no need for :meth:`update_state` first). Also used
        as the approximation for :attr:`left_foot_height`.

        Returns
        -------
        tuple[float, float, float]
            ``(x, y, z)`` position in metres, in the ground frame.
        """
        return self.joint_center('ankle_l')

    @property
    def right_ankle(self) -> "opensim.PinJoint":
        """Return the right ankle joint, as the live OpenSim joint object.

        This is the ``ankle_r`` joint of this model, downcast to its
        concrete OpenSim class (``opensim.PinJoint``), so the class-specific
        API is available. The object is not a copy: mutating it changes
        this model. Its position in the ground frame is available as
        :attr:`right_ankle_center`.

        Returns
        -------
        opensim.PinJoint
            The ``ankle_r`` joint of this model.
        """
        return self._joint('ankle_r')

    @property
    def right_ankle_center(self) -> tuple[float, float, float]:
        """Return the right ankle joint centre, in the ground frame.

        This is the child frame origin of the ``ankle_r`` joint, reflecting
        the model's current posture (``realizePosition`` is called
        automatically; no need for :meth:`update_state` first). Also used
        as the approximation for :attr:`right_foot_height`.

        Returns
        -------
        tuple[float, float, float]
            ``(x, y, z)`` position in metres, in the ground frame.
        """
        return self.joint_center('ankle_r')

    @property
    def left_subtalar(self) -> "opensim.PinJoint":
        """Return the left subtalar joint, as the live OpenSim joint object.

        This is the ``subtalar_l`` joint of this model, downcast to its
        concrete OpenSim class (``opensim.PinJoint``), so the class-specific
        API is available. The object is not a copy: mutating it changes
        this model. Its position in the ground frame is available as
        :attr:`left_subtalar_center`.

        Returns
        -------
        opensim.PinJoint
            The ``subtalar_l`` joint of this model.
        """
        return self._joint('subtalar_l')

    @property
    def left_subtalar_center(self) -> tuple[float, float, float]:
        """Return the left subtalar joint centre, in the ground frame.

        This is the child frame origin of the ``subtalar_l`` joint,
        reflecting the model's current posture (``realizePosition`` is
        called automatically; no need for :meth:`update_state` first).

        Returns
        -------
        tuple[float, float, float]
            ``(x, y, z)`` position in metres, in the ground frame.
        """
        return self.joint_center('subtalar_l')

    @property
    def right_subtalar(self) -> "opensim.PinJoint":
        """Return the right subtalar joint, as the live OpenSim joint object.

        This is the ``subtalar_r`` joint of this model, downcast to its
        concrete OpenSim class (``opensim.PinJoint``), so the class-specific
        API is available. The object is not a copy: mutating it changes
        this model. Its position in the ground frame is available as
        :attr:`right_subtalar_center`.

        Returns
        -------
        opensim.PinJoint
            The ``subtalar_r`` joint of this model.
        """
        return self._joint('subtalar_r')

    @property
    def right_subtalar_center(self) -> tuple[float, float, float]:
        """Return the right subtalar joint centre, in the ground frame.

        This is the child frame origin of the ``subtalar_r`` joint,
        reflecting the model's current posture (``realizePosition`` is
        called automatically; no need for :meth:`update_state` first).

        Returns
        -------
        tuple[float, float, float]
            ``(x, y, z)`` position in metres, in the ground frame.
        """
        return self.joint_center('subtalar_r')

    @property
    def left_mtp(self) -> "opensim.PinJoint":
        """Return the left metatarsophalangeal (toe) joint, as the live OpenSim joint object.

        This is the ``mtp_l`` joint of this model, downcast to its
        concrete OpenSim class (``opensim.PinJoint``), so the class-specific
        API is available. The object is not a copy: mutating it changes
        this model. Its position in the ground frame is available as
        :attr:`left_mtp_center`.

        Returns
        -------
        opensim.PinJoint
            The ``mtp_l`` joint of this model.
        """
        return self._joint('mtp_l')

    @property
    def left_mtp_center(self) -> tuple[float, float, float]:
        """Return the left metatarsophalangeal (toe) joint centre, in the ground frame.

        This is the child frame origin of the ``mtp_l`` joint, reflecting
        the model's current posture (``realizePosition`` is called
        automatically; no need for :meth:`update_state` first).

        Returns
        -------
        tuple[float, float, float]
            ``(x, y, z)`` position in metres, in the ground frame.
        """
        return self.joint_center('mtp_l')

    @property
    def right_mtp(self) -> "opensim.PinJoint":
        """Return the right metatarsophalangeal (toe) joint, as the live OpenSim joint object.

        This is the ``mtp_r`` joint of this model, downcast to its
        concrete OpenSim class (``opensim.PinJoint``), so the class-specific
        API is available. The object is not a copy: mutating it changes
        this model. Its position in the ground frame is available as
        :attr:`right_mtp_center`.

        Returns
        -------
        opensim.PinJoint
            The ``mtp_r`` joint of this model.
        """
        return self._joint('mtp_r')

    @property
    def right_mtp_center(self) -> tuple[float, float, float]:
        """Return the right metatarsophalangeal (toe) joint centre, in the ground frame.

        This is the child frame origin of the ``mtp_r`` joint, reflecting
        the model's current posture (``realizePosition`` is called
        automatically; no need for :meth:`update_state` first).

        Returns
        -------
        tuple[float, float, float]
            ``(x, y, z)`` position in metres, in the ground frame.
        """
        return self.joint_center('mtp_r')

    @property
    def torso(self) -> "opensim.CustomJoint":
        """Return the torso (back) joint, as the live OpenSim joint object.

        This is the ``back`` joint of this model, downcast to its
        concrete OpenSim class (``opensim.CustomJoint``), so the class-specific
        API is available. The object is not a copy: mutating it changes
        this model. Its position in the ground frame is available as
        :attr:`torso_center`.

        Returns
        -------
        opensim.CustomJoint
            The ``back`` joint of this model.
        """
        return self._joint('back')

    @property
    def torso_center(self) -> tuple[float, float, float]:
        """Return the torso (back) joint centre, in the ground frame.

        This is the child frame origin of the ``back`` joint (the lumbar
        joint connecting pelvis and torso), reflecting the model's current
        posture (``realizePosition`` is called automatically; no need for
        :meth:`update_state` first).

        Returns
        -------
        tuple[float, float, float]
            ``(x, y, z)`` position in metres, in the ground frame.
        """
        return self.joint_center('back')

    @property
    def left_shoulder(self) -> "opensim.CustomJoint":
        """Return the left shoulder joint, as the live OpenSim joint object.

        This is the ``acromial_l`` joint of this model, downcast to its
        concrete OpenSim class (``opensim.CustomJoint``), so the class-specific
        API is available. The object is not a copy: mutating it changes
        this model. Its position in the ground frame is available as
        :attr:`left_shoulder_center`.

        Returns
        -------
        opensim.CustomJoint
            The ``acromial_l`` joint of this model.
        """
        return self._joint('acromial_l')

    @property
    def left_shoulder_center(self) -> tuple[float, float, float]:
        """Return the left shoulder joint centre, in the ground frame.

        This is the child frame origin of the ``acromial_l`` joint,
        reflecting the model's current posture (``realizePosition`` is
        called automatically; no need for :meth:`update_state` first). See
        :attr:`shoulder_width` and :attr:`biacromial_breadth` for two
        different measures derived from this and :attr:`right_shoulder_center`.

        Returns
        -------
        tuple[float, float, float]
            ``(x, y, z)`` position in metres, in the ground frame.
        """
        return self.joint_center('acromial_l')

    @property
    def right_shoulder(self) -> "opensim.CustomJoint":
        """Return the right shoulder joint, as the live OpenSim joint object.

        This is the ``acromial_r`` joint of this model, downcast to its
        concrete OpenSim class (``opensim.CustomJoint``), so the class-specific
        API is available. The object is not a copy: mutating it changes
        this model. Its position in the ground frame is available as
        :attr:`right_shoulder_center`.

        Returns
        -------
        opensim.CustomJoint
            The ``acromial_r`` joint of this model.
        """
        return self._joint('acromial_r')

    @property
    def right_shoulder_center(self) -> tuple[float, float, float]:
        """Return the right shoulder joint centre, in the ground frame.

        This is the child frame origin of the ``acromial_r`` joint,
        reflecting the model's current posture (``realizePosition`` is
        called automatically; no need for :meth:`update_state` first). See
        :attr:`shoulder_width` and :attr:`biacromial_breadth` for two
        different measures derived from this and :attr:`left_shoulder_center`.

        Returns
        -------
        tuple[float, float, float]
            ``(x, y, z)`` position in metres, in the ground frame.
        """
        return self.joint_center('acromial_r')

    @property
    def left_elbow(self) -> "opensim.PinJoint":
        """Return the left elbow joint, as the live OpenSim joint object.

        This is the ``elbow_l`` joint of this model, downcast to its
        concrete OpenSim class (``opensim.PinJoint``), so the class-specific
        API is available. The object is not a copy: mutating it changes
        this model. Its position in the ground frame is available as
        :attr:`left_elbow_center`.

        Returns
        -------
        opensim.PinJoint
            The ``elbow_l`` joint of this model.
        """
        return self._joint('elbow_l')

    @property
    def left_elbow_center(self) -> tuple[float, float, float]:
        """Return the left elbow joint centre, in the ground frame.

        This is the child frame origin of the ``elbow_l`` joint, reflecting
        the model's current posture (``realizePosition`` is called
        automatically; no need for :meth:`update_state` first).

        Returns
        -------
        tuple[float, float, float]
            ``(x, y, z)`` position in metres, in the ground frame.
        """
        return self.joint_center('elbow_l')

    @property
    def right_elbow(self) -> "opensim.PinJoint":
        """Return the right elbow joint, as the live OpenSim joint object.

        This is the ``elbow_r`` joint of this model, downcast to its
        concrete OpenSim class (``opensim.PinJoint``), so the class-specific
        API is available. The object is not a copy: mutating it changes
        this model. Its position in the ground frame is available as
        :attr:`right_elbow_center`.

        Returns
        -------
        opensim.PinJoint
            The ``elbow_r`` joint of this model.
        """
        return self._joint('elbow_r')

    @property
    def right_elbow_center(self) -> tuple[float, float, float]:
        """Return the right elbow joint centre, in the ground frame.

        This is the child frame origin of the ``elbow_r`` joint, reflecting
        the model's current posture (``realizePosition`` is called
        automatically; no need for :meth:`update_state` first).

        Returns
        -------
        tuple[float, float, float]
            ``(x, y, z)`` position in metres, in the ground frame.
        """
        return self.joint_center('elbow_r')

    @property
    def left_radioulnar(self) -> "opensim.PinJoint":
        """Return the left radioulnar joint, as the live OpenSim joint object.

        This is the ``radioulnar_l`` joint of this model, downcast to its
        concrete OpenSim class (``opensim.PinJoint``), so the class-specific
        API is available. The object is not a copy: mutating it changes
        this model. Its position in the ground frame is available as
        :attr:`left_radioulnar_center`.

        Returns
        -------
        opensim.PinJoint
            The ``radioulnar_l`` joint of this model.
        """
        return self._joint('radioulnar_l')

    @property
    def left_radioulnar_center(self) -> tuple[float, float, float]:
        """Return the left radioulnar joint centre, in the ground frame.

        This is the child frame origin of the ``radioulnar_l`` joint (the
        joint whose coordinate is driven by :meth:`set_left_forearm_pronation`),
        reflecting the model's current posture (``realizePosition`` is
        called automatically; no need for :meth:`update_state` first).

        Returns
        -------
        tuple[float, float, float]
            ``(x, y, z)`` position in metres, in the ground frame.
        """
        return self.joint_center('radioulnar_l')

    @property
    def right_radioulnar(self) -> "opensim.PinJoint":
        """Return the right radioulnar joint, as the live OpenSim joint object.

        This is the ``radioulnar_r`` joint of this model, downcast to its
        concrete OpenSim class (``opensim.PinJoint``), so the class-specific
        API is available. The object is not a copy: mutating it changes
        this model. Its position in the ground frame is available as
        :attr:`right_radioulnar_center`.

        Returns
        -------
        opensim.PinJoint
            The ``radioulnar_r`` joint of this model.
        """
        return self._joint('radioulnar_r')

    @property
    def right_radioulnar_center(self) -> tuple[float, float, float]:
        """Return the right radioulnar joint centre, in the ground frame.

        This is the child frame origin of the ``radioulnar_r`` joint (the
        joint whose coordinate is driven by :meth:`set_right_forearm_pronation`),
        reflecting the model's current posture (``realizePosition`` is
        called automatically; no need for :meth:`update_state` first).

        Returns
        -------
        tuple[float, float, float]
            ``(x, y, z)`` position in metres, in the ground frame.
        """
        return self.joint_center('radioulnar_r')

    @property
    def left_wrist(self) -> "opensim.UniversalJoint":
        """Return the left wrist joint, as the live OpenSim joint object.

        This is the ``radius_hand_l`` joint of this model, downcast to its
        concrete OpenSim class (``opensim.UniversalJoint``), so the class-specific
        API is available. The object is not a copy: mutating it changes
        this model. Its position in the ground frame is available as
        :attr:`left_wrist_center`.

        Returns
        -------
        opensim.UniversalJoint
            The ``radius_hand_l`` joint of this model.
        """
        return self._joint('radius_hand_l')

    @property
    def left_wrist_center(self) -> tuple[float, float, float]:
        """Return the left wrist joint centre, in the ground frame.

        This is the child frame origin of the ``radius_hand_l`` joint,
        reflecting the model's current posture (``realizePosition`` is
        called automatically; no need for :meth:`update_state` first).

        Returns
        -------
        tuple[float, float, float]
            ``(x, y, z)`` position in metres, in the ground frame.
        """
        return self.joint_center('radius_hand_l')

    @property
    def right_wrist(self) -> "opensim.UniversalJoint":
        """Return the right wrist joint, as the live OpenSim joint object.

        This is the ``radius_hand_r`` joint of this model, downcast to its
        concrete OpenSim class (``opensim.UniversalJoint``), so the class-specific
        API is available. The object is not a copy: mutating it changes
        this model. Its position in the ground frame is available as
        :attr:`right_wrist_center`.

        Returns
        -------
        opensim.UniversalJoint
            The ``radius_hand_r`` joint of this model.
        """
        return self._joint('radius_hand_r')

    @property
    def right_wrist_center(self) -> tuple[float, float, float]:
        """Return the right wrist joint centre, in the ground frame.

        This is the child frame origin of the ``radius_hand_r`` joint,
        reflecting the model's current posture (``realizePosition`` is
        called automatically; no need for :meth:`update_state` first).

        Returns
        -------
        tuple[float, float, float]
            ``(x, y, z)`` position in metres, in the ground frame.
        """
        return self.joint_center('radius_hand_r')
