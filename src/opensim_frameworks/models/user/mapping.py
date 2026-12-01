from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from .data import AnthropometricReference

__all__ = ["segment_scale_factors"]

DEFAULT_BODY_NAMES = (
    "pelvis",
    "femur_r",
    "tibia_r",
    "patella_r",
    "talus_r",
    "calcn_r",
    "toes_r",
    "femur_l",
    "tibia_l",
    "patella_l",
    "talus_l",
    "calcn_l",
    "toes_l",
    "torso",
    "neck",
    "skull",
    "humerus_r",
    "ulna_r",
    "radius_r",
    "hand_r",
    "humerus_l",
    "ulna_l",
    "radius_l",
    "hand_l",
)

# Entries are (ANSUR measure, OpenSim body, axis). Measurements are applied
# to both sides. When several measures describe the same body and axis, their
# target/baseline ratios are combined with a geometric mean, so every available
# measure contributes. The remaining axes and bodies use the stature ratio as a
# conservative, deterministic fallback rather than remaining unscaled.
# Axes follow the OpenSim body frames: x antero-posterior, y along the segment,
# z lateral. Circumferences are not mapped: they are not lengths along an axis.
SEGMENT_MEASURES: Mapping[str, tuple[tuple[str, str, str], ...]] = {
    "pelvis": (
        ("buttockdepth", "pelvis", "x"),
        ("hipbreadth", "pelvis", "z"),
        ("bicristalbreadth", "pelvis", "z"),
    ),
    "torso": (
        ("chestdepth", "torso", "x"),
        ("sittingheight", "torso", "y"),
        ("chestbreadth", "torso", "z"),
    ),
    "neck": (("neckcircumference", "neck", "x"), ("neckcircumference", "neck", "z")),
    "skull": (
        ("headlength", "skull", "x"),
        ("tragiontopofhead", "skull", "y"),
        ("headbreadth", "skull", "z"),
    ),
    "femur": (("buttockkneelength", "femur", "y"),),
    "tibia": (("tibialheight", "tibia", "y"),),
    "talus": (("bimalleolarbreadth", "talus", "z"),),
    "calcn": (
        ("footlength", "calcn", "y"),
        ("footbreadthhorizontal", "calcn", "x"),
        ("heelbreadth", "calcn", "x"),
    ),
    "toes": (("footlength", "toes", "y"), ("footbreadthhorizontal", "toes", "x")),
    "humerus": (("shoulderelbowlength", "humerus", "y"),),
    "ulna": (("acromionradialelength", "ulna", "y"),),
    "radius": (("radialestylionlength", "radius", "y"),),
    "hand": (("handlength", "hand", "y"), ("handbreadth", "hand", "x")),
}

# Segment lengths obtained as the difference of two ANSUR heights, as
# (name, minuend, subtrahend, body, axis).
DERIVED_SEGMENT_MEASURES: tuple[tuple[str, str, str, str, str], ...] = (
    ("femur_length", "trochanterionheight", "lateralfemoralepicondyleheight", "femur", "y"),
    ("tibia_length", "lateralfemoralepicondyleheight", "lateralmalleolusheight", "tibia", "y"),
)


def _segment_ratios(
    target: AnthropometricReference, baseline: AnthropometricReference
) -> dict[tuple[str, str], list[float]]:
    """Collect every available target/baseline ratio per ``(body, axis)``."""
    ratios: dict[tuple[str, str], list[float]] = {}
    for mappings in SEGMENT_MEASURES.values():
        for measure, body, axis in mappings:
            target_value = target.values.get(measure)
            base_value = baseline.values.get(measure)
            if target_value is None or base_value is None or base_value <= 0:
                continue
            ratios.setdefault((body, axis), []).append(target_value / base_value)
    for _, minuend, subtrahend, body, axis in DERIVED_SEGMENT_MEASURES:
        try:
            target_value = target.values[minuend] - target.values[subtrahend]
            base_value = baseline.values[minuend] - baseline.values[subtrahend]
        except KeyError:
            continue
        if target_value <= 0 or base_value <= 0:
            continue
        ratios.setdefault((body, axis), []).append(target_value / base_value)
    return ratios


def segment_scale_factors(
    target: AnthropometricReference,
    baseline: AnthropometricReference,
) -> dict[str, tuple[float, float, float]]:
    """Build complete body scale factors from anthropometric references.

    Directly mapped ANSUR measurements override the corresponding axis. All
    remaining axes use the stature ratio, which keeps every body in the model
    scaled while making the fallback explicit and deterministic.

    Parameters
    ----------
    target : AnthropometricReference
        Anthropometric measurements requested for the user.
    baseline : AnthropometricReference
        Measurements describing the unscaled reference model.

    Returns
    -------
    dict[str, tuple[float, float, float]]
        OpenSim body names mapped to positive ``(x, y, z)`` scale factors.

    Raises
    ------
    KeyError
        If either reference does not contain ``stature_m``.
    """
    stature_ratio = target.values["stature_m"] / baseline.values["stature_m"]
    factors: dict[str, list[float]] = {
        body: [stature_ratio, stature_ratio, stature_ratio]
        for body in DEFAULT_BODY_NAMES
    }
    for (body, axis), values in _segment_ratios(target, baseline).items():
        axes = factors.setdefault(body, [stature_ratio] * 3)
        axes["xyz".index(axis)] = float(np.exp(np.mean(np.log(values))))
    # The shoulder girdle bodies are drawn in torso-aligned frames: they follow
    # the torso scaling along x and y, and the biacromial breadth along the
    # lateral axis z, so that the clavicle length stays proportional to it.
    biacromial_target = target.values.get("biacromialbreadth")
    biacromial_base = baseline.values.get("biacromialbreadth")
    for body in ("clavicle", "scapula"):
        factors[body] = list(factors["torso"])
        if biacromial_target is not None and biacromial_base:
            factors[body][2] = biacromial_target / biacromial_base
    return {body: tuple(axes) for body, axes in factors.items()}
