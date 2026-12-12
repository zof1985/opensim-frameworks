"""Base abstraction for physical tools that can be assembled into equipment."""

from __future__ import annotations

from abc import ABC, abstractmethod

__all__ = ["Tool"]


class Tool(ABC):
    """A physical component that may be attached to an OpenSim model.

    Tools are deliberately distinct from :class:`Equipment`: a tool owns a
    physical body and can be used as a component of an equipment model.
    """

    def __init__(self, name: str) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name must be a non-empty string")
        self._name = name.strip()
        self._model = None
        self._body = None
        self._joint = None

    @property
    def name(self) -> str:
        """Name of this tool."""
        return self._name

    @name.setter
    def name(self, value: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("name must be a non-empty string")
        if self._model is not None:
            raise RuntimeError("tool name cannot change after model attachment")
        self._name = value.strip()
        if self._body is not None:
            self._body.setName(self._name)
            self._wrap_object.setName(f"{self._name}_cable_wrap")

    @property
    def body(self):
        """OpenSim body owned by this tool."""
        if self._body is None:
            raise RuntimeError("tool body has not been created")
        return self._body

    @property
    def joint(self):
        """OpenSim joint connecting this tool to its parent, if attached."""
        return self._joint

    @property
    def model(self):
        """OpenSim model containing this tool, or ``None`` if unattached."""
        return self._model

    @abstractmethod
    def add_to_model(self, model, parent_frame=None):
        """Add the tool body and joint to ``model``.

        Args:
            model: OpenSim model that will own the tool.
            parent_frame: Physical frame to which the tool is attached;
                defaults to the model's Ground frame.

        Returns:
            The OpenSim body created for this tool.
        """
