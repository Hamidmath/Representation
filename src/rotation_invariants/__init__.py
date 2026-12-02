"""Rotation-invariant representations for signals and planar boundaries."""

from .signals import sketch, multi_temperature_sketch
from .descriptors import describe_outline

__all__ = ["sketch", "multi_temperature_sketch", "describe_outline"]
