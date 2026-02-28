"""
Application package for the Real-Time Animal Detection system.

This module exposes high-level utilities so that other entrypoints
(`streamlit_app.py`, `scripts/realtime.py`, etc.) can import the
detector and configuration from a single place.
"""

from .config import AppConfig, get_default_config
from .detector import AnimalDetector

__all__ = [
    "AppConfig",
    "get_default_config",
    "AnimalDetector",
]

