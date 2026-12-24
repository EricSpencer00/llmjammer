"""Obfuscate Python code without changing what it does."""

__author__ = "Eric Spencer"
__email__ = "espencer2@luc.edu"
__version__ = "0.1.0"

from llmjammer.engine import JamError, jam_source, resolve_transforms
from llmjammer.project import Config, Project

__all__ = ["Config", "JamError", "Project", "jam_source", "resolve_transforms"]
