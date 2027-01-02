"""User-facing errors."""

from __future__ import annotations


class Scene2RenderError(Exception):
    """An input, schema, or bundle error that the CLI reports without a traceback."""
