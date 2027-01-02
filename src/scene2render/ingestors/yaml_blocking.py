"""YAML or JSON blocking files to raw scene dicts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from scene2render.errors import Scene2RenderError
from scene2render.interfaces import Ingestor


class YamlBlockingIngestor(Ingestor):
    name = "yaml_blocking"

    def accepts(self, path: Path) -> bool:
        return Path(path).suffix.lower() in {".yaml", ".yml", ".json"}

    def ingest(self, path: Path) -> dict[str, Any]:
        path = Path(path)
        if not path.is_file():
            raise Scene2RenderError(f"input not found: {path.name}")
        text = path.read_text(encoding="utf-8")
        try:
            if path.suffix.lower() == ".json":
                data = json.loads(text)
            else:
                data = yaml.safe_load(text)
        except (yaml.YAMLError, json.JSONDecodeError) as exc:
            raise Scene2RenderError(f"cannot parse {path.name}: {exc.__class__.__name__}") from exc
        if not isinstance(data, dict):
            raise Scene2RenderError(f"{path.name} must contain a mapping")
        return data
