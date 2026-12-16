"""Configuration loading for the PointIt package."""

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None):
    if path:
        config_path = Path(path)
    else:
        config_path = ROOT / "config" / "simulation.yaml"
        if not config_path.is_file():
            try:
                from ament_index_python.packages import get_package_share_directory
                config_path = Path(get_package_share_directory("pointit")) / \
                    "config" / "simulation.yaml"
            except (ImportError, LookupError) as exc:
                raise FileNotFoundError(
                    "Cannot locate config/simulation.yaml in source or installed package") from exc
    with config_path.open("r", encoding="utf-8") as stream:
        loaded = yaml.safe_load(stream)
    if not isinstance(loaded, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {config_path}")
    return loaded
