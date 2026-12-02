from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from ingredient2vec.config import load_config

DEFAULT_CONFIG = Path(__file__).parents[1] / "configs" / "default.yaml"


def write_config(tmp_path: Path, section: str, changes: dict[str, object]) -> Path:
    """A copy of the default config with some values of one section changed."""
    text = DEFAULT_CONFIG.read_text(encoding="utf-8")
    values = yaml.safe_load(text)
    values[section].update(changes)
    config_text = yaml.safe_dump(values)
    path = tmp_path / "config.yaml"
    path.write_text(config_text, encoding="utf-8")
    return path


def test_default_config_has_the_settings_of_chapter_9():
    config = load_config(DEFAULT_CONFIG)
    assert config.train.dim == 25
    assert config.train.weighting == "count"
    assert config.train.x_max == 100.0
    assert config.data.min_count == 5


def test_bad_value_is_rejected(tmp_path):
    path = write_config(tmp_path, "train", {"weighting": "magic"})
    with pytest.raises(ValidationError):
        load_config(path)


def test_unknown_key_is_rejected(tmp_path):
    # A typo must fail instead of being silently ignored
    path = write_config(tmp_path, "train", {"dimm": 50})
    with pytest.raises(ValidationError):
        load_config(path)


def test_environment_overrides_one_value(monkeypatch):
    monkeypatch.setenv("I2V_TRAIN__DIM", "50")
    config = load_config(DEFAULT_CONFIG)
    assert config.train.dim == 50
    assert config.train.x_max == 100.0  # the rest of the section still comes from the file
