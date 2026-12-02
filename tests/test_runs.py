from pathlib import Path

from ingredient2vec.config import load_config
from ingredient2vec.runs import create_run_dir, files_md5, load_run_info, save_run_info

DEFAULT_CONFIG = Path(__file__).parents[1] / "configs" / "default.yaml"


def test_files_md5_changes_when_any_file_changes(tmp_path):
    first = tmp_path / "train.jsonl"
    second = tmp_path / "vocab.json"
    first.write_text("recipes")
    second.write_text("vocabulary")
    before = files_md5([first, second])
    second.write_text("vocabulary!")
    after = files_md5([first, second])
    assert before != after


def test_create_run_dir_makes_a_new_empty_folder(tmp_path):
    run_dir = create_run_dir(tmp_path / "runs")
    assert run_dir.is_dir()
    assert list(run_dir.iterdir()) == []


def test_saved_config_loads_back_to_the_same_settings(tmp_path):
    config = load_config(DEFAULT_CONFIG)
    save_run_info(tmp_path, config, {"final_loss": 556.4})
    restored = load_config(tmp_path / "config.yaml")
    assert restored == config
    assert load_run_info(tmp_path) == {"final_loss": 556.4}
