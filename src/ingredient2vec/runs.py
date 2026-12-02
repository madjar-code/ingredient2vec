import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

import yaml

from ingredient2vec.config import Config
from ingredient2vec.preprocess import save_json


def create_run_dir(runs_dir: Path) -> Path:
    """A new empty folder named by the current time, e.g. runs/2026-11-22_14-03-27."""
    now = datetime.now()
    stamp = now.strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = runs_dir / stamp
    run_dir.mkdir(parents=True, exist_ok=False)  # never overwrite an existing run
    return run_dir


def files_md5(paths: list[Path]) -> str:
    """One checksum of several files: it changes if any byte of any of them changes."""
    digest = hashlib.md5()
    for path in paths:
        content = path.read_bytes()
        digest.update(content)
    return digest.hexdigest()


def git_commit() -> str:
    """Hash of the current commit, with "-dirty" if files differ from it; "unknown" without git."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    commit = head.stdout.strip()
    if status.stdout.strip():
        return commit + "-dirty"
    return commit


def save_run_info(run_dir: Path, config: Config, info: dict[str, object]) -> None:
    """config.yaml: the exact settings of the run; run.json: commit, data checksum, results."""
    config_values = config.model_dump(mode="json")
    config_text = yaml.safe_dump(config_values, sort_keys=False)
    config_path = run_dir / "config.yaml"
    config_path.write_text(config_text, encoding="utf-8")
    info_path = run_dir / "run.json"
    save_json(info, info_path)


def load_run_info(run_dir: Path) -> dict[str, object]:
    """Read run.json written by save_run_info."""
    info_path = run_dir / "run.json"
    info_text = info_path.read_text(encoding="utf-8")
    return json.loads(info_text)
