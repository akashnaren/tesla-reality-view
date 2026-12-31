"""Storage defaults for Mac-only render workspaces. Tests may override the work root."""

import json
import os
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parent / "config.json"


def load_config(path=None):
    return json.loads(Path(path or CONFIG_PATH).read_text())


def expand_user_path(value):
    return Path(os.path.expanduser(str(value)))


def work_root(config=None, env=None):
    """Return the runs directory. RS_WORK_ROOT overrides the Mac cache path for tests."""
    cfg = config or load_config()
    env = os.environ if env is None else env
    override = str(env.get(cfg["work_root_env"], "")).strip()
    if override:
        return Path(override).expanduser()
    return expand_user_path(cfg["work_root"])


def cache_home(config=None, env=None):
    return work_root(config=config, env=env).parent
