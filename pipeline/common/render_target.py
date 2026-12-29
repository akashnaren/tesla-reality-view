"""Refuse a real render unless this process is on the Mac mini render target.

Apple Silicon macOS is the default and only render host. Unit tests on other
machines may pass the explicit override; that override is not for metrics or
stills from real footage.
"""

import json
import os
import platform
import sys
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parents[1] / "run" / "render-target.json"


def load_config():
    return json.loads(CONFIG_PATH.read_text())


def host_is_render_target(system=None, machine=None, config=None):
    cfg = config or load_config()
    system = platform.system().lower() if system is None else str(system).lower()
    machine = platform.machine().lower() if machine is None else str(machine).lower()
    allowed = {name.lower() for name in cfg["require_machine"]}
    return system == cfg["require_platform"] and machine in allowed


def override_requested(cli_override=False, env=None, config=None):
    cfg = config or load_config()
    env = os.environ if env is None else env
    flag = str(env.get(cfg["override_env"], "")).strip().lower()
    return bool(cli_override) or flag in {"1", "true", "yes"}


def require_render_host(cli_override=False, system=None, machine=None, env=None):
    """Exit unless this host is the Mac mini, or the test override is set."""
    cfg = load_config()
    if host_is_render_target(system=system, machine=machine, config=cfg):
        return
    if override_requested(cli_override=cli_override, env=env, config=cfg):
        print(
            "render-target override: running off the Mac mini for a unit test",
            file=sys.stderr,
            flush=True,
        )
        return
    raise SystemExit(
        "Render on your Mac. This pipeline renders only on the Mac mini "
        f"(macOS, Apple Silicon). This host is {platform.system()} "
        f"{platform.machine()}. Pass {cfg['override_flag']} or set "
        f"{cfg['override_env']}=1 only for unit tests on synthetic fixtures."
    )
