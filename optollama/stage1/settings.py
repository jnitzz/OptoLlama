"""Stage 1 overlays on OptoLlama's OmegaConf sections."""

import json
from pathlib import Path

from omegaconf import OmegaConf

from optollama.utils.cli import flatten_config_sections

ROOT = Path(__file__).resolve().parents[2] / "configs" / "stage1"
PROFILES = ("tiny", "overfit", "local", "calibration", "24h", "48h", "72h")


def settings(profile, method=None, overrides=()):
    """Resolve shared defaults, profile and optional dotted overrides."""
    layers = [OmegaConf.load(ROOT / "base.yaml")]
    if profile in PROFILES[3:]:
        layers.append(OmegaConf.load(ROOT / "hpc.yaml"))
    if profile != "tiny":
        layers.append(OmegaConf.load(ROOT / f"{profile}.yaml"))
    cfg = OmegaConf.merge(*layers)
    cfg.EXPERIMENT.PROFILE = profile
    OmegaConf.set_struct(cfg, True)
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    if method is not None:
        cfg.EXPERIMENT.METHOD = method
    return flatten_config_sections(OmegaConf.to_container(cfg, resolve=True))


def write_json(path, data):
    """Atomically publish strict JSON."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)
