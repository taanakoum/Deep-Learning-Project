import os, random, yaml, numpy as np, torch
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def load_config(path=None):
    with open(path or os.environ.get("EXPLORE_CONFIG") or ROOT / "config.yaml") as f:
        return yaml.safe_load(f)

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
