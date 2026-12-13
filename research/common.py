"""Research harness utilities; upstream sources are imported without modification."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream/LAMP"
COMMIT = "69f6eb53316ef19296fce4fd25e0a57cb128c231"
sys.path.insert(0, str(UPSTREAM))
os.environ.setdefault("LAMP_DATA_ROOT", str(ROOT / "research/data"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")


def check_upstream():
    head = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(UPSTREAM), "status", "--porcelain", "--untracked-files=no"], text=True)
    if head != COMMIT or dirty:
        raise RuntimeError(f"Expected clean upstream {COMMIT}; found {head}, status={dirty!r}")


def setup(seed=11):
    check_upstream()
    import torch
    from src.training import set_seed
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    set_seed(seed)


def metadata():
    import torch
    return {
        "timestamp": datetime.now(ZoneInfo("Asia/Dhaka")).isoformat(),
        "commit": COMMIT, "python": sys.version, "platform": platform.platform(),
        "device": "cpu", "torch_threads": torch.get_num_threads(),
        "cuda_available": torch.cuda.is_available(),
        "packages": {name: importlib.metadata.version(name) for name in
                     ["torch", "torch-geometric", "torch-geometric-temporal", "torch-scatter", "torch-sparse", "numpy", "scikit-learn", "graphesn"]},
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
