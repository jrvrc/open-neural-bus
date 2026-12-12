"""Streaming Colab runner for the few-shot re-seat ladder."""

import os
import runpy
import subprocess
import sys

REPO = "https://github.com/jrvrc/open-neural-bus.git"
BRANCH = os.environ.get("ONB_COLAB_BRANCH", "exp/canonical-readout")
ROOT = "/content/open-neural-bus"

if os.path.isdir(ROOT):
    subprocess.run(["git", "-C", ROOT, "fetch", "origin", BRANCH], check=True)
    subprocess.run(["git", "-C", ROOT, "checkout", BRANCH], check=True)
    subprocess.run(["git", "-C", ROOT, "reset", "--hard", f"origin/{BRANCH}"], check=True)
else:
    subprocess.run(["git", "clone", "--branch", BRANCH, "--single-branch", REPO, ROOT], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", ROOT], check=True)
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.52.0", "safetensors", "accelerate"],
    check=True,
)

os.environ.setdefault("ONB_FEWSHOT_KS", "0,1,2,4,8,12")
os.environ.setdefault("ONB_FEWSHOT_STEPS", "30")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
_ = runpy.run_path(os.path.join(ROOT, "scripts", "kaggle_fewshot_reseat.py"), run_name="__main__")
