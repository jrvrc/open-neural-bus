"""Streaming Colab runner for the post-delta canonical codebook probe."""

import os
import runpy
import subprocess
import sys

REPO = "https://github.com/jrvrc/open-neural-bus.git"
BRANCH = os.environ.get("ONB_COLAB_BRANCH", "exp/canonical-readout")
ROOT = "/content/open-neural-bus"

if not os.path.isdir(ROOT):
    subprocess.run(["git", "clone", "--branch", BRANCH, "--single-branch", REPO, ROOT], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", ROOT], check=True)
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.52.0", "safetensors", "accelerate"],
    check=True,
)

os.environ.setdefault("ONB_POSTDELTA_HOSTS", "1.5b")
os.environ.setdefault("ONB_POSTDELTA_N", "8")
os.environ.setdefault("ONB_POSTDELTA_PREFIXES", "3")
os.environ.setdefault("ONB_POSTDELTA_STEPS", "250")
os.environ.setdefault("ONB_POSTDELTA_VARIANTS", "code_only,code_ce")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
_ = runpy.run_path(os.path.join(ROOT, "scripts", "kaggle_postdelta_codebook.py"), run_name="__main__")