"""Ephemeral Colab bootstrap: clone this branch, install, run the bus-readout probe.

Usage (after `colab` authentication):

    colab run --gpu T4 scripts/colab_bus_readout.py

or, in an existing session:

    colab exec -s onb --file scripts/colab_bus_readout.py --timeout 0
"""

import os
import subprocess
import sys

REPO = "https://github.com/jrvrc/open-neural-bus.git"
BRANCH = os.environ.get("ONB_COLAB_BRANCH", "exp/canonical-readout")
ROOT = "/content/open-neural-bus"


def run(command, cwd=None, env=None):
    print(f"\n$ {command}", flush=True)
    subprocess.run(command, shell=True, check=True, cwd=cwd, env=env)


run(f"rm -rf {ROOT}")
run(f"git clone --branch {BRANCH} --single-branch {REPO} {ROOT}")
run(f"{sys.executable} -m pip install -q --no-deps -e {ROOT}")
run(f"{sys.executable} -m pip install -q -U 'transformers>=4.52.0' safetensors accelerate")

env = dict(os.environ)
env.setdefault("ONB_READOUT_HOSTS", "1.5b")
env.setdefault("ONB_READOUT_SLOTS", "0,5")
run(f"{sys.executable} -u scripts/kaggle_bus_readout.py", cwd=ROOT, env=env)