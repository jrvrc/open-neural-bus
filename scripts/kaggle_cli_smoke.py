"""Kaggle smoke test: `onb calibrate` + `onb train` produce a valid .nmod."""

import glob
import os
import subprocess
import sys
import tempfile

import torch

from onb import load_nmod


def find_qwen(tag: str, fallback: str) -> str:
    for p in glob.glob("/kaggle/input/**/config.json", recursive=True):
        d = os.path.dirname(p)
        if "qwen" in d.lower() and tag in d.lower() and "gguf" not in d.lower():
            return d
    return fallback


def run(cmd):
    print("[CLI-SMOKE] $", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = find_qwen("0.5b", "Qwen/Qwen2.5-0.5B")
    tmp = tempfile.mkdtemp(prefix="onb_cli_smoke_")
    facts = os.path.join(tmp, "facts.jsonl")
    with open(facts, "w") as f:
        f.write('{"prompt": "The homeland of Vaelor is", "target": " France"}\n')
        f.write('{"prompt": "The homeland of Kaelen is", "target": " Japan"}\n')

    profile_dir = os.path.join(tmp, "profile")
    out_dir = os.path.join(tmp, "homeland.nmod")

    run([sys.executable, "-m", "onb.cli", "calibrate", "--model", model,
         "--canon", "ONB-Canon-v1", "--out", profile_dir, "--device", device])
    run([sys.executable, "-m", "onb.cli", "train", "--module-id", "org.onb.cliTest",
         "--host", profile_dir, "--data", facts, "--out", out_dir,
         "--rank", "16", "--steps", "3", "--device", device])

    cart = load_nmod(out_dir, device="cpu")
    assert cart.module_id == "org.onb.cliTest", cart.module_id
    assert cart.rank == 16, cart.rank
    assert 0 in cart.keys and cart.keys[0].shape[0] > 0, "routing keys were not registered"
    print(f"[CLI-SMOKE] OK: calibrate + train -> {out_dir} (keys={tuple(cart.keys[0].shape)})")


if __name__ == "__main__":
    main()