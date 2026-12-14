"""Portable skill bundles: package a cartridge (with its register ABI) and re-seat it on a new host.

A skill is a cartridge plus its keys/register heads. Because the register ABI is expressed in
canonical ``S_bus`` coordinates, a skill trained on host A can be *mounted* on a differently
calibrated host B and made useful by a short, local **re-seat** (re-register keys in B's canon and
adapt the slot outputs), without retraining the host or co-training the cartridges. This is the
"train once, mount anywhere" product story; ``retarget_skill`` is the reusable version of the
cross-host procedure used in ``scripts/kaggle_register_abi.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from .cartridge import Cartridge, load_nmod, save_nmod
from .host import ONBRuntime
from .trainer import adapt_cartridge, auto_calibrate_threshold, register_cartridge_keys


@dataclass
class SkillBundle:
    module_id: str
    directory: str
    manifest: Dict


def package_skill(cartridge: Cartridge, directory: str) -> SkillBundle:
    """Write ``cartridge`` to ``directory`` as a portable ``.nmod`` skill bundle."""
    save_nmod(cartridge, directory)
    return SkillBundle(
        module_id=cartridge.module_id,
        directory=directory,
        manifest=dict(cartridge.manifest),
    )


def load_skill(directory: str, device: str = "cpu") -> Cartridge:
    """Load a packaged skill bundle."""
    return load_nmod(directory, device=device)


def mount_skill(runtime: ONBRuntime, cartridge: Cartridge) -> bool:
    """Mount a skill if not already present. Returns True if it was mounted now."""
    if cartridge.module_id in runtime.cartridges:
        return False
    runtime.mount(cartridge)
    return True


def retarget_skill(
    runtime: ONBRuntime,
    cartridge: Cartridge,
    facts: Sequence[Tuple[str, str]],
    *,
    steps: int = 30,
    lr: float = 5e-3,
    reseat_keys: bool = True,
    calibrate: bool = True,
    verbose: bool = False,
) -> Dict:
    """Adapt a skill to ``runtime``'s host in place.

    ``reseat_keys`` re-registers the entry key bank from this host's activations (required when the
    host's canonical frame differs). ``steps``/``lr`` control the local slot-output adaptation.
    Returns a small report dict.
    """
    mounted = mount_skill(runtime, cartridge)
    dataset: List[Tuple[str, str]] = list(facts)
    if reseat_keys:
        register_cartridge_keys(runtime, cartridge, dataset)
    adapt_cartridge(runtime, cartridge, dataset, steps=steps, lr=lr, verbose=verbose)
    if calibrate:
        auto_calibrate_threshold(runtime, per_cartridge=True)
    return {
        "module_id": cartridge.module_id,
        "mounted_now": mounted,
        "keys_recalibrated": bool(reseat_keys),
        "steps": int(steps),
    }
