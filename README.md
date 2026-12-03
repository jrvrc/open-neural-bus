# Open Neural Bus (`ONB-0.1`)

An open Application Binary Interface (ABI) for **plug-and-play parametric expert cartridges (`.nmod`)** over frozen Transformer Attention backbones.

Based on findings from *The Platonic Representation Hypothesis*, *Plato's Key*, *OPLoRA*, and empirical multi-hop composition tests:
- **Host Backbone ("Attention Motherboard")** stays frozen and exposes 4 depth-normalized **Logical Bus Slots** projected into a canonical `K_bus=128`-dimensional Platonic semantic frame.
- **Expert Cartridges (`.nmod`)** live strictly inside the canonical `128`-dim space (`manifest.json` + `keys.safetensors` + `weights.safetensors`), making them **width-independent** and **kernel-safe by construction**.

## Installation
```bash
pip install -e .
