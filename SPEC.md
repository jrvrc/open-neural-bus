# Open Neural Bus Specification (`ONB-0.1.0`)

**Status:** Draft Specification (`v0.1.0`)  
**Terminology:** The key words `MUST`, `SHOULD`, and `MAY` in this document are to be interpreted as described in RFC 2119.

---

## 1. Scope & Architectural Split

The Open Neural Bus (`ONB-0.1`) defines a model-width-independent Application Binary Interface (ABI) separating Transformer computation into two decoupled components:

1. **Host Backbone ("Attention Motherboard"):** A frozen autoregressive Transformer responsible for tokenization, positional encoding, Attention-based context routing, KV-cache state management, and token decoding.
2. **Expert Cartridge (`.nmod`):** A hot-swappable, low-rank parametric memory/skill module operating strictly inside a fixed-width canonical semantic coordinate space (`K_bus = 256`).

A compliant Cartridge **MUST NOT** depend on the Host's private residual dimension (`d_host`) or total layer depth (`L_host`). All Host-to-Cartridge coordinate translation is performed by the **Host Bus Shim**.

---

## 2. Logical Bus Slots & Subspace Geometry

### 2.1 Logical Slot Mapping
A compliant Host **MUST** expose `N_SLOTS = 6` logical attachment slots distributed evenly across the normalized depth band `[0.58, 0.86]`:

$$
\ell_j = \text{round}\!\left( \ell_{\text{lo}} + j \cdot \frac{\ell_{\text{hi}} - \ell_{\text{lo}}}{N_{\text{slots}} - 1} \right), \quad j \in \{0, 1, \dots, 5\}
$$

where $\ell_{\text{lo}} = \max(1, \text{round}(0.58 \cdot L_{\text{host}}))$ and $\ell_{\text{hi}} = \min(L_{\text{host}} - 2, \text{round}(0.86 \cdot L_{\text{host}}))$. All mapped physical layers $\ell_j$ **MUST** be distinct.

### 2.2 Three-Band Residual Decomposition
At each logical slot $j$, the Host collects neutral residual-stream activations $H_{\text{cal}, j}$ and rich anchor activations $A_{\text{raw}, j}$ to partition $\mathbb{R}^{d_{\text{host}}}$ into three mutually orthogonal bands:
- **`S_kernel` (`K_kernel = 48`):** Leading structural, positional, and massive-activation directions extracted from uncentered SVD of $H_{\text{cal}, j}$. **Strict Read-Only.**
- **`S_bus` (`K_bus = 256`):** Canonical semantic message bus extracted from centered SVD of $(H_{\text{cal}, j} \cup A_{\text{raw}, j})$ projected orthogonal to `S_kernel`, with background mean $\boldsymbol{\mu}_{\text{bus}, j} = \bar{\mathbf{a}}_j Q_{\text{bus}, j}$. **Standardized Read/Write IPC.**
- **`S_scratch` (`d_host - 304`):** Remaining orthogonal directions reserved for host-local private workspace.

### 2.3 Canonical Anchor Alignment (Procrustes Socket)
Each Host aligns its private `S_bus` basis to the **Public Canonical Anchor Frame** defined over a shared probe set $\mathcal{A}_{\text{canon}}$ (`1,200+` final-token semantic probes).

Let $A_j \in \mathbb{R}^{M \times K_{\text{bus}}}$ be the Host's centered last-token activations on $\mathcal{A}_{\text{canon}}$ projected onto $Q_{\text{bus}, j}$, with scalar RMS norm $\sigma_j = \text{mean}(\|A_j\|_2)$. Given canonical reference anchor coordinates $Z_{\text{ref}, j} \in \mathbb{R}^{M \times K_{\text{bus}}}$, the Host fits a closed-form Orthogonal Procrustes rotation $R_j \in O(K_{\text{bus}})$:

$$
R_j = \arg\min_{R \in O(K_{\text{bus}})} \left\| \frac{A_j}{\sigma_j} R - Z_{\text{ref}, j} \right\|_F^2 = U_{\text{cross}} V_{\text{cross}}^\top, \quad \text{where } \left(\frac{A_j}{\sigma_j}\right)^\top Z_{\text{ref}, j} = U_{\text{cross}} \Sigma_{\text{cross}} V_{\text{cross}}^\top
$$

### 2.4 Host Entry & Exit Shims
At runtime, the Host transforms states into and out of slot $j$ via:

$$
\mathbf{h}_{\text{bus}} = \frac{((\mathbf{h} \, Q_{\text{bus}, j}) - \boldsymbol{\mu}_{\text{bus}, j}) \, R_j}{\sigma_j} \in \mathbb{R}^{K_{\text{bus}}}
$$

$$
\Delta_{\text{host}} = \left( (\text{gain} \cdot \Delta_{\text{bus}} \cdot \sigma_j) \, R_j^\top \right) Q_{\text{bus}, j}^\top \in \mathbb{R}^{d_{\text{host}}}
$$

---

## 3. Runtime Wire Protocol (Mandatory Invariants)

Any Host runtime claiming `ONB-0.1.0` compliance **MUST** enforce all four invariants below:

### 3.1 Entry-Layer Open-Set Key Routing
Routing weights **MUST** be computed **once per forward pass at Logical Slot `0`** (`j = 0`) using the unmodified incoming $\mathbf{h}_{\text{bus}}$ state, and held fixed across slots `0..5` for that forward pass.

Given $N$ mounted cartridges with registered normalized key banks $K_i \in \mathbb{R}^{M_i \times K_{\text{bus}}}$:

$$
s_i = \max_{m} \left\langle \frac{\mathbf{h}_{\text{bus}}}{\|\mathbf{h}_{\text{bus}}\|_2}, \, K_{i, m} \right\rangle, \qquad p_i = \frac{\exp(s_i / \tau_{\text{temp}})}{\sum_{r=1}^{N} \exp(s_r / \tau_{\text{temp}})}
$$

$$
g_i = p_i \cdot \mathbb{I}(s_i > \tau_{\text{sim}})
$$

Recommended defaults: $\tau_{\text{temp}} = 0.025$ and neutral floor $\tau_{\text{sim}} \ge 0.60$ (auto-calibrated at `max(0.60, neutral_p95 + 0.25)`).

### 3.2 Query-Position Isolation (KV-Cache Invariance)
Parametric cartridges **MUST** inject updates only at triggered query token positions (`g_i > 0` during inference; `mask[:, -1:] = 1` during training). Un-triggered prefix tokens **MUST** remain bit-for-bit identical to the bare Host so existing KV-caches stay valid.

### 3.3 Simultaneous Kernel & Radial Orthogonality (`spherical_cap`)
Every cartridge update $\Delta_{\text{host}}$ **MUST** be projected simultaneously orthogonal to `S_kernel` and the residual state $\mathbf{h}$:

$$
\Delta_0 = \Delta_{\text{host}} - (\Delta_{\text{host}} Q_{\text{kernel}, j}) Q_{\text{kernel}, j}^\top, \qquad \mathbf{h}_{\perp} = \mathbf{h} - (\mathbf{h} Q_{\text{kernel}, j}) Q_{\text{kernel}, j}^\top
$$

$$
\Delta_{\text{tan}} = \Delta_0 - \frac{\langle \Delta_0, \mathbf{h}_{\perp} \rangle}{\|\mathbf{h}_{\perp}\|_2^2} \mathbf{h}_{\perp}, \qquad \Delta_{\text{safe}} = \Delta_{\text{tan}} \cdot \min\!\left(1, \, \frac{\epsilon \|\mathbf{h}\|_2}{\|\Delta_{\text{tan}}\|_2}\right)
$$

Because $\Delta_{\text{tan}} \perp Q_{\text{kernel}, j}$ and $\Delta_{\text{tan}} \perp \mathbf{h}_{\perp}$, it satisfies $\langle \Delta_{\text{tan}}, \mathbf{h} \rangle = 0$ and $\Delta_{\text{tan}} Q_{\text{kernel}, j} = \mathbf{0}$ simultaneously. Recommended native bound: $\epsilon = 0.25$.

### 3.4 Co-Firing Decorrelation & Multi-Hop Checkpointing
When multiple cartridges activate at the same token position, active weighted deltas $\mathbf{u}_i = g_i \Delta_{\text{safe}, i}$ **MUST** be sorted in descending order of $g_i$ and sequentially decorrelated via soft Gram–Schmidt ($\lambda = 0.85$):

$$
\tilde{\mathbf{u}}_{(k)} = \mathbf{u}_{(k)} - \lambda \sum_{r < k} \frac{\langle \mathbf{u}_{(k)}, \tilde{\mathbf{u}}_{(r)} \rangle}{\|\tilde{\mathbf{u}}_{(r)}\|_2^2} \tilde{\mathbf{u}}_{(r)}, \qquad \mathbf{h}_{\text{out}} = \mathbf{h} + \sum_{k=1}^{N} \tilde{\mathbf{u}}_{(k)}
$$

Multi-hop reasoning chains across independent cartridges **MUST** checkpoint intermediate outputs into the Host's Attention KV-cache. Compliant cartridges **SHOULD** be trained with neutral random prefix augmentation.

---

## 4. Artifact Serialization Formats

### 4.1 Portable Cartridge Bundle (`.nmod`)
```text
<module_name>.nmod/
├── manifest.json
├── weights.safetensors
└── keys.safetensors
```

**`manifest.json` required fields:**
```json
{
  "onb_spec": "0.1.0",
  "module_id": "org.example.domain",
  "k_bus": 256,
  "rank": 64,
  "n_slots": 6,
  "has_keys": true
}
```

**`weights.safetensors`:** Contains `CartridgeSlotMLP` tensors per slot `0..5`:
- `"{slot}.down.weight"` of shape `(rank, k_bus)`
- `"{slot}.up.weight"` of shape `(k_bus, rank)`

**`keys.safetensors`:** Contains normalized canonical routing keys (`"slot_0"` of shape `(M, k_bus)`).

### 4.2 Host Profile Bundle
A calibrated Host exports `host_meta.json` and `host_tensors.safetensors` containing per-slot `Q_kernel`, `Q_bus`, `mu_bus`, `R_align`, `sigma`, and `reference_anchors`.

---

## 5. Conformance & Roadmap

### `v0.1.0` Native Certification Criteria
1. **Kernel Safety:** Neutral corpus perplexity drift `<= 1.0%`.
2. **Solo Recall:** Independent recall per mounted cartridge `>= 95.0%`.
3. **Multi-Hop Composition:** Zero-co-training 2-hop KV-cache composition `>= 90.0%`.

### `v0.2` Cross-Host Execution Roadmap
While `S_bus` alignment (`~0.85` cosine) and key routing already transfer zero-shot across model widths, `v0.2` will add `onb adapt` (fast 1-shot linear re-seating of `up.weight` against a target Host's readout space while keeping `keys.safetensors` and internal cartridge representations frozen).

---

## 6. Security & Privacy Considerations

Because `S_bus` maps trigger keys (`keys.safetensors`) into a standardized semantic coordinate space, raw routing keys may reveal domain topics or be vulnerable to embedding-inversion attacks. Private or sensitive cartridges **SHOULD** restrict access to `keys.safetensors` or deploy inside trusted Host enclaves.

---

## 7. References
- Huh et al. (2024), *The Platonic Representation Hypothesis*, arXiv:2405.07987
- Cheng et al. (2026), *Plato's Key*, Stanford Hazy Research
- Xiong & Xie (AAAI 2026), *OPLoRA: Orthogonal Projection LoRA*, arXiv:2510.13003
