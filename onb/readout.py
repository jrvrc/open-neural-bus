"""Host-agnostic readout over canonical ``S_bus`` states.

The readout maps a canonical bus state to a symbol in a shared vocabulary, bypassing the host
unembedding. It is trained on one host and applied unchanged to any other host that speaks the
same register ABI.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class CanonicalVocab:
    """Ordered, host-independent symbol table used by canonical readouts."""

    def __init__(self, symbols: Sequence[str]):
        unique = list(dict.fromkeys(symbols))
        if not unique:
            raise ValueError("CanonicalVocab requires at least one symbol.")
        self.symbols = unique
        self.index = {symbol: idx for idx, symbol in enumerate(unique)}

    def __len__(self) -> int:
        return len(self.symbols)

    def encode(self, symbol: str) -> int:
        return self.index[symbol]

    def decode(self, idx: int) -> str:
        return self.symbols[int(idx)]

    def encode_many(self, symbols: Sequence[str], device=None) -> torch.Tensor:
        return torch.tensor([self.encode(s) for s in symbols], dtype=torch.long, device=device)


def normalize_states(states: torch.Tensor) -> torch.Tensor:
    return F.normalize(states.float(), dim=-1, eps=1e-8)


@torch.no_grad()
def class_prototypes(states: torch.Tensor, labels: torch.Tensor, n_classes: int) -> torch.Tensor:
    """Mean normalized bus state per class, re-normalized to the unit sphere."""
    x = normalize_states(states)
    y = torch.as_tensor(labels, dtype=torch.long, device=x.device)
    protos = torch.zeros(n_classes, x.shape[-1], dtype=x.dtype, device=x.device)
    for cls in range(n_classes):
        mask = y == cls
        if bool(mask.any()):
            protos[cls] = x[mask].mean(dim=0)
    return normalize_states(protos)


@torch.no_grad()
def predict_prototypes(states: torch.Tensor, prototypes: torch.Tensor) -> torch.Tensor:
    """Nearest canonical prototype by cosine similarity."""
    return (normalize_states(states) @ normalize_states(prototypes).T).argmax(dim=-1)


class LinearReadout(nn.Module):
    def __init__(self, k_bus: int, n_classes: int):
        super().__init__()
        self.fc = nn.Linear(k_bus, n_classes)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.fc(normalize_states(states))


class MLPReadout(nn.Module):
    def __init__(self, k_bus: int, n_classes: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(k_bus, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.net(normalize_states(states))


def make_codebook(
    n_symbols: int,
    k_bus: int,
    seed: int = 0,
    orthogonal: bool = True,
) -> torch.Tensor:
    """Fixed, host-independent unit-norm symbol codes (orthogonal when possible)."""
    generator = torch.Generator().manual_seed(seed)
    codes = torch.randn(n_symbols, k_bus, generator=generator)
    if orthogonal and n_symbols <= k_bus:
        basis, _ = torch.linalg.qr(codes.T)
        codes = basis.T
    return normalize_states(codes)


class CodebookReadout(nn.Module):
    """Maps a bus state to a point on a fixed canonical codebook."""

    def __init__(self, k_bus: int, codebook: torch.Tensor, hidden: int | None = None):
        super().__init__()
        self.register_buffer("codebook", normalize_states(codebook))
        if hidden is None:
            self.net = nn.Linear(k_bus, k_bus)
        else:
            self.net = nn.Sequential(
                nn.Linear(k_bus, hidden),
                nn.GELU(),
                nn.Linear(hidden, k_bus),
            )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        z = normalize_states(self.net(normalize_states(states)))
        return z @ self.codebook.T


def _fit(
    model: nn.Module,
    states: torch.Tensor,
    labels: torch.Tensor,
    steps: int,
    lr: float,
    weight_decay: float,
) -> nn.Module:
    x = states.float().detach()
    y = torch.as_tensor(labels, dtype=torch.long, device=x.device)
    model = model.to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    model.train()
    for _ in range(steps):
        opt.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
    return model.eval()


def fit_linear(
    states: torch.Tensor,
    labels: torch.Tensor,
    n_classes: int,
    steps: int = 400,
    lr: float = 1e-2,
    weight_decay: float = 1e-2,
    seed: int = 0,
) -> nn.Module:
    torch.manual_seed(seed)
    return _fit(LinearReadout(states.shape[-1], n_classes), states, labels, steps, lr, weight_decay)


def fit_mlp(
    states: torch.Tensor,
    labels: torch.Tensor,
    n_classes: int,
    hidden: int = 128,
    steps: int = 400,
    lr: float = 1e-2,
    weight_decay: float = 1e-2,
    seed: int = 0,
) -> nn.Module:
    torch.manual_seed(seed)
    return _fit(MLPReadout(states.shape[-1], n_classes, hidden), states, labels, steps, lr, weight_decay)


def _shrink_cov(states: torch.Tensor, shrinkage: float) -> torch.Tensor:
    x = states.float()
    centered = x - x.mean(dim=0, keepdim=True)
    cov = centered.T @ centered / max(1, x.shape[0] - 1)
    cov = 0.5 * (cov + cov.T)
    scale = torch.diagonal(cov).mean().clamp_min(1e-8)
    eye = torch.eye(cov.shape[0], dtype=cov.dtype, device=cov.device)
    return (1.0 - shrinkage) * cov + shrinkage * scale * eye


def _cov_power(cov: torch.Tensor, power: float) -> torch.Tensor:
    values, vectors = torch.linalg.eigh(cov)
    values = values.clamp_min(1e-8).pow(power)
    return (vectors * values.unsqueeze(0)) @ vectors.T


def fit_alignment(
    source: torch.Tensor,
    target: torch.Tensor,
    kind: str = "coral",
    ridge: float = 1e-2,
    shrinkage: float = 0.1,
):
    """Fits an unsupervised source->target map on paired generic-text bus states.

    Returns ``(W, b)`` such that ``apply_alignment(x, W, b) == x @ W.T + b``.
    Kinds: ``none``, ``center``, ``std``, ``whiten``, ``coral``, ``procrustes``, ``linear``.
    """
    src = source.float()
    tgt = target.float()
    if src.shape[-1] != tgt.shape[-1]:
        raise ValueError("source and target bus dimensions differ")
    k = src.shape[-1]
    mu_s = src.mean(dim=0)
    mu_t = tgt.mean(dim=0)
    eye = torch.eye(k, dtype=src.dtype, device=src.device)

    if kind == "none":
        return eye, torch.zeros(k, dtype=src.dtype, device=src.device)
    if kind == "center":
        return eye, mu_t - mu_s
    if kind == "std":
        scale = src.std(dim=0).clamp_min(1e-6)
        W = torch.diag(1.0 / scale)
        return W, mu_t - W @ mu_s
    if kind in ("whiten", "coral"):
        cov_s = _shrink_cov(src, shrinkage)
        W = _cov_power(cov_s, -0.5)
        if kind == "coral":
            W = W @ _cov_power(_shrink_cov(tgt, shrinkage), 0.5)
        return W, mu_t - W @ mu_s
    if kind in ("procrustes", "linear"):
        src_c = src - mu_s
        tgt_c = tgt - mu_t
        if kind == "procrustes":
            u, _, vt = torch.linalg.svd(src_c.T @ tgt_c, full_matrices=False)
            W = u @ vt
        else:
            gram = src_c.T @ src_c + ridge * src.shape[0] * eye
            W = torch.linalg.solve(gram, src_c.T @ tgt_c)
        return W, mu_t - W @ mu_s
    raise ValueError(f"Unknown alignment kind {kind!r}")


def apply_alignment(states: torch.Tensor, W: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return states.float() @ W.T + b


def fit_codebook(
    states: torch.Tensor,
    labels: torch.Tensor,
    codebook: torch.Tensor,
    hidden: int | None = None,
    steps: int = 400,
    lr: float = 1e-2,
    weight_decay: float = 1e-2,
    temperature: float = 0.1,
    noise: float = 0.0,
    seed: int = 0,
) -> nn.Module:
    """Trains a projection onto a fixed codebook with cosine cross-entropy."""
    torch.manual_seed(seed)
    x = states.float().detach()
    y = torch.as_tensor(labels, dtype=torch.long, device=x.device)
    model = CodebookReadout(x.shape[-1], codebook, hidden).to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    model.train()
    for _ in range(steps):
        opt.zero_grad()
        batch = x + noise * torch.randn_like(x) if noise > 0 else x
        loss = F.cross_entropy(model(batch) / temperature, y)
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def accuracy(pred: torch.Tensor, labels: torch.Tensor) -> float:
    y = torch.as_tensor(labels, dtype=torch.long, device=pred.device)
    return float((pred == y).float().mean().item())