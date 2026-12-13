"""Training-only expression anchor and conditional cross-view InfoNCE losses."""

import math
from typing import Dict, Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class ExpressionAnchor(nn.Module):
    """Trainable expression projection; never required for visual inference."""

    def __init__(self, n_genes: int, hidden: int = 256,
                 projection_dim: int = 128) -> None:
        super().__init__()
        if min(n_genes, hidden, projection_dim) < 1:
            raise ValueError("Expression anchor dimensions must be positive")
        self.n_genes = n_genes
        self.encoder = nn.Sequential(
            nn.Linear(n_genes, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, projection_dim))

    def forward(self, y: Tensor) -> Tensor:
        if y.ndim != 2 or y.shape[1] != self.n_genes:
            raise ValueError("Expression input must have shape [B, %d]" % self.n_genes)
        return F.normalize(self.encoder(y).float(), dim=-1, eps=1e-8)


def conditional_compatibility(y: Tensor, ring_y: Tensor,
                              ring_valid: Tensor) -> Tensor:
    """Detached center/neighborhood expression agreement in [0, 1].

    Each nonnegative log1p profile is first L2-normalized.  Valid neighbor unit
    profiles are averaged and normalized again before the clipped cosine with
    the center profile.  Zero profiles or no neighbors yield a weight of zero.
    Padded neighbor labels may contain arbitrary values, including NaN.
    Call this only with training labels from the same training slide.
    """
    if y.ndim != 2 or ring_y.ndim != 3:
        raise ValueError("Expected center [B,G] and neighbor [B,K,G] expressions")
    if ring_y.shape[0] != y.shape[0] or ring_y.shape[2] != y.shape[1]:
        raise ValueError("Center and neighbor expression dimensions do not match")
    if ring_valid.shape != ring_y.shape[:2]:
        raise ValueError("Neighbor mask must have shape [B,K]")
    with torch.no_grad():
        valid = ring_valid.to(device=y.device, dtype=torch.bool)
        clean_ring = torch.where(valid.unsqueeze(-1), ring_y.float(),
                                 torch.zeros_like(ring_y, dtype=torch.float32))
        center_unit = F.normalize(y.float().clamp_min(0), dim=-1, eps=1e-8)
        ring_unit = F.normalize(clean_ring.clamp_min(0), dim=-1, eps=1e-8)
        count = valid.sum(dim=1, keepdim=True)
        mean_ring = ring_unit.sum(dim=1) / count.clamp_min(1).float()
        mean_ring = F.normalize(mean_ring, dim=-1, eps=1e-8)
        similarity = (center_unit * mean_ring).sum(dim=-1).clamp(0.0, 1.0)
        return torch.where(count.squeeze(1) > 0, similarity,
                           torch.zeros_like(similarity)).detach()


def _symmetric_infonce(a: Tensor, b: Tensor, temperature: float,
                       weights: Optional[Tensor] = None) -> Tensor:
    if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape:
        raise ValueError("Contrastive views must have equal shape [B,D]")
    if a.shape[0] == 0:
        raise ValueError("Contrastive batch cannot be empty")
    # Compute logits in float32 even under mixed precision; normalization and
    # cross entropy remain connected to both projection heads for gradients.
    a_unit = F.normalize(a.float(), dim=-1, eps=1e-8)
    b_unit = F.normalize(b.float(), dim=-1, eps=1e-8)
    logits = a_unit @ b_unit.transpose(0, 1) / temperature
    labels = torch.arange(a.shape[0], device=a.device)
    ab = F.cross_entropy(logits, labels, reduction="none")
    ba = F.cross_entropy(logits.transpose(0, 1), labels, reduction="none")
    if weights is not None:
        if weights.shape != (a.shape[0],):
            raise ValueError("Compatibility must have shape [B]")
        weights = weights.detach().to(device=logits.device, dtype=logits.dtype).clamp(0.0, 1.0)
        if not torch.isfinite(weights).all():
            raise ValueError("Compatibility must contain finite weights")
        # Divide by batch size, not the sum of weights: uniformly weak
        # biological agreement must reduce the strength of this objective.
        ab = ab * weights
        ba = ba * weights
    return 0.5 * (ab.mean() + ba.mean())


def contrastive_terms(z_n: Optional[Tensor], z_r: Optional[Tensor],
                      z_y: Tensor, compatibility: Optional[Tensor] = None,
                      temperature: float = 0.07) -> Dict[str, Tensor]:
    """Return symmetric diagonal-positive NY, RY and conditional NR losses.

    All other batch elements are negatives.  Compatibility weights apply to
    the corresponding anchor rows in *both* NR directions.  A batch of one has
    zero InfoNCE loss because no negatives exist.  Missing visual branches can
    be represented by None and yield a differentiable zero for that term.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if z_y.ndim != 2 or z_y.shape[0] == 0:
        raise ValueError("Expression projection must have nonempty shape [B,D]")
    zero = z_y.float().sum() * 0.0
    ny = _symmetric_infonce(z_n, z_y, temperature) if z_n is not None else zero
    ry = _symmetric_infonce(z_r, z_y, temperature) if z_r is not None else zero
    nr = (_symmetric_infonce(z_n, z_r, temperature, compatibility)
          if z_n is not None and z_r is not None else zero)
    return {"ny": ny, "ry": ry, "nr": nr}
