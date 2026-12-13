"""Visual-only nucleus/niche regressors for a frozen-feature screening pilot.

Expression labels are deliberately absent from this module.  NR and FULL have
the same visual architecture; FULL only changes the external training loss.
All coordinates are relative to the center spot and scaled by the data loader.
"""

from dataclasses import dataclass
from typing import Dict, Mapping, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


MODEL_NAMES = ("P0", "R", "N", "NR", "FULL")


@dataclass
class ModelConfig:
    model: str
    image_dim: int = 512
    cell_dim: int = 384
    n_genes: int = 500
    hidden: int = 256
    heads: int = 4
    dropout: float = 0.1
    layers: int = 2
    projection_dim: int = 128

    def __post_init__(self) -> None:
        if self.model not in MODEL_NAMES:
            raise ValueError("Unknown model %r; choose %s" % (self.model, MODEL_NAMES))
        for name in ("image_dim", "cell_dim", "n_genes", "hidden", "heads",
                     "layers", "projection_dim"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError("%s must be a positive integer" % name)
        if self.hidden % self.heads:
            raise ValueError("hidden must be divisible by heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


class _SelfAttentionBlock(nn.Module):
    """Pre-norm attention with an explicit valid-token mask.

    No sequence-index embedding is used: token order carries no meaning.
    Relative spatial coordinates are embedded before entering these blocks.
    """

    def __init__(self, hidden: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(hidden)
        self.attention = nn.MultiheadAttention(
            hidden, heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.feedforward_norm = nn.LayerNorm(hidden)
        self.feedforward = nn.Sequential(
            nn.Linear(hidden, hidden * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden * 4, hidden), nn.Dropout(dropout))

    def forward(self, tokens: Tensor, valid: Tensor) -> Tensor:
        normalized = self.attention_norm(tokens)
        attended, _ = self.attention(
            normalized, normalized, normalized,
            key_padding_mask=~valid, need_weights=False)
        tokens = tokens + self.dropout(attended)
        tokens = tokens + self.feedforward(self.feedforward_norm(tokens))
        # Padded queries can have nonzero attention outputs.  Discard them here
        # so they can never be used as content by another layer.
        return torch.where(valid.unsqueeze(-1), tokens, torch.zeros_like(tokens))


class _CrossAttentionBlock(nn.Module):
    def __init__(self, hidden: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(hidden)
        self.memory_norm = nn.LayerNorm(hidden)
        self.attention = nn.MultiheadAttention(
            hidden, heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.feedforward_norm = nn.LayerNorm(hidden)
        self.feedforward = nn.Sequential(
            nn.Linear(hidden, hidden * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden * 4, hidden), nn.Dropout(dropout))

    def forward(self, query: Tensor, memory: Tensor, valid: Tensor) -> Tensor:
        normalized_memory = self.memory_norm(memory)
        attended, _ = self.attention(
            self.query_norm(query), normalized_memory, normalized_memory,
            key_padding_mask=~valid, need_weights=False)
        query = query + self.dropout(attended)
        return query + self.feedforward(self.feedforward_norm(query))


def _position_encoder(hidden: int) -> nn.Module:
    return nn.Sequential(nn.Linear(2, hidden), nn.GELU(), nn.Linear(hidden, hidden))


def _projection(hidden: int, projection_dim: int) -> nn.Module:
    return nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden),
                         nn.GELU(), nn.Linear(hidden, projection_dim))


def _regression_head(hidden: int, n_genes: int, dropout: float) -> nn.Module:
    return nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden),
                         nn.GELU(), nn.Dropout(dropout),
                         nn.Linear(hidden, n_genes))


class NucleusNicheModel(nn.Module):
    """Predict clean log1p expression from visual features only.

    P0: center. R: center + annular ring. N: center + nuclear instances.
    NR/FULL: both branches, then nucleus-summary Query to ring Key/Value and
    a learned residual fusion gate.  Contrastive supervision is external.

    Empty sequences receive a learned token only for the corresponding empty
    examples.  The fallback token is masked for examples with genuine tokens.
    Padding features/coordinates are zeroed *before* any learned projection.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.has_nuclei = config.model in ("N", "NR", "FULL")
        self.has_ring = config.model in ("R", "NR", "FULL")
        h = config.hidden
        self.image_projection = nn.Sequential(
            nn.Linear(config.image_dim, h), nn.LayerNorm(h), nn.GELU())
        self.prediction_head = _regression_head(h, config.n_genes, config.dropout)

        if self.has_nuclei:
            self.cell_projection = nn.Linear(config.cell_dim, h)
            self.cell_position = _position_encoder(h)
            self.cell_input_norm = nn.LayerNorm(h)
            self.empty_nucleus = nn.Parameter(torch.zeros(1, 1, h))
            nn.init.normal_(self.empty_nucleus, std=0.02)
            self.nucleus_encoder = nn.ModuleList([
                _SelfAttentionBlock(h, config.heads, config.dropout)
                for _ in range(config.layers)])
            self.nucleus_readout = _CrossAttentionBlock(h, config.heads, config.dropout)
            self.nucleus_head = _regression_head(h, config.n_genes, config.dropout)
            self.nucleus_projection = _projection(h, config.projection_dim)

        if self.has_ring:
            # The same image projection encodes center and neighbor features;
            # this ring encoder never takes the center token as an input.
            self.ring_position = _position_encoder(h)
            self.ring_input_norm = nn.LayerNorm(h)
            self.empty_ring = nn.Parameter(torch.zeros(1, 1, h))
            nn.init.normal_(self.empty_ring, std=0.02)
            self.ring_encoder = nn.ModuleList([
                _SelfAttentionBlock(h, config.heads, config.dropout)
                for _ in range(config.layers)])
            self.ring_readout = _CrossAttentionBlock(h, config.heads, config.dropout)
            self.ring_head = _regression_head(h, config.n_genes, config.dropout)
            self.ring_projection = _projection(h, config.projection_dim)

        if self.has_nuclei and self.has_ring:
            self.nucleus_to_ring = _CrossAttentionBlock(h, config.heads, config.dropout)
            self.fusion_gate = nn.Sequential(
                nn.LayerNorm(h * 4), nn.Linear(h * 4, h), nn.GELU(),
                nn.Linear(h, 1), nn.Sigmoid())

    @staticmethod
    def _masked_inputs(visual: Mapping[str, Tensor], feature_key: str,
                       position_key: str, mask_key: str, feature_dim: int,
                       batch_size: int) -> Tuple[Tensor, Tensor, Tensor]:
        features = visual[feature_key]
        xy = visual[position_key]
        valid = visual[mask_key]
        if features.ndim != 3 or features.shape[0] != batch_size or features.shape[2] != feature_dim:
            raise ValueError("%s must have shape [B, L, %d]" % (feature_key, feature_dim))
        if xy.shape != features.shape[:2] + (2,):
            raise ValueError("%s must have shape [B, L, 2]" % position_key)
        if valid.shape != features.shape[:2]:
            raise ValueError("%s must have shape [B, L]" % mask_key)
        valid = valid.to(device=features.device, dtype=torch.bool)
        features = torch.where(valid.unsqueeze(-1), features, torch.zeros_like(features))
        xy = torch.where(valid.unsqueeze(-1), xy, torch.zeros_like(xy))
        return features, xy, valid

    @staticmethod
    def _with_empty_token(tokens: Tensor, valid: Tensor,
                          empty_token: Tensor) -> Tuple[Tensor, Tensor]:
        tokens = torch.where(valid.unsqueeze(-1), tokens, torch.zeros_like(tokens))
        fallback_valid = ~valid.any(dim=1, keepdim=True)
        fallback = empty_token.expand(tokens.shape[0], -1, -1)
        tokens = torch.cat((tokens, fallback), dim=1)
        valid = torch.cat((valid, fallback_valid), dim=1)
        # Mask the fallback content on nonempty rows, too.  Attention masks
        # already exclude it; zeroing keeps downstream padding semantics clear.
        tokens = torch.where(valid.unsqueeze(-1), tokens, torch.zeros_like(tokens))
        return tokens, valid

    def forward(self, visual: Mapping[str, Tensor]) -> Dict[str, Tensor]:
        center_features = visual["center"]
        if center_features.ndim != 2 or center_features.shape[1] != self.config.image_dim:
            raise ValueError("center must have shape [B, %d]" % self.config.image_dim)
        center = self.image_projection(center_features)
        batch_size = center.shape[0]
        query = center.unsqueeze(1)
        result = {}

        if self.has_nuclei:
            cells, cell_xy, cell_valid = self._masked_inputs(
                visual, "cells", "cell_xy", "cell_valid", self.config.cell_dim, batch_size)
            cell_tokens = self.cell_input_norm(
                self.cell_projection(cells) + self.cell_position(cell_xy))
            cell_tokens, cell_valid = self._with_empty_token(
                cell_tokens, cell_valid, self.empty_nucleus)
            for block in self.nucleus_encoder:
                cell_tokens = block(cell_tokens, cell_valid)
            nucleus = self.nucleus_readout(query, cell_tokens, cell_valid).squeeze(1)
            result["nucleus_prediction"] = self.nucleus_head(nucleus)
            result["z_n"] = F.normalize(self.nucleus_projection(nucleus).float(), dim=-1, eps=1e-8)

        if self.has_ring:
            rings, ring_xy, ring_valid = self._masked_inputs(
                visual, "ring", "ring_xy", "ring_valid", self.config.image_dim, batch_size)
            ring_tokens = self.ring_input_norm(
                self.image_projection(rings) + self.ring_position(ring_xy))
            ring_tokens, ring_valid = self._with_empty_token(
                ring_tokens, ring_valid, self.empty_ring)
            for block in self.ring_encoder:
                ring_tokens = block(ring_tokens, ring_valid)
            ring = self.ring_readout(query, ring_tokens, ring_valid).squeeze(1)
            result["ring_prediction"] = self.ring_head(ring)
            result["z_r"] = F.normalize(self.ring_projection(ring).float(), dim=-1, eps=1e-8)
            # Only the third CL term uses the frozen center-query-free ring readout.
            pooled_context = (ring_tokens * ring_valid.unsqueeze(-1)).sum(dim=1) / ring_valid.sum(dim=1, keepdim=True).clamp_min(1)
            result["z_context"] = F.normalize(self.ring_projection(pooled_context).float(), dim=-1, eps=1e-8)

        if self.has_nuclei and self.has_ring:
            # The nuclear summary (already center-conditioned) queries only the
            # independently encoded annular context.  This is an asymmetric
            # interaction, separate from the symmetric contrastive objective.
            interaction = self.nucleus_to_ring(
                nucleus.unsqueeze(1), ring_tokens, ring_valid).squeeze(1)
            gate = self.fusion_gate(torch.cat((center, nucleus, ring, interaction), dim=-1))
            fused = center + gate * (interaction - center) + (1.0 - gate) * (ring - center)
            result["gate"] = gate
        elif self.has_nuclei:
            fused = nucleus
        elif self.has_ring:
            fused = ring
        else:
            fused = center

        result["prediction"] = self.prediction_head(fused)
        return result
