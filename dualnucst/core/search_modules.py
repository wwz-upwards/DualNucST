"""Bottleneck readout and low-rank residual modules."""
import hashlib
import torch
from torch import nn
from readout_native import CompressedReadout, linear
from residual_native import ConservativeResidual


class M2VariableWidth(CompressedReadout):
    def __init__(self, old, seed=42, width=64):
        if width not in (64, 96, 128, 192):
            raise ValueError('Unsupported M2 search width')
        super().__init__(old, 'M2', seed, 64)
        if width != 64:
            self.width = width
            self.down = linear(384, width, seed, bytes.fromhex("56325f4d325f646f776e5f3338345f2564").decode("ascii") % width)
            self.restore = linear(width, 384, seed, bytes.fromhex("56325f4d325f726573746f72655f25645f333834").decode("ascii") % width)


class R1VariableRank(ConservativeResidual):
    def __init__(self, base, seed=42, rank=32):
        if rank not in (16, 32, 64, 128):
            raise ValueError('Unsupported R1 search rank')
        super().__init__(base, seed)
        if rank != 32:
            tag = int.from_bytes(hashlib.sha256(('E05_R1_SHARED_ADAPTER|' + str(seed)).encode()).digest()[:8], 'little') % (2**63 - 1)
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(tag)
                self.adapter = nn.Sequential(nn.Linear(384, rank), nn.GELU(), nn.Linear(rank, 384))
                for layer in self.adapter:
                    if isinstance(layer, nn.Linear):
                        nn.init.xavier_uniform_(layer.weight)
                        nn.init.zeros_(layer.bias)
