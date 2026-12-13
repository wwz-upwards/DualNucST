"""Apply a scoped low-rank residual update to the fused feature."""
import hashlib
import torch
from torch import nn
from common import need

class ConservativeResidual(nn.Module):
    """Native scalar gate reused once. No duplicate gate or changed native heads."""
    def __init__(self,base,seed):
        super().__init__();self.base=base
        tag=int.from_bytes(hashlib.sha256(('E05_R1_SHARED_ADAPTER|'+str(seed)).encode()).digest()[:8],'little')%(2**63-1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(tag)
            self.adapter=nn.Sequential(nn.Linear(384,32),nn.GELU(),nn.Linear(32,384))
            for layer in self.adapter:
                if isinstance(layer,nn.Linear):nn.init.xavier_uniform_(layer.weight);nn.init.zeros_(layer.bias)
        self.scale=nn.Parameter(torch.zeros(()));self._ctx=None;self.last_diagnostics={};self._handles=[]
        def center(module,args,out):
            if self._ctx is not None and out.ndim==2:self._ctx['center']=out
        def ring(module,args,out):self._ctx['ring']=out.squeeze(1)
        def nucleus(module,args):self._ctx['nucleus']=args[0].squeeze(1)
        def interaction(module,args,out):self._ctx['interaction']=out.squeeze(1)
        def gate(module,args,out):self._ctx['gate']=out
        self._handles += [base.image_projection.register_forward_hook(center),base.ring_readout.register_forward_hook(ring),
            base.nucleus_to_ring.register_forward_pre_hook(nucleus),base.nucleus_to_ring.register_forward_hook(interaction),
            base.fusion_gate.register_forward_hook(gate),base.prediction_head.register_forward_pre_hook(self._replace)]
    @property
    def image_projection(self):return self.base.image_projection
    def _replace(self,module,args):
        c=self._ctx;need(c is not None and {'ring','interaction','gate','count','nucleus','center'}<=set(c),'Missing native fusion boundary evidence')
        mask=(c['count']>0).to(c['ring'].dtype).unsqueeze(-1)
        correction=self.scale*mask*c['gate']*self.adapter(c['interaction']-c['ring'])
        fused=c['ring']+correction
        self.last_diagnostics=dict(gate=c['gate'].detach(),correction_norm=correction.detach().norm(dim=1),
            reference_ring_norm=c['ring'].detach().norm(dim=1),real_token_count=c['count'].detach(),
            fused_minus_ring=(fused-c['ring']).detach(),lambda_value=self.scale.detach().clone())
        return (fused,)
    def forward(self,visual):
        need(self._ctx is None,'Nested/shared forward is unsupported in this single-GPU worker')
        self._ctx=dict(count=visual['cell_valid'].sum(1))
        try:return self.base(visual)
        finally:self._ctx=None
