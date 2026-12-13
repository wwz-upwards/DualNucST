"""without_nuclei=R, mean_nuclei=masked-mean nuclear summary, full=unchanged original FULL."""
import torch
from torch import nn
from torch.nn import functional as F
from pinned_model import NucleusNicheModel, ModelConfig
from deep_model import build as original_build, ResidualAdapter, Gate, TemperatureAttention


class MeanNucleusModel(NucleusNicheModel):
    def __init__(self, config):
        super().__init__(config)
        del self.nucleus_encoder
        del self.nucleus_readout

    def forward(self, visual):
        center=self.image_projection(visual['center']);query=center.unsqueeze(1);batch=len(center)
        cells,xy,valid=self._masked_inputs(visual,'cells','cell_xy','cell_valid',self.config.cell_dim,batch)
        tokens=self.cell_input_norm(self.cell_projection(cells)+self.cell_position(xy))
        tokens,valid=self._with_empty_token(tokens,valid,self.empty_nucleus)
        nucleus=(tokens*valid.unsqueeze(-1)).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
        rings,xy,valid=self._masked_inputs(visual,'ring','ring_xy','ring_valid',self.config.image_dim,batch)
        tokens=self.ring_input_norm(self.image_projection(rings)+self.ring_position(xy))
        tokens,valid=self._with_empty_token(tokens,valid,self.empty_ring)
        for block in self.ring_encoder:tokens=block(tokens,valid)
        ring=self.ring_readout(query,tokens,valid).squeeze(1)
        pooled=(tokens*valid.unsqueeze(-1)).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
        interaction=self.nucleus_to_ring(nucleus.unsqueeze(1),tokens,valid).squeeze(1)
        gate=self.fusion_gate(torch.cat((center,nucleus,ring,interaction),dim=-1))
        fused=center+gate*(interaction-center)+(1-gate)*(ring-center)
        return dict(prediction=self.prediction_head(fused),nucleus_prediction=self.nucleus_head(nucleus),
                    ring_prediction=self.ring_head(ring),gate=gate,
                    z_n=F.normalize(self.nucleus_projection(nucleus).float(),dim=-1,eps=1e-8),
                    z_r=F.normalize(self.ring_projection(ring).float(),dim=-1,eps=1e-8),
                    z_context=F.normalize(self.ring_projection(pooled).float(),dim=-1,eps=1e-8))


def build(config,n,image_dim=4608,cell_dim=384,variant='full',seed=42):
    if variant not in ('without_nuclei','mean_nuclei','full'):raise ValueError('Unknown ablation')
    # CPU initialization only. full and the common state source use the original builder.
    torch.random.default_generator.manual_seed(seed)
    reference=original_build(config,n,image_dim,cell_dim)
    common_rng=torch.get_rng_state()
    if variant=='full':return reference
    cls=MeanNucleusModel if variant=='mean_nuclei' else NucleusNicheModel
    model=cls(ModelConfig('FULL' if variant=='mean_nuclei' else 'R',image_dim=image_dim,cell_dim=cell_dim,
                         n_genes=n,hidden=config['hidden'],heads=config['heads'],layers=config['layers'],
                         dropout=.1,projection_dim=config['projection_dim']))
    model.image_projection=ResidualAdapter(model.image_projection,config['hidden'],config['adapter_bottleneck'],config['adapter_scale'],config['adapter_dropout'])
    if variant=='mean_nuclei':model.fusion_gate[-1]=Gate(config['gate_bias'],config['gate_temperature'])
    for name in ('nucleus_projection','ring_projection'):
        if hasattr(model,name):
            old=getattr(model,name)
            setattr(model,name,nn.Sequential(*list(old.children())[:-1],nn.Dropout(config['projection_dropout']),old[-1]))
    blocks=[*model.ring_encoder,model.ring_readout]
    if variant=='mean_nuclei':blocks.append(model.nucleus_to_ring)
    for block in blocks:
        block.attention=TemperatureAttention(block.attention,config['ring_attention_temperature'],config['ring_dropout'])
        for module in block.modules():
            if isinstance(module,nn.Dropout):module.p=config['ring_dropout']
    state=reference.state_dict()
    model.load_state_dict({k:state[k] for k in model.state_dict()},strict=True)
    torch.set_rng_state(common_rng)
    return model
