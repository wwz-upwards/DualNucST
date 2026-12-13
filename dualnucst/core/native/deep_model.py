"""Searchable visual model over frozen pathology features."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from pinned_model import NucleusNicheModel,ModelConfig

class TemperatureAttention(nn.MultiheadAttention):
    """The original Q/K/V projections and masks, with explicit logit temperature."""
    def __init__(self,old,temperature,dropout):
        super().__init__(old.embed_dim,old.num_heads,dropout=dropout,batch_first=True)
        self.load_state_dict(old.state_dict());self.temperature=float(temperature)
        if self.temperature<=0:raise ValueError('Attention temperature must be positive')
    def forward(self,query,key,value,key_padding_mask=None,need_weights=False,**kwargs):
        if kwargs or need_weights or not self._qkv_same_embed_dim:raise ValueError('Unsupported attention mode')
        e=self.embed_dim;w=self.in_proj_weight;b=self.in_proj_bias
        q=F.linear(query,w[:e],None if b is None else b[:e]);k=F.linear(key,w[e:2*e],None if b is None else b[e:2*e]);v=F.linear(value,w[2*e:],None if b is None else b[2*e:])
        n,t,_=q.shape;s=k.shape[1];h=self.num_heads;d=e//h
        q=q.reshape(n,t,h,d).transpose(1,2);k=k.reshape(n,s,h,d).transpose(1,2);v=v.reshape(n,s,h,d).transpose(1,2)
        logits=(q@k.transpose(-2,-1))/(math.sqrt(d)*self.temperature)
        if key_padding_mask is not None:logits=logits.masked_fill(key_padding_mask[:,None,None,:],float('-inf'))
        weights=F.softmax(logits,dim=-1);weights=F.dropout(weights,p=self.dropout,training=self.training)
        z=(weights@v).transpose(1,2).reshape(n,t,e)
        return self.out_proj(z),None

class ResidualAdapter(nn.Module):
    def __init__(self,base,width,bottleneck,scale,dropout):
        super().__init__();self.base=base;self.scale=float(scale)
        self.adapter=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,bottleneck),nn.GELU(),nn.Dropout(dropout),nn.Linear(bottleneck,width))
        nn.init.zeros_(self.adapter[-1].weight);nn.init.zeros_(self.adapter[-1].bias)
    def forward(self,x):
        x=self.base(x);return x+self.scale*self.adapter(x)

class Gate(nn.Module):
    def __init__(self,bias,temperature):super().__init__();self.bias=float(bias);self.temperature=float(temperature)
    def forward(self,x):return torch.sigmoid(x/self.temperature+self.bias)

def build(config,n,image_dim=4608,cell_dim=384):
    model=NucleusNicheModel(ModelConfig('FULL',image_dim=image_dim,cell_dim=cell_dim,n_genes=n,hidden=config['hidden'],heads=config['heads'],layers=config['layers'],
                                       dropout=.1,projection_dim=config['projection_dim']))
    model.image_projection=ResidualAdapter(model.image_projection,config['hidden'],config['adapter_bottleneck'],config['adapter_scale'],config['adapter_dropout'])
    model.fusion_gate[-1]=Gate(config['gate_bias'],config['gate_temperature'])
    for projection in ('nucleus_projection','ring_projection'):
        old=getattr(model,projection);setattr(model,projection,nn.Sequential(*list(old.children())[:-1],nn.Dropout(config['projection_dropout']),old[-1]))
    for block in [*model.ring_encoder,model.ring_readout,model.nucleus_to_ring]:
        block.attention=TemperatureAttention(block.attention,config['ring_attention_temperature'],config['ring_dropout'])
        for module in block.modules():
            if isinstance(module,nn.Dropout):module.p=config['ring_dropout']
    return model
