"""V4 changes CA① only. Original residual, norms, FFN and empty-token policy remain."""
import math,hashlib
import torch
from torch import nn
from torch.nn import functional as F
from common import need

def linear(in_dim,out_dim,seed,tag):
 # Independent tagged streams preserve all compatible shared initial weights.
 value=int.from_bytes(hashlib.sha256(f'V4|{seed}|{tag}'.encode()).digest()[:8],'little')%(2**63-1)
 with torch.random.fork_rng(devices=[]):
  torch.manual_seed(value);layer=nn.Linear(in_dim,out_dim);nn.init.xavier_uniform_(layer.weight);nn.init.zeros_(layer.bias)
 return layer

class CompressedReadout(nn.Module):
 def __init__(self,old,kind,seed=42,width=64):
  super().__init__();need(kind in ['M2','M3-Sym','M3-Asym'] and width==64,'Only locked64D V4 candidates are implemented')
  need(old.attention.embed_dim==384 and old.attention.num_heads==8,'Reference attention differs')
  self.kind=kind;self.width=width;self.heads=8;self.dk=8 if kind=='M3-Sym' else 16;self.dv=8
  self.query_norm=old.query_norm;self.memory_norm=old.memory_norm;self.dropout=old.dropout;self.feedforward_norm=old.feedforward_norm;self.feedforward=old.feedforward
  self.down=linear(384,64,seed,'common_down_384_64');self.last_shapes={}
  if kind=='M2':self.attention=old.attention;self.restore=linear(64,384,seed,'M2_restore_64_384')
  else:
   self.query=linear(384,128,seed,'Q128');self.key=linear(64,128,seed,'K128')
   if self.dk==8:
    q=self.query;k=self.key;indices=torch.cat([torch.arange(h*16,h*16+8) for h in range(8)])
    self.query=nn.Linear(384,64);self.key=nn.Linear(64,64)
    with torch.no_grad():self.query.weight.copy_(q.weight[indices]);self.query.bias.copy_(q.bias[indices]);self.key.weight.copy_(k.weight[indices]);self.key.bias.copy_(k.bias[indices])
   self.value=linear(64,64,seed,'common_V64');self.output=linear(64,384,seed,'common_O64_384');self.attention_dropout=float(old.attention.dropout)

 def forward(self,query,memory,valid):
  need(query.ndim==3 and query.shape[2]==384 and memory.ndim==3 and memory.shape[0]==query.shape[0] and memory.shape[2]==384,'Readout shape mismatch')
  need(valid.dtype==torch.bool and valid.shape==memory.shape[:2] and bool(valid.any(1).all()),'Missing valid memory: use full model learned-empty-token fallback')
  # Padding must be safe even if a caller supplies NaN/Inf in masked slots.
  clean=torch.where(valid.unsqueeze(-1),memory,torch.zeros_like(memory));z=F.gelu(self.down(self.memory_norm(clean)));qnorm=self.query_norm(query)
  if self.kind=='M2':
   mem=self.restore(z);attended,_=self.attention(qnorm,mem,mem,key_padding_mask=~valid,need_weights=False)
   self.last_shapes=dict(query=list(query.shape),bottleneck=list(z.shape),restored_memory=list(mem.shape))
  else:
   b,t,_=query.shape;s=memory.shape[1]
   q=self.query(qnorm).reshape(b,t,8,self.dk).transpose(1,2);k=self.key(z).reshape(b,s,8,self.dk).transpose(1,2);v=self.value(z).reshape(b,s,8,self.dv).transpose(1,2)
   scores=(q@k.transpose(-2,-1))/math.sqrt(self.dk);scores=scores.masked_fill(~valid[:,None,None,:],float('-inf'));weights=F.softmax(scores,dim=-1);weights=F.dropout(weights,p=self.attention_dropout,training=self.training)
   merged=(weights@v).transpose(1,2).reshape(b,t,64);attended=self.output(merged)
   self.last_shapes=dict(Q=list(q.shape),K=list(k.shape),V=list(v.shape),merged=list(merged.shape),projected=list(attended.shape),scale=math.sqrt(self.dk))
  query=query+self.dropout(attended)
  return query+self.feedforward(self.feedforward_norm(query))
