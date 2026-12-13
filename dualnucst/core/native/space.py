"""Finite adaptive three-stage grid; never selects LC=0 as candidate."""
import hashlib,json,math,random

GRID={
 'radius_um':[300,400,500,600], 'neighbors':[8,12,16,20,24],
 'ring_attention_temperature':[.5,.75,1.,1.5,2.], 'ring_dropout':[0.,.1,.2,.3],
 'lambda_ny':[.01,.02,.04,.08,.12], 'lambda_ry':[.01,.02,.04,.08,.12],
 'lambda_lc':[.002,.005,.01,.02,.04], 'tau_ny':[.03,.05,.07,.1], 'tau_ry':[.03,.05,.07,.1],
 'tau_lc':[.07,.1,.2,.3,.5], 'lc_schedule':['constant','warmup_decay'], 'lc_warmup_epochs':[0,3,5,10],
 'hidden':[128,256,384], 'heads':[4,8], 'layers':[1,2,3],
 'projection_dim':[64,128,256], 'projection_dropout':[0.,.1,.2,.3],
 'gate_bias':[-2.,-1.5,-1.,-.5,0.,.5,1.], 'gate_temperature':[.3,.5,.7,1.,1.5,2.],
 'adapter_scale':[.05,.1,.25,.5,1.], 'adapter_bottleneck':[16,32,64,128], 'adapter_dropout':[0.,.1,.2,.3],
 'aux_nucleus':[0.,.01,.02,.05,.1], 'aux_ring':[0.,.01,.02,.05,.1],
 'trend_kind':['pcc','cosine'], 'trend_weight':[0.,.02,.05,.1,.2],
 'lr_head':[1e-5,2e-5,5e-5,1e-4,2e-4,5e-4], 'lr_adapter_ratio':[.1,.3,1.,2.],
 'weight_decay':[1e-5,1e-4,1e-3,1e-2,5e-2], 'batch_size':[32,64,128],
 'warmup_epochs':[0,3,5,10], 'min_lr_ratio':[.01,.05,.1,.2], 'grad_clip':[.5,1.,2.,5.,10.]
}
def canonical(config,control=False):
    assert set(config)==set(GRID),'Unknown or missing search parameter'
    for key,values in GRID.items():
        if key=='lambda_lc' and control and config[key]==0:continue
        assert config[key] in values,(key,config[key])
    assert config['lambda_ny']>0 and config['lambda_ry']>0
    assert config['lambda_lc']>0 or (control and config['lambda_lc']==0)
    return dict(config)
def key(config,n,seed,role):
    b=json.dumps(dict(config=config,N=n,seed=seed,role=role),sort_keys=True,separators=(',',':')).encode()
    return hashlib.sha256(b).hexdigest()
def phase1(count=40):
    rng=random.Random(20261027);columns={}
    for name,values in GRID.items():
        v=[values[i%len(values)] for i in range(count)];rng.shuffle(v);columns[name]=v
    out=[{key:values[i] for key,values in columns.items()} for i in range(count)]
    for config in out:canonical(config)
    assert len({json.dumps(v,sort_keys=True) for v in out})==count
    return out
def refine(winners,count,seed,changes,previous=()):
    """Deterministic adaptive grid patches around prior stage leaders."""
    assert winners
    rng=random.Random(seed);seen={json.dumps(x,sort_keys=True) for x in [*winners,*previous]};out=[];keys=list(GRID)
    while len(out)<count:
        c=dict(winners[len(out)%len(winners)])
        for name in rng.sample(keys,changes):c[name]=rng.choice(GRID[name])
        token=json.dumps(c,sort_keys=True)
        if token in seen:continue
        canonical(c);seen.add(token);out.append(c)
    return out
def lc_weight(c,epoch,total):
    warmup=c['lc_warmup_epochs'];ramp=1. if warmup==0 else min(1.,epoch/warmup)
    if c['lc_schedule']=='constant':return c['lambda_lc']*ramp
    # Retain a positive floor: LC does not vanish late in training.
    return c['lambda_lc']*ramp*(.2+.8*min(1.,max(0.,(total-epoch)/max(1,total-warmup))))
