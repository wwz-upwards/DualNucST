"""Variant-aware objective and explicit 40-epoch cosine schedule."""
import math
import torch
from torch.nn import functional as F
from pinned_losses import conditional_compatibility, _symmetric_infonce
from space import lc_weight
from pinned_helpers import augment_features


def augment_for_step(visual,seed,epoch,updates):
    device=visual['center'].device
    devices=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=='cuda' else []
    with torch.random.fork_rng(devices=devices):
        value=seed+epoch*1000003+updates
        torch.random.default_generator.manual_seed(value)
        if devices:torch.cuda.manual_seed(value)
        return augment_features(visual)


def lr_ratio(index,cfg,total=40):
    warm=cfg['warmup_epochs']
    if total<=warm+1:raise ValueError('Schedule must include decay epochs')
    if warm and index<warm:return (index+1)/warm
    progress=min(1.,max(0.,(index-warm)/(total-warm-1)))
    return cfg['min_lr_ratio']+(1-cfg['min_lr_ratio'])*.5*(1+math.cos(math.pi*progress))


def objective(o,y,anchor,context,visual,cfg,epoch,total,variant,lc_mode):
    zero=o['prediction'].sum()*0
    mse=F.mse_loss(o['prediction'],y);rmse=F.mse_loss(o['ring_prediction'],y)
    z=anchor(y);ry=_symmetric_infonce(o['z_r'],z,cfg['tau_ry'])
    ny=nmse=lc=zero
    if variant!='without_nuclei':
        valid=context['ring_valid'].to(y.device)&visual['ring_valid']
        agreement=conditional_compatibility(y,context['ring_y'].to(y.device),valid)
        ny=_symmetric_infonce(o['z_n'],z,cfg['tau_ny'])
        nmse=F.mse_loss(o['nucleus_prediction'],y)
        lc_view=o['z_r'] if lc_mode=='ring' else o['z_context']
        lc=_symmetric_infonce(o['z_n'],lc_view,cfg['tau_lc'],agreement)
    if cfg['trend_kind']=='cosine':trend=1-F.cosine_similarity(o['prediction'],y,dim=1,eps=1e-8).mean()
    else:
        pc=o['prediction']-o['prediction'].mean(0);yc=y-y.mean(0);valid_genes=yc.square().sum(0)>1e-10
        corr=(pc*yc).sum(0)/(pc.square().sum(0).sqrt().clamp_min(1e-6)*yc.square().sum(0).sqrt().clamp_min(1e-6))
        trend=1-corr[valid_genes].mean() if valid_genes.any() else zero
    cl=min(1.,epoch/5.)*(cfg['lambda_ny']*ny+cfg['lambda_ry']*ry)+lc_weight(cfg,epoch,total)*lc
    loss=mse+cfg['aux_nucleus']*nmse+cfg['aux_ring']*rmse+cfg['trend_weight']*trend+cl
    return loss,dict(total=loss,mse=mse,nucleus_mse=nmse,ring_mse=rmse,ny=ny,ry=ry,lc=lc,weighted_cl=cl,trend=trend)
