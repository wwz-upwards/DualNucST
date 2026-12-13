"""100% Native DualNucST (M2-FULL + OutZeroMean) engine importing verbatim ALEX_RUN modules & config."""
import os, sys, json, time, random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PKG_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PKG_ROOT.parent
NATIVE_ROOT = PKG_ROOT / "core"
CFG_PATH = REPO_ROOT / "configs" / "default_config.json"

for p in [str(NATIVE_ROOT / "native"), str(NATIVE_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from ablation_model import build as native_build
from search_modules import M2VariableWidth, R1VariableRank
from pinned_losses import ExpressionAnchor
from ablation_objective import objective as native_objective, augment_for_step, lr_ratio

def load_native_cfg():
    raw = json.loads(CFG_PATH.read_text("utf-8-sig"))
    cfg = dict(raw["config"] if "config" in raw else raw)
    cfg.setdefault("nucleus_bottleneck", 64)
    cfg.setdefault("residual_rank", 32)
    return cfg

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def pearson_cols(y, p):
    yc, pc = y - y.mean(0, keepdims=True), p - p.mean(0, keepdims=True)
    den = np.sqrt((yc * yc).sum(0) * (pc * pc).sum(0))
    ok = den > 1e-12
    r = np.zeros(y.shape[1], dtype=np.float64)
    r[ok] = (yc[:, ok] * pc[:, ok]).sum(0) / den[ok]
    return r, ok

def build_native_model(num_genes: int, cfg: dict, variant: str = "full", use_ozm: bool = True, seed: int = 42, *, img_dim: int = 4608):
    base = native_build(cfg, num_genes, img_dim, 384, variant, seed)
    if variant != "without_nuclei":
        with torch.random.fork_rng(devices=[]):
            base.nucleus_readout = M2VariableWidth(base.nucleus_readout, seed, cfg["nucleus_bottleneck"])
        model = R1VariableRank(base, seed, cfg["residual_rank"])
    else:
        model = base
    with torch.random.fork_rng(devices=[]):
        model.retrieval_anchor = ExpressionAnchor(num_genes, 384, cfg["projection_dim"])

    model.output_macro_head = nn.Sequential(
        nn.LayerNorm(768), nn.Linear(768, 256), nn.LayerNorm(256), nn.GELU(),
        nn.Linear(256, num_genes, bias=False),
    )
    model.alpha = nn.Parameter(torch.zeros(1), requires_grad=use_ozm)
    model._macro_mean = None
    model._last_dy = None
    model._last_ybase = None
    model._use_ozm = use_ozm

    inner = model.base if hasattr(model, "base") else model
    def pre_hook(module, args):
        h = args[0]
        g = inner.image_projection(model._macro_mean[:1]).expand(len(h), -1)
        model._last_dy = model.output_macro_head(torch.cat((h, g), dim=1))
        return args
    def post_hook(module, args, ybase):
        model._last_ybase = ybase
        return ybase
    inner.prediction_head.register_forward_pre_hook(pre_hook)
    inner.prediction_head.register_forward_hook(post_hook)
    return model

def full_slide_spatial_loss(pred: torch.Tensor, target: torch.Tensor):
    pm, tm = pred.mean(dim=0, keepdim=True), target.mean(dim=0, keepdim=True)
    pc, tc = pred - pm, target - tm
    valid = tc.square().sum(dim=0) > 1e-12
    if not valid.any():
        return pred.sum() * 0.0
    pc_v, tc_v = pc[:, valid], tc[:, valid]
    pcc = (pc_v * tc_v).sum(dim=0) / torch.sqrt((pc_v.square().sum(dim=0) + 1e-8) * (tc_v.square().sum(dim=0) + 1e-8))
    pv, tv = pc_v.square().mean(dim=0), tc_v.square().mean(dim=0)
    cov = (pc_v * tc_v).mean(dim=0)
    ccc = (2.0 * cov) / (pv + tv + (pm[0, valid] - tm[0, valid]).square() + 1e-8)
    return 0.5 * (1.0 - pcc).mean() + 0.5 * (1.0 - ccc).mean()

def train_and_eval_fold(sp, secs, make_batch_fn, out_dir: Path, device, variant="full", use_ozm=True, epochs=60, seed=42, tag="NATIVE"):
    te_slides = sp["test"] if isinstance(sp["test"], list) else [sp["test"]]
    va_slides = sp["val"] if isinstance(sp["val"], list) else [sp["val"]]
    tr_slides = sp["train"]
    tdir_d = out_dir / f"DualNucST_DIRECT_{sp['fold']}_seed{seed}"
    tdir_f = out_dir / f"DualNucST_FUSION_{sp['fold']}_seed{seed}"
    if all((tdir_f / "predictions_best" / f"{s}.npz").exists() for s in te_slides):
        print(f"[{tag} {sp['fold']}] Already done, skipping.", flush=True)
        return

    t0 = time.time()
    cfg = load_native_cfg()
    set_seed(seed)
    num_genes = secs[tr_slides[0]]["y"].shape[1]

    all_im = np.concatenate([secs[s]["features"] for s in tr_slides], 0)
    im_mu = all_im.mean(0, keepdims=True).astype(np.float32)
    im_sd = (all_im.std(0, keepdims=True) + 1e-6).astype(np.float32)
    all_ce = np.concatenate([secs[s]["cell_emb"].astype(np.float32) for s in tr_slides if len(secs[s]["cell_emb"]) > 0], 0)
    c_mu = all_ce.mean(0, keepdims=True).astype(np.float32)
    c_sd = (all_ce.std(0, keepdims=True) + 1e-6).astype(np.float32)
    del all_im, all_ce

    slide_means = {
        s: torch.from_numpy(((secs[s]["features"] - im_mu) / im_sd).mean(0, keepdims=True)).to(device)
        for s in tr_slides + va_slides + te_slides
    }

    model = build_native_model(num_genes, cfg, variant=variant, use_ozm=use_ozm, seed=seed).to(device)
    inner = model.base if hasattr(model, "base") else model
    adapter_params = list(inner.image_projection.adapter.parameters()) if hasattr(inner.image_projection, "adapter") else []
    adapter_ids = {id(p) for p in adapter_params}
    other_params = [p for p in model.parameters() if p.requires_grad and id(p) not in adapter_ids]
    param_groups = [{"params": [p for p in adapter_params if p.requires_grad], "lr": cfg["lr_head"] * cfg["lr_adapter_ratio"]},
                    {"params": other_params, "lr": cfg["lr_head"]}]
    optimizer = torch.optim.AdamW([g for g in param_groups if g["params"]], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda ep_idx: lr_ratio(ep_idx, cfg, epochs))
    bs = int(cfg.get("batch_size", 128))

    # Build ring neighbor y indices per slide for native LC conditional_compatibility
    ring_y_idx = {}
    for s in tr_slides:
        xy = secs[s]["coords"]
        d2 = np.sum((xy[:, None, :] - xy[None, :, :]) ** 2, axis=-1)
        ring_y_idx[s] = np.argsort(d2, axis=1)[:, 1:21]  # (N, 20)

    def infer_slide(s):
        model.eval()
        sec = secs[s]
        n = len(sec["y"])
        model._macro_mean = slide_means[s]
        yb_l, dy_l, zr_l = [], [], []
        with torch.inference_mode():
            for i0 in range(0, n, 256):
                rows = np.arange(i0, min(n, i0 + 256))
                out = model(make_batch_fn(sec, rows, im_mu, im_sd, c_mu, c_sd, device))
                yb_l.append(model._last_ybase.cpu())
                dy_l.append(model._last_dy.cpu())
                zr_l.append(out["z_r"].cpu())
        yb, dy = torch.cat(yb_l, 0), torch.cat(dy_l, 0)
        dy_c = dy - dy.double().mean(0, keepdim=True).to(dy.dtype)
        pred = (yb + (model.alpha.detach().cpu() * dy_c if use_ozm else 0.0)).numpy()
        return pred, torch.cat(zr_l, 0).numpy()

    updates = 0
    best_pcc, best_ep, best_st = -1e9, 0, None
    for ep in range(1, epochs + 1):
        # Ramp spatial beta exactly as native config (start_epoch=6, ramp=5, beta=0.3)
        if ep < cfg["pcc_start_epoch"]:
            beta_sp = 0.0
        else:
            beta_sp = cfg["pcc_beta"] * min(1.0, (ep - cfg["pcc_start_epoch"] + 1) / max(1, cfg["pcc_ramp_epochs"]))

        order = list(tr_slides)
        random.shuffle(order)
        for s in order:
            model.train()
            sec = secs[s]
            n = len(sec["y"])
            model._macro_mean = slide_means[s]
            y_true = torch.from_numpy(sec["y"]).to(device)
            step_seed = updates

            # Pass 1: collect exact full-slide ybase & dy with identical deterministic augmentation
            yb_c, dy_c_l = [], []
            with torch.no_grad():
                for j, i0 in enumerate(range(0, n, bs)):
                    rows = np.arange(i0, min(n, i0 + bs))
                    vb = augment_for_step(make_batch_fn(sec, rows, im_mu, im_sd, c_mu, c_sd, device), seed, ep, step_seed + j)
                    model(vb)
                    yb_c.append(model._last_ybase.detach())
                    dy_c_l.append(model._last_dy.detach())

            yb_all = torch.cat(yb_c, 0).detach().requires_grad_(True)
            dy_all = torch.cat(dy_c_l, 0).detach().requires_grad_(True)
            if use_ozm:
                alpha_leaf = model.alpha.detach().requires_grad_(True)
                dy_c = dy_all - dy_all.double().mean(0, keepdim=True).to(dy_all.dtype)
                pred_all = yb_all + alpha_leaf * dy_c
                loss_main = F.mse_loss(pred_all, y_true) + beta_sp * full_slide_spatial_loss(pred_all, y_true)
                g_yb, g_dy, g_alpha = torch.autograd.grad(loss_main, [yb_all, dy_all, alpha_leaf])
            else:
                pred_all = yb_all
                loss_main = F.mse_loss(pred_all, y_true) + beta_sp * full_slide_spatial_loss(pred_all, y_true)
                (g_yb,) = torch.autograd.grad(loss_main, [yb_all])
                g_dy, g_alpha = None, None

            # Pass 2: replay with exact native aux_objective (NY + RY + LC + aux_nucleus + aux_ring + trend)
            optimizer.zero_grad(set_to_none=True)
            for j, i0 in enumerate(range(0, n, bs)):
                i1 = min(n, i0 + bs)
                rows = np.arange(i0, i1)
                vb = augment_for_step(make_batch_fn(sec, rows, im_mu, im_sd, c_mu, c_sd, device), seed, ep, step_seed + j)
                out = model(vb)
                yb_gt = y_true[i0:i1]
                ry_idx = ring_y_idx[s][rows]
                ctx = dict(
                    ring_valid=vb["ring_valid"],
                    ring_y=y_true[torch.from_numpy(ry_idx).to(device)],
                )
                full_aux, terms = native_objective(out, yb_gt, model.retrieval_anchor, ctx, vb, cfg, ep, epochs, variant, "context")
                aux_loss = (full_aux - terms["mse"]) * ((i1 - i0) / n)
                if use_ozm:
                    torch.autograd.backward([model._last_ybase, model._last_dy, aux_loss],
                                            [g_yb[i0:i1], g_dy[i0:i1], torch.ones_like(aux_loss)])
                else:
                    torch.autograd.backward([model._last_ybase, aux_loss],
                                            [g_yb[i0:i1], torch.ones_like(aux_loss)])
            if use_ozm and g_alpha is not None:
                model.alpha.grad = g_alpha.detach().clone()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            optimizer.step()
            updates += (n + bs - 1) // bs

        scheduler.step()
        va_pccs = []
        for s in va_slides:
            vp, _ = infer_slide(s)
            rv, ok = pearson_cols(secs[s]["y"], vp)
            va_pccs.append(float(rv[ok].mean()))
        mp = float(np.mean(va_pccs))
        if mp > best_pcc:
            best_pcc, best_ep = mp, ep
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 20 == 0 or ep == 1:
            print(f"[{tag} {sp['fold']}] ep={ep:02d}/{epochs} val_PCCM={mp:.4f} (best={best_pcc:.4f}@{best_ep})", flush=True)

    # Retrieval fusion with native top_k=400, temp=0.10
    model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    tr_k, tr_v = [], []
    for s in tr_slides:
        _, zr = infer_slide(s)
        tr_k.append(zr); tr_v.append(secs[s]["y"])
    tr_kt = F.normalize(torch.from_numpy(np.concatenate(tr_k, 0)).to(device), dim=-1)
    tr_vt = torch.from_numpy(np.concatenate(tr_v, 0)).to(device)

    def retrieve(zr_np, top_k=400, temp=0.10):
        q = F.normalize(torch.from_numpy(zr_np).to(device), dim=-1)
        k_eff = min(top_k, tr_kt.shape[0])
        out_l = []
        with torch.no_grad():
            for i0 in range(0, len(q), 512):
                sim = q[i0:i0+512] @ tr_kt.T
                vals, idx = sim.topk(k_eff, dim=1)
                w = torch.softmax(vals / temp, dim=1)
                out_l.append((w[:, :, None] * tr_vt[idx]).sum(1).cpu().numpy())
        return np.concatenate(out_l, 0)

    va_c = {s: infer_slide(s) for s in va_slides}
    va_r = {s: retrieve(va_c[s][1]) for s in va_slides}
    best_w, best_fp = 0.75, -1e9
    for w in [1.0, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6]:
        ps = [float(pearson_cols(secs[s]["y"], w * va_c[s][0] + (1.0 - w) * va_r[s])[0].mean()) for s in va_slides]
        if np.mean(ps) > best_fp:
            best_fp, best_w = float(np.mean(ps)), w

    (tdir_d / "predictions_best").mkdir(parents=True, exist_ok=True)
    (tdir_f / "predictions_best").mkdir(parents=True, exist_ok=True)
    for s in te_slides:
        dp, zr = infer_slide(s)
        fp = best_w * dp + (1.0 - best_w) * retrieve(zr)
        np.savez_compressed(tdir_d / "predictions_best" / f"{s}.npz", y_pred=dp.astype(np.float32))
        np.savez_compressed(tdir_f / "predictions_best" / f"{s}.npz", y_pred=fp.astype(np.float32), best_w=best_w)
    print(f"[{tag} {sp['fold']}] DONE in {time.time()-t0:.1f}s | best_val={best_pcc:.4f}@{best_ep} | w={best_w}", flush=True)
