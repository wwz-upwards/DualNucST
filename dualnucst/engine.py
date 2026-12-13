#!/usr/bin/env python3
"""Two-pass training, validation-only selection and held-out prediction."""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree

from .inference import DEFAULT_FUSION_MODE, FUSION_MODES, fuse_predictions
from .metrics import verify_fold_isolation
from .retrieval import build_reference_keys, retrieve_expression

PKG_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PKG_ROOT.parent
REF_CODE = PKG_ROOT / "core"
REF_NATIVE = REF_CODE / "native"

for p in (str(REF_NATIVE), str(REF_CODE)):
    if p not in sys.path:
        sys.path.insert(0, p)

NATIVE_CFG = json.loads((REPO_ROOT / "configs" / "default_config.json").read_text("utf-8"))

def pearson_cols(y: np.ndarray, p: np.ndarray):
    yc = y - y.mean(0, keepdims=True)
    pc = p - p.mean(0, keepdims=True)
    den = np.sqrt((yc ** 2).sum(0) * (pc ** 2).sum(0))
    ok = den > 1e-12
    r = np.zeros(y.shape[1], dtype=np.float64)
    r[ok] = (yc[:, ok] * pc[:, ok]).sum(0) / den[ok]
    return r, ok

def fixed_validity_f64(y: torch.Tensor, threshold: float = 1e-12):
    yf = y.to(torch.float64)
    centered = yf - yf.mean(0)
    return centered.square().sum(0) > threshold

def native_pcc_ccc_terms(pred: torch.Tensor, y: torch.Tensor, valid: torch.Tensor, eps_variance: float = 1e-8):
    p = pred.to(torch.float64)
    target = y.to(torch.float64)
    pc = p - p.mean(0)
    yc = target - target.mean(0)
    truth_ss = yc.square().sum(0)
    rho_pcc = (pc[:, valid] * yc[:, valid]).sum(0) / (
        torch.sqrt(pc[:, valid].square().sum(0) + len(p) * eps_variance) * torch.sqrt(truth_ss[valid])
    )
    rho_ccc = 2.0 * (pc[:, valid] * yc[:, valid]).mean(0) / (
        pc[:, valid].square().mean(0) + yc[:, valid].square().mean(0)
        + (p[:, valid].mean(0) - target[:, valid].mean(0)).square() + eps_variance
    )
    rho = 0.5 * rho_pcc + 0.5 * rho_ccc
    mse = (p - target).square().mean()
    pcc_loss = 1.0 - rho.mean()
    return mse, pcc_loss

def full_prediction_gradient(pred: torch.Tensor, y: torch.Tensor, valid: torch.Tensor, beta: float):
    leaf = pred.detach().to(torch.float64).requires_grad_(True)
    mse, pcc_loss = native_pcc_ccc_terms(leaf, y, valid)
    loss = mse + beta * pcc_loss
    (grad,) = torch.autograd.grad(loss, leaf)
    return grad.to(pred.dtype).detach(), float(mse.detach()), float(pcc_loss.detach()), float(loss.detach())

def build_model(num_genes: int, variant: str = "full", use_ozm: bool = True, seed: int = 42, *, img_dim: int = 4608):
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from dualnucst import native_engine as eng1
    cfg = eng1.load_native_cfg()
    model = eng1.build_native_model(num_genes, cfg, variant=variant, use_ozm=use_ozm, seed=seed, img_dim=img_dim)
    return model, cfg

def seeded_forward(model, x_dict, seed: int, epoch: int, slide: str, j: int, device: torch.device):
    from pinned_helpers import augment_features
    # Keep the archived augmentation seed namespace byte-for-byte.
    tag = int.from_bytes(
        hashlib.sha256(json.dumps([bytes.fromhex("4531325f56495355414c").decode("ascii"), seed, epoch, slide, j], separators=(",", ":")).encode()).digest()[:8],
        "little",
    ) % (2**63 - 1)
    devs = [0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devs):
        torch.random.default_generator.manual_seed(tag)
        if device.type == "cuda":
            torch.cuda.manual_seed(tag)
        vis = augment_features(x_dict)
        return model(vis), vis

def train_and_eval_fold(sp, secs, make_batch_fn, out_dir: Path, device: torch.device,
                           variant: str = "full", use_ozm: bool = True, epochs: int = 60, seed: int = 42,
                           tag: str = "DualNucST", *, fusion_mode: str = DEFAULT_FUSION_MODE):
    from ablation_objective import objective as full_objective, lr_ratio
    tr_slides = sp.get("train_slides", sp.get("train"))
    va_slides = sp.get("val_slides", sp.get("val"))
    te_slides = sp.get("test_slides", sp.get("test"))
    fold = sp["fold"]
    if fusion_mode not in FUSION_MODES or not all((tr_slides, va_slides, te_slides)):
        raise ValueError("Expected a valid fusion mode and nonempty split roles")
    verify_fold_isolation(tr_slides, va_slides, te_slides)
    if fusion_mode == "full" and any("coords" not in secs[s] for s in te_slides):
        raise ValueError("Full requires secs[slide]['coords'] for each test slide")

    tdir_d = out_dir / f"DualNucST_DIRECT_{fold}_seed{seed}"
    tdir_r = out_dir / f"DualNucST_RETRIEVAL_{fold}_seed{seed}"
    tdir_f = out_dir / f"DualNucST_{fusion_mode.upper()}_{fold}_seed{seed}"
    hist_path = tdir_f / "history.json"
    if hist_path.exists() and all((tdir_f / "predictions_best" / f"{s}.npz").exists() for s in te_slides):
        print(f"[{tag} {fold}] Already completed with history, skipping.", flush=True)
        return

    t0 = time.time()
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    num_genes = secs[tr_slides[0]]["y"].shape[1]
    img_dim = secs[tr_slides[0]]["features"].shape[1]
    model, cfg = build_model(num_genes, variant=variant, use_ozm=use_ozm, seed=seed, img_dim=img_dim)
    model = model.to(device)

    # Fit feature scalers strictly on D_train
    all_feat = np.concatenate([secs[s]["features"] for s in tr_slides], axis=0)
    im_mu = all_feat.mean(0, keepdims=True).astype(np.float32)
    im_sd = (all_feat.std(0, keepdims=True) + 1e-6).astype(np.float32)
    all_cell = np.concatenate([secs[s]["cell_emb"].astype(np.float32) for s in tr_slides if len(secs[s]["cell_emb"]) > 0], axis=0)
    c_mu = all_cell.mean(0, keepdims=True).astype(np.float32)
    c_sd = (all_cell.std(0, keepdims=True) + 1e-6).astype(np.float32)
    assert np.isfinite(im_mu).all() and np.isfinite(im_sd).all() and np.isfinite(c_mu).all() and np.isfinite(c_sd).all(), "Non-finite scaler stats!"

    adapter_params = list(model.image_projection.adapter.parameters())
    adapter_ids = {id(p) for p in adapter_params}
    optimizer = torch.optim.AdamW(
        [
            dict(params=adapter_params, lr=float(cfg["lr_head"]) * float(cfg.get("lr_adapter_ratio", 1.0))),
            dict(params=[p for p in model.parameters() if id(p) not in adapter_ids], lr=float(cfg["lr_head"])),
        ],
        weight_decay=float(cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: lr_ratio(i, cfg, epochs))
    bs = int(cfg["batch_size"])
    pcc_beta = float(cfg["pcc_beta"])
    pcc_start = int(cfg["pcc_start_epoch"])
    pcc_ramp = int(cfg["pcc_ramp_epochs"])
    grad_clip = float(cfg["grad_clip"])

    slide_means = {
        k: torch.from_numpy(((secs[k]['features'] - im_mu) / im_sd).mean(0, keepdims=True).astype(np.float32)).to(device)
        for k in set(list(tr_slides) + list(va_slides) + list(te_slides))
    }

    ring_y_idx = {}
    for s in tr_slides:
        n_s = len(secs[s]["y"])
        if "neighbor_index" in secs[s]:
            ring_y_idx[s] = np.clip(secs[s]["neighbor_index"].astype(np.int64), 0, n_s - 1)
        else:
            k_q = min(21, n_s)
            _, idx = cKDTree(secs[s]["coords"].astype(np.float64)).query(secs[s]["coords"].astype(np.float64), k=k_q)
            nbr = idx[:, 1:] if k_q > 1 else np.zeros((n_s, 1), dtype=np.int64)
            if nbr.shape[1] < 20:
                pad = np.repeat(nbr[:, -1:], 20 - nbr.shape[1], axis=1)
                nbr = np.concatenate([nbr, pad], axis=1)
            ring_y_idx[s] = nbr[:, :20].astype(np.int64)

    def infer_slide(s: str):
        model.eval()
        model._macro_mean = slide_means[s]
        n = len(secs[s]["features"])
        yb_l, dy_l, zrs = [], [], []
        with torch.inference_mode():
            for i0 in range(0, n, bs):
                rows = np.arange(i0, min(n, i0 + bs), dtype=np.int64)
                vb = make_batch_fn(secs[s], rows, im_mu, im_sd, c_mu, c_sd, device)
                o = model(vb)
                yb_l.append(model._last_ybase.detach().cpu())
                dy_l.append(model._last_dy.detach().cpu())
                zrs.append(F.normalize(o["z_r"], dim=-1).cpu().numpy())
        yb = torch.cat(yb_l, 0)
        dy = torch.cat(dy_l, 0)
        dy_c = dy - dy.double().mean(0, keepdim=True).to(dy.dtype)
        pred = (yb + (model.alpha.detach().cpu() * dy_c if use_ozm else 0.0)).numpy()
        return pred, np.concatenate(zrs, 0)

    best_pcc, best_ep, best_state = -1e9, 0, None
    history = []
    rng = np.random.default_rng(seed)

    for ep in range(1, epochs + 1):
        beta = 0.0 if ep < pcc_start else min(pcc_beta, pcc_beta * (ep - pcc_start + 1) / pcc_ramp)
        slide_order = list(tr_slides)
        rng.shuffle(slide_order)
        max_replay_err = 0.0

        for s in slide_order:
            model.train()
            model._macro_mean = slide_means[s]
            y_all = torch.from_numpy(secs[s]["y"]).to(device)
            valid = fixed_validity_f64(y_all)
            n = len(y_all)
            starts = list(range(0, n, bs))

            # Pass 1: full-slide ybase & dy under exact seeded RNG (P0-1 OutZeroMean)
            first_yb, first_dy = [], []
            with torch.no_grad():
                for j, i0 in enumerate(starts):
                    rows = np.arange(i0, min(n, i0 + bs), dtype=np.int64)
                    vb = make_batch_fn(secs[s], rows, im_mu, im_sd, c_mu, c_sd, device)
                    seeded_forward(model, vb, seed, ep, s, j, device)
                    first_yb.append(model._last_ybase.detach())
                    first_dy.append(model._last_dy.detach())

            yb_all = torch.cat(first_yb, 0).detach().requires_grad_(True)
            dy_all = torch.cat(first_dy, 0).detach().requires_grad_(True)
            if use_ozm:
                dy_c = dy_all - dy_all.double().mean(0, keepdim=True).to(dy_all.dtype)
                full_pred = (yb_all + model.alpha.detach() * dy_c).detach()
                grad_pred, mse_val, pcc_val, _ = full_prediction_gradient(full_pred, y_all, valid, beta)
                tw = float(cfg["trend_weight"])
                if tw != 0.0:
                    g_tr_list = []
                    for i0 in starts:
                        i1 = min(n, i0 + bs)
                        leaf = full_pred[i0:i1].detach().requires_grad_(True)
                        y_mb = y_all[i0:i1]
                        if cfg["trend_kind"] == "cosine":
                            tr_mb = 1.0 - F.cosine_similarity(leaf, y_mb, dim=1, eps=1e-8).mean()
                        else:
                            pc = leaf - leaf.mean(0)
                            yc = y_mb - y_mb.mean(0)
                            vg = yc.square().sum(0) > 1e-10
                            corr = (pc * yc).sum(0) / (pc.square().sum(0).sqrt().clamp_min(1e-6) * yc.square().sum(0).sqrt().clamp_min(1e-6))
                            tr_mb = (1.0 - corr[vg].mean()) if vg.any() else (leaf.sum() * 0.0)
                        loss_tr = tw * tr_mb * ((i1 - i0) / float(n))
                        gg, = torch.autograd.grad(loss_tr, leaf, allow_unused=True)
                        g_tr_list.append(torch.zeros_like(leaf) if gg is None else gg.detach())
                    total_up = grad_pred + torch.cat(g_tr_list, 0)
                else:
                    total_up = grad_pred
                g_center = total_up.double().mean(0, keepdim=True).to(total_up.dtype)
                g_yb = total_up
                g_dy = model.alpha.detach() * (total_up - g_center)
                g_alpha = (total_up.double() * dy_c.double()).sum().to(model.alpha.dtype).reshape_as(model.alpha)
            else:
                grad_pred, mse_val, pcc_val, _ = full_prediction_gradient(yb_all.detach(), y_all, valid, beta)
                g_yb, g_dy, g_alpha = grad_pred, None, None

            # Pass 2: exact RNG replay + OutZeroMean backward + real LC ring_y/ring_valid (P0-1 + P0-2)
            optimizer.zero_grad(set_to_none=True)
            for j, i0 in enumerate(starts):
                i1 = min(n, i0 + bs)
                rows = np.arange(i0, i1, dtype=np.int64)
                vb = make_batch_fn(secs[s], rows, im_mu, im_sd, c_mu, c_sd, device)
                o, vis = seeded_forward(model, vb, seed, ep, s, j, device)
                err_yb = float((model._last_ybase.detach() - first_yb[j]).abs().max())
                err_dy = float((model._last_dy.detach() - first_dy[j]).abs().max())
                max_replay_err = max(max_replay_err, err_yb, err_dy)
                assert torch.allclose(model._last_ybase.detach(), first_yb[j], rtol=1e-4, atol=1e-5), f"Replay yb mismatch {err_yb}"
                assert torch.allclose(model._last_dy.detach(), first_dy[j], rtol=1e-4, atol=1e-5), f"Replay dy mismatch {err_dy}"

                yb = y_all[i0:i1]
                aux_out = dict(o, prediction=full_pred[i0:i1].detach() if use_ozm else model._last_ybase)
                ry_idx = ring_y_idx[s][rows]
                ctx = dict(
                    ring_valid=vis["ring_valid"],
                    ring_y=y_all[torch.from_numpy(ry_idx).to(device)],
                )
                full_aux, terms = full_objective(aux_out, yb, model.retrieval_anchor, ctx, vis, cfg, ep, epochs, variant, "context")
                if use_ozm:
                    aux_loss = (full_aux - terms["mse"] - cfg["trend_weight"] * terms["trend"]) * (len(rows) / float(n))
                else:
                    aux_loss = (full_aux - terms["mse"]) * (len(rows) / float(n))
                if use_ozm:
                    torch.autograd.backward([model._last_ybase, model._last_dy, aux_loss],
                                            [g_yb[i0:i1], g_dy[i0:i1], torch.ones_like(aux_loss)])
                else:
                    torch.autograd.backward([model._last_ybase, aux_loss],
                                            [g_yb[i0:i1], torch.ones_like(aux_loss)])
            if use_ozm and g_alpha is not None:
                model.alpha.grad = g_alpha.detach().clone()

            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        scheduler.step()

        # Validation on Direct PCC(M) (single-best)
        vpccs = []
        for vs in va_slides:
            vp, _ = infer_slide(vs)
            r, ok = pearson_cols(secs[vs]["y"].astype(np.float64), vp.astype(np.float64))
            vpccs.append(float(r[ok].mean()) if ok.any() else -1.0)
        vpcc = float(np.mean(vpccs))
        if vpcc > best_pcc:
            best_pcc, best_ep = vpcc, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(dict(epoch=ep, beta=beta, val_pcc=vpcc, best_val_pcc=best_pcc, best_epoch=best_ep, replay_max_err=max_replay_err))
        if ep in (1, 20, 40, epochs):
            print(f"[{tag} {fold}] ep={ep:02d}/{epochs} val_PCCM={vpcc:.4f} (best={best_pcc:.4f}@{best_ep}) replay_err={max_replay_err:.2e}", flush=True)

    # Restore the validation-selected model before building the training reference bank.
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    tr_ys = np.concatenate([secs[s]["y"] for s in tr_slides], axis=0).astype(np.float32)
    bank_keys = build_reference_keys(model.retrieval_anchor, tr_ys, device)

    # Preserve the historical validation selector used to archive the paper weights.
    va_cache = []
    for vs in va_slides:
        dp, zr = infer_slide(vs)
        rp = retrieve_expression(zr, bank_keys, tr_ys)
        rp_aligned = rp - rp.mean(0, keepdims=True) + dp.mean(0, keepdims=True)
        va_cache.append((secs[vs]["y"].astype(np.float64), dp.astype(np.float64), rp_aligned.astype(np.float64)))

    best_w, best_fp = 0.75, -1e9
    for w in [0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]:
        ps = []
        for yt, dp, rpa in va_cache:
            fp = w * dp + (1.0 - w) * rpa
            r, ok = pearson_cols(yt, fp)
            ps.append(float(r[ok].mean()) if ok.any() else -1.0)
        if float(np.mean(ps)) > best_fp:
            best_fp, best_w = float(np.mean(ps)), w

    for d in (tdir_d, tdir_r, tdir_f):
        (d / "predictions_best").mkdir(parents=True, exist_ok=True)
    for s in te_slides:
        dp, zr = infer_slide(s)
        rp = retrieve_expression(zr, bank_keys, tr_ys)
        sids = secs[s].get("spot_ids", np.arange(len(dp)).astype(str))
        axes = {"spot_ids": np.asarray(sids, dtype=str)}
        genes = secs[s].get("gene_ids", secs[s].get("genes"))
        if genes is not None:
            axes["genes"] = np.asarray(genes, dtype=str)
        fp = fuse_predictions(dp, rp, best_w, fusion_mode=fusion_mode,
                              coords=secs[s].get("coords"), y_train=tr_ys)
        np.savez_compressed(tdir_r / "predictions_best" / f"{s}.npz",
                            y_pred=rp, stage="retrieval", **axes)
        if fusion_mode != "direct":
            np.savez_compressed(tdir_d / "predictions_best" / f"{s}.npz",
                                y_pred=dp, stage="direct", **axes)
        np.savez_compressed(tdir_f / "predictions_best" / f"{s}.npz", y_pred=fp, best_w=best_w,
                            stage=fusion_mode, already_bigraph=fusion_mode == "full", **axes)

    hist_path.write_text(json.dumps(dict(
        fold=fold, variant=variant, use_ozm=use_ozm, seed=seed, best_epoch=best_ep,
        best_val_pcc=best_pcc, best_w=best_w, retrieval_key="ExpressionAnchor(Y_train)",
        fusion_mode=fusion_mode, validation_weight_selector="archived_validation_selector",
        train_slides=tr_slides, val_slides=va_slides,
        test_slides=te_slides, elapsed_sec=round(time.time() - t0, 1), history=history
    ), indent=2))
    print(f"[{tag} {fold}] DONE in {time.time()-t0:.1f}s | best_val={best_pcc:.4f}@{best_ep} | {fusion_mode} w={best_w}", flush=True)
