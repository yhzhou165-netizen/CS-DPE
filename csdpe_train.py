#!/usr/bin/env python

import os
import math
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
from matplotlib.patches import ConnectionPatch
from matplotlib.patches import ConnectionPatch
import numpy as np
import torch
from typing import Tuple, Sequence, Dict, Any, Optional
from sklearn.metrics import roc_auc_score, average_precision_score

import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve
import datetime
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import pandas as pd

from csdpe_utils import (
    seed_everything, build_graph, make_A_hat, recompute_fold_features,
    precision_at_k, find_best_f1, find_best_fbeta, node_features_from_IDIM
)
from csdpe_model import LGFPairModel

RECALL_TWEAK_MODE = "max"
RECALL_TOL = 5e-4
DATA_ROOT = "data_new3.2"
ENSEMBLE_SEEDS = [41, 42, 43]

EPOCHS = 170
NEG_RATIO = 6

POS_WEIGHT_GAMMA = 1.45
LR = 1.0e-3
WEIGHT_DECAY = 1.0e-3
DROPOUT = 0.40
FUSION_DIM = 168
HEADS = 4
K_LOCAL = 2
VAL_FRAC = 0.11
EARLY_STOP_PATIENCE = 20

TE_ALL_NEG = False
VAL_NEG_RATIO = 1
TEST_NEG_RATIO = 1

LOG_EVERY = 10

FEATURE_SCOPE = "train"
ADJ_SCOPE = "train"
USE_IDIM = True

HARDNEG_ENABLE = True
HARDNEG_WARMUP = 140
HARDNEG_INTERVAL = 10
HARDNEG_POOL_MULT = 2

LAMBDA_RANK = 0.20
RANK_MARGIN = 0.15
NEG_PER_POS_RANK = 2
RANK_SAMPLE_MAX = 2000

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CIRC_NAME_FILE = "circ.xlsx"
DISEASE_NAME_FILE = "disease.xlsx"


def kfold_pos_splits(A: np.ndarray, n_splits: int = 5, seed: int = 42):
    rng = np.random.RandomState(seed)
    pos = np.argwhere(A > 0.0)
    rng.shuffle(pos)
    folds = np.array_split(pos, n_splits)
    return folds


def sample_negatives(A: np.ndarray, n: int, rng: np.random.RandomState):
    D, M = A.shape
    neg = []
    seen = set()
    while len(neg) < n:
        i = rng.randint(0, D)
        j = rng.randint(0, M)
        if A[i, j] == 0 and (i, j) not in seen:
            neg.append((i, j))
            seen.add((i, j))
    return np.array(neg, dtype=np.int64)


def to_tensor_pairs(pairs):
    di = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=DEVICE)
    mj = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=DEVICE)
    return di, mj


def prf_acc_at(y_true: np.ndarray, y_score: np.ndarray, thr: float):
    y_pred = (y_score >= thr).astype(np.int64)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    P = tp / (tp + fp + 1e-12)
    R = tp / (tp + fn + 1e-12)
    F = 2 * P * R / (P + R + 1e-12)
    ACC = (tp + tn) / (tp + tn + fp + fn + 1e-12)
    return P, R, F, ACC, tp, tn, fp, fn


def evaluate(scores: np.ndarray, y: np.ndarray):
    if len(np.unique(y)) > 1:
        auc = roc_auc_score(y, scores)
        aupr = average_precision_score(y, scores)
    else:
        auc = float("nan"); aupr = float("nan")

    f1beta, thr0 = find_best_fbeta(y, scores, beta=1.5)
    P0, R0, F0, ACC0, tp0, tn0, fp0, fn0 = prf_acc_at(y, scores, thr0)

    thr = thr0; P, R, F, ACC = P0, R0, F0, ACC0
    if RECALL_TWEAK_MODE != "none":
        uniq = np.unique(scores)
        T = np.concatenate(([uniq.min() - 1.0], uniq, [uniq.max() + 1.0]))
        best_idx = None; best_val = None
        for i, t in enumerate(T):
            Pi, Ri, Fi, ACCi, *_ = prf_acc_at(y, scores, t)
            if abs(Fi - F0) <= RECALL_TOL:
                key = Ri if RECALL_TWEAK_MODE == "max" else -Ri
                sub = -abs(t - thr0)
                cand = (key, sub)
                if (best_val is None) or (cand > best_val):
                    best_val = cand; best_idx = (t, Pi, Ri, Fi, ACCi)
        if best_idx is not None:
            thr, P, R, F, ACC = best_idx

    pks = precision_at_k(y, scores, ks=(2, 3, 5, 10, 20))
    return auc, aupr, P, R, F, ACC, f1beta, thr, pks, (tp0, tn0, fp0, fn0)


def recompute_features(ID, IM, A_full, LPE_base, A_train, scope: str, use_idim: bool):
    if scope == "train":
        LPE_use = recompute_fold_features(A_train, LPE_base)
    else:
        LPE_use = LPE_base
    if use_idim:
        X_idim = node_features_from_IDIM(ID, IM).astype(np.float32)
        maxW = max(LPE_use.shape[1], X_idim.shape[1])
        if LPE_use.shape[1] < maxW:
            pad = maxW - LPE_use.shape[1]
            LPE_use = np.pad(LPE_use, ((0, 0), (0, pad)), mode="constant")
        if X_idim.shape[1] < maxW:
            pad = maxW - X_idim.shape[1]
            X_idim = np.pad(X_idim, ((0, 0), (0, pad)), mode="constant")
        X = np.concatenate([LPE_use, X_idim], axis=1)
    else:
        X = LPE_use
    return X.astype(np.float32)


def inspect_weights(model: LGFPairModel, X: torch.Tensor, A_hat: torch.Tensor):
    with torch.no_grad():
        Z = model.input_proj(X)
        betas = None
        if hasattr(model.pre, 'logits'):
            betas = torch.softmax(model.pre.logits, dim=0).detach().cpu().numpy()
        Z = model.pre(Z, A_hat)
        L = model.local(Z, A_hat)
        G = model.global_block(Z, A_hat)
        g_mean, g_q = None, None
        if getattr(model, 'fusion', None) is not None:
            g = model.fusion.net(torch.cat([L, G], dim=-1)).detach().cpu().numpy()
            g_mean = float(g.mean())
            g_q = np.quantile(g, [0.1, 0.25, 0.5, 0.75, 0.9]).astype(float)
        return betas, g_mean, g_q, L, G


def alpha_scan_best(model: LGFPairModel, L: torch.Tensor, G: torch.Tensor,
                    di: torch.Tensor, mj: torch.Tensor, y_true: np.ndarray,
                    grid=11):
    best = {"alpha": 0.0, "auc": -1.0, "aupr": -1.0}
    with torch.no_grad():
        for a in np.linspace(0.0, 1.0, grid):
            Fused = a * L + (1.0 - a) * G
            zd = Fused[di.long()]; zm = Fused[mj.long()]
            scores = torch.sigmoid(model.scorer(zd, zm)).detach().cpu().numpy()
            auc = roc_auc_score(y_true, scores)
            aupr = average_precision_score(y_true, scores)
            if (aupr, auc) > (best["aupr"], best["auc"]):
                best = {"alpha": float(a), "auc": float(auc), "aupr": float(aupr)}
    return best


def train_one_seed(seed: int,
                   fold_id: int,
                   A: np.ndarray,
                   ID, IM, LPE,
                   fixed_test_pairs: Optional[Sequence[Tuple[int, int]]] = None,
                   fixed_y_te: Optional[np.ndarray] = None):
    torch.cuda.empty_cache()
    seed_everything(seed)
    rng = np.random.RandomState(seed)

    D, M = A.shape

    folds = kfold_pos_splits(A, n_splits=5, seed=ENSEMBLE_SEEDS[0])
    test_pos = folds[fold_id]
    train_pos_all = np.vstack([folds[i] for i in range(5) if i != fold_id])

    n_val_pos = max(1, int(len(train_pos_all) * VAL_FRAC))
    rng.shuffle(train_pos_all)
    val_pos = train_pos_all[:n_val_pos]
    train_pos = train_pos_all[n_val_pos:]

    n_neg_tr = len(train_pos) * NEG_RATIO
    n_neg_val = len(val_pos) * VAL_NEG_RATIO
    train_neg = sample_negatives(A, n_neg_tr, rng)
    val_neg = sample_negatives(A, n_neg_val, np.random.RandomState(12345))

    if TE_ALL_NEG:
        test_neg = np.argwhere(A == 0)
    else:
        test_neg = sample_negatives(A, len(test_pos) * TEST_NEG_RATIO, np.random.RandomState(123456))
    te_pairs = [(int(i), int(j)) for i, j in np.vstack([test_pos, test_neg])]
    y_te = np.array([1] * len(test_pos) + [0] * len(test_neg), dtype=np.float32)

    A_train = np.zeros_like(A); A_train[tuple(np.array(train_pos).T)] = 1.0
    A_hat_np = make_A_hat(A_train if ADJ_SCOPE == "train" else A)
    X_np = recompute_features(ID, IM, A, LPE, A_train, FEATURE_SCOPE, USE_IDIM)

    X = torch.from_numpy(X_np).to(DEVICE)
    A_hat_t = torch.from_numpy(A_hat_np.astype(np.float32)).to(DEVICE)

    model = LGFPairModel(in_dim=X.shape[1], dropout=DROPOUT,
                         fusion_dim=FUSION_DIM, heads=HEADS, K_local=K_LOCAL).to(DEVICE)
    model.set_graph(A_hat_t)

    tr_pairs = [(int(i), int(j)) for i, j in np.vstack([train_pos, train_neg])]
    va_pairs = [(int(i), int(j)) for i, j in np.vstack([val_pos, val_neg])]
    y_tr = torch.tensor([1] * len(train_pos) + [0] * len(train_neg), dtype=torch.float32, device=DEVICE)
    y_va = torch.tensor([1] * len(val_pos) + [0] * len(val_neg), dtype=torch.float32, device=DEVICE)
    di_tr, mj_tr = to_tensor_pairs(tr_pairs)
    di_va, mj_va = to_tensor_pairs(va_pairs)

    pos_w = max(1.0, len(train_neg) / max(1, len(train_pos)))
    pos_w = pos_w * POS_WEIGHT_GAMMA
    loss_bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_w, device=DEVICE))
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best = {"aupr": -1.0, "state": None, "epoch": 0}

    di_te, mj_te = to_tensor_pairs(te_pairs)
    n_pos = len(train_pos)
    n_neg = len(train_neg)

    for epoch in range(1, EPOCHS + 1):
        model.train(); opt.zero_grad()
        logits = model(di_tr, mj_tr + D, X)
        loss = loss_bce(logits, y_tr)

        if LAMBDA_RANK > 1e-9:
            rN = min(RANK_SAMPLE_MAX, n_pos)
            pos_idx = torch.randint(0, n_pos, (rN,), device=DEVICE)
            neg_idx = torch.randint(0, n_neg, (rN, NEG_PER_POS_RANK), device=DEVICE) + n_pos
            s_pos = logits[pos_idx].unsqueeze(1)
            s_neg = logits[neg_idx]
            rank_loss = torch.relu(RANK_MARGIN - s_pos + s_neg).mean()
            loss = loss + LAMBDA_RANK * rank_loss

        loss.backward(); opt.step()

        if epoch % LOG_EVERY == 0 or epoch in [1, EPOCHS]:
            model.eval()
            with torch.no_grad():
                scores_va = torch.sigmoid(model(di_va, mj_va + D, X)).detach().cpu().numpy()
            auc_v, aupr_v, P_v, R_v, F_v, ACC_v, f1_v, thr_v, pks_v, _ = evaluate(scores_va,
                                                                                  y_va.detach().cpu().numpy())
            print(
                f"[Fold {fold_id + 1:02d}][Seed {seed}] Epoch {epoch:03d}: "
                f"AUC={auc_v * 100:5.2f}%  AUPR={aupr_v * 100:5.2f}%"
            )
            if aupr_v > best["aupr"]:
                best = {"aupr": float(aupr_v), "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "epoch": epoch}

        if HARDNEG_ENABLE and epoch >= HARDNEG_WARMUP and epoch % HARDNEG_INTERVAL == 0:
            model.eval()
            pool_size = max(n_neg * HARDNEG_POOL_MULT, n_neg + 1)
            neg_pool = sample_negatives(A, pool_size, rng)
            di_pool, mj_pool = to_tensor_pairs(neg_pool)
            with torch.no_grad():
                scores_pool = torch.sigmoid(model(di_pool, mj_pool + D, X)).detach().cpu().numpy()
            idx = np.argsort(scores_pool)[::-1][:n_neg]
            train_neg = neg_pool[idx]
            tr_pairs = [(int(i), int(j)) for i, j in np.vstack([train_pos, train_neg])]
            y_tr = torch.tensor([1] * len(train_pos) + [0] * len(train_neg), dtype=torch.float32, device=DEVICE)
            di_tr, mj_tr = to_tensor_pairs(tr_pairs)
            n_neg = len(train_neg)
            pos_w = max(1.0, n_neg / max(1, n_pos))
            pos_w = pos_w * POS_WEIGHT_GAMMA
            loss_bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_w, device=DEVICE))

    if best["state"] is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best["state"].items()})
        print(
            f"[Fold {fold_id + 1:02d}][Seed {seed}] Load best epoch = {best['epoch']} (val AUPR={best['aupr'] * 100:.2f}%)")

    model.eval()
    with torch.no_grad():
        scores_te = torch.sigmoid(model(di_te, mj_te + D, X)).detach().cpu().numpy()

    return scores_te, y_te, model, X, A_hat_t, te_pairs


def _read_names(file_path: str) -> list:
    if not os.path.exists(file_path):
        print(f"[Name-File] Not found: {file_path}")
        return []
    ext = os.path.splitext(file_path)[1].lower()
    if ext in [".xlsx", ".xls"]:
        df = pd.read_excel(file_path, header=None)
    else:
        df = pd.read_csv(file_path, header=None)
    col0 = df.iloc[:, 0].astype(str)
    names = (
        col0.str.strip()
            .str.replace(r"^['\"]+|['\"]+$", "", regex=True)
            .replace({"nan": ""})
            .tolist()
    )
    return names


def _align_names(names: list, target_len: int, prefix: str) -> list:
    if len(names) >= target_len:
        return names[:target_len]
    pad = [f"{prefix}_{i}" for i in range(len(names), target_len)]
    return names + pad


def run():
    D_all, M_all, ID, IM, A, LPE = build_graph(DATA_ROOT)
    D, M = A.shape

    folds = kfold_pos_splits(A, n_splits=5, seed=ENSEMBLE_SEEDS[0])

    metrics_all = []

    roc_curves = []
    pr_curves = []

    fold1_models_X_graph = []

    for f in range(5):
        print(f"========== Fold {f + 1:02d} (Seed ensemble: {','.join(map(str, ENSEMBLE_SEEDS))}) ==========")
        test_pos = folds[f]
        if TE_ALL_NEG:
            test_neg = np.argwhere(A == 0)
        else:
            test_neg = sample_negatives(A, len(test_pos) * TEST_NEG_RATIO, np.random.RandomState(123456))
        te_pairs_fixed = [(int(i), int(j)) for i, j in np.vstack([test_pos, test_neg])]
        y_te_fixed = np.array([1] * len(test_pos) + [0] * len(test_neg), dtype=np.float32)

        scores_ensemble = []
        last_artifacts = None

        models_X_graph_this_fold = []

        for sd in ENSEMBLE_SEEDS:
            scores_te, y_te, model, X, A_hat_t, te_pairs_out = train_one_seed(
                sd, f, A, ID, IM, LPE,
                fixed_test_pairs=te_pairs_fixed,
                fixed_y_te=y_te_fixed
            )
            scores_ensemble.append(scores_te)
            last_artifacts = (model, X, A_hat_t, te_pairs_out)
            if f == 0:
                models_X_graph_this_fold.append((model, X, A_hat_t))

        scores_ensemble = np.mean(np.stack(scores_ensemble, axis=0), axis=0)

        auc, aupr, P, R, F, ACC, f1, thr, pks, cm = evaluate(scores_ensemble, y_te_fixed)
        print(
            f"[Fold {f + 1:02d}] TEST(Ensemble): "
            f"AUC={auc * 100:5.2f}%  AUPR={aupr * 100:5.2f}%  "
            f"Precision={P * 100:5.2f}%  Recall={R * 100:5.2f}%  F={F * 100:5.2f}%  ACC={ACC * 100:5.2f}%  P@10={pks.get('P@10', 0) * 100:5.2f}%"
        )
        metrics_all.append((auc, aupr, P, R, F, ACC))

        fpr, tpr, _ = roc_curve(y_te_fixed, scores_ensemble)
        precision, recall, _ = precision_recall_curve(y_te_fixed, scores_ensemble)
        roc_curves.append({'fpr': fpr, 'tpr': tpr, 'auc': auc, 'fold': f + 1})
        pr_curves.append({'precision': precision, 'recall': recall, 'aupr': aupr, 'fold': f + 1})

        model, X, A_hat_t, te_pairs_out = last_artifacts
        betas, g_mean, g_q, L, G = inspect_weights(model, X, A_hat_t)
        print("[Weight] DPE beta_k (k=0..K):", (None if betas is None else np.round(betas, 4)))
        if g_mean is not None:
            q10, q25, q50, q75, q90 = g_q
            print(f"[Weight] GCF gate g (Local weight) mean={g_mean:.4f}  q10/25/50/75/90="
                  f"{q10:.3f}/{q25:.3f}/{q50:.3f}/{q75:.3f}/{q90:.3f}")
        else:
            print("[Weight] GCF not enabled (using linear concatenation).")

        di_te = torch.tensor([p[0] for p in te_pairs_out], device=DEVICE)
        mj_te = torch.tensor([p[1] for p in te_pairs_out], device=DEVICE)
        best_alpha = alpha_scan_best(model, L, G, di_te, mj_te, y_te_fixed, grid=11)
        print(
            f"[Alpha-Scan] best α(local)={best_alpha['alpha']:.2f}  AUC={best_alpha['auc'] * 100:5.2f}%  AUPR={best_alpha['aupr'] * 100:5.2f}%")

        if f == 0:
            fold1_models_X_graph = models_X_graph_this_fold

    mets = np.array(metrics_all)
    mean = mets.mean(axis=0); std = mets.std(axis=0)
    names = ["AUC", "AUPR", "P", "R", "F", "ACC"]
    print("======== 5-fold Summary (Seed-ensemble, mean ± std)  ========")
    for i, n in enumerate(names):
        print(f"{n:>4}: {mean[i] * 100:5.2f}% ± {std[i] * 100:4.2f}%")

    os.makedirs('figs', exist_ok=True)
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')

    FOLD_COLORS = ["#6c90c2", "#ebe974", "#609f8e", "#7de489", "#a7dcd8"]
    BASELINE = "#94A3B8"

    fig, (ax_roc, ax_pr) = plt.subplots(
        1, 2, figsize=(12.6, 5.2), constrained_layout=True
    )
    ax_roc.set_box_aspect(1)
    ax_pr.set_box_aspect(1)

    for idx, d in enumerate(roc_curves):
        ax_roc.plot(d['fpr'], d['tpr'], lw=1.8, marker=None,
                    color=FOLD_COLORS[idx % len(FOLD_COLORS)],
                    label=f"Fold {d['fold']} (AUC={d['auc'] * 100:.2f}%)")
    ax_roc.set_xlabel('False Positive Rate')
    ax_roc.set_ylabel('True Positive Rate')
    ax_roc.set_title('ROC (5-fold)')
    ax_roc.grid(True, ls='--', alpha=0.35)
    ax_roc.set_ylim(0.0, 1.01)
    x1_roc, x2_roc = 0.00, 0.20
    y1_roc, y2_roc = 0.80, 1.00
    axins_roc = inset_axes(ax_roc, width="46%", height="46%", loc="lower right", borderpad=2)
    for idx, d in enumerate(roc_curves):
        axins_roc.plot(d['fpr'], d['tpr'], lw=1.2, color=FOLD_COLORS[idx % len(FOLD_COLORS)])
    axins_roc.set_xlim(x1_roc, x2_roc); axins_roc.set_ylim(y1_roc, y2_roc)
    axins_roc.grid(True, ls='--', alpha=0.30)
    ax_roc.add_patch(plt.Rectangle((x1_roc, y1_roc), x2_roc - x1_roc, y2_roc - y1_roc,
                                   fill=False, lw=1.0, ls=(0, (3, 2)), ec=BASELINE))
    fig.add_artist(ConnectionPatch(xyA=(x2_roc, y1_roc), coordsA=ax_roc.transData,
                                   xyB=(0.0, 1.0), coordsB=axins_roc.transAxes,
                                   lw=1.0, ls=(0, (3, 2)), color=BASELINE))

    for idx, d in enumerate(pr_curves):
        ax_pr.plot(d['recall'], d['precision'], lw=1.8, marker=None,
                   color=FOLD_COLORS[idx % len(FOLD_COLORS)],
                   label=f"Fold {d['fold']} (AUPR={d['aupr'] * 100:.2f}%)")
        ax_pr.set_xlim(0, 1); ax_pr.set_ylim(0, 1.01)
    ax_pr.set_xlabel('Recall'); ax_pr.set_ylabel('Precision')
    ax_pr.set_title('PR (5-fold)')
    ax_pr.grid(True, ls='--', alpha=0.35)

    Y_TICK_LEN = 6.0
    for ax in (ax_roc, ax_pr):
        ax.tick_params(axis='y', which='major', length=Y_TICK_LEN)
        ax.tick_params(axis='y', which='minor', length=Y_TICK_LEN)

    from matplotlib.font_manager import FontProperties
    def legend_with_axis_tick_font(ax, **legend_kwargs):
        ticklabels = ax.get_yticklabels()
        if ticklabels:
            fp = ticklabels[0].get_fontproperties()
            size = ticklabels[0].get_fontsize()
        else:
            fp = ax.yaxis.label.get_fontproperties()
            size = ax.yaxis.label.get_fontsize()
        return ax.legend(
            prop=FontProperties(
                family=fp.get_family(),
                style=fp.get_style(),
                weight=fp.get_weight(),
                size=size
            ),
            **legend_kwargs
        )

    legend_with_axis_tick_font(
        ax_roc,
        loc='upper right', bbox_to_anchor=(0.98, 0.90),
        handlelength=1.0, handletextpad=0.4, labelspacing=0.25,
        borderpad=0.25, framealpha=0.9
    )
    legend_with_axis_tick_font(
        ax_pr,
        loc='upper left', bbox_to_anchor=(0.02, 0.90),
        handlelength=1.0, handletextpad=0.4, labelspacing=0.25,
        borderpad=0.25, framealpha=0.9
    )

    x1_pr, x2_pr = 0.80, 1.00
    y1_pr, y2_pr = 0.80, 1.01
    axins_pr = inset_axes(
        ax_pr, width="46%", height="46%",
        loc="lower left", borderpad=0,
        bbox_to_anchor=(0.10, 0.06, 1, 1),
        bbox_transform=ax_pr.transAxes
    )
    for idx, d in enumerate(pr_curves):
        axins_pr.plot(d['recall'], d['precision'], lw=1.2, color=FOLD_COLORS[idx % len(FOLD_COLORS)])
    axins_pr.set_xlim(x1_pr, x2_pr); axins_pr.set_ylim(y1_pr, y2_pr)
    axins_pr.grid(True, ls='--', alpha=0.30)

    ax_pr.add_patch(plt.Rectangle((x1_pr, y1_pr), x2_pr - x1_pr, y2_pr - y1_pr,
                                  fill=False, lw=1.0, ls=(0, (3, 2)), ec=BASELINE))
    fig.add_artist(ConnectionPatch(xyA=(x1_pr, y1_pr), coordsA=ax_pr.transData,
                                   xyB=(1.0, 1.0), coordsB=axins_pr.transAxes,
                                   lw=1.0, ls=(0, (3, 2)), color=BASELINE))

    save_path_both = os.path.join('figs', f'ROC_PR_5fold_{timestamp}.png')
    fig.savefig(save_path_both, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[Plot] Saved combined ROC+PR to: {save_path_both}")


if __name__ == "__main__":
    run()