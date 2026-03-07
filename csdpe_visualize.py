import os, numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, auc, average_precision_score

def _ensure_dir(d):
    os.makedirs(d, exist_ok=True)

def _interp_mean_band(xs, curves):
    ys = []
    for (x, y) in curves:
        x2, idx = np.unique(x, return_index=True)
        y2 = y[idx]
        ys.append(np.interp(xs, x2, y2, left=y2[0], right=y2[-1]))
    ys = np.stack(ys, 0)
    return ys.mean(0), ys.std(0)

def save_fold_curves(y_true, scores, fold_idx, out_dir, prefix=""):
    _ensure_dir(out_dir)
    base = f"{prefix}fold{fold_idx:02d}"
    fpr, tpr, _ = roc_curve(y_true, scores)
    auc_ = auc(fpr, tpr)
    plt.figure(figsize=(5,4), dpi=300)
    plt.plot(fpr, tpr, lw=2, label=f"AUC={auc_*100:.2f}%")
    plt.plot([0,1],[0,1], ls="--", lw=1)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title(f"ROC (Fold {fold_idx:02d})"); plt.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, f"{base}_roc.png")); plt.close()

    precision, recall, _ = precision_recall_curve(y_true, scores)
    aupr_ = average_precision_score(y_true, scores)
    pos_rate = np.mean(y_true)
    plt.figure(figsize=(5,4), dpi=300)
    plt.plot(recall, precision, lw=2, label=f"AUPR={aupr_*100:.2f}%")
    plt.hlines(pos_rate, 0, 1, linestyles="--", lw=1, label=f"Pos rate={pos_rate*100:.1f}%")
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title(f"PR (Fold {fold_idx:02d})"); plt.legend(loc="lower left")
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, f"{base}_pr.png")); plt.close()

    np.savez(os.path.join(out_dir, f"{base}_preds.npz"),
             y_true=np.asarray(y_true, dtype=np.float32),
             scores=np.asarray(scores, dtype=np.float32),
             fpr=fpr, tpr=tpr, precision=precision, recall=recall,
             auc=auc_, aupr=aupr_)

def save_cv_overlay(y_list, s_list, fold_names, out_dir, prefix=""):
    _ensure_dir(out_dir)
    roc_curves, aucs = [], []
    for y, s in zip(y_list, s_list):
        fpr, tpr, _ = roc_curve(y, s)
        roc_curves.append((fpr, tpr))
        aucs.append(auc(fpr, tpr))
    xs = np.linspace(0,1,501)
    mean_tpr, std_tpr = _interp_mean_band(xs, roc_curves)
    plt.figure(figsize=(6,5), dpi=300)
    for (fpr, tpr), name, a in zip(roc_curves, fold_names, aucs):
        plt.plot(fpr, tpr, lw=1.2, alpha=0.7, label=f"{name}: AUC={a*100:.2f}%")
    plt.plot(xs, mean_tpr, lw=2.5, label=f"Mean AUC={np.mean(aucs)*100:.2f}%")
    plt.fill_between(xs, np.maximum(0, mean_tpr-std_tpr), np.minimum(1, mean_tpr+std_tpr), alpha=0.15, label="±1 std")
    plt.plot([0,1],[0,1], ls="--", lw=1)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC (5-fold overlay)"); plt.legend(loc="lower right", fontsize=8, ncol=2)
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, f"{prefix}cv_roc_overlay.png")); plt.close()

    pr_curves, auprs, pos_rates = [], [], []
    for y, s in zip(y_list, s_list):
        p, r, _ = precision_recall_curve(y, s)
        pr_curves.append((r, p))
        auprs.append(average_precision_score(y, s))
        pos_rates.append(np.mean(y))
    rs = np.linspace(0,1,501)
    mean_p, std_p = _interp_mean_band(rs, pr_curves)
    plt.figure(figsize=(6,5), dpi=300)
    for (r, p), name, ap in zip(pr_curves, fold_names, auprs):
        plt.plot(r, p, lw=1.2, alpha=0.7, label=f"{name}: AUPR={ap*100:.2f}%")
    plt.plot(rs, mean_p, lw=2.5, label=f"Mean AUPR={np.mean(auprs)*100:.2f}%")
    plt.fill_between(rs, np.maximum(0, mean_p-std_p), np.minimum(1, mean_p+std_p), alpha=0.15, label="±1 std")
    plt.hlines(np.mean(pos_rates), 0, 1, linestyles="--", lw=1, label=f"Avg pos rate={np.mean(pos_rates)*100:.1f}%")
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title("PR (5-fold overlay)"); plt.legend(loc="lower left", fontsize=8, ncol=2)
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, f"{prefix}cv_pr_overlay.png")); plt.close()

def save_metrics_table(rows, out_dir, fname="cv_metrics.csv"):
    _ensure_dir(out_dir)
    header = "fold,AUC,AUPR,Precision,Recall,F,ACC\n"
    with open(os.path.join(out_dir, fname), "w", encoding="utf-8") as f:
        f.write(header)
        for fold_name, (auc_, aupr_, P, R, F, ACC) in rows:
            f.write(f"{fold_name},{auc_:.6f},{aupr_:.6f},{P:.6f},{R:.6f},{F:.6f},{ACC:.6f}\n")