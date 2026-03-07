import os, warnings, random
from typing import Tuple, Dict, Any, Optional, List
import numpy as np

try:
    import pandas as pd
except Exception:
    pd = None

try:
    from scipy.io import loadmat
    _has_scipy = True
except Exception:
    _has_scipy = False

try:
    from scipy import sparse as _sp
except Exception:
    _sp = None


def node_features_from_IDIM(ID: np.ndarray, IM: np.ndarray) -> np.ndarray:
    def _row_norm(X: np.ndarray) -> np.ndarray:
        X = X.astype(np.float32, copy=False)
        denom = np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
        return X / denom

    D = ID.shape[0]
    M = IM.shape[0]
    max_len = max(D, M)

    IDn = _row_norm(ID)
    IMn = _row_norm(IM)

    if IDn.shape[1] < max_len:
        IDn = np.pad(IDn, ((0, 0), (0, max_len - IDn.shape[1])), mode="constant")
    if IMn.shape[1] < max_len:
        IMn = np.pad(IMn, ((0, 0), (0, max_len - IMn.shape[1])), mode="constant")

    X = np.vstack([IDn, IMn]).astype(np.float32, copy=False)
    return X


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def _safe_loadtxt(path: str, dtype=float) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return np.loadtxt(path, delimiter=",", dtype=dtype)
        except Exception:
            pass
        try:
            return np.loadtxt(path, dtype=dtype)
        except Exception:
            pass
        rows: List[List[float]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip().replace("\\t", " ")
                if not line:
                    continue
                parts = [p for p in line.split(",") if p != ""]
                if len(parts) == 1:
                    parts = [p for p in line.split(" ") if p != ""]
                row = [float(x) for x in parts]
                rows.append(row)
        maxc = max(len(r) for r in rows)
        for r in rows:
            if len(r) < maxc:
                r += [0.0] * (maxc - len(r))
        return np.asarray(rows, dtype=dtype)


def _ensure_square_2d(mat: np.ndarray, src: str):
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"{src} should be 2D square matrix. Actual shape: {mat.shape}")
    return mat


def _read_similarity_txt(path: str) -> np.ndarray:
    mat = _safe_loadtxt(path, dtype=float)
    return _ensure_square_2d(mat, path)


def _read_similarity_mat(path: str) -> np.ndarray:
    if not _has_scipy:
        raise RuntimeError("Reading .mat requires scipy (scipy.io.loadmat). Please install scipy.")
    data = loadmat(path)
    cand = {k: v for k, v in data.items() if not k.startswith("__")}
    preferred = ["ID", "IM", "dd", "cc", "S", "sim", "similarity", "W"]

    def _to_ndarray(x):
        if _sp is not None and _sp.issparse(x):
            x = x.toarray()
        return np.asarray(x)

    for k in preferred:
        v = cand.get(k, None)
        if v is None:
            continue
        v = _to_ndarray(v)
        if v.ndim == 2 and v.shape[0] == v.shape[1]:
            return _ensure_square_2d(v.astype(np.float64), f"{path}:{k}")

    best = None
    best_key = None
    for k, v in cand.items():
        v = _to_ndarray(v)
        if v.ndim == 2 and v.shape[0] == v.shape[1]:
            if (best is None) or (v.shape[0] > best.shape[0]):
                best = v
                best_key = k
    if best is not None:
        return _ensure_square_2d(best.astype(np.float64), f"{path}:{best_key}")

    raise ValueError(f".mat file does not contain 2D square similarity matrix: {path}")


def _read_similarity_auto(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".mat":
        return _read_similarity_mat(path)
    return _read_similarity_txt(path)


def _resolve_existing_path(data_dir: str, fname: str) -> str:
    p = os.path.join(data_dir, fname)
    if os.path.isfile(p):
        return p

    stem, ext = os.path.splitext(fname)
    exts = [".mat", ".txt", ".csv"]
    if ext and ext.lower() in exts:
        exts.remove(ext.lower())
    candidates = [stem + e for e in exts] + [fname]
    for cand in candidates:
        q = os.path.join(data_dir, cand)
        if os.path.isfile(q):
            print(f"[Auto] File not found: {fname}, using: {os.path.basename(q)}", flush=True)
            return q
    return p


def _read_association_from_xlsx(xlsx_path: str) -> Tuple[np.ndarray, str]:
    if pd is None:
        raise RuntimeError("pandas required to read Excel. Please install pandas.")
    xl = pd.ExcelFile(xlsx_path)
    cand_sheets = ["m-d", "m_d", "Association Matrix", "Association Matrixs", "Association", "Sheet1"]
    sheet_to_use = None
    for s in cand_sheets:
        if s in xl.sheet_names:
            sheet_to_use = s
            break
    if sheet_to_use is None:
        sheet_to_use = xl.sheet_names[0]
    df = xl.parse(sheet_to_use, header=None)
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna(how="all", axis=0).dropna(how="all", axis=1)
    A = df.values.astype(float)
    hint = f"xlsx:{sheet_to_use}"
    return A, hint


def _read_association(data_dir: str,
                      xlsx_name: Optional[str] = "Association Matrixs.xlsx",
                      txt_name: Optional[str] = "m-d.txt") -> Tuple[np.ndarray, str]:
    if xlsx_name is not None:
        xlsx_path = os.path.join(data_dir, xlsx_name)
        if os.path.isfile(xlsx_path):
            A, hint = _read_association_from_xlsx(xlsx_path)
            print(f"[Association] Loaded shape {A.shape} from {hint}.", flush=True)
            return A, hint
    if txt_name is not None:
        txt_path = os.path.join(data_dir, txt_name)
        if os.path.isfile(txt_path):
            A = _safe_loadtxt(txt_path, dtype=float)
            return A, "txt"
    raise FileNotFoundError(
        f"m-d not found: {os.path.join(data_dir, xlsx_name)} or {os.path.join(data_dir, txt_name)}"
    )


def _maybe_transpose_dm(A: np.ndarray, D: int, M: int) -> np.ndarray:
    if A.shape == (D, M):
        return A
    if A.shape == (M, D):
        print(f"[Association] Detected (miRNA×disease), transposed to (D×M) => ({D}, {M}).", flush=True)
        return A.T
    raise AssertionError(f"Association matrix shape should be ({D},{M}) or ({M},{D}), actual {A.shape}")


def _read_lpe(path: str) -> np.ndarray:
    E = _safe_loadtxt(path, dtype=float)
    if E.ndim == 1:
        E = E.reshape(-1, 1)
    if E.ndim != 2:
        raise ValueError(f"LPE embedding should be 2D matrix or 1D vector, actual {E.shape}")
    return E


def precision_at_k(y_true: np.ndarray, y_score: np.ndarray, ks=(2, 3, 5, 10, 20)) -> Dict[str, float]:
    order = np.argsort(-y_score)
    y_sorted = y_true[order]
    out = {}
    for k in ks:
        kk = min(k, len(y_sorted))
        out[f"P@{k}"] = float(np.sum(y_sorted[:kk])) / float(max(1, kk))
    return out


def find_best_f1(y_true: np.ndarray, y_score: np.ndarray, n_thresh: int = 200) -> Tuple[float, float]:
    if len(y_true) == 0:
        return 0.0, 0.0
    mn, mx = float(np.min(y_score)), float(np.max(y_score))
    if mx <= mn:
        thr = 0.5 * (mn + mx)
        y_pred = (y_score >= thr).astype(np.int64)
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        fn = np.sum((y_pred == 0) & (y_true == 1))
        prec = tp / (tp + fp + 1e-9)
        rec = tp / (tp + fn + 1e-9)
        f1 = 2 * prec * rec / (prec + rec + 1e-9)
        return float(f1), float(thr)
    best_f1, best_thr = 0.0, mn
    for t in np.linspace(mn, mx, num=max(2, n_thresh)):
        y_pred = (y_score >= t).astype(np.int64)
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        fn = np.sum((y_pred == 0) & (y_true == 1))
        prec = tp / (tp + fp + 1e-9)
        rec = tp / (tp + fn + 1e-9)
        f1 = 2 * prec * rec / (prec + rec + 1e-9)
        if f1 > best_f1:
            best_f1, best_thr = f1, t
    return float(best_f1), float(best_thr)

def find_best_fbeta(y_true: np.ndarray, y_score: np.ndarray, beta: float = 1.5, n_thresh: int = 200) -> Tuple[float, float]:
    if len(y_true) == 0:
        return 0.0, 0.0
    mn, mx = float(np.min(y_score)), float(np.max(y_score))
    if mx <= mn:
        thr = 0.5 * (mn + mx)
        y_pred = (y_score >= thr).astype(np.int64)
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        fn = np.sum((y_pred == 0) & (y_true == 1))
        prec = tp / (tp + fp + 1e-9)
        rec  = tp / (tp + fn + 1e-9)
        b2 = beta * beta
        fbeta = (1 + b2) * prec * rec / (b2 * prec + rec + 1e-9)
        return float(fbeta), float(thr)
    best_f, best_thr = 0.0, mn
    b2 = beta * beta
    for t in np.linspace(mn, mx, num=max(2, n_thresh)):
        y_pred = (y_score >= t).astype(np.int64)
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        fn = np.sum((y_pred == 0) & (y_true == 1))
        prec = tp / (tp + fp + 1e-9)
        rec  = tp / (tp + fn + 1e-9)
        fbeta = (1 + b2) * prec * rec / (b2 * prec + rec + 1e-9)
        if fbeta > best_f:
            best_f, best_thr = fbeta, t
    return float(best_f), float(best_thr)


def recompute_fold_features(A_train: np.ndarray, base_lpe: np.ndarray) -> np.ndarray:
    D, M = A_train.shape
    base_dim = base_lpe.shape[1]
    def _norm_rows(X):
        X = X.astype(np.float32)
        row_norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
        return X / row_norms
    prof_d = _norm_rows(A_train.astype(np.float32))
    prof_m = _norm_rows(A_train.T.astype(np.float32))
    max_len = max(D, M)
    if prof_d.shape[1] < max_len:
        prof_d = np.pad(prof_d, ((0,0),(0,max_len - prof_d.shape[1])), mode="constant")
    if prof_m.shape[1] < max_len:
        prof_m = np.pad(prof_m, ((0,0),(0,max_len - prof_m.shape[1])), mode="constant")
    new_lpe_d = np.concatenate([base_lpe[:D], prof_d], axis=1)
    new_lpe_m = np.concatenate([base_lpe[D:], prof_m], axis=1)
    new_lpe = np.vstack([new_lpe_d, new_lpe_m])
    return new_lpe


def make_A_hat(A_dm: np.ndarray) -> np.ndarray:
    D, M = A_dm.shape
    n = D + M
    adj = np.zeros((n, n), dtype=np.float32)
    adj[:D, D:] = A_dm
    adj[D:, :D] = A_dm.T
    np.fill_diagonal(adj, 1.0)
    deg = np.sum(adj, axis=1)
    inv_sqrt = np.power(deg, -0.5, where=deg>0)
    D_inv = np.diag(inv_sqrt)
    return D_inv @ adj @ D_inv


def build_graph(
    data_dir: str,
    dd_file: str = "integrated_dise_sim.mat",
    cc_file: str = "integrated_circ_sim.mat",
    assoc_file: str = "Association Matrixs.xlsx",
    lpe_file: str = "epsilon_NoNorm_D-0.5_lpe64_fullGraph.txt",
):
    dd_path = _resolve_existing_path(data_dir, dd_file)
    cc_path = _resolve_existing_path(data_dir, cc_file)

    ID = _read_similarity_auto(dd_path)
    IM = _read_similarity_auto(cc_path)
    D0, M0 = ID.shape[0], IM.shape[0]
    print(f"[Sanity] D(from d-d)={D0}, M(from c-c)={M0}, LPE rows=?", flush=True)

    lpe_path = os.path.join(data_dir, lpe_file)
    if not os.path.isfile(lpe_path):
        raise FileNotFoundError(f"LPE file not found: {lpe_path}")
    lpe = _read_lpe(lpe_path)
    print(f"[Sanity] LPE file='{lpe_file}', shape={lpe.shape}")

    A_raw, hint = _read_association(data_dir, assoc_file, "m-d.txt")
    A = _maybe_transpose_dm(A_raw, D0, M0)
    print(f"[Association] Loaded shape {A_raw.shape} from {hint}. Aligned to (D×M) => ({A.shape[0]}, {A.shape[1]}).")

    if lpe.shape[0] != (D0 + M0):
        raise ValueError(f"LPE rows must be D+M={D0+M0}, actual {lpe.shape[0]}. Please check LPE file.")

    diseases_all = np.arange(D0, dtype=np.int64)
    mirnas_all   = np.arange(M0, dtype=np.int64)
    return diseases_all, mirnas_all, ID, IM, A, lpe