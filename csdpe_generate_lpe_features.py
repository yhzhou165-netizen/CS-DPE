import argparse
import numpy as np
import pandas as pd

def load_assoc(path: str) -> np.ndarray:
    df = pd.read_excel(path, header=None)
    A = df.values
    if A.shape[0] > A.shape[1]:
        A = A.T
    return A.astype(np.float64, copy=False)

def load_sim(path: str) -> np.ndarray:
    return np.loadtxt(path, dtype=np.float64, delimiter=",")

def build_full_adjacency(assoc: np.ndarray, Dsim: np.ndarray, Msim: np.ndarray) -> np.ndarray:
    D, M = assoc.shape
    if Dsim.shape != (D, D):
        raise ValueError(f"d-d.txt shape {Dsim.shape} != ({D},{D})")
    if Msim.shape != (M, M):
        raise ValueError(f"c-c.txt shape {Msim.shape} != ({M},{M})")
    A = np.zeros((D + M, D + M), dtype=np.float64)
    A[:D, :D]   = Dsim
    A[D:, D:]   = Msim
    A[:D, D:]   = assoc
    A[D:, :D]   = assoc.T
    return A

def lpe_from_normalized_laplacian(A: np.ndarray, k: int) -> np.ndarray:
    deg = A.sum(axis=1) + 1e-12
    Dm12 = np.diag(1.0 / np.sqrt(deg))
    S = Dm12 @ A @ Dm12
    L = np.eye(A.shape[0]) - S

    w, V = np.linalg.eigh(L)
    idx = np.argsort(w)
    V = V[:, idx]

    if V.shape[1] > k:
        Z = V[:, 1:k+1]
    else:
        Z = V

    Z = Z.astype(np.float64, copy=False)
    Z /= (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    return Z

def main():
    ap = argparse.ArgumentParser(description="Generate LPE-64 on full graph (D-sim + M-sim + Assoc).")
    ap.add_argument("--assoc_xlsx", type=str, default="Association Matrixs.xlsx")
    ap.add_argument("--d_sim",      type=str, default="d-d.txt")
    ap.add_argument("--m_sim",      type=str, default="c-c.txt")
    ap.add_argument("--k",          type=int, default=64)
    ap.add_argument("--out",        type=str, default="epsilon_NoNorm_D-0.5_lpe64_fullGraph.txt")
    ap.add_argument("--precision",  type=int, default=9, help="decimal places in output")
    args = ap.parse_args()

    assoc = load_assoc(args.assoc_xlsx)
    Dsim  = load_sim(args.d_sim)
    Msim  = load_sim(args.m_sim)

    D, M = assoc.shape
    print(f"[Info] assoc shape = {assoc.shape}, Dsim = {Dsim.shape}, Msim = {Msim.shape}")

    A_full = build_full_adjacency(assoc, Dsim, Msim)
    Z = lpe_from_normalized_laplacian(A_full, k=args.k)

    fmt = f"%.{args.precision}f"
    np.savetxt(args.out, Z, fmt=fmt)
    print(f"[Done] Saved LPE -> {args.out}  shape={Z.shape}")

if __name__ == "__main__":
    main()