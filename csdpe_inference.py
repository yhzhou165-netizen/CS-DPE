import torch
import numpy as np
import scipy.io
import pandas as pd
from sklearn.preprocessing import normalize
from csdpe_model import LGFPairModel
from csdpe_utils import build_graph, make_A_hat

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_ROOT = "C:/Users/lenovo/Desktop/LGFMDA-main/data_new3.2"

diseases_all, mirnas_all, ID, IM, A, lpe = build_graph(DATA_ROOT)

print("CircRNA similarity matrix shape:", ID.shape)
print("Disease similarity matrix shape:", IM.shape)
print("Association matrix shape:", A.shape)
print("LPE matrix shape:", lpe.shape)

if A.shape[0] != lpe.shape[0]:
    print(f"Warning: The row count of A_train ({A.shape[0]}) does not match the row count of LPE ({lpe.shape[0]}).")
    A = np.pad(A, ((0, lpe.shape[0] - A.shape[0]), (0, 0)), 'constant')
    print(f"Adjusted Association Matrix shape: {A.shape}")

assert A.shape[0] == lpe.shape[0], "Association matrix and LPE rows don't match!"

A_hat = make_A_hat(A)

assert A_hat.shape[0] == lpe.shape[0] == A.shape[0], f"Mismatch in shapes: A_hat {A_hat.shape}, LPE {lpe.shape}, A {A.shape}"

X_tensor = torch.tensor(lpe, dtype=torch.float32).to(device)
A_hat_tensor = torch.tensor(A_hat, dtype=torch.float32).to(device)

model = LGFPairModel(in_dim=X_tensor.shape[1], dropout=0.2, fusion_dim=128, heads=4, K_local=2).to(device)
model.set_graph(A_hat_tensor)

dis_idx = torch.tensor([0, 1, 2]).to(device)
mir_idx = torch.tensor([0, 1, 2]).to(device)
lpe_input = X_tensor

model.eval()
with torch.no_grad():
    logits = model(dis_idx, mir_idx, lpe_input)

scores = torch.sigmoid(logits).cpu().numpy()

sorted_scores = np.argsort(scores)[::-1]

for idx in sorted_scores:
    print(f"Pair: (Disease {dis_idx[idx].item()}, CircRNA {mir_idx[idx].item()}), Score: {scores[idx]}")