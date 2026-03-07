# CS-DPE

**Cross-Scale Graph Learning with Diffusion Pre-encoding for circRNA–Disease Association Prediction**

## Overview

CS-DPE is a deep learning model for predicting circRNA-disease associations using cross-scale graph learning. The model combines:
- **Diffusion Pre-Encoding (DPE)**: Laplacian Positional Encoding with learnable diffusion weights
- **Cross-Scale Learning**: Local GCN + Global Transformer with gated fusion
- **5-Fold Cross-Validation**: Robust evaluation with ensemble learning

## Requirements

```bash
pip install torch numpy scipy pandas scikit-learn matplotlib openpyxl
```

- Python 3.7+
- PyTorch 1.8+
- CUDA (optional, for GPU acceleration)

## Quick Start

### 1. Prepare Data

Place these files in `data_new3.2/` directory:
- `integrated_dise_sim.mat` - Disease similarity matrix
- `integrated_circ_sim.mat` - CircRNA similarity matrix  
- `Association Matrixs.xlsx` - Known associations

### 2. Generate LPE Features

```bash
python csdpe_generate_lpe_features.py \
    --assoc_xlsx "Association Matrixs.xlsx" \
    --d_sim "integrated_dise_sim.mat" \
    --m_sim "integrated_circ_sim.mat" \
    --k 64
```

### 3. Train Model

```bash
python csdpe_train.py
```

Results will be saved in `figs/` directory with ROC and PR curves.

### 4. Inference

```bash
python csdpe_inference.py
```

## Model Architecture

```
Input → DPE → Local GCN ─┐
              └─→ Global Transformer → Gated Fusion → Bilinear Classifier → Output
```

## Key Parameters

Edit in `csdpe_train.py`:

```python
FUSION_DIM = 168      # Hidden dimension
HEADS = 4             # Attention heads
DROPOUT = 0.40        # Dropout rate
EPOCHS = 170          # Training epochs
LR = 1.0e-3          # Learning rate
NEG_RATIO = 6        # Negative sampling ratio
```

## Results

Performance on benchmark dataset (5-fold cross-validation with 3-seed ensemble):

| Metric | Mean ± Std |
|--------|------------|
| AUC    | 95.56% ± 1.91% |
| AUPR   | 96.44% ± 1.42% |
| Precision | 93.30% ± 4.33% |
| Recall | 87.99% ± 4.46% |
| F1-Score | 90.43% ± 2.78% |
| Accuracy | 90.70% ± 2.66% |

The model achieves state-of-the-art performance with superior AUC and AUPR scores.

## Files

- `csdpe_generate_lpe_features.py` - Generate LPE embeddings
- `csdpe_train.py` - Training with 5-fold CV
- `csdpe_inference.py` - Prediction on new pairs
- `csdpe_model.py` - Model architecture
- `csdpe_utils.py` - Helper functions
- `csdpe_layers.py` - Neural network layers
- `csdpe_visualize.py` - Plotting tools

## License

MIT License