""" Hyperparameter configuration."""

import torch

# Keep ROI_NUM=116: model.py uses 6670 = 116 * 115 / 2 input features.
ROI_NUM = 116
NUM_WINDOWS = 54
TIMEPOINTS = 30  # Number of time points in each segment.
BATCH_SIZE = 4
EPOCHS = 5
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# K-means clusters fitted to training instances only.
NUM_CLUSTERS = 2

SEED=3407
W_D= 5e-4
LR = 1e-4
PATIENCE=70
