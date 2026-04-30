"""
TDA Feature Extraction Module

Computes persistent homology and Betti numbers for sensor data samples using giotto-tda.
"""
import os
import pandas as pd
import numpy as np
from gtda.homology import VietorisRipsPersistence
from gtda.diagrams import BettiCurve
import matplotlib.pyplot as plt

DATA_DIR = os.path.join(os.path.dirname(__file__), '../data/UCI HAR Dataset')
TRAIN_X = os.path.join(DATA_DIR, 'train', 'X_train.txt')
FEATURES = os.path.join(DATA_DIR, 'features.txt')

# Load feature names and make them unique
features = pd.read_csv(FEATURES, sep='\s+', header=None, names=['idx', 'feature'])
feature_names = features['feature'].tolist()
from collections import Counter
counts = Counter()
unique_feature_names = []
for name in feature_names:
    counts[name] += 1
    if counts[name] > 1:
        unique_feature_names.append(f"{name}_{counts[name]}")
    else:
        unique_feature_names.append(name)

# Load a subset of the data (first 100 samples for speed)
X = pd.read_csv(TRAIN_X, sep='\s+', header=None, names=unique_feature_names, nrows=100)
X_np = X.values

# Compute persistent homology (Vietoris-Rips on feature vectors)
persistence = VietorisRipsPersistence(homology_dimensions=[0, 1])
diagrams = persistence.fit_transform(X_np[:, :, None])  # Add extra dim for giotto-tda

# Compute Betti curves
betti = BettiCurve(n_bins=30)
betti_curves = betti.fit_transform(diagrams)

# Plot Betti-0 and Betti-1 curves for the first sample
plt.figure(figsize=(8, 4))
plt.plot(betti_curves[0][:, 0], label='Betti-0')
plt.plot(betti_curves[0][:, 1], label='Betti-1')
plt.title('Betti Curves (Sample 0)')
plt.xlabel('Filtration Bin')
plt.ylabel('Betti Number')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(os.path.dirname(__file__), '../figures/tda_betti_curves_sample0.png'))
plt.show()

print('Persistent homology and Betti curves computed for first 100 samples.')
print('Betti curve shape:', betti_curves.shape)
