# Topological Data Analysis for Delhi Air Quality Sensor Networks

Master's Thesis Project - Indian Institute of Technology (ISM) Dhanbad

**Author:** Hemal Sinha (21JE0397)  
**Supervisor:** Prof. Jyoti Dasgupta  
**Department:** Mathematics and Computing  
**Year:** 2026

## Overview

Application of persistent homology to analyze Delhi's air quality sensor network structure. The analysis identifies natural sensor clusters and validates network coverage using algebraic topology.

## Key Results

- **Clusters:** 4 natural groups identified via β₀ analysis
- **Coverage:** Excellent (β₁ ≈ 0) with one minor gap
- **ML Performance:** +14.3% improvement using TDA features

## Repository Structure

```
├── notebooks/          # Jupyter notebooks (Phase 1-4)
├── modules/           # Python modules
├── figures/           # Generated visualizations
├── data/              # Sensor data and features
└── requirements.txt   # Dependencies
```

## Usage

Install dependencies:
```bash
pip install -r requirements.txt
```

Run notebooks sequentially:
1. `phase1_data_acquisition.ipynb` - Data loading and preprocessing
2. `phase2_topological_analysis.ipynb` - Persistent homology computation
3. `phase3_interpretation.ipynb` - Cluster and gap analysis
4. `phase4_ml_comparison.ipynb` - ML validation

## Citation

```bibtex
@mastersthesis{sinha2026tda,
  title={Homology and Topological Data Analysis (TDA): Exploring Algebraic Foundations and Data Applications},
  author={Sinha, Hemal},
  year={2026},
  school={Indian Institute of Technology (ISM), Dhanbad}
}
```
