# Explainable Recommender Systems (XRS) with Matrix Factorization & SHAP

**Author:** Henok Sisay Admasu (BSc in Computer Science, Addis Ababa University)  
**Tech Stack:** Python · Surprise · Scikit-Learn · SHAP (SHapley Additive exPlanations) · Pandas · NumPy

---

## Overview

Traditional collaborative filtering models achieve strong predictive accuracy but operate as opaque "black boxes," limiting user trust in high-stakes decision-support environments. This project implements a **Singular Value Decomposition (SVD)** collaborative filtering pipeline and applies **SHAP (SHapley Additive exPlanations)** to explore the contribution of latent-factor vectors and biases to individual rating predictions.

## Methodology

1. **Collaborative Filtering Model:** Trained a 100-latent-factor SVD matrix factorization model on the MovieLens 100K dataset.
2. **Post-Hoc Explainability Layer:** Used KernelSHAP to estimate the contribution of user factors, item factors, user bias, and item bias to five selected rating predictions.
3. **Visualization:** Generated local SHAP force plots and a global summary plot for inspecting prediction-level and aggregate latent-factor attribution patterns.

## Key Results

- **Predictive Performance:** Achieved an **RMSE of 0.9352** on the MovieLens 100K test split.
- **Explainability Output:** The notebook exports local force plots and a summary plot to `assets/` for report and presentation use.

### SHAP Summary Plot

![SHAP summary plot](assets/shap_summary_plot.png)

### SHAP Force Plot Example

![SHAP force plot for instance 40](assets/shap_force_plot_instance_40.png)

## Repository Structure

- `Shap_implementation_with_3_datasets.ipynb` - End-to-end data preprocessing, SVD training, SHAP attribution computation, and visualization notebook.

## Relevance to Operations Research & Logistics

In complex supply chain and freight decision-support systems, dispatchers and planners rarely act on black-box algorithmic outputs without understanding *why* a route, carrier, or inventory allocation is recommended. This framework demonstrates how post-hoc feature attributions bridge predictive modeling with human operational trust.
