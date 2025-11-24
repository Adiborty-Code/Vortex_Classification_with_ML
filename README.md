# Automated Classification of Vortex Flow Regimes Using Physics-Informed Machine Learning  
*A fusion of Fluid Mechanics + Machine Learning.*

### - Physics Meets Machine Learning  
### - Free vs Forced Vortices — Automatically Classified  
### - Dataset Engineered from First Principles  
### - Boosting Models, PyTorch MLP, SHAP Interpretability  
### - Full Research-Style PDF Report Included  

---

## Project Summary

This project builds a **machine-learning pipeline** that distinguishes between:

- **Forced Vortices** (rigid-body rotation)  
- **Free Vortices** (irrotational deformation)

using the motion of a **Lagrangian Fluid Cross**.

The result?  
A **99%+ accurate classifier** powered by **Physics-Informed Feature Engineering** and **state-of-the-art ML models** including:

- Logistic Regression  
- SVM (RBF)  
- Random Forest  
- XGBoost  
- **LightGBM (Best Performer)**  
- CatBoost  
- PyTorch MLP  

All trained using **Stratified 5-Fold CV** & fully **interpreted using SHAP**.

---

## Why This Project is Great

Unlike traditional ML projects, this one incorporates **hardcore physics**:

- Geometric Spread  
- Radial Asymmetry  
- Angular Velocity  
- Velocity/Radius dynamics  
- Strain, Vorticity Approximations

This is **Machine Learning meeting Navier–Stokes**.

The model doesn’t just “predict” vortex type —  
it **understands the fluid dynamics behind it**.

---

## Project Structure

```bash
Vortex_Classification_with_ML
├── notebooks
|   ├── 00_DIY_vortex_simulation.ipynb
│   ├── 01_EDA_and_FE.ipynb
│   ├── 02_Model_Training.ipynb
│   └── 03_Interpretability_SHAP.ipynb
│
├── src
│   ├── data_preprocess.py
│   ├── features.py
│   ├── train.py
│   └── utils.py
│
├── data
│   ├── vortex_data.csv
|   ├── vortex_data_cleaned.csv
|   └── model_comparison_table.csv
│
├── model
│   └── all the pickle model file (every model used)
|
├── reports
│   └── Vortex Project Report.pdf
|
├── plots
│   └── all the plots in the notebooks
|
├── vortex_animations
|   ├── free vortex animation.gif
│   └── forced vortex animation.gif
│
├── requirements.txt
└── README.md
```

---

## Models Implemented

| Model | Notes |
|-------|-------|
| Logistic Regression | Linear baseline |
| SVM (RBF) | Smooth nonlinear boundaries |
| Random Forest | Strong ensemble baseline |
| XGBoost | High-performance boosting |
| **LightGBM** | **ABSOLUTE BEAST — Best Accuracy** |
| CatBoost | Strong gradient boosting |
| MLP (PyTorch) | Custom neural network |

---

## Evaluation Protocol

- Stratified 5-Fold Cross Validation  
- Accuracy, Precision, Recall, F1, ROC-AUC  
- Timing & efficiency metrics  
- Final model selection using ROC-AUC  

---

## Interpretability with SHAP

Using SHAP:

- Global feature importance  
- Dependence plots (Spread, Angular Velocity, etc.)  
- Force plots for sample predictions  
- Cross-validation with vortex physics  

The ML model isn't guessing —  
it's **learning the underlying fluid mechanics**.

---

## Full Research Report

A detailed research-style report is included:

**`Vortex Project Report.pdf`**

Contains:

- Vortex physics  
- Free vs Forced vortex theory  
- Fluid cross geometry  
- Full ML pipeline  
- Mathematical modeling  
- Feature engineering  
- Metrics and analysis  
- SHAP explainers  
- Future scope  

---

## How to Run

```bash
git clone https://github.com/Adiborty-Code/Vortex_Classification_with_ML
cd Vortex_Classification_with_ML
pip install -r requirements.txt
```
Then open Jupyter or VS Code and run the notebooks.

--- 

## Acknowledgment

This project was carried out independently,
but the core idea was inspired by:

- Prof. Hari Warrior — IIT Kharagpur

- Prof. Aditya Bandyopadhyay — Vortex Simulation in Python (Problem Statement)

---

## Final Words

Machine Learning becomes unstoppable
when fused with real physics.

If you're into AI, Fluid Mechanics, CFD, or research…
you’re gonna love this project.

## Star the repo if you liked it!


