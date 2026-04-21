# KNN vs SVM Classification on Diabetes Dataset

This project compares two machine learning classification algorithms - **K-Nearest Neighbors (KNN)** and **Support Vector Machine (SVM)** - on the Pima Indians Diabetes dataset.

## Dataset

**Pima Indians Diabetes Dataset**
- **Samples:** 768
- **Features:** 8 (Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age)
- **Target:** Binary classification (0 = No Diabetes, 1 = Diabetes)
- **Class Distribution:** ~35% positive (diabetic)

## Files

| File | Description |
|------|-------------|
| `knn_diabetes.ipynb` | KNN classifier implementation with cross-validation for optimal K |
| `svm_diabetes.ipynb` | SVM classifier with linear kernel |
| `comparison_knn_vs_svm.ipynb` | Side-by-side comparison of both models |
| `diabetes.csv` | The dataset |

## Results Summary

### Performance Metrics

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| **KNN (K=21)** | 79.87% | 0.6923 | 0.5745 | 0.6279 | 0.8485 |
| **SVM (Linear)** | 82.47% | 0.8077 | 0.5532 | 0.6563 | 0.8616 |

### Key Findings

1. **SVM outperforms KNN** by ~2.6% in accuracy (82.47% vs 79.87%)
2. **SVM has higher precision** (80.77% vs 69.23%) - fewer false positives
3. **KNN has slightly higher recall** (57.45% vs 55.32%) - catches slightly more diabetic cases
4. **Both models have similar ROC-AUC** (~0.85-0.86), indicating comparable discriminative ability

## Visualizations

### Confusion Matrices
![Confusion Matrices](confusion_matrices.png)

**Interpretation:**
- KNN: 98 true negatives, 27 true positives, 9 false positives, 20 false negatives
- SVM: 106 true negatives, 26 true positives, 1 false positive, 21 false negatives
- SVM has significantly fewer false positives (1 vs 9)

### Performance Comparison
![Metrics Comparison](metrics_comparison.png)

### ROC Curves
![ROC Curves](roc_curves.png)

Both models achieve good AUC scores (~0.85), showing they can distinguish between diabetic and non-diabetic cases effectively.

### KNN K-Value Optimization
![K Optimization](knn_k_optimization.png)

Cross-validation determined **K=21** as the optimal number of neighbors.

## Algorithm Comparison

### KNN (K-Nearest Neighbors)
- **How it works:** Classifies based on majority vote of K nearest neighbors
- **Pros:** Simple, no training phase, works well with small datasets
- **Cons:** Slow prediction on large datasets, sensitive to feature scaling, requires tuning K

### SVM (Support Vector Machine)
- **How it works:** Finds optimal hyperplane that maximizes margin between classes
- **Pros:** Effective in high dimensions, memory efficient, works well with clear margins
- **Cons:** Not ideal for very large datasets, sensitive to feature scaling

## Conclusion

For this diabetes classification task, **SVM with a linear kernel performs better** than KNN:
- Higher accuracy and precision
- Much fewer false positives (important in medical diagnosis to avoid unnecessary treatments)
- Both algorithms benefit from feature standardization

## How to Run

```bash
# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn

# Run notebooks
jupyter notebook
```

## Requirements

- Python 3.8+
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
