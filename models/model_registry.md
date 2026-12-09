# Model Registry

| Version | File | Training Data | Model Type | Key Hyperparameters | Test ROC AUC | Test F1 (thr=0.5) | Date |
| --- | --- | --- | --- | --- | ---: | ---: | --- |
| `v1` | `models/model_v1.pkl` | `data/processed/orders_model.csv` | Logistic Regression (best untuned baseline) | max_iter=1000, StandardScaler | 0.7901 | 0.3429 | 2026-12-08 |
| `v2` | `models/model_v2.pkl` | `data/processed/orders_model.csv` | Tuned Random Forest (champion) | n_estimators=200, max_depth=6, min_samples_leaf=8 | 0.7786 | 0.3000 | 2026-12-08 |
