# Credit Card Fraud Detection

9 classification algorithms × 7 imbalance-handling strategies — **58 of the 63
combinations** (`class_weight` doesn't apply to KNN, Naive Bayes, or the 3
boosting libraries, so those 5 are skipped) — SHAP explainability, PCA/t-SNE/UMAP
embeddings, and an interactive Dash dashboard.

**Best result:** CatBoost (baseline) — PR-AUC 0.809, precision 0.947, recall
0.735. Full comparison: `results/model_comparison.csv` (sortable in the
dashboard's leaderboard).

Live: https://credit-card-fraud-detection-6as5.onrender.com/



## Dashboard, top to bottom

1. **Dataset overview** — what the data is, why PR-AUC.
2. **Fraud volume over time** — fraud count by hour of day.
3. **Leaderboard** — all 58 runs, sortable.
4. **Compare two runs** — side-by-side metric comparison.
5. **Feature importance** — mean |SHAP value|, bar or treemap.
6. **Transaction detail** — SHAP waterfall for a selected transaction.
7. **2D embedding** — PCA/t-SNE/UMAP; click a point to load its SHAP detail above.
8. **Threshold tuner** — live precision/recall/F1, confusion matrix, and a
   toggleable ROC/PR curve with a marker at the current cutoff.
9. **Live transaction stream** — replays held-out test data with real-time
   inference and fraud flagging.
