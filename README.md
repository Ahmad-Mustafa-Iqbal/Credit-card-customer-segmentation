# Week 4 — Customer Segmentation with Clustering (Unsupervised Learning)

## Overview
This project segments ~9,000 active credit card holders into behavioural groups using **K-Means** and **Agglomerative Hierarchical Clustering**, based on 6 months of card usage data (balance, purchases, cash advances, payments, etc.). Unlike prior supervised-learning weeks, there is no target column — the goal is to discover natural customer groupings that a bank could use for marketing, risk management, and personalization.

## Dataset
- **Name:** Credit Card Dataset for Clustering
- **Source:** [Kaggle — arjunbhasin2013/ccdata](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata)
- **Size:** 8,950 customers × 18 columns (17 behavioural features + `CUST_ID`)
- **Location in repo:** `data/CC_GENERAL.csv`

## Repository Structure
```
.
├── notebooks/
│   └── week4_clustering.ipynb    # Full analysis, all cells run, outputs visible
├── data/
│   └── CC_GENERAL.csv            # Raw dataset
├── outputs/
│   ├── clustered_customers.csv   # Final dataset with cluster labels
│   ├── elbow_curve.png
│   ├── silhouette_curve.png
│   ├── cluster_heatmap.png
│   ├── dendrogram.png
│   └── cluster_profile_means.csv
├── README.md
└── requirements.txt
```

## Approach Summary

### Part 1 — K-Means Clustering
1. Loaded the data, dropped the non-feature `CUST_ID` identifier.
2. Imputed missing values (`MINIMUM_PAYMENTS`, `CREDIT_LIMIT`) with the column **median** (robust to the strong right-skew in monetary columns).
3. Standardized all 17 features with `StandardScaler` — mandatory since clustering relies on Euclidean distance, and unscaled monetary columns (thousands) would otherwise dominate unscaled ratio/frequency columns (0–1).
4. Ran K-Means for k = 2..10, recording inertia and silhouette score for each k.
5. Plotted the Elbow Curve and the Silhouette Score curve.
6. Selected **k = 4** — the elbow bend, and a strong practical balance between statistical fit and business-interpretable granularity (silhouette peaks technically at k=3, discussed in the notebook).
7. Fit the final K-Means model, assigned cluster labels, profiled each cluster's feature means, and visualized them with a heatmap.
8. Interpreted the 4 clusters as: **dormant / low-engagement**, **premium high-spenders**, **cash-advance / at-risk revolvers**, and **regular responsible transactors**.

### Part 2 — Hierarchical Clustering
1. Took a random 300-row sample of the scaled data and ran Ward-linkage agglomerative clustering via `scipy.cluster.hierarchy.linkage`.
2. Plotted a dendrogram with a labeled horizontal cut line producing 4 clusters.
3. Re-ran the same clustering with scikit-learn's `AgglomerativeClustering` (k=4).
4. Cross-tabulated K-Means vs. hierarchical cluster assignments on the same sample to check agreement.
5. Concluded that **K-Means is the better production choice** (scales to the full dataset, faster to refresh, stable segments), while the **dendrogram is a stronger exploratory/diagnostic tool** for sanity-checking k or drilling into a specific segment.

## Key Results
| k | Inertia | Silhouette |
|---|---|---|
| 2 | 127,784.5 | 0.210 |
| 3 | 111,975.0 | **0.251** |
| **4 (chosen)** | 99,061.9 | 0.198 |
| 5 | 91,490.5 | 0.193 |

Final model: **K-Means, k=4**, silhouette = 0.198 on the full dataset.

## How to Run
```bash
pip install -r requirements.txt
jupyter notebook notebooks/week4_clustering.ipynb
```

## Deliverables
- `notebooks/week4_clustering.ipynb` — full notebook, all cells executed, outputs visible
- `README.md`, `requirements.txt`, `data/CC_GENERAL.csv` (this repository)
- Separate Word/PDF documentation report (submitted alongside this repository, per internship requirements)
