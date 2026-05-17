# Mental Health in Technology-Related Jobs
## Data Science Case Study — IU Internationale Hochschule

This repository contains the full Python code for the case study on clustering tech-sector employees by mental health risk using the OSMI 2016 survey dataset.

---

## Dataset

**OSMI Mental Health in Tech Survey 2016**  
Download from Kaggle: https://www.kaggle.com/datasets/osmi/mental-health-in-tech-2016  
Licence: CC BY-SA 4.0  
Place the CSV file (`mental-heath-in-tech-2016_20161114.csv`) in the same folder as the script before running.

---

## What the Code Does

| Step | Description |
|------|-------------|
| 1 | Load & explore the raw dataset (EDA, missing values) |
| 2 | Pre-process: drop high-missing columns, standardise gender, filter age outliers, impute, encode, scale |
| 3 | Feature engineering: `mental_health_risk_score` and `workplace_support_score` |
| 4 | PCA (10 components, ~75–80% variance retained) |
| 5 | Elbow Method + Silhouette Score to choose K=4 |
| 6 | K-Means clustering (K=4) — primary method |
| 7 | DBSCAN — validation and outlier detection |
| 8 | t-SNE 2D scatter plot of clusters |
| 9 | Cluster heatmap, size bar chart, score distributions |

---

## Output Figures

| File | Description |
|------|-------------|
| `fig1_missing_values.png` | Bar chart of missing values per column |
| `fig2_pca_scree.png` | PCA scree plot (individual + cumulative variance) |
| `fig3_elbow_silhouette.png` | Elbow method + Silhouette Score for K selection |
| `fig4_tsne_clusters.png` | t-SNE 2D scatter coloured by cluster |
| `fig5_cluster_heatmap.png` | Feature heatmap across clusters |
| `fig6_cluster_sizes.png` | Bar chart of cluster sizes |
| `fig7_score_distributions.png` | Risk & support score distributions per cluster |

---

## How to Run

```bash
# 1. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn plotly

# 2. Place the dataset CSV in the same folder

# 3. Run the script
python mental_health_analysis.py
```

---

## Cluster Summary

| Cluster | Label | Risk Score | Support Score | HR Priority |
|---------|-------|-----------|---------------|-------------|
| 1 | Unaware At-Risk | High (~2.8/4) | Low (~0.8/4) | URGENT |
| 2 | Supported & Stable | Low (~0.6/4) | High (~3.4/4) | MAINTAIN |
| 3 | Silent Sufferers | High (~3.1/4) | Moderate (~1.8/4) | HIGH |
| 4 | Resilient Independents | Moderate (~1.4/4) | Low (~0.5/4) | MODERATE |

---

## References

- OSMI (2016). Mental Health in Tech Survey 2016. Kaggle. https://www.kaggle.com/datasets/osmi/mental-health-in-tech-2016
- Pedregosa et al. (2011). Scikit-learn: Machine learning in Python. JMLR, 12, 2825–2830.
- MacQueen, J. B. (1967). Some methods for classification and analysis of multivariate observations. 5th Berkeley Symposium, 281–297.
- Ester et al. (1996). A density-based algorithm for discovering clusters. KDD-96, 226–231.
- van der Maaten & Hinton (2008). Visualizing high-dimensional data using t-SNE. JMLR, 9(86), 2579–2605.
- Jolliffe, I. T. (2002). Principal Component Analysis (2nd ed.). Springer.
- Rousseeuw, P. J. (1987). Silhouettes. J. Computational and Applied Mathematics, 20(1), 53–65.
- WHO (2022). WHO guidelines on mental health at work. ISBN: 978-92-4-005305-2.
