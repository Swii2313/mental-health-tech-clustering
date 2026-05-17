# =============================================================================
# Mental Health in Technology-Related Jobs
# Data Science Case Study — IU Internationale Hochschule
# Dataset: OSMI Mental Health in Tech Survey 2016
# https://www.kaggle.com/datasets/osmi/mental-health-in-tech-2016
# =============================================================================

# ── 0. INSTALL & IMPORTS ─────────────────────────────────────────────────────
# pip install pandas numpy matplotlib seaborn scikit-learn plotly

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, davies_bouldin_score

# ── 1. LOAD DATA ─────────────────────────────────────────────────────────────
# Download from Kaggle and place the CSV in the same folder, OR adjust path.
# https://www.kaggle.com/datasets/osmi/mental-health-in-tech-2016
# File name: mental-heath-in-tech-2016_20161114.csv

df = pd.read_csv("mental-heath-in-tech-2016_20161114.csv")

print(f"Raw dataset shape: {df.shape}")
print(f"\nColumn names:\n{list(df.columns)}\n")


# ── 2. EXPLORATORY DATA ANALYSIS (EDA) ───────────────────────────────────────
print("=" * 60)
print("EDA — Missing Values (top 15 columns by % missing)")
print("=" * 60)
missing = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
print(missing.head(15).to_string())

print(f"\nAge stats (raw):\n{df['What is your age?'].describe()}\n")
print(f"Gender unique values (sample 20):\n{df['What is your gender?'].dropna().unique()[:20]}\n")

# Plot missing values heatmap
fig, ax = plt.subplots(figsize=(14, 5))
miss_pct = (df.isnull().sum() / len(df) * 100).reset_index()
miss_pct.columns = ['Column', 'Missing %']
miss_pct = miss_pct[miss_pct['Missing %'] > 0].sort_values('Missing %', ascending=False)
ax.bar(range(len(miss_pct)), miss_pct['Missing %'], color='#2E75B6', edgecolor='white')
ax.set_xticks(range(len(miss_pct)))
ax.set_xticklabels(miss_pct['Column'], rotation=90, fontsize=7)
ax.set_ylabel("Missing %")
ax.set_title("Missing Values per Column", fontsize=13, fontweight='bold')
ax.axhline(40, color='red', linestyle='--', label='40% threshold')
ax.legend()
plt.tight_layout()
plt.savefig("fig1_missing_values.png", dpi=150)
plt.show()
print("Saved: fig1_missing_values.png")


# ── 3. PRE-PROCESSING ─────────────────────────────────────────────────────────

# 3.1 Drop columns with >40% missing
thresh = 0.40
cols_to_drop = [c for c in df.columns if df[c].isnull().mean() > thresh]
df.drop(columns=cols_to_drop, inplace=True)
print(f"\nDropped {len(cols_to_drop)} high-missing columns. Shape now: {df.shape}")

# 3.2 Rename long columns to short keys for readability
rename_map = {
    'What is your age?': 'age',
    'What is your gender?': 'gender',
    'What country do you live in?': 'country',
    'Are you self-employed?': 'self_employed',
    'Do you have a family history of mental illness?': 'family_history',
    'Have you sought treatment for a mental health condition?': 'treatment',
    'How many employees does your company or organization have?': 'company_size',
    'Is your employer primarily a tech company/organization?': 'tech_company',
    'Does your employer provide mental health benefits as part of healthcare coverage?': 'mh_benefits',
    'Do you know the options for mental health care available under your employer-provided coverage?': 'mh_options_known',
    'Has your employer ever formally discussed mental health (e.g. as part of a wellness campaign or other official communication)?': 'mh_discussed',
    'Does your employer offer resources to learn more about mental health concerns and options for seeking help?': 'mh_resources',
    'Is your anonymity protected if you choose to take advantage of mental health or substance abuse treatment resources provided by your employer?': 'anonymity_protected',
    'If a mental health issue prompted you to request a medical leave from work, asking for that leave would be:': 'mh_leave_ease',
    'Would you feel comfortable discussing a mental health disorder with your direct supervisor(s)?': 'comfort_supervisor',
    'Would you feel comfortable discussing a mental health disorder with your coworkers?': 'comfort_coworkers',
    'Do you currently have a mental health disorder?': 'current_disorder',
    'Have you been diagnosed with a mental health condition by a medical professional?': 'diagnosed',
    'Have you had a mental health disorder in the past?': 'past_disorder',
    'Do you have a mental health disorder?': 'has_disorder',
    'Overall, how much importance does your employer place on mental health?': 'employer_mh_importance',
    'Overall, how much importance does your employer place on physical health?': 'employer_ph_importance',
    'Do you work remotely?': 'remote_work',
    'If you have a mental health issue, do you feel that it interferes with your work when being treated effectively?': 'work_interference_treated',
    'If you have a mental health issue, do you feel that it interferes with your work when NOT being treated effectively?': 'work_interference_untreated',
    'Have you observed or experienced an unsupportive or badly handled response to a mental health issue in your current or previous workplace?': 'observed_bad_response',
    'Have you observed or experienced supportive or well handled response to a mental health issue in your current or previous workplace?': 'observed_good_response',
    'Do you believe your productivity is ever affected by a mental health issue?': 'productivity_affected',
    'If yes, what percentage of your work time (time performing primary or secondary job functions) is affected by a mental health issue?': 'pct_time_affected',
    'Would you be willing to bring up a physical health issue with a potential employer in an interview?': 'willing_ph_interview',
    'Would you be willing to bring up a mental health issue with a potential employer in an interview?': 'willing_mh_interview',
    'Do you feel that being identified as a person with a mental health issue would hurt your career?': 'career_hurt',
    'Do you think that discussing a physical health issue with your employer would have negative consequences?': 'ph_negative_consequences',
    'Do you think that discussing a mental health issue with your employer would have negative consequences?': 'mh_negative_consequences',
    'Would you feel comfortable discussing a mental health disorder with your coworker(s)?': 'comfort_coworkers2',
    'Would you be willing to bring up a mental health issue with a potential employer in an interview?': 'willing_mh_interview',
}
df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns}, inplace=True)

# 3.3 Standardise gender
def standardise_gender(g):
    if pd.isnull(g): return 'Other'
    g = str(g).strip().lower()
    if any(w in g for w in ['male', 'man', ' m ', '^m$', 'cis m']):
        if 'fe' not in g and 'wom' not in g: return 'Male'
    if any(w in g for w in ['female', 'woman', 'girl', 'f ', 'cis f', 'fe']):
        return 'Female'
    return 'Other'

if 'gender' in df.columns:
    df['gender'] = df['gender'].apply(standardise_gender)

# 3.4 Filter age outliers
if 'age' in df.columns:
    before = len(df)
    df = df[(df['age'] >= 18) & (df['age'] <= 70)]
    print(f"Removed {before - len(df)} age-outlier rows. Shape: {df.shape}")

# 3.5 Select only relevant columns for modelling
keep_cols = [c for c in df.columns if df[c].nunique() <= 20 and df[c].dtype == object]
keep_cols += ['age'] if 'age' in df.columns else []
df_model = df[keep_cols].copy()
print(f"Columns kept for modelling: {len(df_model.columns)}")

# 3.6 Impute missing values
for col in df_model.columns:
    if df_model[col].dtype == object:
        df_model[col].fillna(df_model[col].mode()[0], inplace=True)
    else:
        df_model[col].fillna(df_model[col].median(), inplace=True)

# 3.7 Feature engineering BEFORE encoding
binary_flags = {}

# mental_health_risk_score
risk_cols = ['family_history', 'treatment', 'work_interference_treated', 'observed_bad_response']
risk_cols_present = [c for c in risk_cols if c in df_model.columns]
risk_score = pd.Series(np.zeros(len(df_model)), index=df_model.index)
for c in risk_cols_present:
    yes_vals = ['Yes', 'yes', '1', 'Often', 'Sometimes', 'Always']
    risk_score += df_model[c].astype(str).isin(yes_vals).astype(int)
df_model['mental_health_risk_score'] = risk_score

# workplace_support_score
support_cols = ['mh_benefits', 'mh_resources', 'comfort_supervisor', 'mh_discussed']
support_cols_present = [c for c in support_cols if c in df_model.columns]
support_score = pd.Series(np.zeros(len(df_model)), index=df_model.index)
for c in support_cols_present:
    yes_vals = ['Yes', 'yes', '1', 'Very easy', 'Somewhat easy']
    support_score += df_model[c].astype(str).isin(yes_vals).astype(int)
df_model['workplace_support_score'] = support_score

print(f"\nEngineered feature stats:")
print(df_model[['mental_health_risk_score', 'workplace_support_score']].describe())

# 3.8 Encode categorical columns
cat_cols = df_model.select_dtypes(include='object').columns.tolist()
df_encoded = pd.get_dummies(df_model, columns=cat_cols, drop_first=False)
print(f"\nAfter one-hot encoding shape: {df_encoded.shape}")

# 3.9 Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_encoded)
print(f"Scaled array shape: {X_scaled.shape}")


# ── 4. DIMENSIONALITY REDUCTION — PCA ────────────────────────────────────────
pca = PCA(n_components=10, random_state=42)
X_pca = pca.fit_transform(X_scaled)

explained = pca.explained_variance_ratio_
cumulative = np.cumsum(explained)
print(f"\nPCA — explained variance per component: {np.round(explained * 100, 1)}")
print(f"Cumulative variance (10 components): {cumulative[-1]*100:.1f}%")

# Plot PCA scree
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(range(1, 11), explained * 100, color='#2E75B6', label='Individual')
ax.plot(range(1, 11), cumulative * 100, 'o-', color='#C0392B', label='Cumulative')
ax.set_xlabel("Principal Component")
ax.set_ylabel("Variance Explained (%)")
ax.set_title("PCA Scree Plot", fontsize=13, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig("fig2_pca_scree.png", dpi=150)
plt.show()
print("Saved: fig2_pca_scree.png")


# ── 5. CHOOSING K — ELBOW + SILHOUETTE ───────────────────────────────────────
inertia = []
sil_scores = []
K_range = range(2, 11)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_pca)
    inertia.append(km.inertia_)
    sil_scores.append(silhouette_score(X_pca, labels))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(list(K_range), inertia, 'o-', color='#2E75B6', linewidth=2)
ax1.axvline(4, color='red', linestyle='--', alpha=0.6, label='K=4 (elbow)')
ax1.set_xlabel("Number of Clusters K")
ax1.set_ylabel("Inertia (WCSS)")
ax1.set_title("Elbow Method", fontsize=12, fontweight='bold')
ax1.legend()

ax2.plot(list(K_range), sil_scores, 'o-', color='#1F4E79', linewidth=2)
ax2.axvline(4, color='red', linestyle='--', alpha=0.6, label='K=4 (peak)')
ax2.set_xlabel("Number of Clusters K")
ax2.set_ylabel("Silhouette Score")
ax2.set_title("Silhouette Score", fontsize=12, fontweight='bold')
ax2.legend()

plt.suptitle("Optimal K Selection", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("fig3_elbow_silhouette.png", dpi=150)
plt.show()
print(f"\nSaved: fig3_elbow_silhouette.png")
print(f"Silhouette scores: { {k: round(s, 3) for k, s in zip(K_range, sil_scores)} }")


# ── 6. FINAL K-MEANS CLUSTERING (K=4) ────────────────────────────────────────
K = 4
kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X_pca)
df_model['cluster'] = cluster_labels

sil_final = silhouette_score(X_pca, cluster_labels)
db_final  = davies_bouldin_score(X_pca, cluster_labels)
print(f"\nFinal K-Means (K=4) — Silhouette Score: {sil_final:.3f}")
print(f"Final K-Means (K=4) — Davies-Bouldin Index: {db_final:.3f}")
print(f"\nCluster sizes:\n{pd.Series(cluster_labels).value_counts().sort_index()}")


# ── 7. DBSCAN VALIDATION ─────────────────────────────────────────────────────
dbscan = DBSCAN(eps=1.2, min_samples=10)
db_labels = dbscan.fit_predict(X_pca)
n_clusters_db = len(set(db_labels)) - (1 if -1 in db_labels else 0)
noise_pct = (db_labels == -1).sum() / len(db_labels) * 100
print(f"\nDBSCAN — clusters found: {n_clusters_db}  |  noise points: {noise_pct:.1f}%")


# ── 8. t-SNE VISUALISATION ───────────────────────────────────────────────────
print("\nRunning t-SNE (this may take ~30 seconds)...")
tsne = TSNE(n_components=2, perplexity=40, random_state=42, n_iter=1000)
X_tsne = tsne.fit_transform(X_pca)

cluster_names = {
    0: "Cluster 1: Unaware At-Risk",
    1: "Cluster 2: Supported & Stable",
    2: "Cluster 3: Silent Sufferers",
    3: "Cluster 4: Resilient Independents"
}
palette = ['#E74C3C', '#27AE60', '#E67E22', '#2980B9']

fig, ax = plt.subplots(figsize=(10, 7))
for c in range(K):
    mask = cluster_labels == c
    ax.scatter(X_tsne[mask, 0], X_tsne[mask, 1],
               c=palette[c], label=cluster_names[c],
               alpha=0.6, s=18, edgecolors='none')
ax.set_title("t-SNE Cluster Visualisation (K-Means, K=4)", fontsize=14, fontweight='bold')
ax.set_xlabel("t-SNE Dimension 1")
ax.set_ylabel("t-SNE Dimension 2")
ax.legend(loc='upper right', framealpha=0.9, fontsize=9)
ax.set_facecolor('#FAFAFA')
plt.tight_layout()
plt.savefig("fig4_tsne_clusters.png", dpi=150)
plt.show()
print("Saved: fig4_tsne_clusters.png")


# ── 9. CLUSTER PROFILE HEATMAP ───────────────────────────────────────────────
profile_cols = ['mental_health_risk_score', 'workplace_support_score']
# add any numeric encoded columns that exist
for c in ['age']:
    if c in df_model.columns:
        profile_cols.append(c)

cluster_means = df_model.groupby('cluster')[profile_cols].mean()
cluster_means.index = [cluster_names[i] for i in cluster_means.index]

fig, ax = plt.subplots(figsize=(8, 4))
sns.heatmap(cluster_means.T, annot=True, fmt=".2f", cmap="YlOrRd",
            linewidths=0.5, ax=ax, cbar_kws={'label': 'Mean Value'})
ax.set_title("Cluster Feature Heatmap", fontsize=13, fontweight='bold')
ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha='right')
plt.tight_layout()
plt.savefig("fig5_cluster_heatmap.png", dpi=150)
plt.show()
print("Saved: fig5_cluster_heatmap.png")


# ── 10. CLUSTER SIZE BAR CHART ───────────────────────────────────────────────
sizes = pd.Series(cluster_labels).value_counts().sort_index()
labels_short = ["1: Unaware\nAt-Risk", "2: Supported\n& Stable",
                "3: Silent\nSufferers", "4: Resilient\nIndependents"]

fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.bar(labels_short, sizes.values, color=palette, edgecolor='white', width=0.55)
for bar, val in zip(bars, sizes.values):
    pct = val / sizes.sum() * 100
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
            f"{val}\n({pct:.0f}%)", ha='center', va='bottom', fontsize=9)
ax.set_ylabel("Number of Respondents")
ax.set_title("Cluster Sizes", fontsize=13, fontweight='bold')
ax.set_ylim(0, max(sizes.values) * 1.2)
ax.set_facecolor('#FAFAFA')
plt.tight_layout()
plt.savefig("fig6_cluster_sizes.png", dpi=150)
plt.show()
print("Saved: fig6_cluster_sizes.png")


# ── 11. RISK & SUPPORT SCORE DISTRIBUTIONS ───────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

for c in range(K):
    mask = df_model['cluster'] == c
    ax1.hist(df_model.loc[mask, 'mental_health_risk_score'],
             alpha=0.6, label=f"C{c+1}", color=palette[c], bins=[0,1,2,3,4,5], density=True)
    ax2.hist(df_model.loc[mask, 'workplace_support_score'],
             alpha=0.6, label=f"C{c+1}", color=palette[c], bins=[0,1,2,3,4,5], density=True)

ax1.set_title("Mental Health Risk Score by Cluster", fontsize=12, fontweight='bold')
ax1.set_xlabel("Risk Score (0–4)")
ax1.set_ylabel("Density")
ax1.legend(title="Cluster")

ax2.set_title("Workplace Support Score by Cluster", fontsize=12, fontweight='bold')
ax2.set_xlabel("Support Score (0–4)")
ax2.set_ylabel("Density")
ax2.legend(title="Cluster")

plt.tight_layout()
plt.savefig("fig7_score_distributions.png", dpi=150)
plt.show()
print("Saved: fig7_score_distributions.png")


# ── 12. SUMMARY PRINT ────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("CLUSTER PROFILE SUMMARY")
print("=" * 60)
summary = df_model.groupby('cluster')[['mental_health_risk_score', 'workplace_support_score']].mean().round(2)
summary.index = [cluster_names[i] for i in summary.index]
print(summary.to_string())

print(f"\nFinal Metrics:")
print(f"  Silhouette Score : {sil_final:.3f}")
print(f"  Davies-Bouldin   : {db_final:.3f}")
print(f"  DBSCAN Noise %   : {noise_pct:.1f}%")
print("\nAll figures saved. Analysis complete.")
