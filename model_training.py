"""
Model Training Script - Employee Attrition Prediction
Dataset: Employee_Attrition_Filled_AllColumns.csv (20000 records)
"""

import os, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             confusion_matrix, classification_report)
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import joblib

warnings.filterwarnings('ignore')

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATASET     = os.path.join(BASE_DIR, 'dataset', 'Employee_Attrition_Filled_AllColumns.csv')
MODEL_DIR   = os.path.join(BASE_DIR, 'models')
IMAGES_DIR  = os.path.join(BASE_DIR, 'static', 'images')

os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)

print("=" * 60)
print("  Employee Attrition Model Training")
print("=" * 60)

# ── Load Dataset ──
print("\n[1] Loading dataset...")
df = pd.read_csv(DATASET)
print(f"    Shape: {df.shape}")
print(f"    Attrition: {df['Attrition'].value_counts().to_dict()}")

# ── Feature Engineering ──
print("\n[2] Engineering features...")
df['IncomePerYear']    = df['Monthly_Income'] / (df['Years_at_Company'] + 1)
df['SatisfactionScore']= (df['Job_Satisfaction'] + df['Work_Life_Balance']) / 2
df['OvertimeFlag']     = (df['Average_Work_Hours'] > 190).astype(int)
df['HighAbsenteeism']  = (df['Absenteeism_Days'] > 8).astype(int)
df['LowSalaryFlag']    = (df['Monthly_Income'] < 40000).astype(int)
df['StagnantRole']     = (df['Years_at_Company'] > 5).astype(int)
df['HighWorkHours']    = (df['Average_Work_Hours'] > 200).astype(int)
df['CareerScore']      = df['Job_Level'] * df['Performance_Rating']
df['TenureRisk']       = ((df['Years_at_Company'] < 2) | (df['Years_at_Company'] > 15)).astype(int)
df['BurnoutRisk']      = df['Burnout_Self_Report'] * df['Workload_Index']
df['EngagementRisk']   = 5 - df['Engagement_Index']

# ── Encode Target ──
df['Attrition_Num'] = (df['Attrition'] == 'Yes').astype(int)

# ── Encode Categorical ──
cat_cols = ['Gender', 'Department']
label_encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col + '_Enc'] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

# ── Feature Columns ──
feature_cols = [
    'Age', 'Gender_Enc', 'Department_Enc', 'Job_Level',
    'Monthly_Income', 'Years_at_Company', 'Performance_Rating',
    'Job_Satisfaction', 'Work_Life_Balance', 'Average_Work_Hours',
    'Projects_Handled', 'Training_Hours', 'Absenteeism_Days',
    'Burnout_Self_Report', 'Workload_Index', 'Engagement_Index',
    'Stress_Score', 'Stability_Score',
    'IncomePerYear', 'SatisfactionScore', 'OvertimeFlag',
    'HighAbsenteeism', 'LowSalaryFlag', 'StagnantRole',
    'HighWorkHours', 'CareerScore', 'TenureRisk',
    'BurnoutRisk', 'EngagementRisk'
]

X = df[feature_cols]
y = df['Attrition_Num']

print(f"    Features: {len(feature_cols)}")
print(f"    Class distribution: {y.value_counts().to_dict()}")

# ── Train/Test Split ──
print("\n[3] Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"    Train: {X_train.shape}, Test: {X_test.shape}")

# ── Scale ──
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── Train Models ──
print("\n[4] Training models...")

models = {
    'Random Forest':       RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42, n_jobs=-1),
    'Gradient Boosting':   GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'SVM':                 SVC(probability=True, random_state=42),
}

results = {}
for name, m in models.items():
    if name in ['Logistic Regression', 'SVM']:
        m.fit(X_train_sc, y_train)
        preds = m.predict(X_test_sc)
        probs = m.predict_proba(X_test_sc)[:, 1]
    else:
        m.fit(X_train, y_train)
        preds = m.predict(X_test)
        probs = m.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, preds)
    f1  = f1_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)
    results[name] = {'acc': acc, 'f1': f1, 'auc': auc, 'model': m}
    print(f"    {name:25s} Acc:{acc:.4f}  F1:{f1:.4f}  AUC:{auc:.4f}")

# ── Best Model ──
best_name = max(results, key=lambda k: results[k]['auc'])
best      = results[best_name]
print(f"\n    Best Model: {best_name} (AUC: {best['auc']:.4f})")

# ── Feature Importance ──
rf_model = results['Random Forest']['model']
fi = dict(zip(feature_cols, rf_model.feature_importances_))
fi_sorted = dict(sorted(fi.items(), key=lambda x: x[1], reverse=True)[:15])

# ── Analytics JSON ──
print("\n[5] Computing analytics...")
dept_attr = df.groupby('Department')['Attrition_Num'].mean().mul(100).round(1).to_dict()
age_bins  = pd.cut(df['Age'], bins=[20,25,30,35,40,45,50,60],
                   labels=['21-25','26-30','31-35','36-40','41-45','46-50','51-60'])
age_attr  = df.groupby(age_bins, observed=True)['Attrition_Num'].mean().mul(100).round(1).to_dict()
js_attr   = df.groupby('Job_Satisfaction')['Attrition_Num'].mean().mul(100).round(1).to_dict()
inc_bins  = pd.cut(df['Monthly_Income'], bins=[0,50000,100000,150000,200000],
                   labels=['<50K','50-100K','100-150K','150K+'])
inc_attr  = df.groupby(inc_bins, observed=True)['Attrition_Num'].mean().mul(100).round(1).to_dict()
ot_attr   = {
    'No OT':  round(df[df['OvertimeFlag']==0]['Attrition_Num'].mean()*100, 1),
    'OT':     round(df[df['OvertimeFlag']==1]['Attrition_Num'].mean()*100, 1)
}
yr_bins   = pd.cut(df['Years_at_Company'], bins=[-1,2,5,10,15,50],
                   labels=['0-2','3-5','6-10','11-15','15+'])
yr_attr   = df.groupby(yr_bins, observed=True)['Attrition_Num'].mean().mul(100).round(1).to_dict()

risk_high   = int((df['Attrition_Num']==1).sum())
risk_low    = int((df['Attrition_Num']==0).sum())

analytics = {
    'total_employees':      int(len(df)),
    'attrition_rate':       round(df['Attrition_Num'].mean()*100, 2),
    'departments':          int(df['Department'].nunique()),
    'avg_satisfaction':     round(df['Job_Satisfaction'].mean(), 2),
    'avg_income':           round(df['Monthly_Income'].mean(), 2),
    'avg_age':              round(df['Age'].mean(), 1),
    'high_risk_employees':  risk_high,
    'medium_risk_employees':0,
    'low_risk_employees':   risk_low,
    'attrition_yes':        risk_high,
    'attrition_no':         risk_low,
    'dept_attrition':       {str(k): float(v) for k,v in dept_attr.items()},
    'age_attrition':        {str(k): float(v) for k,v in age_attr.items()},
    'jobsat_attrition':     {str(k): float(v) for k,v in js_attr.items()},
    'overtime_attrition':   ot_attr,
    'income_attrition':     {str(k): float(v) for k,v in inc_attr.items()},
    'years_attrition':      {str(k): float(v) for k,v in yr_attr.items()},
    'risk_low':             risk_low,
    'risk_medium':          0,
    'risk_high':            risk_high,
    'model_accuracy':       round(best['acc']*100, 2),
    'model_f1':             round(best['f1']*100, 2),
    'model_auc':            round(best['auc']*100, 2),
}

# ── Save Analytics ──
with open(os.path.join(MODEL_DIR, 'analytics.json'), 'w') as f:
    json.dump(analytics, f, indent=2)

# ── Save Feature Importance ──
with open(os.path.join(MODEL_DIR, 'feature_importance.json'), 'w') as f:
    json.dump(fi_sorted, f, indent=2)

# ── Dept Roles ──
dept_roles = {
    'HR':         ['HR Manager','HR Executive','Recruiter','Training Coordinator'],
    'Sales':      ['Sales Manager','Sales Executive','Business Development','Account Manager'],
    'Operations': ['Operations Manager','Operations Executive','Supply Chain','Logistics'],
    'Finance':    ['Finance Manager','Budget Analyst','Accountant','Financial Analyst'],
    'IT':         ['IT Manager','Software Engineer','Data Analyst','Systems Admin'],
}
with open(os.path.join(MODEL_DIR, 'dept_roles.json'), 'w') as f:
    json.dump(dept_roles, f, indent=2)

# ── Plots ──
print("\n[6] Generating plots...")
plt.style.use('dark_background')

# Feature Importance
fig, ax = plt.subplots(figsize=(10, 7))
names = list(fi_sorted.keys())
vals  = list(fi_sorted.values())
colors = ['#f78166' if v > 0.05 else '#79c0ff' for v in vals]
ax.barh(names[::-1], vals[::-1], color=colors[::-1])
ax.set_title('Top Feature Importances', fontsize=14, pad=12)
ax.set_xlabel('Importance Score')
fig.tight_layout()
fig.savefig(os.path.join(IMAGES_DIR, 'feature_importance.png'), dpi=120, bbox_inches='tight')
plt.close()

# PCA Clusters
print("    PCA clustering...")
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_train_sc)
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_train_sc[:2000])
c2    = clusters[:2000]
fig, ax = plt.subplots(figsize=(9, 7))
sc = ax.scatter(X_pca[:,0], X_pca[:,1], c=c2, cmap='RdYlGn', alpha=0.6, s=12)
plt.colorbar(sc, ax=ax, label='Risk Cluster')
ax.set_title('PCA Employee Clustering (Risk Segments)', fontsize=13)
ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)')
fig.tight_layout()
fig.savefig(os.path.join(IMAGES_DIR, 'pca_clusters.png'), dpi=120, bbox_inches='tight')
plt.close()

# Confusion Matrix
rf_preds = rf_model.predict(X_test)
cm = confusion_matrix(y_test, rf_preds)
fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=['Stay','Leave'], yticklabels=['Stay','Leave'])
ax.set_title('Confusion Matrix — Best RF Model', fontsize=13)
ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
fig.tight_layout()
fig.savefig(os.path.join(IMAGES_DIR, 'confusion_matrix.png'), dpi=120, bbox_inches='tight')
plt.close()

# Model Comparison
fig, ax = plt.subplots(figsize=(10, 6))
model_names = list(results.keys())
accs = [results[n]['acc'] for n in model_names]
f1s  = [results[n]['f1']  for n in model_names]
x = np.arange(len(model_names))
w = 0.35
ax.bar(x-w/2, accs, w, label='Accuracy', color='#79c0ff')
ax.bar(x+w/2, f1s,  w, label='F1 Score', color='#f78166')
ax.set_xticks(x); ax.set_xticklabels(model_names, rotation=10)
ax.set_ylim(0, 1.1); ax.set_title('Model Comparison', fontsize=13)
ax.legend(); ax.set_ylabel('Score')
fig.tight_layout()
fig.savefig(os.path.join(IMAGES_DIR, 'model_comparison.png'), dpi=120, bbox_inches='tight')
plt.close()
print("    Plots saved.")

# ── Save Model ──
print("\n[7] Saving model...")
pkg = {
    'model':           rf_model,
    'scaler':          scaler,
    'label_encoders':  label_encoders,
    'feature_cols':    feature_cols,
    'categorical':     cat_cols,
    'all_departments': df['Department'].unique().tolist(),
    'all_jobroles':    [r for roles in dept_roles.values() for r in roles],
}
joblib.dump(pkg, os.path.join(MODEL_DIR, 'attrition_model.pkl'))
print("    Model saved.")

print("\n" + "=" * 60)
print(f"  Training Complete!")
print(f"  Dataset : Employee_Attrition_Filled_AllColumns.csv")
print(f"  Records : {len(df):,}")
print(f"  Features: {len(feature_cols)}")
print(f"  Best Model Accuracy : {best['acc']*100:.2f}%")
print(f"  Best Model AUC      : {best['auc']*100:.2f}%")
print("=" * 60)
