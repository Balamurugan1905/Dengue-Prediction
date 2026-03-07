# dengue_finalModel_validation.py

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

from xgboost import XGBClassifier

# --------------------------------
# STEP 1 — Load Dataset
# --------------------------------
df = pd.read_csv("epiclam_dengue.csv")

print("Dataset shape:", df.shape)

# --------------------------------
# STEP 2 — Filter Dengue
# --------------------------------
df = df[df["Disease"].str.contains("Dengue", case=False, na=False)]

print("After filtering dengue:", df.shape)

# --------------------------------
# STEP 3 — Remove duplicates
# --------------------------------
df = df.drop_duplicates()

# --------------------------------
# STEP 4 — Convert week
# --------------------------------
df["week_num"] = df["week_of_outbreak"].str.extract(r'(\d+)').astype(int)

# --------------------------------
# STEP 5 — Convert numeric
# --------------------------------
df["Cases"] = pd.to_numeric(df["Cases"], errors="coerce")
df["Temp"] = pd.to_numeric(df["Temp"], errors="coerce")
df["preci"] = pd.to_numeric(df["preci"], errors="coerce")
df["LAI"] = pd.to_numeric(df["LAI"], errors="coerce")

df = df.fillna(0)

# --------------------------------
# STEP 6 — Sort dataset
# --------------------------------
df = df.sort_values(["district","year","week_num"])

# --------------------------------
# STEP 7 — Create outbreak label
# --------------------------------
threshold = df["Cases"].quantile(0.75)

df["Outbreak"] = (df["Cases"] > threshold).astype(int)

# --------------------------------
# STEP 8 — Lag Features
# --------------------------------
df["Lag_1"] = df.groupby("district")["Cases"].shift(1)
df["Lag_2"] = df.groupby("district")["Cases"].shift(2)
df["Lag_3"] = df.groupby("district")["Cases"].shift(3)

# --------------------------------
# STEP 9 — Rolling mean
# --------------------------------
df["Rolling_Mean_3"] = (
    df.groupby("district")["Cases"]
    .rolling(3)
    .mean()
    .reset_index(level=0, drop=True)
)

# --------------------------------
# STEP 10 — Temperature lag
# --------------------------------
df["Temp_Lag1"] = df.groupby("district")["Temp"].shift(1)

df["Temp_Rolling_3"] = (
    df.groupby("district")["Temp"]
    .rolling(3)
    .mean()
    .reset_index(level=0, drop=True)
)

# --------------------------------
# STEP 11 — Season feature
# --------------------------------
df["season"] = df["mon"].apply(lambda x: 1 if x in [6,7,8,9] else 0)

# --------------------------------
# STEP 12 — Case growth
# --------------------------------
df["Case_Growth"] = df["Lag_1"] - df["Lag_2"]

# --------------------------------
# STEP 13 — Climate interaction
# --------------------------------
df["climate_risk"] = df["Temp"] * df["preci"]

# --------------------------------
# STEP 14 — Previous outbreak
# --------------------------------
df["Outbreak_Lag1"] = df.groupby("district")["Outbreak"].shift(1)

df = df.fillna(0)

# --------------------------------
# STEP 15 — Encode district
# --------------------------------
le = LabelEncoder()

df["district_enc"] = le.fit_transform(df["district"])

# --------------------------------
# STEP 16 — Feature Selection
# --------------------------------
features = [
"Lag_1","Lag_2","Lag_3",
"Rolling_Mean_3",
"Temp","Temp_Lag1",
"Temp_Rolling_3",
"preci","LAI",
"Latitude","Longitude",
"district_enc",
"season",
"Case_Growth",
"climate_risk",
"Outbreak_Lag1"
]

X = df[features]
y = df["Outbreak"]

# --------------------------------
# STEP 17 — Train Test Split
# --------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# --------------------------------
# STEP 18 — Model
# --------------------------------
model = XGBClassifier(
    objective="binary:logistic",
    n_estimators=1500,
    max_depth=8,
    learning_rate=0.015,
    subsample=0.9,
    colsample_bytree=0.9,
    gamma=0.2,
    min_child_weight=2,
    reg_lambda=1.2,
    eval_metric="logloss",
    random_state=42
)

# --------------------------------
# STEP 19 — Train model
# --------------------------------
model.fit(X_train,y_train)

# --------------------------------
# STEP 20 — Prediction
# --------------------------------
y_pred = model.predict(X_test)

print("\nTest Accuracy:",accuracy_score(y_test,y_pred))

print("\nClassification Report")
print(classification_report(y_test,y_pred))

print("\nConfusion Matrix")
print(confusion_matrix(y_test,y_pred))

joblib.dump(model, "dengue_model.pkl")

print("Model saved as dengue_model.pkl")

# --------------------------------
# STEP 21 — ROC AUC
# --------------------------------
probs = model.predict_proba(X_test)[:,1]

print("\nROC-AUC:",roc_auc_score(y_test,probs))

# --------------------------------
# STEP 22 — Cross Validation
# --------------------------------
cv = StratifiedKFold(n_splits=5,shuffle=True,random_state=42)

scores = cross_val_score(model,X,y,cv=cv,scoring="accuracy")

print("\nCross Validation Scores:",scores)

print("Mean CV Accuracy:",scores.mean())

# --------------------------------
# STEP 23 — Feature Importance
# --------------------------------
importance = model.feature_importances_

plt.figure(figsize=(10,6))

plt.barh(features,importance)

plt.title("Feature Importance")

plt.show()