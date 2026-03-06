# dengue_model.py

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
import json

# -----------------------------
# STEP 1: Load dataset
# -----------------------------
df = pd.read_csv("epiclam_dengue.csv")

print("Dataset shape:", df.shape)

# -----------------------------
# STEP 2: Filter Dengue Only
# -----------------------------
df = df[df["Disease"].str.contains("Dengue", case=False, na=False)]

print("After filtering dengue:", df.shape)

# -----------------------------
# STEP 3: Remove duplicates
# -----------------------------
df = df.drop_duplicates()

# -----------------------------
# STEP 4: Convert week format
# -----------------------------
df["week_num"] = df["week_of_outbreak"].str.extract(r"(\d+)").astype(int)

# -----------------------------
# STEP 5: Convert numeric
# -----------------------------
df["Cases"] = pd.to_numeric(df["Cases"], errors="coerce")
df["Temp_C"] = pd.to_numeric(df["Temp"], errors="coerce")

df = df.fillna(0)

# Create outbreak label
threshold = df["Cases"].quantile(0.75)
df["Outbreak"] = (df["Cases"] > threshold).astype(int)

# -----------------------------
# STEP 6: Sort dataset
# -----------------------------
df = df.sort_values(["district", "year", "week_num"])

# -----------------------------
# STEP 7: Feature Engineering
# -----------------------------
df["Lag_1"] = df.groupby("district")["Cases"].shift(1)
df["Lag_2"] = df.groupby("district")["Cases"].shift(2)
df["Lag_3"] = df.groupby("district")["Cases"].shift(3)

df["Rolling_Mean_3"] = (
    df.groupby("district")["Cases"]
    .rolling(3)
    .mean()
    .reset_index(level=0, drop=True)
)

df["Temp_Lag1"] = df.groupby("district")["Temp_C"].shift(1)

df = df.fillna(0)

# -----------------------------
# STEP 8: Encode district
# -----------------------------
le = LabelEncoder()
df["district_enc"] = le.fit_transform(df["district"])

# -----------------------------
# STEP 9: Feature selection
# -----------------------------
features = [
    "Lag_1", "Lag_2", "Lag_3",
    "Rolling_Mean_3",
    "Temp_C", "Temp_Lag1",
    "preci", "LAI",
    "Latitude", "Longitude",
    "district_enc"
]

X = df[features]
y = df["Outbreak"]

# -----------------------------
# STEP 10: Train Test Split
# -----------------------------
# STEP 10: Train Test Split (Random Split)

from sklearn.model_selection import train_test_split

X = df[features]
y = df["Outbreak"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# STEP 11: Handle imbalance
# -----------------------------
scale_pos_weight = (len(y_train) - sum(y_train)) / sum(y_train)

# -----------------------------
# STEP 12: Train XGBoost
# -----------------------------
model = XGBClassifier(
    objective="binary:logistic",
    n_estimators=900,
    max_depth=6,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    eval_metric="logloss",
    random_state=42
)

model.fit(X_train, y_train)

# -----------------------------
# STEP 13: Prediction
# -----------------------------
y_pred = model.predict(X_test)

# -----------------------------
# STEP 14: Evaluation
# -----------------------------
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))



# -----------------------------
# ROC CURVE
# -----------------------------

y_prob = model.predict_proba(X_test)[:,1]

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

roc_auc = auc(fpr, tpr)

plt.figure()

plt.plot(fpr, tpr, color="darkorange", lw=2,
label="ROC curve (area = %0.2f)" % roc_auc)

plt.plot([0,1], [0,1], color="navy", lw=2, linestyle="--")

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("Receiver Operating Characteristic")

plt.legend(loc="lower right")

plt.savefig("static/roc_curve.png")

plt.close()

accuracy = accuracy_score(y_test, y_pred)

metrics = {
    "accuracy": float(round(accuracy * 100, 2)),
    "mean_score": float(round(float(y_prob.mean()) * 100, 2))
}

with open("model_metrics.json","w") as f:
    json.dump(metrics,f)