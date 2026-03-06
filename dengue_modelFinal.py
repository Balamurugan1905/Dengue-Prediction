import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier


df = pd.read_csv("epiclam_dengue.csv")

print("Dataset shape:", df.shape)


df = df[df["Disease"].str.contains("Dengue", case=False, na=False)]

print("After filtering dengue:", df.shape)


df = df.drop_duplicates()


df["week_num"] = df["week_of_outbreak"].str.extract(r'(\d+)').astype(int)


df["Cases"] = pd.to_numeric(df["Cases"], errors="coerce")
df["Temp"] = pd.to_numeric(df["Temp"], errors="coerce")
df["preci"] = pd.to_numeric(df["preci"], errors="coerce")
df["LAI"] = pd.to_numeric(df["LAI"], errors="coerce")

df = df.fillna(0)


df = df.sort_values(["district", "year", "week_num"])


threshold = df["Cases"].quantile(0.75)
df["Outbreak"] = (df["Cases"] > threshold).astype(int)


df["Lag_1"] = df.groupby("district")["Cases"].shift(1)
df["Lag_2"] = df.groupby("district")["Cases"].shift(2)
df["Lag_3"] = df.groupby("district")["Cases"].shift(3)


df["Rolling_Mean_3"] = (
    df.groupby("district")["Cases"]
    .rolling(3)
    .mean()
    .reset_index(level=0, drop=True)
)


df["Temp_Lag1"] = df.groupby("district")["Temp"].shift(1)


df["Temp_Rolling_3"] = (
    df.groupby("district")["Temp"]
    .rolling(3)
    .mean()
    .reset_index(level=0, drop=True)
)

df = df.fillna(0)


df["season"] = df["mon"].apply(lambda x: 1 if x in [6,7,8,9] else 0)


df["Case_Growth"] = df["Lag_1"] - df["Lag_2"]


df["climate_risk"] = df["Temp"] * df["preci"]


df["Outbreak_Lag1"] = df.groupby("district")["Outbreak"].shift(1)

df = df.fillna(0)



le = LabelEncoder()
df["district_enc"] = le.fit_transform(df["district"])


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


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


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

model.fit(X_train, y_train)


y_pred = model.predict(X_test)


print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))