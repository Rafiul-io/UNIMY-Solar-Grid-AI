import time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

FEATURE_COLS = [
    "GHI",
    "DNI",
    "DHI",
    "Ambient_Temp",
    "Module_Temp",
    "Humidity",
    "Cloud_Cover",
    "Wind_Speed",
    "Pressure",
    "Hour_Sin",
    "Hour_Cos",
    "Month_Sin",
    "Month_Cos",
    "GHI_Lag_1",
    "Power_Lag_1",
]


# Function 1: Data Loading & Chronological Sorting
def load_and_sort_data(filepath):
  df = pd.read_csv(filepath)
  df["Timestamp"] = pd.to_datetime(df["Timestamp"])
  df = df.sort_values("Timestamp").reset_index(drop=True)
  print(f"[Stage 1] Loaded {len(df)} chronological records.")
  return df


# Function 2: Data Cleaning & Outlier Filtering
def clean_sensor_data(df):
  df = df.interpolate(method="linear").bfill().ffill()

  # Physical boundary validation & daytime filtering (GHI > 0)
  df = df[
      (df["GHI"] > 0)
      & (df["Humidity"].between(0, 100))
      & (df["Ambient_Temp"].between(-10, 55))
  ].copy()

  # IQR filtering for Wind_Speed anomalies
  q1 = df["Wind_Speed"].quantile(0.25)
  q3 = df["Wind_Speed"].quantile(0.75)
  iqr = q3 - q1
  df = df[
      df["Wind_Speed"].between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
  ].reset_index(drop=True)
  print(f"[Stage 2] Cleaned records remaining: {len(df)}")
  return df


# Function 3: Feature Engineering (Cyclical Time + 1-Hr Lags)
def engineer_features(df):
  hour = df["Timestamp"].dt.hour
  month = df["Timestamp"].dt.month

  # Cyclical temporal encoding
  df["Hour_Sin"] = np.sin(2 * np.pi * hour / 24.0)
  df["Hour_Cos"] = np.cos(2 * np.pi * hour / 24.0)
  df["Month_Sin"] = np.sin(2 * np.pi * month / 12.0)
  df["Month_Cos"] = np.cos(2 * np.pi * month / 12.0)

  # Strict chronological 1-hour lag features
  df["GHI_Lag_1"] = df["GHI"].shift(1)
  df["Power_Lag_1"] = df["Power_Output"].shift(1)

  df = df.dropna().reset_index(drop=True)
  print("[Stage 3] Engineered cyclical time & lag features.")
  return df


# Function 4: Leakage-Free Chronological Split & Min-Max Scaling
def split_and_scale(df):
  split_idx = int(len(df) * 0.80)
  train_df = df.iloc[:split_idx].copy()
  test_df = df.iloc[split_idx:].copy()

  # Compute 33rd and 67th percentile cutoffs strictly on training data
  lower_limit = train_df["Power_Output"].quantile(0.33)
  upper_limit = train_df["Power_Output"].quantile(0.67)

  bins = [-float("inf"), lower_limit, upper_limit, float("inf")]
  labels = ["Low", "Medium", "High"]

  train_df["Solar_Class"] = pd.cut(
      train_df["Power_Output"], bins=bins, labels=labels, include_lowest=True
  )
  test_df["Solar_Class"] = pd.cut(
      test_df["Power_Output"], bins=bins, labels=labels, include_lowest=True
  )

  # Fit MinMaxScaler strictly on training features
  scaler = MinMaxScaler()
  X_train = scaler.fit_transform(train_df[FEATURE_COLS])
  X_test = scaler.transform(test_df[FEATURE_COLS])

  y_train = train_df["Solar_Class"]
  y_test = test_df["Solar_Class"]

  print(
      f"[Stage 4] Train size: {len(train_df)} | Test size: {len(test_df)} |"
      f" Cutoffs: Low <= {lower_limit:.1f} kW, High > {upper_limit:.1f} kW"
  )
  return (
      X_train,
      X_test,
      y_train,
      y_test,
      scaler,
      (lower_limit, upper_limit),
      test_df,
  )


# Function 5 & 6: Model Training, Benchmark Comparison & Serialization
def train_evaluate_save(X_train, X_test, y_train, y_test, scaler, thresholds):
  # 1. Primary Model: Random Forest Classifier (200 trees)
  t0 = time.time()
  rf_model = RandomForestClassifier(
      n_estimators=200,
      max_depth=20,
      min_samples_leaf=2,
      class_weight="balanced",
      random_state=42,
      n_jobs=-1,
  )
  rf_model.fit(X_train, y_train)
  rf_time = time.time() - t0
  rf_preds = rf_model.predict(X_test)
  rf_acc = accuracy_score(y_test, rf_preds)

  # 2. Benchmark Model: Support Vector Machine (RBF Kernel)
  t1 = time.time()
  svm_model = SVC(C=1.0, kernel="rbf", gamma="scale", random_state=42)
  svm_model.fit(X_train, y_train)
  svm_time = time.time() - t1
  svm_preds = svm_model.predict(X_test)
  svm_acc = accuracy_score(y_test, svm_preds)

  print("\n" + "=" * 55)
  print("MODEL BENCHMARK COMPARISON (UNSEEN 20% FUTURE TEST SET)")
  print("=" * 55)
  print(
      f"Random Forest (200 Trees) -> Accuracy: {rf_acc*100:.2f}% | Training"
      f" Time: {rf_time:.2f}s"
  )
  print(
      f"SVM (RBF Kernel)          -> Accuracy: {svm_acc*100:.2f}% | Training"
      f" Time: {svm_time:.2f}s"
  )
  print("\nRandom Forest Classification Report:")
  print(classification_report(y_test, rf_preds, digits=4))

  cm = confusion_matrix(y_test, rf_preds, labels=["Low", "Medium", "High"])
  importances = dict(zip(FEATURE_COLS, rf_model.feature_importances_))

  # Save everything into a single portable .pkl artifact
  artifact = {
      "model": rf_model,
      "scaler": scaler,
      "thresholds": thresholds,
      "feature_cols": FEATURE_COLS,
      "metrics": {
          "rf_acc": rf_acc,
          "rf_time": rf_time,
          "svm_acc": svm_acc,
          "svm_time": svm_time,
          "confusion_matrix": cm.tolist(),
          "feature_importances": importances,
      },
  }
  joblib.dump(artifact, "solar_rf_model.pkl")
  print(
      "[Stage 6] Serialized model, scaler & thresholds to 'solar_rf_model.pkl'."
  )


if __name__ == "__main__":
  raw_df = load_and_sort_data("solar_data.csv")
  clean_df = clean_sensor_data(raw_df)
  feat_df = engineer_features(clean_df)
  X_tr, X_te, y_tr, y_te, sc, thresh, _ = split_and_scale(feat_df)
  train_evaluate_save(X_tr, X_te, y_tr, y_te, sc, thresh)
