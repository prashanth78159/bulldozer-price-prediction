import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error, root_mean_squared_log_error
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor

def add_datetime_features(df, date_col="saledate"):
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df["saleYear"] = df[date_col].dt.year
    df["saleMonth"] = df[date_col].dt.month
    df["saleDay"] = df[date_col].dt.day
    df["saleDayofweek"] = df[date_col].dt.dayofweek
    df["saleDayofyear"] = df[date_col].dt.dayofyear
    return df.drop(columns=[date_col])

def load_kaggle_split(data_dir: Path):
    train_fp = data_dir / "Train.csv"
    valid_fp = data_dir / "Valid.csv"
    sol_fp   = data_dir / "ValidSolution.csv"
    if not (train_fp.exists() and valid_fp.exists() and sol_fp.exists()):
        return None, None
    train_df = pd.read_csv(train_fp, parse_dates=["saledate"], low_memory=False)
    valid_df = pd.read_csv(valid_fp, parse_dates=["saledate"], low_memory=False)
    sol_df   = pd.read_csv(sol_fp)
    valid_df["SalesID"] = sol_df["SalesID"] # Ensure SalesID is in valid_df before mapping
    valid_df["SalePrice"] = valid_df["SalesID"].map(sol_df.set_index("SalesID")["SalePrice"])
    train_df = train_df.sort_values("saledate").reset_index(drop=True)
    valid_df = valid_df.sort_values("saledate").reset_index(drop=True)
    return train_df, valid_df

def time_split(data_dir: Path, valid_year: int = 2011): # Changed default valid_year to 2011
    df = pd.read_csv(data_dir / "Train.csv", parse_dates=["saledate"], low_memory=False)
    df = df.sort_values("saledate").reset_index(drop=True)
    df_with_dates = add_datetime_features(df, "saledate")
    df["saleYear"] = df_with_dates["saleYear"]
    df_train = df[df["saleYear"] != valid_year].copy()
    df_valid = df[df["saleYear"] == valid_year].copy()
    return df_train, df_valid

def train_and_evaluate(
    data_dir: str,
    out_dir: str,
    model_type: str = "hgb",
    n_estimators: int = 300,
    sample_rows: int = 50_000,
    cat_min_freq: float = 0.01,
    random_state: int = 42,
):
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_df, va_df = load_kaggle_split(data_dir)
    if tr_df is None:
        tr_df, va_df = time_split(data_dir, valid_year=2011) # Changed to 2011 here too

    # Add date features
    tr_df = add_datetime_features(tr_df, "saledate")
    va_df = add_datetime_features(va_df, "saledate")

    # Optional downsampling of training rows ONLY (keeps validation intact)
    if sample_rows is not None and len(tr_df) > sample_rows:
        tr_df = tr_df.sample(n=sample_rows, random_state=random_state).sort_values("saleYear")

    target = "SalePrice"
    y_train = tr_df[target].astype(float)
    X_train = tr_df.drop(columns=[target])
    y_valid = va_df[target].astype(float)
    X_valid = va_df.drop(columns=[target])

    num_cols = [c for c in X_train.columns if pd.api.types.is_numeric_dtype(X_train[c])]
    cat_cols = [c for c in X_train.columns if not pd.api.types.is_numeric_dtype(X_train[c])]

    preprocess = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_cols),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="missing")),
            ("oh", OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=cat_min_freq,   # group rare categories
                sparse_output=False           # dense output for HGBR
            ))
        ]), cat_cols)
    ])

    if model_type == "rf":
        model = RandomForestRegressor(
            n_estimators=n_estimators, n_jobs=-1, random_state=random_state
        )
        model_name = f"bulldozer_rf.joblib"
    else:
        model = HistGradientBoostingRegressor(random_state=random_state)
        model_name = f"bulldozer_hgb.joblib"

    pipe = Pipeline([("preprocess", preprocess), ("model", model)])
    pipe.fit(X_train, y_train)

    pred_tr = np.clip(pipe.predict(X_train), 0, None)
    pred_va = np.clip(pipe.predict(X_valid), 0, None)

    metrics = {
        "train_MAE": float(mean_absolute_error(y_train, pred_tr)) if len(y_train) else None,
        "valid_MAE": float(mean_absolute_error(y_valid, pred_va)) if len(y_valid) else None,
        "train_RMSLE": float(root_mean_squared_log_error(y_train, pred_tr)) if len(y_train) else None,
        "valid_RMSLE": float(root_mean_squared_log_error(y_valid, pred_va)) if len(y_valid) else None,
        "train_R2": float(pipe.score(X_train, y_train)) if len(y_train) else None,
        "valid_R2": float(pipe.score(X_valid, y_valid)) if len(y_valid) else None,
        "model_type": model_type,
        "n_estimators": int(n_estimators) if model_type == "rf" else None,
        "sample_rows": int(sample_rows) if sample_rows is not None else None,
        "cat_min_freq": float(cat_min_freq),
        "n_train": int(len(X_train)),
        "n_valid": int(len(X_valid)),
    }
    print("[INFO] Metrics:", metrics)

    joblib.dump(pipe, out_dir / model_name)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    try:
        fn = pipe.named_steps["preprocess"].get_feature_names_out()
        with open(out_dir / "feature_names.txt", "w") as f:
            for name in fn:
                f.write(f"{name}\n")
    except Exception:
        pass

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/bulldozers")
    ap.add_argument("--out_dir", default="models")
    ap.add_argument("--model_type", default="hgb", choices=["hgb", "rf"])
    ap.add_argument("--n_estimators", type=int, default=300)
    ap.add_argument("--sample_rows", type=lambda x: None if x.lower()=="none" else int(x), default=50_000)
    ap.add_argument("--cat_min_freq", type=float, default=0.01)
    ap.add_argument("--random_state", type=int, default=42)
    args = ap.parse_args()

    train_and_evaluate(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        model_type=args.model_type,
        n_estimators=args.n_estimators,
        sample_rows=args.sample_rows,
        cat_min_freq=args.cat_min_freq,
        random_state=args.random_state,
    )

if __name__ == "__main__":
    main()
