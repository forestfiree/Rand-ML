#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
题项级认知灵活性建模（1016样本）——可复现脚本
- 数据：
  1) ml_item_level_with_cogflex_targets.csv（套A：full）
  2) ml_item_level_noleak_without_EF_items_with_cogflex_targets.csv（套B：noleak，不含 EF_Q*）
  3) cv_5fold_by_cogflex_binary.csv（训练集内部 5 折预定义 fold_id）
  4) data_dictionary_for_delivery.csv（可选：用于核对字段/缺失信息）

- 目标变量：
  - 分类：target_cogflex_binary（1=高认知灵活性，0=低认知灵活性）
  - 回归：target_cogflex_continuous（连续）

- 划分：
  - 按 target_cogflex_binary 分层 80/20 Train/Test（random_state=42）
  - Train 内部按 fold_id 做 5 折 CV（来自 cv_5fold_by_cogflex_binary.csv）

- 预处理（Pipeline 内完成，避免泄露）：
  - 数值：中位数填补；线性模型与 MLP 做 StandardScaler(with_mean=False)
  - 类别：gender_raw、grade_raw one-hot；（并鲁棒处理 object/category/bool 列）
  - 树模型不强制标准化

- 模型：
  - 分类：Logistic Regression、RandomForest、XGBoost（缺失则 HistGradientBoosting）、MLPClassifier
  - 回归：ElasticNet、RandomForestRegressor、XGBoostRegressor（缺失则 HistGradientBoostingRegressor）、MLPRegressor

- 输出（CSV）：
  - classification_results_cogflex_full_vs_noleak.csv
  - regression_results_cogflex_full_vs_noleak.csv
  - top_features_cogflex_full_vs_noleak.csv
"""

import argparse
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.base import clone
from sklearn.metrics import (
    roc_auc_score, f1_score, accuracy_score, precision_score, recall_score,
    mean_squared_error, mean_absolute_error, r2_score
)
from sklearn.linear_model import LogisticRegression, ElasticNet
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor
)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.inspection import permutation_importance

# Optional XGBoost
try:
    from xgboost import XGBClassifier, XGBRegressor
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False
    XGBClassifier = None
    XGBRegressor = None

RANDOM_STATE = 42
ID_COL = "participant_id"
TARGET_COLS = ["target_cogflex_binary", "target_cogflex_tertile", "target_cogflex_continuous"]

def _make_onehot():
    """兼容不同 sklearn 版本的 OneHotEncoder 参数名。"""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)

def build_preprocessor(X: pd.DataFrame, scale_numeric: bool) -> ColumnTransformer:
    # 规范要求：gender_raw、grade_raw one-hot
    categorical_cols = [c for c in ["gender_raw", "grade_raw"] if c in X.columns]
    # 鲁棒处理：若数据中存在 object/category/bool 列，统一纳入类别编码，避免模型报错
    for c in X.select_dtypes(include=["object", "category", "bool"]).columns.tolist():
        if c not in categorical_cols:
            categorical_cols.append(c)
    numeric_cols = [c for c in X.columns if c not in categorical_cols]

    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        # 稀疏矩阵下不可居中，因此 with_mean=False
        num_steps.append(("scaler", StandardScaler(with_mean=False)))
    num_pipe = Pipeline(steps=num_steps)

    cat_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", _make_onehot()),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ],
        remainder="drop",
        sparse_threshold=0.3
    )

def feature_cols_for(df: pd.DataFrame):
    # 重要约束：不使用 participant_id 与三类 target 列作为特征
    return [c for c in df.columns if c not in [ID_COL] + TARGET_COLS]

def summarize(scores):
    arr = np.array(scores, dtype=float)
    mean = float(np.nanmean(arr))
    sd = float(np.nanstd(arr, ddof=1)) if np.sum(~np.isnan(arr)) > 1 else float("nan")
    return mean, sd

def safe_auc(y_true, model, X):
    try:
        if hasattr(model, "predict_proba"):
            p = model.predict_proba(X)[:, 1]
            return roc_auc_score(y_true, p)
        if hasattr(model, "decision_function"):
            s = model.decision_function(X)
            return roc_auc_score(y_true, s)
    except Exception:
        return float("nan")
    return float("nan")

def get_feature_names(fitted_pipe: Pipeline):
    return fitted_pipe.named_steps["preprocess"].get_feature_names_out()

def classification_specs():
    specs = []
    specs.append(("LogisticRegression",
                  LogisticRegression(penalty="l2", solver="liblinear", max_iter=2000, random_state=RANDOM_STATE),
                  True,
                  "sklearn.linear_model.LogisticRegression"))
    specs.append(("RandomForest",
                  RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
                  False,
                  "sklearn.ensemble.RandomForestClassifier"))
    if XGBOOST_AVAILABLE:
        specs.append(("XGBoost",
                      XGBClassifier(
                          n_estimators=200, learning_rate=0.1, max_depth=3,
                          subsample=0.9, colsample_bytree=0.9,
                          reg_lambda=1.0, objective="binary:logistic",
                          eval_metric="logloss", tree_method="hist",
                          random_state=RANDOM_STATE, n_jobs=1
                      ),
                      False,
                      "xgboost.XGBClassifier"))
    else:
        specs.append(("XGBoost",
                      HistGradientBoostingClassifier(random_state=RANDOM_STATE),
                      False,
                      "sklearn.ensemble.HistGradientBoostingClassifier (fallback)"))
    specs.append(("MLPClassifier",
                  MLPClassifier(
                      hidden_layer_sizes=(32, 16), activation="relu",
                      solver="adam", alpha=1e-4, learning_rate="adaptive",
                      max_iter=200, early_stopping=True, n_iter_no_change=15,
                      random_state=RANDOM_STATE
                  ),
                  True,
                  "sklearn.neural_network.MLPClassifier"))
    return specs

def regression_specs():
    specs = []
    specs.append(("ElasticNet",
                  ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=10000, random_state=RANDOM_STATE),
                  True,
                  "sklearn.linear_model.ElasticNet"))
    specs.append(("RandomForestRegressor",
                  RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
                  False,
                  "sklearn.ensemble.RandomForestRegressor"))
    if XGBOOST_AVAILABLE:
        specs.append(("XGBoostRegressor",
                      XGBRegressor(
                          n_estimators=250, learning_rate=0.08, max_depth=3,
                          subsample=0.9, colsample_bytree=0.9,
                          reg_lambda=1.0, objective="reg:squarederror",
                          eval_metric="rmse", tree_method="hist",
                          random_state=RANDOM_STATE, n_jobs=1
                      ),
                      False,
                      "xgboost.XGBRegressor"))
    else:
        specs.append(("XGBoostRegressor",
                      HistGradientBoostingRegressor(random_state=RANDOM_STATE),
                      False,
                      "sklearn.ensemble.HistGradientBoostingRegressor (fallback)"))
    specs.append(("MLPRegressor",
                  MLPRegressor(
                      hidden_layer_sizes=(32, 16), activation="relu",
                      solver="adam", alpha=1e-4, learning_rate="adaptive",
                      max_iter=300, early_stopping=True, n_iter_no_change=15,
                      random_state=RANDOM_STATE
                  ),
                  True,
                  "sklearn.neural_network.MLPRegressor"))
    return specs

def eval_classification_one(df, folds, train_ids, test_ids, analysis_set, model_name, estimator, scale_numeric, model_backend):
    df_train = df[df[ID_COL].isin(train_ids)].copy()
    df_test  = df[df[ID_COL].isin(test_ids)].copy()
    df_train = df_train.merge(folds[[ID_COL, "fold_id"]], on=ID_COL, how="left")
    assert df_train["fold_id"].isna().sum() == 0

    feat_cols = feature_cols_for(df)
    X_train = df_train[feat_cols]
    y_train = df_train["target_cogflex_binary"].astype(int).values
    X_test  = df_test[feat_cols]
    y_test  = df_test["target_cogflex_binary"].astype(int).values

    pipe = Pipeline(steps=[
        ("preprocess", build_preprocessor(X_train, scale_numeric=scale_numeric)),
        ("model", estimator)
    ])

    cv_auc=[]; cv_f1=[]; cv_acc=[]; cv_prec=[]; cv_rec=[]
    for fold in sorted(df_train["fold_id"].unique()):
        tr_mask = df_train["fold_id"] != fold
        va_mask = df_train["fold_id"] == fold
        X_tr, y_tr = X_train.loc[tr_mask], y_train[tr_mask]
        X_va, y_va = X_train.loc[va_mask], y_train[va_mask]

        m = clone(pipe)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(X_tr, y_tr)

        y_hat = m.predict(X_va)
        cv_auc.append(safe_auc(y_va, m, X_va))
        cv_f1.append(f1_score(y_va, y_hat, zero_division=0))
        cv_acc.append(accuracy_score(y_va, y_hat))
        cv_prec.append(precision_score(y_va, y_hat, zero_division=0))
        cv_rec.append(recall_score(y_va, y_hat, zero_division=0))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(X_train, y_train)

    test_auc = safe_auc(y_test, pipe, X_test)
    test_hat = pipe.predict(X_test)

    row = {
        "analysis_set": analysis_set,
        "model": model_name,
        "model_backend": model_backend,
        "cv_auc_mean": summarize(cv_auc)[0],
        "cv_auc_sd": summarize(cv_auc)[1],
        "cv_f1_mean": summarize(cv_f1)[0],
        "cv_f1_sd": summarize(cv_f1)[1],
        "cv_accuracy_mean": summarize(cv_acc)[0],
        "cv_accuracy_sd": summarize(cv_acc)[1],
        "cv_precision_mean": summarize(cv_prec)[0],
        "cv_precision_sd": summarize(cv_prec)[1],
        "cv_recall_mean": summarize(cv_rec)[0],
        "cv_recall_sd": summarize(cv_rec)[1],
        "test_auc": float(test_auc),
        "test_f1": float(f1_score(y_test, test_hat, zero_division=0)),
        "test_accuracy": float(accuracy_score(y_test, test_hat)),
        "test_precision": float(precision_score(y_test, test_hat, zero_division=0)),
        "test_recall": float(recall_score(y_test, test_hat, zero_division=0)),
        "xgboost_available": bool(XGBOOST_AVAILABLE),
    }

    top=[]
    if model_name in ["LogisticRegression", "RandomForest", "XGBoost"]:
        feat_names = get_feature_names(pipe)
        fitted = pipe.named_steps["model"]
        if model_name == "LogisticRegression":
            coef = fitted.coef_.ravel()
            idx = np.argsort(np.abs(coef))[::-1][:10]
            for rank, j in enumerate(idx, start=1):
                top.append({
                    "analysis_set": analysis_set, "task": "classification", "model": model_name,
                    "importance_type": "abs_coef", "rank": rank,
                    "feature": str(feat_names[j]),
                    "importance": float(coef[j]), "importance_abs": float(abs(coef[j]))
                })
        else:
            if hasattr(fitted, "feature_importances_"):
                imp = fitted.feature_importances_
                idx = np.argsort(imp)[::-1][:10]
                for rank, j in enumerate(idx, start=1):
                    top.append({
                        "analysis_set": analysis_set, "task": "classification", "model": model_name,
                        "importance_type": "feature_importances_", "rank": rank,
                        "feature": str(feat_names[j]),
                        "importance": float(imp[j]), "importance_abs": float(imp[j])
                    })
            else:
                # fallback：无原生重要性时用 permutation importance
                pi = permutation_importance(pipe, X_train, y_train, scoring="roc_auc",
                                            n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1)
                imp = pi.importances_mean
                idx = np.argsort(imp)[::-1][:10]
                for rank, j in enumerate(idx, start=1):
                    top.append({
                        "analysis_set": analysis_set, "task": "classification", "model": model_name,
                        "importance_type": "permutation_importance", "rank": rank,
                        "feature": str(feat_names[j]),
                        "importance": float(imp[j]), "importance_abs": float(abs(imp[j]))
                    })

    return row, top

def eval_regression_one(df, folds, train_ids, test_ids, analysis_set, model_name, estimator, scale_numeric, model_backend):
    df_train = df[df[ID_COL].isin(train_ids)].copy()
    df_test  = df[df[ID_COL].isin(test_ids)].copy()
    df_train = df_train.merge(folds[[ID_COL, "fold_id"]], on=ID_COL, how="left")
    assert df_train["fold_id"].isna().sum() == 0

    feat_cols = feature_cols_for(df)
    X_train = df_train[feat_cols]
    y_train = df_train["target_cogflex_continuous"].astype(float).values
    X_test  = df_test[feat_cols]
    y_test  = df_test["target_cogflex_continuous"].astype(float).values

    pipe = Pipeline(steps=[
        ("preprocess", build_preprocessor(X_train, scale_numeric=scale_numeric)),
        ("model", estimator)
    ])

    cv_rmse=[]; cv_mae=[]; cv_r2=[]
    for fold in sorted(df_train["fold_id"].unique()):
        tr_mask = df_train["fold_id"] != fold
        va_mask = df_train["fold_id"] == fold
        X_tr, y_tr = X_train.loc[tr_mask], y_train[tr_mask]
        X_va, y_va = X_train.loc[va_mask], y_train[va_mask]

        m = clone(pipe)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(X_tr, y_tr)

        y_hat = m.predict(X_va)
        cv_rmse.append(mean_squared_error(y_va, y_hat, squared=False))
        cv_mae.append(mean_absolute_error(y_va, y_hat))
        cv_r2.append(r2_score(y_va, y_hat))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(X_train, y_train)

    test_hat = pipe.predict(X_test)

    row = {
        "analysis_set": analysis_set,
        "model": model_name,
        "model_backend": model_backend,
        "cv_rmse_mean": summarize(cv_rmse)[0],
        "cv_rmse_sd": summarize(cv_rmse)[1],
        "cv_mae_mean": summarize(cv_mae)[0],
        "cv_mae_sd": summarize(cv_mae)[1],
        "cv_r2_mean": summarize(cv_r2)[0],
        "cv_r2_sd": summarize(cv_r2)[1],
        "test_rmse": float(mean_squared_error(y_test, test_hat, squared=False)),
        "test_mae": float(mean_absolute_error(y_test, test_hat)),
        "test_r2": float(r2_score(y_test, test_hat)),
        "xgboost_available": bool(XGBOOST_AVAILABLE),
    }

    top=[]
    if model_name in ["ElasticNet", "RandomForestRegressor", "XGBoostRegressor"]:
        feat_names = get_feature_names(pipe)
        fitted = pipe.named_steps["model"]
        if model_name == "ElasticNet":
            coef = fitted.coef_.ravel()
            idx = np.argsort(np.abs(coef))[::-1][:10]
            for rank, j in enumerate(idx, start=1):
                top.append({
                    "analysis_set": analysis_set, "task": "regression", "model": model_name,
                    "importance_type": "abs_coef", "rank": rank,
                    "feature": str(feat_names[j]),
                    "importance": float(coef[j]), "importance_abs": float(abs(coef[j]))
                })
        else:
            if hasattr(fitted, "feature_importances_"):
                imp = fitted.feature_importances_
                idx = np.argsort(imp)[::-1][:10]
                for rank, j in enumerate(idx, start=1):
                    top.append({
                        "analysis_set": analysis_set, "task": "regression", "model": model_name,
                        "importance_type": "feature_importances_", "rank": rank,
                        "feature": str(feat_names[j]),
                        "importance": float(imp[j]), "importance_abs": float(imp[j])
                    })
            else:
                pi = permutation_importance(pipe, X_train, y_train, scoring="r2",
                                            n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1)
                imp = pi.importances_mean
                idx = np.argsort(imp)[::-1][:10]
                for rank, j in enumerate(idx, start=1):
                    top.append({
                        "analysis_set": analysis_set, "task": "regression", "model": model_name,
                        "importance_type": "permutation_importance", "rank": rank,
                        "feature": str(feat_names[j]),
                        "importance": float(imp[j]), "importance_abs": float(abs(imp[j]))
                    })

    return row, top

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", type=str, required=True,
                    help="包含 data/ 与 metadata/ 的根目录（解压后的文件夹）")
    ap.add_argument("--out_dir", type=str, default=".",
                    help="输出目录（默认当前目录）")
    args = ap.parse_args()

    base_dir = Path(args.base_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load
    df_full = pd.read_csv(base_dir / "data" / "ml_item_level_with_cogflex_targets.csv")
    df_noleak = pd.read_csv(base_dir / "data" / "ml_item_level_noleak_without_EF_items_with_cogflex_targets.csv")
    folds = pd.read_csv(base_dir / "data" / "cv_5fold_by_cogflex_binary.csv")
    # dict file is optional for modeling; load to ensure it exists
    _ = pd.read_csv(base_dir / "metadata" / "data_dictionary_for_delivery.csv")

    # Checks
    assert not df_full[ID_COL].duplicated().any()
    assert not df_noleak[ID_COL].duplicated().any()
    assert not folds[ID_COL].duplicated().any()
    assert set(df_full[ID_COL]) == set(df_noleak[ID_COL]) == set(folds[ID_COL]), "participant_id mismatch"
    for t in TARGET_COLS:
        assert t in df_full.columns and t in df_noleak.columns, f"missing target: {t}"
    assert sorted(folds["fold_id"].unique().tolist()) == [1,2,3,4,5]
    # noleak must not include EF_Q*
    assert not any(c.startswith("EF_Q") for c in df_noleak.columns), "noleak contains EF_Q* columns"

    # Train/Test split (once, then reused for both sets)
    train_ids, test_ids = train_test_split(
        df_full[ID_COL].values,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=df_full["target_cogflex_binary"].astype(int).values
    )

    cls_rows, reg_rows, top_rows = [], [], []

    for analysis_set, df in [("full", df_full), ("noleak", df_noleak)]:
        for name, est, scale, backend in classification_specs():
            row, top = eval_classification_one(df, folds, train_ids, test_ids, analysis_set, name, est, scale, backend)
            cls_rows.append(row); top_rows.extend(top)

        for name, est, scale, backend in regression_specs():
            row, top = eval_regression_one(df, folds, train_ids, test_ids, analysis_set, name, est, scale, backend)
            reg_rows.append(row); top_rows.extend(top)

    pd.DataFrame(cls_rows).to_csv(out_dir / "classification_results_cogflex_full_vs_noleak.csv",
                                  index=False, encoding="utf-8-sig")
    pd.DataFrame(reg_rows).to_csv(out_dir / "regression_results_cogflex_full_vs_noleak.csv",
                                  index=False, encoding="utf-8-sig")
    pd.DataFrame(top_rows).to_csv(out_dir / "top_features_cogflex_full_vs_noleak.csv",
                                  index=False, encoding="utf-8-sig")

    print("Done. XGBoost available:", XGBOOST_AVAILABLE)
    print("Saved to:", str(out_dir))

if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
