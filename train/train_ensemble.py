"""
앙상블 학습 스크립트
CatBoost + LightGBM + XGBoost 3개 모델을 학습하고,
검증 세트에서 최적 가중치를 찾아 앙상블 예측을 수행합니다.
"""
import os
import sys
import time
import joblib
import yaml
import pandas as pd
import numpy as np
from scipy.optimize import minimize
from tqdm import tqdm

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

# 피처 엔지니어링 모듈 임포트
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feature_engineering import build_engineered_features, ENGINEERED_CAT_COLS


def load_config(config_path="config.yaml"):
    if not os.path.exists(config_path):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(script_dir, "config.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def brier_score(y_true, y_pred):
    return ((y_pred - y_true) ** 2).mean()


def calc_score(y_true, y_pred):
    brier = brier_score(y_true, y_pred)
    r = y_true.mean()
    baseline = r * (1 - r)
    return max(0, 100000 * (1 - brier / baseline))


def find_optimal_weights(preds_list, y_true):
    """검증 세트에서 Brier Score를 최소화하는 최적 가중치를 찾습니다."""
    def objective(weights):
        # softmax 정규화로 가중치 합이 1이 되도록
        w = np.exp(weights) / np.exp(weights).sum()
        blended = sum(w_i * p for w_i, p in zip(w, preds_list))
        return brier_score(y_true, blended)

    n_models = len(preds_list)
    # 초기값: 균등 가중치
    x0 = np.zeros(n_models)
    result = minimize(objective, x0, method="Nelder-Mead",
                      options={"maxiter": 10000, "xatol": 1e-8})
    
    optimal_w = np.exp(result.x) / np.exp(result.x).sum()
    return optimal_w


def main():
    cfg = load_config()

    DATA_DIR = cfg["paths"]["data_dir"]
    MODEL_DIR = cfg["paths"]["model_dir"]

    ID = cfg["columns"]["id"]
    TARGET = cfg["columns"]["target"]
    CAT_COLS = cfg["columns"]["categorical_cols"]

    os.makedirs(MODEL_DIR, exist_ok=True)

    # ── 데이터 로드 ──
    print("=" * 60)
    print("  앙상블 학습 시작 (CatBoost + LightGBM + XGBoost)")
    print("=" * 60)

    print("\n데이터 로드 중...")
    test_cols = pd.read_csv(os.path.join(DATA_DIR, "test.csv"), encoding="utf-8-sig", nrows=0).columns
    FEATURES = [c for c in test_cols if c != ID]

    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), encoding="utf-8-sig", usecols=FEATURES + [TARGET])

    # 범주형 전처리
    print("범주형 변수 전처리 중...")
    for col in tqdm(CAT_COLS, desc="Categorical Preprocessing"):
        if col in FEATURES:
            train[col] = train[col].fillna("missing").astype(str)

    # 피처 엔지니어링
    print("피처 엔지니어링 적용 중...")
    train = build_engineered_features(train)

    new_features = [c for c in train.columns if c not in FEATURES and c != TARGET]
    FEATURES = FEATURES + new_features

    for col in ENGINEERED_CAT_COLS:
        if col in FEATURES:
            train[col] = train[col].fillna("missing").astype(str)

    cat_features = [c for c in CAT_COLS + ENGINEERED_CAT_COLS if c in FEATURES]

    print(f"전체 피처 수: {len(FEATURES)} | 범주형: {len(cat_features)}개")

    # ── 검증 분할 ──
    is_val = train["season"] == 2024
    X_train, y_train = train.loc[~is_val, FEATURES].copy(), train.loc[~is_val, TARGET].copy()
    X_val, y_val = train.loc[is_val, FEATURES].copy(), train.loc[is_val, TARGET].copy()

    print(f"[분할] Train: {len(X_train):,}행 | Val: {len(X_val):,}행\n")

    # LightGBM/XGBoost용: 범주형을 label encoding
    from sklearn.preprocessing import LabelEncoder
    label_encoders = {}
    X_train_lgb = X_train.copy()
    X_val_lgb = X_val.copy()
    train_lgb = train.copy()

    for col in cat_features:
        le = LabelEncoder()
        # train 전체에서 fit
        all_vals = pd.concat([train[col]], ignore_index=True).astype(str)
        le.fit(all_vals)
        label_encoders[col] = le
        X_train_lgb[col] = le.transform(X_train_lgb[col].astype(str))
        X_val_lgb[col] = le.transform(X_val_lgb[col].astype(str))
        train_lgb[col] = le.transform(train_lgb[col].astype(str))

    cat_indices = [FEATURES.index(c) for c in cat_features]

    val_preds = {}

    # ════════════════════════════════════════
    # 1. CatBoost
    # ════════════════════════════════════════
    print("━" * 50)
    print("  [1/3] CatBoost 학습")
    print("━" * 50)

    cb_model = CatBoostClassifier(
        iterations=5000,
        learning_rate=0.02,
        depth=7,
        l2_leaf_reg=5,
        random_strength=1.0,
        bagging_temperature=0.8,
        border_count=254,
        eval_metric="Logloss",
        random_seed=42,
        task_type="GPU",
        verbose=100,
    )
    start_t = time.time()
    cb_model.fit(
        X_train, y_train,
        cat_features=cat_features,
        eval_set=(X_val, y_val),
        early_stopping_rounds=150,
        use_best_model=True,
    )
    cb_time = time.time() - start_t
    val_preds["catboost"] = cb_model.predict_proba(X_val)[:, 1]
    cb_score = calc_score(y_val.values, val_preds["catboost"])
    print(f"  CatBoost Score: {cb_score:.2f} (소요: {cb_time:.1f}초, best_iter: {cb_model.get_best_iteration()})\n")

    # ════════════════════════════════════════
    # 2. LightGBM
    # ════════════════════════════════════════
    print("━" * 50)
    print("  [2/3] LightGBM 학습")
    print("━" * 50)

    lgb_model = LGBMClassifier(
        n_estimators=5000,
        learning_rate=0.02,
        max_depth=7,
        num_leaves=63,
        reg_alpha=0.1,
        reg_lambda=5.0,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=50,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    start_t = time.time()
    lgb_model.fit(
        X_train_lgb, y_train,
        eval_set=[(X_val_lgb, y_val)],
        callbacks=[
            __import__("lightgbm").early_stopping(150, verbose=True),
            __import__("lightgbm").log_evaluation(100),
        ],
    )
    lgb_time = time.time() - start_t
    val_preds["lightgbm"] = lgb_model.predict_proba(X_val_lgb)[:, 1]
    lgb_score = calc_score(y_val.values, val_preds["lightgbm"])
    print(f"  LightGBM Score: {lgb_score:.2f} (소요: {lgb_time:.1f}초, best_iter: {lgb_model.best_iteration_})\n")

    # ════════════════════════════════════════
    # 3. XGBoost
    # ════════════════════════════════════════
    print("━" * 50)
    print("  [3/3] XGBoost 학습")
    print("━" * 50)

    xgb_model = XGBClassifier(
        n_estimators=5000,
        learning_rate=0.02,
        max_depth=7,
        reg_alpha=0.1,
        reg_lambda=5.0,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=50,
        tree_method="hist",
        device="cuda",
        eval_metric="logloss",
        random_state=42,
        verbosity=0,
        enable_categorical=True,
    )
    start_t = time.time()
    from xgboost import callback as xgb_cb
    xgb_model.set_params(callbacks=[xgb_cb.EarlyStopping(rounds=150, save_best=True)])
    xgb_model.fit(
        X_train_lgb, y_train,
        eval_set=[(X_val_lgb, y_val)],
        verbose=100,
    )
    xgb_time = time.time() - start_t
    val_preds["xgboost"] = xgb_model.predict_proba(X_val_lgb)[:, 1]
    xgb_score = calc_score(y_val.values, val_preds["xgboost"])
    xgb_best_iter = getattr(xgb_model, 'best_iteration', xgb_model.n_estimators)
    print(f"  XGBoost Score: {xgb_score:.2f} (소요: {xgb_time:.1f}초, best_iter: {xgb_best_iter})\n")

    # ════════════════════════════════════════
    # 4. 앙상블 최적 가중치 탐색
    # ════════════════════════════════════════
    print("━" * 50)
    print("  앙상블 최적 가중치 탐색")
    print("━" * 50)

    preds_list = [val_preds["catboost"], val_preds["lightgbm"], val_preds["xgboost"]]
    model_names = ["CatBoost", "LightGBM", "XGBoost"]

    # 균등 가중치 앙상블
    equal_blend = sum(p / 3 for p in preds_list)
    equal_score = calc_score(y_val.values, equal_blend)
    print(f"\n  균등 가중치 (1/3, 1/3, 1/3) Score: {equal_score:.2f}")

    # 최적 가중치 탐색
    optimal_weights = find_optimal_weights(preds_list, y_val.values)
    optimal_blend = sum(w * p for w, p in zip(optimal_weights, preds_list))
    optimal_score = calc_score(y_val.values, optimal_blend)

    print(f"  최적 가중치 Score: {optimal_score:.2f}")
    for name, w in zip(model_names, optimal_weights):
        print(f"    {name:12s}: {w:.4f}")

    # ════════════════════════════════════════
    # 5. 최종 결과 요약
    # ════════════════════════════════════════
    print("\n" + "=" * 60)
    print("  최종 결과 요약")
    print("=" * 60)
    print(f"  CatBoost 단독    : {cb_score:.2f}")
    print(f"  LightGBM 단독    : {lgb_score:.2f}")
    print(f"  XGBoost 단독     : {xgb_score:.2f}")
    print(f"  균등 앙상블       : {equal_score:.2f}")
    print(f"  ★ 최적 앙상블    : {optimal_score:.2f}")
    print("=" * 60)

    # ════════════════════════════════════════
    # 6. 전체 데이터 재학습 및 저장
    # ════════════════════════════════════════
    print("\n--- 전체 데이터 재학습 시작 ---")

    # CatBoost 재학습
    print("[CatBoost] 전체 재학습...")
    cb_best_iter = cb_model.get_best_iteration() or 300
    cb_full = CatBoostClassifier(
        iterations=cb_best_iter, learning_rate=0.02, depth=7,
        l2_leaf_reg=5, random_strength=1.0, bagging_temperature=0.8,
        border_count=254, random_seed=42, task_type="GPU", verbose=100,
    )
    cb_full.fit(train[FEATURES], train[TARGET], cat_features=cat_features)

    # LightGBM 재학습
    print("[LightGBM] 전체 재학습...")
    lgb_full = LGBMClassifier(
        n_estimators=lgb_model.best_iteration_, learning_rate=0.02,
        max_depth=7, num_leaves=63, reg_alpha=0.1, reg_lambda=5.0,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
        random_state=42, n_jobs=-1, verbose=-1,
    )
    lgb_full.fit(train_lgb[FEATURES], train[TARGET])

    # XGBoost 재학습
    print("[XGBoost] 전체 재학습...")
    xgb_full = XGBClassifier(
        n_estimators=xgb_best_iter, learning_rate=0.02,
        max_depth=7, reg_alpha=0.1, reg_lambda=5.0,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=50,
        tree_method="hist", device="cuda", random_state=42,
        verbosity=0, enable_categorical=True,
    )
    xgb_full.fit(train_lgb[FEATURES], train[TARGET])

    # 모델 및 메타데이터 저장
    ensemble_data = {
        "catboost_model": cb_full,
        "lightgbm_model": lgb_full,
        "xgboost_model": xgb_full,
        "weights": optimal_weights.tolist(),
        "label_encoders": label_encoders,
        "cat_features": cat_features,
        "features": FEATURES,
    }

    save_path = os.path.join(MODEL_DIR, "ensemble_model.pkl")
    joblib.dump(ensemble_data, save_path, compress=3)
    print(f"\n앙상블 모델 저장 완료: {save_path}")

    submit_save_path = "./submit/model/ensemble_model.pkl"
    if save_path != submit_save_path:
        joblib.dump(ensemble_data, submit_save_path, compress=3)
        print(f"제출용 앙상블 모델 저장 완료: {submit_save_path}")

    # CatBoost 단독 모델도 저장 (백업)
    cb_save_path = os.path.join(MODEL_DIR, "catboost_model.pkl")
    joblib.dump(cb_full, cb_save_path, compress=3)
    print(f"CatBoost 단독 모델 저장 완료: {cb_save_path}")


if __name__ == "__main__":
    main()
