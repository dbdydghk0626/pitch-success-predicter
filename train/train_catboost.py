import os
import time
import joblib
import yaml
import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
from tqdm import tqdm

# 피처 엔지니어링 모듈 임포트
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feature_engineering import build_engineered_features, ENGINEERED_CAT_COLS

def load_config(config_path="config.yaml"):
    # 스크립트 실행 위치 고려한 상대 경로 처리
    if not os.path.exists(config_path):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(script_dir, "config.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def main():
    # 1. YAML 설정 파일 로드
    cfg = load_config()

    DATA_DIR = cfg["paths"]["data_dir"]
    MODEL_DIR = cfg["paths"]["model_dir"]
    MODEL_FILENAME = cfg["paths"]["model_filename"]

    ID = cfg["columns"]["id"]
    TARGET = cfg["columns"]["target"]
    CAT_COLS = cfg["columns"]["categorical_cols"]

    PARAMS = cfg["model_params"]

    os.makedirs(MODEL_DIR, exist_ok=True)

    # 2. 데이터 불러오기
    print("데이터 로드 중...")
    test_cols = pd.read_csv(os.path.join(DATA_DIR, "test.csv"), encoding="utf-8-sig", nrows=0).columns
    FEATURES = [c for c in test_cols if c != ID]

    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), encoding="utf-8-sig", usecols=FEATURES + [TARGET])

    # 범주형 변수의 결측치 처리 및 문자열 타입 변환 (tqdm 프로그레스 바 적용)
    print("범주형 변수 전처리 중...")
    for col in tqdm(CAT_COLS, desc="Categorical Preprocessing"):
        if col in FEATURES:
            train[col] = train[col].fillna("missing").astype(str)

    # ── 피처 엔지니어링 적용 ──
    print("피처 엔지니어링 적용 중...")
    train = build_engineered_features(train)

    # 새로 추가된 피처들을 FEATURES 리스트에 추가
    new_features = [c for c in train.columns if c not in FEATURES and c != TARGET]
    FEATURES = FEATURES + new_features

    # 새로 추가된 범주형 피처 처리
    for col in ENGINEERED_CAT_COLS:
        if col in FEATURES:
            train[col] = train[col].fillna("missing").astype(str)

    cat_features = [c for c in CAT_COLS + ENGINEERED_CAT_COLS if c in FEATURES]

    print(f"train 데이터 크기: {train.shape} | 사용 피처 수: {len(FEATURES)}")
    print(f"범주형 피처 ({len(cat_features)}개): {cat_features}")
    print(f"추가된 파생 피처 ({len(new_features)}개): {new_features}")
    print(f"시즌 범위: {train['season'].min()} ~ {train['season'].max()}")
    print(f"전체 평균 제구 성공률 (r): {train[TARGET].mean():.4f}")

    # 3. 검증 데이터 분리 (2024 시즌 검증용)
    is_val = train["season"] == 2024
    X_train, y_train = train.loc[~is_val, FEATURES], train.loc[~is_val, TARGET]
    X_val, y_val = train.loc[is_val, FEATURES], train.loc[is_val, TARGET]
    
    print(f"\n[Validation 분할] Train: {len(X_train):,}행 | Val (2024 시즌): {len(X_val):,}행")

    # 4. CatBoost 모델 정의 및 학습 (검증)
    model_params = {
        "iterations": PARAMS["iterations"],
        "learning_rate": PARAMS["learning_rate"],
        "depth": PARAMS["depth"],
        "eval_metric": PARAMS["eval_metric"],
        "random_seed": PARAMS["random_seed"],
        "task_type": PARAMS["task_type"],
        "verbose": PARAMS["verbose"],
    }
    # 선택적 파라미터 추가
    for opt_key in ["l2_leaf_reg", "random_strength", "bagging_temperature", "border_count"]:
        if opt_key in PARAMS:
            model_params[opt_key] = PARAMS[opt_key]

    model = CatBoostClassifier(**model_params)

    print("\n--- 검증 모델 학습 시작 (2019~2023 학습 / 2024 검증) ---")
    start_t = time.time()
    model.fit(
        X_train, y_train,
        cat_features=cat_features,
        eval_set=(X_val, y_val),
        early_stopping_rounds=PARAMS.get("early_stopping_rounds", 50),
        use_best_model=True
    )
    print(f"검증 학습 완료 (소요시간: {time.time() - start_t:.1f}초)")

    # 5. 검증 점수 계산 (Brier Skill Score)
    val_pred = model.predict_proba(X_val)[:, 1]
    r = y_val.mean()
    brier = ((val_pred - y_val) ** 2).mean()
    baseline_brier = r * (1 - r)
    score = max(0, 100000 * (1 - brier / baseline_brier))

    print("\n==========================================")
    print(f"Validation Brier Score: {brier:.6f}")
    print(f"Baseline Brier Score  : {baseline_brier:.6f}")
    print(f"★ Validation Score   : {score:.2f}")
    print("==========================================")

    # Feature Importance Top 20 출력
    feat_imp = model.get_feature_importance()
    feat_names = model.feature_names_
    imp_df = pd.DataFrame({"feature": feat_names, "importance": feat_imp})
    imp_df = imp_df.sort_values("importance", ascending=False).head(20)
    print("\n[Feature Importance Top 20]")
    for _, row in imp_df.iterrows():
        print(f"  {row['feature']:45s} {row['importance']:.2f}")

    # 6. 전체 데이터로 재학습 및 저장
    print("\n--- 전체 데이터 재학습 시작 (2019~2024 전체) ---")
    best_iteration = model.get_best_iteration() or PARAMS["iterations"]
    
    full_model_params = model_params.copy()
    full_model_params["iterations"] = best_iteration
    full_model = CatBoostClassifier(**full_model_params)
    
    start_t = time.time()
    full_model.fit(
        train[FEATURES], train[TARGET],
        cat_features=cat_features
    )
    print(f"전체 재학습 완료 (소요시간: {time.time() - start_t:.1f}초)")

    save_path = os.path.join(MODEL_DIR, MODEL_FILENAME)
    joblib.dump(full_model, save_path, compress=3)
    print(f"\n최종 모델 저장 완료: {save_path}")

if __name__ == "__main__":
    main()


