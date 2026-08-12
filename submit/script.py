import os
import sys
import joblib
import pandas as pd
import numpy as np

# 피처 엔지니어링 모듈 임포트
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feature_engineering import build_engineered_features, ENGINEERED_CAT_COLS

ID_COL = "row_id"
TARGET_COL = "control_success"

# CatBoost 학습 시 사용한 범주형 변수 목록
CAT_COLS = [
    "top_bottom", 
    "game_type", 
    "base_state", 
    "pitcher_id", 
    "batter_id", 
    "pitcher_hand", 
    "batter_hand", 
    "pitcher_team_id", 
    "batter_team_id"
]

def load_test(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    if ID_COL not in df.columns:
        raise ValueError(f"test 데이터에 {ID_COL} 컬럼이 없음")
    return df

def load_sample_submission(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    return df

def build_features(df):
    X = df.drop(columns=[ID_COL]).copy()
    # 범주형 컬럼 문자열 변환
    for col in CAT_COLS:
        if col in X.columns:
            X[col] = X[col].fillna("missing").astype(str)
    
    # 피처 엔지니어링 적용
    X = build_engineered_features(X)
    
    # 새로 추가된 범주형 피처 처리
    for col in ENGINEERED_CAT_COLS:
        if col in X.columns:
            X[col] = X[col].fillna("missing").astype(str)
    
    return X

def main():
    TEST_DIR = "./data" if os.path.exists("./data") else "../data"
    
    # 모델 경로 탐색 (루트 실행 vs submit 폴더 내 실행 대응)
    for model_dir_candidate in ["./submit/model", "./model", "../model"]:
        if os.path.exists(model_dir_candidate):
            MODEL_DIR = model_dir_candidate
            break
    else:
        MODEL_DIR = "./model"

    OUT_DIR = "./output"
    
    TEST_PATH = os.path.join(TEST_DIR, "test.csv")
    SAMPLE_SUB_PATH = os.path.join(TEST_DIR, "sample_submission.csv")
    OUT_PATH = os.path.join(OUT_DIR, "submission.csv")

    # 앙상블 모델 경로 (우선) 또는 CatBoost 단독 모델
    ENSEMBLE_PATH = os.path.join(MODEL_DIR, "ensemble_model.pkl")
    CATBOOST_PATH = os.path.join(MODEL_DIR, "catboost_model.pkl")

    # 테스트 데이터 로드
    test = load_test(TEST_PATH)
    sub = load_sample_submission(SAMPLE_SUB_PATH)

    # 전처리
    X = build_features(test)

    if os.path.exists(ENSEMBLE_PATH):
        # ── 앙상블 모델 추론 ──
        print("앙상블 모델 로드 중...")
        ensemble = joblib.load(ENSEMBLE_PATH)

        cb_model = ensemble["catboost_model"]
        lgb_model = ensemble["lightgbm_model"]
        xgb_model = ensemble["xgboost_model"]
        weights = ensemble["weights"]
        label_encoders = ensemble["label_encoders"]
        cat_features = ensemble["cat_features"]

        # CatBoost 예측 (문자열 범주형 그대로)
        cb_pred = cb_model.predict_proba(X)[:, 1]

        # LightGBM/XGBoost용 label encoding
        X_encoded = X.copy()
        for col in cat_features:
            if col in label_encoders:
                le = label_encoders[col]
                # 학습 시 없던 카테고리는 -1로 처리
                vals = X_encoded[col].astype(str)
                known = set(le.classes_)
                X_encoded[col] = vals.map(
                    lambda v: le.transform([v])[0] if v in known else -1
                )

        lgb_pred = lgb_model.predict_proba(X_encoded)[:, 1]
        xgb_pred = xgb_model.predict_proba(X_encoded)[:, 1]

        # 가중 앙상블
        preds = weights[0] * cb_pred + weights[1] * lgb_pred + weights[2] * xgb_pred
        print(f"앙상블 가중치: CatBoost={weights[0]:.4f}, LightGBM={weights[1]:.4f}, XGBoost={weights[2]:.4f}")

    elif os.path.exists(CATBOOST_PATH):
        # ── CatBoost 단독 추론 (fallback) ──
        print("CatBoost 모델 로드 중...")
        model = joblib.load(CATBOOST_PATH)
        preds = model.predict_proba(X)[:, 1] if len(X) else []

    else:
        raise FileNotFoundError("모델 파일을 찾을 수 없습니다.")

    # 제출 파일 생성
    sub[TARGET_COL] = preds
    os.makedirs(OUT_DIR, exist_ok=True)
    sub.to_csv(OUT_PATH, index=False, encoding="utf-8")
    print(f"추론 및 저장 완료: {OUT_PATH} (샘플 수: {len(sub)})")

if __name__ == "__main__":
    main()
