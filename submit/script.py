import os
import joblib
import pandas as pd
import numpy as np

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
    return X

def main():
    TEST_DIR = "./data"
    MODEL_DIR = "./model"
    OUT_DIR = "./output"
    
    TEST_PATH = os.path.join(TEST_DIR, "test.csv")
    SAMPLE_SUB_PATH = os.path.join(TEST_DIR, "sample_submission.csv")
    MODEL_PATH = os.path.join(MODEL_DIR, "catboost_model.pkl")
    OUT_PATH = os.path.join(OUT_DIR, "submission.csv")

    # 1. 모델 로드
    print("CatBoost 모델 로드 중...")
    model = joblib.load(MODEL_PATH)

    # 2. 테스트 데이터 로드
    test = load_test(TEST_PATH)
    sub = load_sample_submission(SAMPLE_SUB_PATH)

    # 3. 전처리
    X = build_features(test)

    # 4. 추론 (제구 성공 확률)
    preds = model.predict_proba(X)[:, 1] if len(X) else []

    # 5. 제출 파일 생성
    sub[TARGET_COL] = preds
    os.makedirs(OUT_DIR, exist_ok=True)
    sub.to_csv(OUT_PATH, index=False, encoding="utf-8")
    print(f"추론 및 저장 완료: {OUT_PATH} (샘플 수: {len(sub)})")

if __name__ == "__main__":
    main()

