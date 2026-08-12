"""
공통 피처 엔지니어링 모듈
train/train_catboost.py 와 submit/script.py 에서 동일하게 사용
"""
import numpy as np
import pandas as pd


def build_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """원본 DataFrame에 파생 피처를 추가하여 반환합니다.
    
    주의: 이 함수는 test 데이터 단독으로도 동작해야 하므로,
    train 전체 통계에 의존하는 연산(target encoding 등)은 포함하지 않습니다.
    """
    df = df.copy()

    # ── 1. 볼카운트 조합 (상황별 제구 패턴 반영) ──
    df["count_state"] = df["balls_before"].astype(str) + "-" + df["strikes_before"].astype(str)

    # 볼카운트 수치 파생
    df["total_count"] = df["balls_before"] + df["strikes_before"]
    df["count_ratio"] = df["balls_before"] / (df["total_count"] + 1)  # +1로 0 방지

    # 투수 유리/불리 카운트
    df["pitcher_ahead"] = (df["strikes_before"] > df["balls_before"]).astype(int)
    df["full_count"] = ((df["balls_before"] == 3) & (df["strikes_before"] == 2)).astype(int)

    # ── 2. 투수-타자 좌우 매치업 ──
    df["hand_matchup"] = df["pitcher_hand"].astype(str) + "_" + df["batter_hand"].astype(str)

    # ── 3. 이닝 × 아웃카운트 (등판 피로도 proxy) ──
    df["inning_outs"] = df["inning"] * 3 + df["outs_before"]

    # ── 4. 투수 컨디션/트렌드 피처 ──
    # 최근 폼 vs 시즌 전체 폼 차이 (양수 = 최근에 더 좋음)
    if "asof_pitcher_prev3_game_success_rate" in df.columns and "asof_pitcher_success_rate" in df.columns:
        df["pitcher_recent_trend"] = (
            df["asof_pitcher_prev3_game_success_rate"] - df["asof_pitcher_success_rate"]
        )
    
    # 최근 1경기 vs 5경기 변동성 (안정적 vs 들쭉날쭉)
    if "asof_pitcher_prev1_game_success_rate" in df.columns and "asof_pitcher_prev5_game_success_rate" in df.columns:
        df["pitcher_consistency"] = (
            df["asof_pitcher_prev1_game_success_rate"] - df["asof_pitcher_prev5_game_success_rate"]
        ).abs()

    # 최근 미들존 트렌드 (양수 = 최근에 위험 코스 증가 → 제구 나빠지는 중)
    if "asof_pitcher_prev3_game_middle_rate" in df.columns and "asof_pitcher_middle_rate" in df.columns:
        df["pitcher_middle_trend"] = (
            df["asof_pitcher_prev3_game_middle_rate"] - df["asof_pitcher_middle_rate"]
        )

    # 투수 볼-스트라이크 비율 (제구 안정성 지표)
    if "asof_pitcher_ball_rate" in df.columns and "asof_pitcher_strike_rate" in df.columns:
        df["pitcher_ball_strike_ratio"] = (
            df["asof_pitcher_ball_rate"] / (df["asof_pitcher_strike_rate"] + 1e-6)
        )

    # ── 5. 상황 압박도 피처 ──
    # 득점권 주자 유무 (2루 or 3루)
    df["scoring_position"] = ((df["runner_on_2b"] == 1) | (df["runner_on_3b"] == 1)).astype(int)

    # 점수차 절대값 (접전 여부)
    df["abs_score_diff"] = df["score_diff_pitcher_team"].abs()

    # 이닝 후반부 (7회 이후)
    df["late_inning"] = (df["inning"] >= 7).astype(int)

    # 압박도 × 득점권 조합
    if "li" in df.columns:
        df["pressure_scoring"] = df["li"] * df["scoring_position"]

    # ── 6. 투수 경험/표본 크기 피처 ──
    if "asof_pitcher_n" in df.columns:
        # 로그 변환 투구 수 (대형 스케일 차이 완화)
        df["log_pitcher_n"] = np.log1p(df["asof_pitcher_n"])

    if "asof_batter_n" in df.columns:
        df["log_batter_n"] = np.log1p(df["asof_batter_n"])

    # ── 7. 구종 다양성 지표 ──
    if all(c in df.columns for c in ["asof_pitcher_fastball_rate", "asof_pitcher_breaking_rate", "asof_pitcher_offspeed_rate"]):
        # 엔트로피 기반 구종 다양성 (높을수록 다양한 구종 사용)
        rates = df[["asof_pitcher_fastball_rate", "asof_pitcher_breaking_rate", "asof_pitcher_offspeed_rate"]].clip(1e-6, 1.0)
        df["pitch_mix_entropy"] = -(rates * np.log(rates)).sum(axis=1)

    return df


# 새로 추가되는 범주형 피처 목록
ENGINEERED_CAT_COLS = ["count_state", "hand_matchup"]
