"""Production feature engineering module (Feature Set F) — strictly leakage-free.

Excludes Risk_Indication_Index and Risk_Level from model input matrices.
Shared by single-student inference, batch CSV inference, and XAI explanations.
"""

from typing import List

import numpy as np
import pandas as pd

from data.student_data_generator import (
    POST_HOC_FEATURES,
    WEEKLY_HOURS_COLS,
    WEEKLY_LOGINS_COLS,
)

CAT_COLS: List[str] = ["Gender", "Parental_Education", "Socioeconomic_Status"]


def build_feature_set_f(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build domain-grounded temporal, rolling-window, momentum, volatility,
    and nonlinear interaction features strictly from raw observable columns.

    Guaranteed to exclude `Risk_Indication_Index` and `Risk_Level`.
    Works identically for single-row DataFrames and large batch DataFrames.
    """
    work = df.copy()
    drop_cols = [c for c in ["Risk_Level", *POST_HOC_FEATURES] if c in work.columns]
    X = work.drop(columns=drop_cols)

    # Raw 12-week matrices
    w_h = X[WEEKLY_HOURS_COLS].to_numpy(dtype=np.float64)
    w_l = X[WEEKLY_LOGINS_COLS].to_numpy(dtype=np.float64)

    # Rolling 4-week windows (early W1-4, mid W5-8, late W9-12)
    h_early = w_h[:, :4].mean(axis=1)
    h_mid = w_h[:, 4:8].mean(axis=1)
    h_late = w_h[:, 8:].mean(axis=1)
    l_early = w_l[:, :4].mean(axis=1)
    l_mid = w_l[:, 4:8].mean(axis=1)
    l_late = w_l[:, 8:].mean(axis=1)

    X["H_Early_4W"] = h_early
    X["H_Mid_4W"] = h_mid
    X["H_Late_4W"] = h_late
    X["L_Early_4W"] = l_early
    X["L_Mid_4W"] = l_mid
    X["L_Late_4W"] = l_late

    # Normalized momentum & window shifts
    X["H_Momentum_Norm"] = (h_late - h_early) / (h_early + h_late + 2.0)
    X["L_Momentum_Norm"] = (l_late - l_early) / (l_early + l_late + 1.5)
    X["H_Late_Minus_Mid"] = h_late - h_mid
    X["L_Late_Minus_Mid"] = l_late - l_mid
    X["H_Ratio_Late_Early"] = (h_late + 0.5) / (h_early + 0.5)
    X["L_Ratio_Late_Early"] = (l_late + 0.5) / (l_early + 0.5)

    # Week-over-week slopes & volatility
    t = np.arange(12, dtype=np.float64)
    tc = t - t.mean()
    denom = float(tc @ tc)
    X["H_Linear_Slope"] = (w_h @ tc) / denom
    X["L_Linear_Slope"] = (w_l @ tc) / denom
    X["H_Std_12W"] = w_h.std(axis=1)
    X["L_Std_12W"] = w_l.std(axis=1)
    X["H_CV_12W"] = w_h.std(axis=1) / (w_h.mean(axis=1) + 1.0)
    X["L_CV_12W"] = w_l.std(axis=1) / (w_l.mean(axis=1) + 1.0)
    X["H_WoW_Diff_Mean"] = np.diff(w_h, axis=1).mean(axis=1)
    X["H_WoW_Diff_Std"] = np.diff(w_h, axis=1).std(axis=1)
    X["L_WoW_Diff_Mean"] = np.diff(w_l, axis=1).mean(axis=1)
    X["H_Min_12W"] = w_h.min(axis=1)
    X["H_Max_12W"] = w_h.max(axis=1)
    X["H_Range_12W"] = w_h.max(axis=1) - w_h.min(axis=1)

    # Nonlinear transforms & academic/behavioral interactions
    att = X["Attendance_Rate"].to_numpy(dtype=np.float64)
    mid = X["Past_Midterm_Score"].to_numpy(dtype=np.float64)
    quiz = X["Quiz_Average"].to_numpy(dtype=np.float64)
    hours = X["Study_Hours_Per_Week"].to_numpy(dtype=np.float64)
    logins = X["LMS_Logins"].to_numpy(dtype=np.float64)
    forum = X["Forum_Posts"].to_numpy(dtype=np.float64)
    delay = X["Assignment_Submission_Delay"].to_numpy(dtype=np.float64)

    X["Log_Study_Hours"] = np.log1p(np.maximum(0.0, hours))
    X["Log_LMS_Logins"] = np.log1p(np.maximum(0.0, logins) / 10.0)
    X["Log_Forum_Posts"] = np.log1p(np.maximum(0.0, forum))
    X["Attendance_Pow"] = (att / 100.0) ** 1.35
    X["Att_x_Quiz"] = (att / 100.0) * (quiz / 100.0)
    X["Att_x_Midterm"] = (att / 100.0) * (mid / 100.0)
    X["Quiz_Minus_Midterm"] = quiz - mid
    X["Academic_Mean"] = 0.5 * (quiz + mid)
    X["Delay_Pos"] = np.maximum(0.0, delay)
    X["Delay_Pos_Sq"] = np.maximum(0.0, delay) ** 2
    X["Delay_Neg"] = np.minimum(0.0, delay)
    X["Hours_x_Consistency"] = hours * X["Consistency_Index"].to_numpy(dtype=np.float64)
    X["LMS_Mean_12W"] = w_l.mean(axis=1)

    return X
