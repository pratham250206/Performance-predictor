"""
Realistic, reproducible synthetic student cohort generator (OULAD-inspired).

Phase 2 upgrades:
- Uses isolated numpy.random.default_rng(seed) (never mutates global random state).
- Generates 8 distinct behavioral student archetypes with meaningful temporal dynamics.
- Avoids deterministic linear mappings and removes socioeconomic bias as a strong driver.
- Computes all 4 retained engineered features (LMS_Efficiency_Score, Consistency_Index,
  LMS_Engagement_Rate, Risk_Indication_Index) while avoiding using engineered features
  as target inputs.
- Preserves the full public interface of StudentDataGenerator.
"""

import json
import os
from typing import Dict, Tuple

import numpy as np
import pandas as pd

ARCHETYPE_NAMES = [
    "Consistent",
    "Declining Engagement",
    "Improving Over Time",
    "Irregular Study Pattern",
    "High Attendance Weak Scores",
    "Low Attendance Improving",
    "High LMS Poor Scores",
    "Inconsistent Submissions",
]

ARCHETYPE_PROBS = np.array([0.24, 0.14, 0.14, 0.12, 0.09, 0.08, 0.09, 0.10])

# Engineered feature excluded from model training by default to avoid target circularity
POST_HOC_FEATURES = ["Risk_Indication_Index"]

WEEKLY_HOURS_COLS = [f"W{i}_Study_Hours" for i in range(1, 13)]
WEEKLY_LOGINS_COLS = [f"W{i}_LMS_Logins" for i in range(1, 13)]


class StudentDataGenerator:
    """
    Generates realistic, research-aligned synthetic student datasets mimicking
    educational environments like the Open University Learning Analytics Dataset (OULAD).
    Includes intelligent feature engineering and simulated 12-week temporal sequence logs.
    """

    def __init__(self, seed: int = 42):
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

    def _reset_rng(self) -> np.random.Generator:
        return np.random.default_rng(self.seed)

    def generate_raw_data(self, num_students: int = 50000, include_archetype: bool = False) -> pd.DataFrame:
        """
        Generate raw demographic, academic, LMS, and 12-week temporal student records.
        By default returns the exact column schema expected by existing pipelines.
        """
        rng = self._reset_rng()

        # 1. Demographic features (kept neutral relative to academic ability)
        genders = rng.choice(["Male", "Female"], size=num_students, p=[0.49, 0.51])
        parent_edu = rng.choice(
            ["High School", "Associate Degree", "Bachelor Degree", "Master Degree", "PhD"],
            size=num_students,
            p=[0.32, 0.23, 0.26, 0.14, 0.05],
        )
        socioeconomic = rng.choice(["Low", "Medium", "High"], size=num_students, p=[0.32, 0.46, 0.22])
        age = rng.integers(18, 46, size=num_students)

        # 2. Sample 8 behavioral archetypes (vectorized for fast 50k generation)
        archetype_idx = rng.choice(len(ARCHETYPE_NAMES), size=num_students, p=ARCHETYPE_PROBS)

        # Base latent readiness (not directly exposed as a feature; drives noisy correlations)
        latent_ability = rng.normal(loc=0.0, scale=1.0, size=num_students)

        # Initialize baseline distributions
        attendance = rng.normal(loc=80.0, scale=12.0, size=num_students)
        study_hours = rng.normal(loc=12.5, scale=4.8, size=num_students)
        midterm_score = 68.0 + 11.5 * latent_ability + rng.normal(0.0, 9.0, size=num_students)
        quiz_avg = 70.0 + 11.0 * latent_ability + rng.normal(0.0, 8.5, size=num_students)
        lms_logins = study_hours * 3.8 + rng.normal(18.0, 12.0, size=num_students)
        submission_delay = 1.2 - 0.18 * (study_hours - 10.0) - 0.6 * latent_ability + rng.normal(0.0, 2.2, size=num_students)

        # Weekly normalized trend curves (shape: num_students x 12)
        t_grid = np.linspace(0.0, 1.0, 12)
        weekly_h_mult = np.ones((num_students, 12), dtype=np.float64)
        weekly_l_mult = np.ones((num_students, 12), dtype=np.float64)
        h_noise_scale = np.full(num_students, 1.6)
        l_noise_scale = np.full(num_students, 1.3)

        # Archetype 0: Consistent
        m0 = archetype_idx == 0
        attendance[m0] += 6.0
        study_hours[m0] += 2.0
        midterm_score[m0] += 5.0
        quiz_avg[m0] += 5.0
        submission_delay[m0] -= 1.2
        h_noise_scale[m0] = 1.2

        # Archetype 1: Declining engagement over time
        m1 = archetype_idx == 1
        n1 = m1.sum()
        attendance[m1] -= 9.0
        midterm_score[m1] -= 4.0
        quiz_avg[m1] -= 9.0
        submission_delay[m1] += 2.3
        weekly_h_mult[m1] = np.linspace(1.45, 0.38, 12) + rng.normal(0.0, 0.06, size=(n1, 12))
        weekly_l_mult[m1] = np.linspace(1.50, 0.35, 12) + rng.normal(0.0, 0.08, size=(n1, 12))

        # Archetype 2: Improving over time
        m2 = archetype_idx == 2
        n2 = m2.sum()
        attendance[m2] += 1.5
        midterm_score[m2] -= 2.5
        quiz_avg[m2] += 6.5
        submission_delay[m2] -= 0.7
        weekly_h_mult[m2] = np.linspace(0.48, 1.52, 12) + rng.normal(0.0, 0.06, size=(n2, 12))
        weekly_l_mult[m2] = np.linspace(0.45, 1.55, 12) + rng.normal(0.0, 0.08, size=(n2, 12))

        # Archetype 3: Irregular / volatile study patterns
        m3 = archetype_idx == 3
        n3 = m3.sum()
        wave = np.sin(2.0 * np.pi * (t_grid[None, :] * rng.uniform(1.5, 3.0, size=(n3, 1)) + rng.uniform(0, 1, size=(n3, 1))))
        weekly_h_mult[m3] = np.clip(1.0 + 0.58 * wave, 0.25, 2.0)
        weekly_l_mult[m3] = np.clip(1.0 + 0.62 * wave + rng.normal(0.0, 0.15, size=(n3, 12)), 0.2, 2.2)
        h_noise_scale[m3] = 3.2
        l_noise_scale[m3] = 2.6
        submission_delay[m3] += rng.uniform(0.0, 2.5, size=n3)

        # Archetype 4: High attendance but weak academic performance
        m4 = archetype_idx == 4
        n4 = m4.sum()
        attendance[m4] = rng.normal(91.0, 4.5, size=n4)
        midterm_score[m4] = rng.normal(52.0, 9.5, size=n4)
        quiz_avg[m4] = rng.normal(54.0, 9.0, size=n4)
        study_hours[m4] = rng.normal(9.5, 3.5, size=n4)

        # Archetype 5: Low attendance but improving academic performance
        m5 = archetype_idx == 5
        n5 = m5.sum()
        attendance[m5] = rng.normal(59.0, 7.5, size=n5)
        midterm_score[m5] = rng.normal(63.0, 9.0, size=n5)
        quiz_avg[m5] = rng.normal(74.0, 8.5, size=n5)
        weekly_h_mult[m5] = np.linspace(0.55, 1.48, 12) + rng.normal(0.0, 0.08, size=(n5, 12))
        weekly_l_mult[m5] = np.linspace(0.60, 1.50, 12) + rng.normal(0.0, 0.10, size=(n5, 12))

        # Archetype 6: High LMS activity but poor assessment scores (passive browsing / inefficient study)
        m6 = archetype_idx == 6
        n6 = m6.sum()
        lms_logins[m6] = rng.normal(115.0, 22.0, size=n6)
        midterm_score[m6] = rng.normal(53.0, 10.0, size=n6)
        quiz_avg[m6] = rng.normal(51.0, 9.5, size=n6)
        weekly_l_mult[m6] = rng.uniform(0.9, 1.35, size=(n6, 12))

        # Archetype 7: Inconsistent assignment submissions (capable students with deadline spikes)
        m7 = archetype_idx == 7
        n7 = m7.sum()
        submission_delay[m7] = rng.normal(4.6, 2.8, size=n7)
        midterm_score[m7] += rng.normal(0.5, 8.0, size=n7)
        quiz_avg[m7] -= rng.normal(3.5, 6.0, size=n7)
        h_noise_scale[m7] = 2.6

        # Clip base academic & LMS variables to realistic educational ranges
        attendance = np.clip(attendance, 30.0, 100.0)
        study_hours = np.clip(study_hours, 1.0, 38.0)
        midterm_score = np.clip(midterm_score, 0.0, 100.0)
        quiz_avg = np.clip(quiz_avg, 0.0, 100.0)
        lms_logins = np.clip(np.round(lms_logins), 3, 250).astype(int)
        submission_delay = np.clip(submission_delay, -7.0, 14.0)

        # Social/forum & resource access (correlated noisily with LMS logins & study hours)
        forum_lambda = np.clip(1.8 + study_hours * 0.22 + (lms_logins / 45.0), 0.5, 18.0)
        forum_posts = np.clip(rng.poisson(lam=forum_lambda), 0, 50).astype(int)
        resource_access = np.clip(
            np.round(lms_logins * rng.uniform(1.6, 2.8, size=num_students) + rng.normal(18.0, 14.0, size=num_students)),
            5,
            650,
        ).astype(int)

        # Build 12-week temporal sequences (vectorized)
        base_h = study_hours[:, None]
        base_l = (lms_logins / 12.0)[:, None]
        h_noise = rng.normal(0.0, 1.0, size=(num_students, 12)) * h_noise_scale[:, None]
        l_noise = rng.normal(0.0, 1.0, size=(num_students, 12)) * l_noise_scale[:, None]

        weekly_hours_arr = np.clip(base_h * weekly_h_mult + h_noise, 0.25, 50.0)
        weekly_logins_arr = np.clip(base_l * weekly_l_mult + l_noise, 0.0, 60.0)

        # Make summary Study_Hours_Per_Week gently reflect actual 12-week mean (+ small measurement noise)
        # while retaining realistic self-report variance
        observed_mean_h = weekly_hours_arr.mean(axis=1)
        study_hours = np.clip(0.55 * observed_mean_h + 0.45 * study_hours + rng.normal(0.0, 0.8, size=num_students), 1.0, 38.0)

        # Assemble DataFrame
        df_dict = {
            "Gender": genders,
            "Parental_Education": parent_edu,
            "Socioeconomic_Status": socioeconomic,
            "Age": age.astype(int),
            "Attendance_Rate": np.round(attendance, 2),
            "Study_Hours_Per_Week": np.round(study_hours, 2),
            "Past_Midterm_Score": np.round(midterm_score, 2),
            "Quiz_Average": np.round(quiz_avg, 2),
            "LMS_Logins": lms_logins,
            "Forum_Posts": forum_posts,
            "Resource_Access_Frequency": resource_access,
            "Assignment_Submission_Delay": np.round(submission_delay, 2),
        }

        for w in range(12):
            df_dict[f"W{w + 1}_Study_Hours"] = np.round(weekly_hours_arr[:, w], 2)
            df_dict[f"W{w + 1}_LMS_Logins"] = np.round(weekly_logins_arr[:, w], 2)

        df = pd.DataFrame(df_dict)
        if include_archetype:
            df["_Archetype"] = [ARCHETYPE_NAMES[i] for i in archetype_idx]
        return df

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Applies research-inspired feature engineering:
        - LMS_Efficiency_Score: assessment performance relative to active logins.
        - Consistency_Index: regularity of weekly study hours (1 - coefficient of variation).
        - LMS_Engagement_Rate: LMS logins per weekly study hour.
        - Risk_Indication_Index: post-hoc dashboard summary index (excluded from ML/DL training
          by default to prevent target circularity / leakage).
        """
        df = df.copy()

        # 1. LMS Efficiency Score
        df["LMS_Efficiency_Score"] = (df["Quiz_Average"] + df["Past_Midterm_Score"]) / (df["LMS_Logins"] + 5.0)

        # 2. Engagement Consistency (12-week study hour regularity)
        h_stds = df[WEEKLY_HOURS_COLS].std(axis=1)
        h_means = df[WEEKLY_HOURS_COLS].mean(axis=1)
        df["Consistency_Index"] = (1.0 - (h_stds / (h_means + 0.1))).clip(0.0, 1.0)

        # 3. LMS Engagement Rate
        df["LMS_Engagement_Rate"] = df["LMS_Logins"] / (df["Study_Hours_Per_Week"] + 1.0)

        # 4. Risk Indication Index (post-hoc descriptive indicator for dashboard UI)
        norm_attendance = (100.0 - df["Attendance_Rate"]) / 100.0
        norm_quiz = (100.0 - df["Quiz_Average"]) / 100.0
        norm_delay = np.clip(df["Assignment_Submission_Delay"], 0.0, 14.0) / 14.0
        df["Risk_Indication_Index"] = 0.45 * norm_quiz + 0.35 * norm_attendance + 0.20 * norm_delay

        return df

    def assign_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Assign performance categories ('At Risk', 'Average Performer', 'High Performer')
        using a documented, nonlinear outcome utility driven by RAW academic, attendance,
        LMS, and 12-week temporal signals plus controlled stochastic noise.

        Scientific integrity rules enforced:
        - Does NOT read any engineered feature columns (no Risk_Indication_Index, etc.).
        - Socioeconomic status is NOT used as a strong determinant (tiny contextual effect <= 0.4).
        - Captures genuine nonlinearities (synergy between attendance & study, penalty for
          sharp late-term decline, diminishing returns on passive LMS browsing).
        - Includes stochastic variance representing unmeasured real-world factors.
        """
        rng = np.random.default_rng(self.seed + 7919)
        df = df.copy()

        att = df["Attendance_Rate"].to_numpy(dtype=float)
        mid = df["Past_Midterm_Score"].to_numpy(dtype=float)
        quiz = df["Quiz_Average"].to_numpy(dtype=float)
        hours = df["Study_Hours_Per_Week"].to_numpy(dtype=float)
        logins = df["LMS_Logins"].to_numpy(dtype=float)
        forum = df["Forum_Posts"].to_numpy(dtype=float)
        delay = df["Assignment_Submission_Delay"].to_numpy(dtype=float)

        # Compute temporal trajectory directly from raw 12-week columns
        w_h = df[WEEKLY_HOURS_COLS].to_numpy(dtype=float)
        w_l = df[WEEKLY_LOGINS_COLS].to_numpy(dtype=float)
        early_h = w_h[:, :4].mean(axis=1)
        late_h = w_h[:, 8:].mean(axis=1)
        early_l = w_l[:, :4].mean(axis=1)
        late_l = w_l[:, 8:].mean(axis=1)

        # Normalized momentum (-1 declining, +1 improving)
        hours_momentum = (late_h - early_h) / (early_h + late_h + 2.0)
        login_momentum = (late_l - early_l) / (early_l + late_l + 1.5)
        temporal_volatility = w_h.std(axis=1) / (w_h.mean(axis=1) + 1.0)

        # Nonlinear interactions & diminishing returns
        academic_core = 0.32 * quiz + 0.28 * mid
        attendance_term = 22.0 * (att / 100.0) ** 1.35
        study_term = 8.5 * np.log1p(np.maximum(0.0, hours))
        lms_diminishing = 4.2 * np.log1p(np.maximum(0.0, logins) / 10.0) + 1.6 * np.log1p(np.maximum(0.0, forum))
        synergy_term = 4.5 * ((att / 100.0) * (quiz / 100.0))

        # Strong realistic temporal effect (so CNN-LSTM has true sequential signal to learn!)
        temporal_term = 14.0 * hours_momentum + 8.5 * login_momentum - 5.5 * np.clip(temporal_volatility, 0.0, 1.2)

        # Asymmetric delay penalty (late hurts nonlinearly; early gives small bonus)
        delay_penalty = 2.1 * np.maximum(0.0, delay) + 0.14 * np.maximum(0.0, delay) ** 2 - 0.35 * np.minimum(0.0, delay)

        # Controlled stochastic noise representing unobserved life/course factors
        noise = rng.normal(loc=0.0, scale=8.5, size=len(df))

        # Deliberately omit strong SES penalty so model does not learn socioeconomic bias
        utility = (
            academic_core
            + attendance_term
            + study_term
            + lms_diminishing
            + synergy_term
            + temporal_term
            - delay_penalty
            + noise
        )

        # Thresholds set from domain intuition on the utility scale (not forced class counts)
        labels = np.where(
            utility >= 91.0,
            "High Performer",
            np.where(utility >= 72.0, "Average Performer", "At Risk"),
        )
        df["Risk_Level"] = labels
        return df

    def get_processed_dataset(self, num_students: int = 50000) -> pd.DataFrame:
        """
        Master method to generate, engineer, label, and return the student dataset.
        Note: Default changed to 50,000 for Phase 2 while callers may still pass any size.
        """
        raw_df = self.generate_raw_data(num_students=num_students, include_archetype=False)
        engineered_df = self.engineer_features(raw_df)
        labeled_df = self.assign_labels(engineered_df)
        return labeled_df

    def validate_dataset(self, df: pd.DataFrame) -> Dict:
        """Run comprehensive data quality, outlier, correlation, and leakage checks."""
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        class_counts = df["Risk_Level"].value_counts().to_dict()
        class_pcts = {k: round(v / len(df) * 100.0, 2) for k, v in class_counts.items()}

        # Range checks
        ranges = {
            "Age": (15, 60),
            "Attendance_Rate": (0, 100),
            "Study_Hours_Per_Week": (0, 50),
            "Past_Midterm_Score": (0, 100),
            "Quiz_Average": (0, 100),
            "LMS_Logins": (0, 500),
            "Assignment_Submission_Delay": (-7, 14),
            "Consistency_Index": (0, 1),
        }
        range_violations = {}
        for col, (lo, hi) in ranges.items():
            if col in df.columns:
                bad = int((~df[col].between(lo, hi)).sum())
                range_violations[col] = bad

        # IQR outlier counts for core academic numeric columns
        core_cols = [
            "Attendance_Rate", "Study_Hours_Per_Week", "Past_Midterm_Score",
            "Quiz_Average", "LMS_Logins", "Forum_Posts", "Resource_Access_Frequency",
            "Assignment_Submission_Delay",
        ]
        outliers = {}
        for col in core_cols:
            q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            iqr = q3 - q1
            cnt = int(((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum())
            outliers[col] = cnt

        # Target correlation audit (numeric ordinal encoding: At Risk=0, Avg=1, High=2)
        target_ord = df["Risk_Level"].map({"At Risk": 0, "Average Performer": 1, "High Performer": 2})
        corr_with_target = (
            df[num_cols]
            .corrwith(target_ord)
            .sort_values(key=np.abs, ascending=False)
            .round(4)
            .to_dict()
        )

        # SES distribution across classes (fairness/bias sanity check)
        ses_class_rate = (
            pd.crosstab(df["Socioeconomic_Status"], df["Risk_Level"], normalize="index")
            .round(4)
            .to_dict()
        )

        desc_stats = df[core_cols + ["LMS_Efficiency_Score", "Consistency_Index", "LMS_Engagement_Rate", "Risk_Indication_Index"]].describe().round(3).to_dict()

        return {
            "shape": list(df.shape),
            "columns": df.columns.tolist(),
            "dtypes": {k: str(v) for k, v in df.dtypes.items()},
            "missing_values_total": int(df.isna().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
            "class_distribution": class_counts,
            "class_percentages": class_pcts,
            "range_violations": range_violations,
            "iqr_outliers": outliers,
            "target_correlation_audit": corr_with_target,
            "ses_by_class_distribution": ses_class_rate,
            "descriptive_statistics": desc_stats,
            "post_hoc_excluded_features": POST_HOC_FEATURES,
        }

    def generate_and_save_dataset(
        self,
        num_students: int = 50000,
        csv_path: str = "data/generated/student_performance_50000.csv",
        metadata_path: str = "data/generated/dataset_metadata.json",
    ) -> Tuple[pd.DataFrame, Dict]:
        """Generate, validate, and persist the dataset and its metadata report."""
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        df = self.get_processed_dataset(num_students=num_students)
        report = self.validate_dataset(df)

        metadata = {
            "seed": self.seed,
            "num_students": num_students,
            "archetypes": dict(zip(ARCHETYPE_NAMES, [float(p) for p in ARCHETYPE_PROBS])),
            "label_generation": {
                "method": "Nonlinear stochastic utility over raw academic, attendance, LMS, and 12-week temporal features",
                "uses_engineered_features": False,
                "uses_socioeconomic_status": False,
                "noise_std": 8.5,
                "thresholds": {"High Performer": ">= 91.0", "Average Performer": ">= 72.0 and < 91.0", "At Risk": "< 72.0"},
            },
            "limitations": [
                "Synthetic data inspired by educational LMS behavior; does not prove real-world institutional validity.",
                "Single-term academic snapshot with 12 simulated weekly logs per student.",
                "Hidden unmeasured factors are approximated with Gaussian noise (std=8.5).",
            ],
            "validation": report,
        }

        df.to_csv(csv_path, index=False)
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        return df, metadata


if __name__ == "__main__":
    gen = StudentDataGenerator(seed=42)
    df, meta = gen.generate_and_save_dataset(50000)
    print("Generated shape:", df.shape)
    print("Class distribution:", meta["validation"]["class_percentages"])
    print("Missing:", meta["validation"]["missing_values_total"], "Duplicates:", meta["validation"]["duplicate_rows"])
