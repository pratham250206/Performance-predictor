import numpy as np
import pandas as pd
import streamlit as st
import torch

from data.student_data_generator import StudentDataGenerator

# column: (min, max)
REQUIRED = {
    'Age': (15, 60), 'Attendance_Rate': (0, 100), 'Past_Midterm_Score': (0, 100),
    'Quiz_Average': (0, 100), 'Study_Hours_Per_Week': (0, 40), 'LMS_Logins': (0, 500),
    'Assignment_Submission_Delay': (-7, 14),
}
# Same defaults as the "Custom" profile in the single-student form
OPTIONAL = {'Forum_Posts': 4, 'Resource_Access_Frequency': 120}
CATEGORIES = {
    'Gender': (['Female', 'Male'], None),
    'Parental_Education': (None, 'Bachelor Degree'),
    'Socioeconomic_Status': (['Low', 'Medium', 'High'], 'Medium'),
}
WEEKS = [f'W{i}_Study_Hours' for i in range(1, 13)]
LOGINS = [f'W{i}_LMS_Logins' for i in range(1, 13)]
RISK = ['High Risk', 'Moderate', 'Safe']


def template_csv():
    names = ['Student_Name', 'Gender'] + list(REQUIRED) + WEEKS
    rows = [['Asha', 'Female', 21, 92, 84, 88, 18, 85, -2] + [18] * 12,
            ['Ravi', 'Male', 23, 55, 45, 50, 4, 18, 4] + [4] * 12]
    return pd.DataFrame(rows, columns=names).to_csv(index=False)


def validate(raw, education_levels):
    """Return (clean dataframe, list of error messages)."""
    df = raw.copy()
    df.columns = df.columns.str.strip()
    missing = [c for c in ['Student_Name', 'Gender', *REQUIRED] if c not in df]
    if missing:
        return df, [f"Missing columns: {', '.join(missing)}"]
    if df.empty:
        return df, ["The file has no student rows."]

    errors = []

    def flag(mask, column, problem):
        if mask.any():
            rows = ', '.join(str(i + 2) for i in np.flatnonzero(mask)[:10])
            errors.append(f"{column}: {problem} (CSV row {rows})")

    # Blank optional values fall back to the form defaults
    for col, default in OPTIONAL.items():
        df[col] = df[col].fillna(default) if col in df else default
    for col in WEEKS:
        df[col] = df[col].fillna(df['Study_Hours_Per_Week']) if col in df else df['Study_Hours_Per_Week']

    limits = {**REQUIRED, **{c: (0, 50) for c in WEEKS}, **{c: (0, 10000) for c in OPTIONAL}}
    for col, (low, high) in limits.items():
        df[col] = pd.to_numeric(df[col], errors='coerce')
        flag(~df[col].between(low, high), col, f"must be a number from {low} to {high}")

    for col, (allowed, default) in CATEGORIES.items():
        allowed = allowed or education_levels
        if default:
            df[col] = df[col].fillna(default) if col in df else default
        lookup = {a.lower(): a for a in allowed}
        df[col] = df[col].astype(str).str.strip().str.lower().map(lookup)
        flag(df[col].isna(), col, f"must be one of {', '.join(allowed)}")

    flag(df['Student_Name'].isna(), 'Student_Name', "is blank")
    return df, errors


def predict(df, model, preprocessor, seq_scaler=None):
    """Score all rows with the hybrid model, reusing fitted training sequence scaling when provided."""
    hours = df[WEEKS].to_numpy(dtype=float)
    total = hours.sum(axis=1, keepdims=True)
    share = np.divide(hours, total, out=np.full_like(hours, 1 / 12), where=total > 0)
    logins = share * df[['LMS_Logins']].to_numpy(dtype=float)

    features = df.drop(columns=['Student_Name'])
    features[LOGINS] = logins
    features = StudentDataGenerator().engineer_features(features)
    tabular = preprocessor.transform(features.drop(columns=WEEKS + LOGINS))
    raw_seq = np.stack([hours, logins], axis=2).astype(np.float32)
    if seq_scaler is not None:
        mean = np.asarray(seq_scaler['mean'], dtype=np.float32)
        std = np.maximum(np.asarray(seq_scaler['std'], dtype=np.float32), 1e-6)
        sequence = ((raw_seq - mean) / std).astype(np.float32)
    else:
        sequence = np.stack([hours / 20.0, logins / 30.0], axis=2).astype(np.float32)

    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(tabular, dtype=torch.float32), torch.from_numpy(sequence))
        return torch.softmax(logits, dim=1).numpy()


def render_bulk_panel(model, preprocessor, education_levels):
    st.title("Check a class")
    st.markdown("Upload a CSV with one student per row to get risk predictions for the whole class.")
    st.download_button("Download CSV template", template_csv(), "students_template.csv", "text/csv")

    file = st.file_uploader("Upload student CSV", type="csv")
    if file is None:
        return
    try:
        raw = pd.read_csv(file)
    except (ValueError, UnicodeDecodeError):
        st.error("Could not read this file. Save it as a UTF-8 CSV and upload it again.")
        return

    df, errors = validate(raw, education_levels)
    if errors:
        st.error("Fix these and upload again:\n\n" + "\n".join(f"- {e}" for e in errors))
        return

    probs = predict(df[['Student_Name', *CATEGORIES, *REQUIRED, *OPTIONAL, *WEEKS]], model, preprocessor)
    best = probs.argmax(axis=1)
    results = pd.DataFrame({
        'Student': df['Student_Name'],
        'Risk Level': [RISK[i] for i in best],
        'Confidence %': (probs.max(axis=1) * 100).round(1),
        'At-Risk Probability %': (probs[:, 0] * 100).round(1),
    }).sort_values('At-Risk Probability %', ascending=False)

    for column, level in zip(st.columns(3), RISK):
        column.metric(level, int((results['Risk Level'] == level).sum()))
    shown = st.multiselect("Show risk levels", RISK, default=RISK)
    colors = {'High Risk': '#7f1d1d', 'Moderate': '#78350f', 'Safe': '#064e3b'}
    table = results[results['Risk Level'].isin(shown)].style.apply(
        lambda col: [f'background-color: {colors[v]}; color: white' for v in col], subset=['Risk Level']
    ).format('{:.1f}', subset=['Confidence %', 'At-Risk Probability %'])
    st.dataframe(table, use_container_width=True, hide_index=True)

    # Stop spreadsheet apps from running a name as a formula
    export = results.copy()
    export['Student'] = export['Student'].astype(str).str.replace(r'^([=+\-@])', r"'\1", regex=True)
    st.download_button("Download all results", export.to_csv(index=False), "risk_predictions.csv", "text/csv")