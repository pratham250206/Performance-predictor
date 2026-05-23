# EduPredict: Explainable AI & Hybrid DL Student Performance Analytics Platform

EduPredict is an end-to-end, research-grade student performance prediction and pedagogical intervention engine. It is designed to demonstrate how high-performing, "black-box" Deep Learning (DL) models and traditional Machine Learning (ML) classifiers can be combined with Explainable AI (XAI) to create actionable, trustworthy early warning systems for educators.

This project is inspired by the research paper: **“Predicting Student Performance: A Comprehensive Review of Machine Learning, Deep Learning, and Explainable AI Approaches”**.

---

## 🎯 Platform Objectives
1. **Predict Student Outcomes**: Classify students into **At Risk**, **Average Performer**, or **High Performer** early in the semester.
2. **Handle Temporal Sequences**: Analyze 12 weeks of historical study hours and LMS logins using a hybrid **1D CNN + LSTM** model.
3. **Bridge the Interpretability Gap**: Use **SHAP** for global model understanding (cohort dynamics) and **LIME** for local individual predictions (explaining single-student risk factors).
4. **Automated Interventions**: Convert attribution weights directly into specific, structured pedagogical recommendations.
5. **Generate Downloadable Reports**: Expose print-ready HTML evaluation sheets and Markdown summaries.

---

## 🏗️ System Architecture
```
                     +---------------------------------------+
                     |    Raw Data: Demographics & LMS Logs  |
                     +-------------------+-------------------+
                                         |
                                         v
                     +-------------------+-------------------+
                     |  Intelligent Feature Engineering      |
                     |  (Efficiency, Consistency Indices)   |
                     +-------------------+-------------------+
                                         |
                                         v
                               +---------+---------+
                               |                   |
                               v                   v
                     +---------+---------+   +-----+-------------+
                     |   Tabular Static  |   | Sequential Logs   |
                     |   Features (MLP)  |   | (12 weeks of logs)|
                     +---------+---------+   +-----+-------------+
                               |                   |
                               |                   v
                               |             +-----+-------------+
                               |             | 1D CNN Spatial    |
                               |             +-----+-------------+
                               |                   |
                               |                   v
                               |             +-----+-------------+
                               |             | LSTM Temporal     |
                               |             +-----+-------------+
                               |                   |
                               +---------+---------+
                                         |
                                         v
                               +---------+---------+
                               | Concatenation &   |
                               | Classifier Head   |
                               +---------+---------+
                                         |
                                         v
                               +---------+---------+
                               |   XAI Engine      |
                               |  (SHAP / LIME)    |
                               +---------+---------+
                                         |
                                         v
                               +---------+---------+
                               |   Dashboard UI    |
                               | & Recommendations |
                               +-------------------+
```

---

## 📂 Project Structure
```
ML_Mini_Poject/
│
├── data/
│   └── student_data_generator.py      # Generates synthetic cohort logs & features
│
├── models/
│   ├── ml_pipeline.py                 # AutoML trainer for 7 traditional classifiers
│   ├── dl_pipeline.py                 # PyTorch networks: dense MLP and Hybrid CNN-LSTM
│   └── explainers.py                  # SHAP & LIME wrapper (Plotly chart rendering)
│
├── utils/
│   ├── recommendations.py             # Rule-based XAI pedagogical advisor
│   └── report_generator.py            # Compiles printable HTML/Markdown assessment briefs
│
├── app.py                             # Main Streamlit Glassmorphic Web App
├── requirements.txt                   # Platform requirements
├── test_runner.py                     # E2E pipeline verifier
└── README.md                          # Platform documentation (this file)
```

---

## 🚀 Installation & Quick Start

### 1. Install Dependencies
Make sure you have Python 3.8+ installed. Run:
```bash
pip install -r requirements.txt
```

### 2. Verify Pipeline Integrity
Run the sanity test script to confirm data loading, model training, and XAI plots compile successfully:
```bash
python test_runner.py
```

### 3. Launch the Dashboard
Run the Streamlit web server:
```bash
streamlit run app.py
```
Open your browser and navigate to `http://localhost:8501`.

---

## 💻 Dashboard Tabs
1. **📊 Cohort Analytics Desk**: Inspect distributions, correlation matrices, and 12-week study/login trends grouped by student risk level.
2. **⚙️ AutoML ML Leaderboard**: Displays model performance rankings, confusion matrices, and the Interpretability vs. Accuracy tradeoff curve.
3. **🧠 Deep Learning Suite**: View loss/accuracy progression and architectural notes.
4. **🔍 Explainable AI (SHAP)**: Explains the global feature attribution rankings driving predictions.
5. **🚨 Early Warning Predictor**: Form-fill a student profile, see real-time classifications, view a custom LIME attribution chart, read pedagogical advice, and download official briefs.
