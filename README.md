# EduPredict: Explainable AI & Hybrid DL Student Performance Analytics Platform

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://performance-predictor-fi5usdw6gxlz8qyzfdsori.streamlit.app/)
[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat&logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-%23FF4B4B.svg?style=flat&logo=Streamlit&logoColor=white)](https://streamlit.io/)
[![XAI](https://img.shields.io/badge/Explainable%20AI-SHAP%20%2F%20LIME-green.svg)](#)

EduPredict is an end-to-end, research-grade student performance prediction and pedagogical intervention engine. It combines high-performing Deep Learning (DL) models and traditional Machine Learning (ML) classifiers with **Explainable AI (XAI)** to create actionable, trustworthy early-warning systems for educators.

🚀 **[Access the Live Dashboard here](https://performance-predictor-fi5usdw6gxlz8qyzfdsori.streamlit.app/)**

This project is inspired by the research paper: **“Predicting Student Performance: A Comprehensive Review of Machine Learning, Deep Learning, and Explainable AI Approaches”**.

---

## 🎯 Platform Objectives & Key Features

1. **Early Risk Prediction**: Classify students into **At Risk**, **Average Performer**, or **High Performer** early in the term using both demographic attributes and continuous study metrics.
2. **Temporal & Sequential Modeling**: Analyze 12 weeks of historical study hours and Learning Management System (LMS) logins using a hybrid **1D CNN + LSTM** network built with PyTorch.
3. **Multi-Model AutoML Benchmarking**: Automatically preprocess and benchmark **7 traditional ML classifiers** (Logistic Regression, Decision Trees, Random Forests, XGBoost, SVM, Naive Bayes, and KNN) to analyze performance tradeoffs.
4. **Bridging the Explainability Gap (XAI)**:
   - **SHAP (Shapley Additive exPlanations)**: Provides global model insight to understand cohort-wide feature importance.
   - **LIME (Local Interpretable Model-agnostic Explanations)**: Provides local, student-specific feature attribution plots, revealing *why* a particular student was flagged.
5. **Auto-Generated Counseling Recommendations**: Translates local model attribution weights into concrete, prioritized pedagogical interventions (e.g. attendance reviews, mock quizzes, Pomodoro schedules).
6. **Centralized Database Logging (Google Sheets Connection)**: Automatically captures and logs prediction transactions, including student metrics, risk levels, model confidences, and consistency scores to a Google Sheet database for audits.
7. **Professional Assessment Briefs**: Instantly compile and download print-ready HTML evaluation sheets and Markdown summaries.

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

## 📂 Project Directory Structure

```
ML_Mini_Poject/
│
├── .streamlit/
│   └── secrets.toml                   # Google Sheets Connection secrets & GCP credentials
│
├── data/
│   └── student_data_generator.py      # Synthetic cohort data generator (12-week logs)
│
├── models/
│   ├── ml_pipeline.py                 # AutoML trainer for 7 traditional classifiers
│   ├── dl_pipeline.py                 # PyTorch networks: dense MLP and Hybrid CNN-LSTM
│   ├── explainers.py                  # SHAP & LIME wrappers for global/local explainability
│   └── saved/                         # Directory containing serialized model weights
│
├── utils/
│   ├── recommendations.py             # Rule-based XAI pedagogical advisor
│   ├── report_generator.py            # Academic brief compilers (HTML/Markdown reports)
│   └── db_logger.py                   # Google Sheets Read-Append-Write logging agent
│
├── app.py                             # Main Streamlit Glassmorphic Web App
├── requirements.txt                   # Project dependency configurations
├── test_runner.py                     # E2E pipeline sanity tester
└── README.md                          # Platform documentation (this file)
```

---

## 🚀 Installation & Quick Start

### 1. Clone & Set Up Directory
```bash
git clone <your-repo-url>
cd ML_Mini_Poject
```

### 2. Install Dependencies
Ensure you have Python 3.8+ installed. Install the platform dependencies:
```bash
pip install -r requirements.txt
```

### 3. Verify Pipeline Integrity
Run the sanity test script to confirm data loading, feature engineering, model training, and XAI plot generation function properly:
```bash
python test_runner.py
```

### 4. Run the App Locally
Start the Streamlit web server:
```bash
streamlit run app.py
```
Open your browser and navigate to `http://localhost:8501`.

---

## 🔌 Google Sheets Database Setup & Connection

The platform is designed to record all client diagnostic results to a Google Sheet database for administrative tracking. Setting this up is optional; if credentials are not configured, the platform degrades gracefully and operates locally.

### Step-by-Step Configuration:

1. **Create a Google Sheets Database**:
   - Open [Google Sheets](https://sheets.google.com) and create a new blank spreadsheet.
   - Note the **Spreadsheet ID** from the URL:
     `https://docs.google.com/spreadsheets/d/YOUR_SPREADSHEET_ID_HERE/edit`

2. **Set up a Google Cloud Service Account**:
   - Navigate to the [Google Cloud Console](https://console.cloud.google.com/).
   - Create a new project, and search for the **Google Sheets API** and **Google Drive API** to enable them.
   - Go to **APIs & Services > Credentials**. Click **Create Credentials** and select **Service Account**.
   - Create the account, then click on it in the list. Go to the **Keys** tab, click **Add Key > Create new key**, and select **JSON**. Save this downloaded credentials file securely.

3. **Share Sheets Permission**:
   - Open your Google Sheet, click **Share**, and paste the Service Account's email (found inside your JSON file, e.g., `your-service-account@your-project.iam.gserviceaccount.com`).
   - Grant it **Editor** permissions.

4. **Add Credentials to Streamlit Secrets**:
   - Open `.streamlit/secrets.toml` in your project folder.
   - Populate it using the service account credential fields and spreadsheet URL:
     ```toml
     [connections.gsheets]
     spreadsheet = "https://docs.google.com/spreadsheets/d/YOUR_SPREADSHEET_ID_HERE/edit"
     type = "service_account"
     project_id = "your-project-id"
     private_key_id = "your-private-key-id"
     private_key = "-----BEGIN PRIVATE KEY-----\nYour-Private-Key-Here\n-----END PRIVATE KEY-----\n"
     client_email = "your-service-account@your-project-id.iam.gserviceaccount.com"
     client_id = "your-client-id"
     auth_uri = "https://accounts.google.com/o/oauth2/auth"
     token_uri = "https://oauth2.googleapis.com/token"
     auth_provider_x509_cert_url = "https://www.googleapis.com/oauth2/v1/certs"
     client_x509_cert_url = "https://www.googleapis.com/robot/v1/metadata/x509/your-service-account..."
     universe_domain = "googleapis.com"
     ```

---

## 📊 Dashboard Modules

### 📊 Cohort Analytics Desk
- **Demographics & Distribution**: Analyze cohort class splits, age averages, gender demographics, and key index correlations.
- **Weekly Logs Plotter**: Renders 12-week mean hours and logins to compare high performers, average performers, and at-risk students.

### 🚨 Early Warning Predictor
- **Preconfigured Templates**: Test predictions instantly with preconfigured profiles (High Performer, Borderline/Average, or At-Risk).
- **Interactive Tuning**: Manually tweak attendance, midterm exams, quiz averages, weekly study hours, and assignment delays.
- **Custom Time-Series Input**: Fine-tune week-by-week study patterns across the 12-week schedule.
- **Interactive Explanations**: View the local LIME explanation chart to see how each variable impacts the student's risk rating.
- **Report Downloader**: Download the pedagogical evaluations as print-ready HTML/Markdown summaries.
