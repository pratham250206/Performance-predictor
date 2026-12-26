import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import torch
import os
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# Custom Imports
from data.student_data_generator import StudentDataGenerator
from models.ml_pipeline import MLPipeline
from models.dl_pipeline import StudentDataset, MLPClassifier, HybridCNNLSTM, train_dl_model, evaluate_dl_model
from models.explainers import XAIExplainer
from utils.recommendations import RecommendationEngine
from utils.report_generator import AcademicReportGenerator
from utils.db_logger import log_prediction_to_gsheets
from utils.batch_predictor import render_bulk_panel


# ==========================================
# PAGE SETTINGS & GLASSMORPHISM DESIGN SYSTEM
# ==========================================
st.set_page_config(
    page_title="EduPredict: Explainable AI Student Performance Platform",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Dark style injection
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');
    
    /* Global Font Override (targeted to avoid overriding icon font-family) */
    html, body, .stApp, [data-testid="stSidebar"], [data-testid="stHeader"], p, li, a, input, select, textarea, button, label {
        font-family: 'Outfit', sans-serif !important;
    }
    
    /* Main container background */
    .stApp {
        background: radial-gradient(circle at 50% 50%, #151515 0%, #000000 100%) !important;
        color: #cbd5e1;
    }
    
    /* Headers styling */
    h1, h2, h3, h4, h5, h6 {
        color: #ffffff !important;
        font-weight: 700 !important;
        text-shadow: 0 0 15px rgba(212, 175, 55, 0.15);
    }
    
    /* Block container alignment */
    .block-container {
        padding-top: 2rem !important;
        padding-bottom: 2rem !important;
    }
    
    /* Hide Streamlit Default Headers and Footer */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Gold & Glass Card with hover transitions */
    .glass-card {
        background: rgba(10, 10, 10, 0.75) !important;
        backdrop-filter: blur(12px) !important;
        border: 1px solid rgba(212, 175, 55, 0.35) !important;
        border-radius: 16px !important;
        padding: 24px;
        margin-bottom: 24px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.8), inset 0 0 0 1px rgba(255, 255, 255, 0.05);
        transition: all 0.4s cubic-bezier(0.16, 1, 0.3, 1);
    }
    
    .glass-card:hover {
        border-color: rgba(255, 255, 255, 0.8) !important; /* Glow white on hover */
        box-shadow: 0 12px 40px 0 rgba(212, 175, 55, 0.25);
        transform: translateY(-4px);
    }
    
    .glass-header {
        font-size: 1.25rem;
        font-weight: 700;
        color: #d4af37; /* Gold header text */
        margin-bottom: 15px;
        border-bottom: 1px solid rgba(212, 175, 55, 0.35);
        padding-bottom: 8px;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
    
    /* Sidebar border & background styling */
    [data-testid="stSidebar"] {
        border-right: 2px solid #d4af37 !important;
    }
    [data-testid="stSidebarContent"] {
        background: linear-gradient(180deg, rgba(10, 10, 10, 0.95) 0%, rgba(0, 0, 0, 1) 100%) !important;
    }
    
    /* Input & Select Box styling */
    div[data-baseweb="select"], div[data-baseweb="input"], .stNumberInput input, div[role="radiogroup"] {
        border: 1px solid rgba(212, 175, 55, 0.4) !important;
        border-radius: 8px !important;
        background-color: rgba(10, 10, 10, 0.8) !important;
        color: #ffffff !important;
        transition: all 0.3s ease;
    }
    
    div[data-baseweb="select"]:hover, div[data-baseweb="input"]:hover, .stNumberInput input:hover,
    div[data-baseweb="select"]:focus-within, div[data-baseweb="input"]:focus-within, .stNumberInput input:focus {
        border-color: #ffffff !important;
        box-shadow: 0 0 10px rgba(212, 175, 55, 0.4) !important;
    }
    
    /* Navigation Radio options labels */
    div[role="radiogroup"] label {
        color: #cbd5e1 !important;
        font-weight: 500 !important;
    }
    div[role="radiogroup"] label:hover {
        color: #ffffff !important;
    }
    
    /* Chat input & bubble boundaries styling */
    div[data-testid="stChatInput"] {
        border: 1px solid rgba(212, 175, 55, 0.5) !important;
        border-radius: 16px !important;
        background-color: rgba(10, 10, 10, 0.85) !important;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.6) !important;
        transition: all 0.3s ease !important;
    }
    div[data-testid="stChatInput"]:focus-within {
        border-color: #ffffff !important;
        box-shadow: 0 0 20px rgba(212, 175, 55, 0.4) !important;
    }
    
    [data-testid="stChatMessage"] {
        border: 1px solid rgba(212, 175, 55, 0.4) !important;
        border-radius: 16px !important;
        background: rgba(15, 15, 15, 0.75) !important;
        backdrop-filter: blur(8px) !important;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.5) !important;
        transition: all 0.3s ease !important;
    }
    [data-testid="stChatMessage"]:hover {
        border-color: #ffffff !important;
        box-shadow: 0 0 15px rgba(212, 175, 55, 0.3) !important;
    }
    
    /* Expander styling */
    div[data-testid="stExpander"] {
        border: 1px solid rgba(212, 175, 55, 0.35) !important;
        border-radius: 12px !important;
        background: rgba(10, 10, 10, 0.6) !important;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3) !important;
        transition: all 0.3s ease !important;
    }
    div[data-testid="stExpander"]:hover {
        border-color: rgba(255, 255, 255, 0.7) !important;
        box-shadow: 0 0 15px rgba(212, 175, 55, 0.2) !important;
    }
    
    /* Button styles */
    div.stButton > button, div.stDownloadButton > button {
        background: linear-gradient(135deg, rgba(15, 15, 15, 0.8) 0%, rgba(5, 5, 5, 0.9) 100%) !important;
        color: #ffffff !important;
        border: 1px solid rgba(212, 175, 55, 0.5) !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        padding: 10px 24px !important;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.4);
        transition: all 0.3s cubic-bezier(0.16, 1, 0.3, 1) !important;
    }
    div.stButton > button:hover, div.stDownloadButton > button:hover {
        border-color: #ffffff !important;
        background: linear-gradient(135deg, #d4af37 0%, #ffdf00 100%) !important;
        color: #000000 !important;
        box-shadow: 0 8px 25px rgba(212, 175, 55, 0.5) !important;
        transform: translateY(-2px);
    }
    
    /* Slider styling */
    div[data-testid="stSlider"] [role="slider"] {
        background-color: #ffffff !important;
        border: 3px solid #d4af37 !important;
        box-shadow: 0 0 10px rgba(212, 175, 55, 0.6);
    }
    div[data-testid="stSlider"] div[role="presentation"] div {
        background: linear-gradient(90deg, #d4af37 0%, #ffdf00 100%) !important;
    }
    
    /* Dataframe container */
    div[data-testid="stDataFrame"] {
        border: 1px solid rgba(212, 175, 55, 0.35) !important;
        border-radius: 10px !important;
        overflow: hidden !important;
    }
    
    /* Horizontal divider styling */
    hr {
        border-color: rgba(212, 175, 55, 0.4) !important;
        border-width: 1px !important;
        opacity: 0.6 !important;
    }
    
    /* Metric Card styling */
    .metric-card {
        background: rgba(10, 10, 10, 0.75) !important;
        backdrop-filter: blur(12px) !important;
        border: 1px solid rgba(212, 175, 55, 0.3) !important;
        border-top: 4px solid #d4af37 !important; /* Gold top bar */
        border-radius: 12px !important;
        padding: 20px;
        margin-bottom: 24px;
        text-align: center;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.8);
        transition: all 0.4s cubic-bezier(0.16, 1, 0.3, 1);
    }
    .metric-card:hover {
        border-color: rgba(255, 255, 255, 0.8) !important;
        border-top-color: #ffdf00 !important;
        box-shadow: 0 12px 40px 0 rgba(212, 175, 55, 0.25);
        transform: translateY(-4px);
    }
    
    .metric-value {
        background: linear-gradient(135deg, #ffffff 30%, #d4af37 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.4rem;
        font-weight: 800;
        margin-bottom: 5px;
    }
    
    .metric-label {
        font-size: 0.85rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-weight: 600;
    }
    
    /* Custom Scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    ::-webkit-scrollbar-track {
        background: #000000;
    }
    ::-webkit-scrollbar-thumb {
        background: #d4af37; /* Gold scrollbar thumb */
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #ffffff;
    }
    
    /* Styled Alerts with Gold/Yellow glassmorphism */
    .risk-banner-red {
        background: rgba(239, 68, 68, 0.08) !important;
        border: 1px solid #ef4444 !important;
        border-left: 5px solid #ef4444 !important;
        color: #fca5a5 !important;
        padding: 18px;
        border-radius: 12px;
        margin-bottom: 24px;
        box-shadow: 0 8px 32px 0 rgba(239, 68, 68, 0.15);
    }
    .risk-banner-yellow {
        background: rgba(212, 175, 55, 0.08) !important;
        border: 1px solid #d4af37 !important;
        border-left: 5px solid #d4af37 !important;
        color: #fde047 !important;
        padding: 18px;
        border-radius: 12px;
        margin-bottom: 24px;
        box-shadow: 0 8px 32px 0 rgba(212, 175, 55, 0.15);
    }
    .risk-banner-green {
        background: rgba(16, 185, 129, 0.08) !important;
        border: 1px solid #10b981 !important;
        border-left: 5px solid #10b981 !important;
        color: #a7f3d0 !important;
        padding: 18px;
        border-radius: 12px;
        margin-bottom: 24px;
        box-shadow: 0 8px 32px 0 rgba(16, 185, 129, 0.15);
    }
    /* Calmer styling */
    .glass-card:hover, .metric-card:hover, div.stButton > button:hover, div.stDownloadButton > button:hover { transform: none !important; }
    .glass-card, .metric-card, .glass-card:hover, .metric-card:hover, [data-testid="stChatMessage"], div[data-testid="stExpander"], div.stButton > button, div.stButton > button:hover, div.stDownloadButton > button, div.stDownloadButton > button:hover { box-shadow: none !important; }
    div.stButton > button, div.stDownloadButton > button { text-transform: none !important; letter-spacing: normal; }
    h1, h2, h3, h4, h5, h6 { text-shadow: none; }
</style>
""", unsafe_allow_html=True)

# ==========================================
# CACHED DATA PIPELINE & TRAINING SERVICES
# ==========================================

@st.cache_data
def load_data():
    generator = StudentDataGenerator()
    return generator.get_processed_dataset(1000)

@st.cache_resource
def train_ml_pipeline(df):
    pipeline = MLPipeline(df)
    X_train, X_test, X_train_proc, X_test_proc, y_train, y_test = pipeline.preprocess_data()
    pipeline.train_models(X_train_proc, X_test_proc, y_train, y_test)
    pipeline.save_pipeline()
    return pipeline, X_train, X_test, X_train_proc, X_test_proc, y_train, y_test

@st.cache_resource
def train_dl_pipeline(df):
    # Split
    train_df = df.iloc[:800]
    val_df = df.iloc[800:]
    
    train_ds = StudentDataset(train_df, None, is_train=True)
    val_ds = StudentDataset(val_df, train_ds.tabular_preprocessor, is_train=False)
    
    from torch.utils.data import DataLoader
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    
    tabular_dim = train_ds.tabular_features.shape[1]
    
    # Train Hybrid model
    hybrid_model = HybridCNNLSTM(tabular_dim=tabular_dim)
    hybrid_history = train_dl_model(hybrid_model, train_loader, val_loader, epochs=40, lr=0.001)
    
    # Evaluate Hybrid
    y_true, y_pred, y_probas = evaluate_dl_model(hybrid_model, val_loader)
    
    # MLP baseline
    mlp_model = MLPClassifier(input_dim=tabular_dim)
    mlp_criterion = torch.nn.CrossEntropyLoss()
    mlp_optimizer = torch.optim.Adam(mlp_model.parameters(), lr=0.001)
    
    mlp_history = {'train_loss': [], 'val_loss': []}
    for epoch in range(40):
        mlp_model.train()
        epoch_loss = 0.0
        for batch in train_loader:
            mlp_optimizer.zero_grad()
            logits = mlp_model(batch['tabular'])
            loss = mlp_criterion(logits, batch['label'])
            loss.backward()
            mlp_optimizer.step()
            epoch_loss += loss.item() * len(batch['label'])
        epoch_loss /= len(train_ds)
        mlp_history['train_loss'].append(epoch_loss)
        
        # Val loss
        mlp_model.eval()
        epoch_val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                logits = mlp_model(batch['tabular'])
                loss = mlp_criterion(logits, batch['label'])
                epoch_val_loss += loss.item() * len(batch['label'])
        epoch_val_loss /= len(val_ds)
        mlp_history['val_loss'].append(epoch_val_loss)
        
    y_true_mlp, y_pred_mlp, y_probas_mlp = evaluate_dl_model(mlp_model, val_loader)
    
    # Store weights
    os.makedirs('models/saved', exist_ok=True)
    torch.save(hybrid_model.state_dict(), 'models/saved/hybrid_model.pt')
    torch.save(mlp_model.state_dict(), 'models/saved/mlp_model.pt')
    
    return {
        'hybrid_model': hybrid_model,
        'mlp_model': mlp_model,
        'hybrid_history': hybrid_history,
        'mlp_history': mlp_history,
        'tabular_preprocessor': train_ds.tabular_preprocessor,
        'hybrid_metrics': {
            'Accuracy': accuracy_score(y_true, y_pred),
            'Precision': precision_recall_fscore_support(y_true, y_pred, average='macro')[0],
            'Recall': precision_recall_fscore_support(y_true, y_pred, average='macro')[1],
            'F1-score': precision_recall_fscore_support(y_true, y_pred, average='macro')[2],
            'True': y_true, 'Pred': y_pred
        },
        'mlp_metrics': {
            'Accuracy': accuracy_score(y_true_mlp, y_pred_mlp),
            'Precision': precision_recall_fscore_support(y_true_mlp, y_pred_mlp, average='macro')[0],
            'Recall': precision_recall_fscore_support(y_true_mlp, y_pred_mlp, average='macro')[1],
            'F1-score': precision_recall_fscore_support(y_true_mlp, y_pred_mlp, average='macro')[2],
            'True': y_true_mlp, 'Pred': y_pred_mlp
        }
    }

@st.cache_resource
def get_xai_explainer(_ml_pipeline, X_train_proc):
    # Use Random Forest from the pipeline as our explanation backbone (supports TreeExplainer fast calculation)
    rf_model = _ml_pipeline.models['Random Forest']
    return XAIExplainer(rf_model, X_train_proc, _ml_pipeline.feature_names)

# ==========================================
# DATA LOADING & INITIALIZATION
# ==========================================

# Show a loading spinner
with st.spinner("Initializing Research Platform and Synthesizing Cohort logs..."):
    df = load_data()
    ml_pipeline, X_train, X_test, X_train_proc, X_test_proc, y_train, y_test = train_ml_pipeline(df)
    dl_results = train_dl_pipeline(df)
    xai_engine = get_xai_explainer(ml_pipeline, X_train_proc)
    rec_engine = RecommendationEngine()

# ==========================================
# SIDEBAR NAVIGATION & PLATFORM STATS
# ==========================================
st.sidebar.markdown("""
<div style="text-align: center; margin-bottom: 20px;">
    <h2 style="margin: 0; color: #d4af37 !important;">EduPredict AI</h2>
    <span style="font-size: 0.85rem; color: #94a3b8;">Research-Grade Student Analytics</span>
</div>
""", unsafe_allow_html=True)

# Main Navigation
st.sidebar.header("Navigation")
menu_selection = st.sidebar.radio(
    "Select Desk Panel:",
    [
        "📊 Cohort Analytics Desk",
        "👤 Check one student",
        "📂 Check a class"
    ]
)

# Quick stats in sidebar
st.sidebar.markdown("<br><hr>", unsafe_allow_html=True)
advanced = st.sidebar.expander("Advanced")
advanced.markdown(f"**Cohort Size:** {len(df)} Students")
best_model_name = ml_pipeline.compile_leaderboard().iloc[0]['Model Name']
advanced.markdown(f"**Top ML Model:** {best_model_name}")
advanced.markdown(f"**Hybrid DL Accuracy:** {dl_results['hybrid_metrics']['Accuracy']:.2%}")

# ==========================================
# DESK PANEL ROUTING
# ==========================================

# --- PANEL 2: COHORT ANALYTICS DESK ---
if menu_selection == "📊 Cohort Analytics Desk":
    st.title("📊 Cohort Analytics Desk")
    st.markdown("Explore the academic properties and temporal behaviors of our student cohort.")
    
    # Cohort stats metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{df['Attendance_Rate'].mean():.1f}%</div>
            <div class="metric-label">Average Attendance</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{df['Study_Hours_Per_Week'].mean():.1f}h</div>
            <div class="metric-label">Avg Weekly Study Hours</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{df['Quiz_Average'].mean():.1f}/100</div>
            <div class="metric-label">Quiz Average Score</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{(df['Risk_Level'] == 'At Risk').sum()}</div>
            <div class="metric-label">At-Risk Students Count</div>
        </div>
        """, unsafe_allow_html=True)
        
    # Dataset preview
    with st.expander("🔍 View Raw Cohort Dataset (Tabular + Temporal Logs)"):
        st.dataframe(df.head(10), use_container_width=True)
        
    col_a = st.container()
    
    with col_a:
        # Class distribution
        fig_class = px.pie(
            df, names='Risk_Level', 
            title="Class Imbalance: Student Performance Distribution",
            color='Risk_Level',
            color_discrete_map={'At Risk': '#ef4444', 'Average Performer': '#f59e0b', 'High Performer': '#10b981'}
        )
        fig_class.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#e2e8f0'))
        st.plotly_chart(fig_class, use_container_width=True)
        
    with st.expander("Advanced: feature correlations"):
        # Correlation heatmap
        num_cols_corr = ['Attendance_Rate', 'Study_Hours_Per_Week', 'Past_Midterm_Score', 'Quiz_Average', 
                         'LMS_Logins', 'Forum_Posts', 'Assignment_Submission_Delay', 'LMS_Efficiency_Score', 
                         'Consistency_Index', 'Risk_Indication_Index']
        corr_matrix = df[num_cols_corr].corr()
        fig_corr = px.imshow(
            corr_matrix, 
            x=num_cols_corr, 
            y=num_cols_corr, 
            color_continuous_scale='RdBu_r', 
            title="Feature Correlation Matrix"
        )
        fig_corr.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#e2e8f0'))
        st.plotly_chart(fig_corr, use_container_width=True)
        
    st.markdown("<hr>", unsafe_allow_html=True)
    
    # Temporal Student Behavior Analysis
    st.subheader("📈 Temporal Learning Activity (12-Week Logs)")
    
    # We will compute the mean weekly study hours and weekly logins grouped by Risk Level
    weekly_hours_cols = [f'W{i}_Study_Hours' for i in range(1, 13)]
    weekly_logins_cols = [f'W{i}_LMS_Logins' for i in range(1, 13)]
    
    # Group and average
    hours_grouped = df.groupby('Risk_Level')[weekly_hours_cols].mean().T
    logins_grouped = df.groupby('Risk_Level')[weekly_logins_cols].mean().T
    
    hours_grouped.index = [f"Week {i}" for i in range(1, 13)]
    logins_grouped.index = [f"Week {i}" for i in range(1, 13)]
    
    col_t1, col_t2 = st.columns(2)
    
    with col_t1:
        fig_th = go.Figure()
        for c in hours_grouped.columns:
            color_map = {'At Risk': '#ef4444', 'Average Performer': '#f59e0b', 'High Performer': '#10b981'}
            fig_th.add_trace(go.Scatter(
                x=hours_grouped.index, y=hours_grouped[c],
                mode='lines+markers', name=f"{c} (Hours)",
                line=dict(color=color_map.get(c, '#ffffff'), width=3)
            ))
        fig_th.update_layout(
            title="Weekly Study Hours Trend",
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#e2e8f0'),
            xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
            yaxis=dict(gridcolor='rgba(255,255,255,0.05)', title="Avg Study Hours")
        )
        st.plotly_chart(fig_th, use_container_width=True)
        
    with col_t2:
        fig_tl = go.Figure()
        for c in logins_grouped.columns:
            color_map = {'At Risk': '#ef4444', 'Average Performer': '#f59e0b', 'High Performer': '#10b981'}
            fig_tl.add_trace(go.Scatter(
                x=logins_grouped.index, y=logins_grouped[c],
                mode='lines+markers', name=f"{c} (Logins)",
                line=dict(color=color_map.get(c, '#ffffff'), width=3)
            ))
        fig_tl.update_layout(
            title="Weekly LMS Logins Trend",
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#e2e8f0'),
            xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
            yaxis=dict(gridcolor='rgba(255,255,255,0.05)', title="Avg Logins")
        )
        st.plotly_chart(fig_tl, use_container_width=True)

# --- PANEL 6: EARLY WARNING PREDICTOR ---
elif menu_selection == "👤 Check one student":
    st.title("Check one student")
    st.markdown("Select or build a student profile below to run real-time risk assessment, inspect XAI attributions, and compile counseling reports.")
    
    # Provide templates
    profile_template = st.selectbox(
        "Select a Pre-configured Profile Template:",
        [
            "Custom (Build your own)",
            "High Performer Student Profile",
            "Borderline/Average Student Profile",
            "At-Risk Student Profile (Late submissions, low logins)"
        ]
    )
    
    # Set default values based on selected profile
    if profile_template == "High Performer Student Profile":
        def_gender, def_parent, def_ses, def_age = "Female", "Master Degree", "High", 22
        def_att, def_hours, def_mid, def_quiz = 95.0, 18.0, 85.0, 90.0
        def_logins, def_forum, def_access, def_delay = 85, 8, 220, -2.5
        def_w_hours = [15.0]*4 + [18.0]*4 + [20.0]*4
        def_w_logins = [7.0]*12
    elif profile_template == "Borderline/Average Student Profile":
        def_gender, def_parent, def_ses, def_age = "Male", "Associate Degree", "Medium", 20
        def_att, def_hours, def_mid, def_quiz = 78.0, 10.0, 65.0, 68.0
        def_logins, def_forum, def_access, def_delay = 45, 3, 110, 0.5
        def_w_hours = [10.0]*12
        def_w_logins = [4.0]*12
    elif profile_template == "At-Risk Student Profile (Late submissions, low logins)":
        def_gender, def_parent, def_ses, def_age = "Male", "High School", "Low", 23
        def_att, def_hours, def_mid, def_quiz = 55.0, 4.5, 45.0, 50.0
        def_logins, def_forum, def_access, def_delay = 18, 1, 35, 4.2
        # Decreasing trend
        def_w_hours = [8.0, 7.0, 6.5, 5.0, 4.5, 4.0, 3.5, 3.0, 2.5, 2.0, 1.5, 1.0]
        def_w_logins = [2.0, 2.0, 1.5, 1.5, 1.0, 1.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0]
    else:
        def_gender, def_parent, def_ses, def_age = "Female", "Bachelor Degree", "Medium", 21
        def_att, def_hours, def_mid, def_quiz = 85.0, 12.0, 70.0, 75.0
        def_logins, def_forum, def_access, def_delay = 50, 4, 120, 0.0
        def_w_hours = [12.0]*12
        def_w_logins = [5.0]*12

    st.subheader("👤 Student Profile")
    col_profile1, col_profile2, col_profile3 = st.columns(3)
    with col_profile1:
        g_name = st.text_input("Student Name", value="Jane Doe" if def_gender == "Female" else "John Doe")
    with col_profile2:
        g_age = st.number_input("Age", min_value=15, max_value=60, value=def_age, step=1)
    with col_profile3:
        g_gender = st.selectbox("Gender", ["Female", "Male"], index=0 if def_gender == "Female" else 1)

    col_f1, col_f2 = st.columns(2)

    
    with col_f1:
        st.subheader("Academic Features")
        g_att = st.slider("Attendance Rate (%)", 0.0, 100.0, def_att, step=1.0)
        g_mid = st.slider("Midterm Exam Score", 0.0, 100.0, def_mid, step=1.0)
        g_quiz = st.slider("Quiz Average Score", 0.0, 100.0, def_quiz, step=1.0)
        g_hours = st.slider("Target Weekly Study Hours", 0.0, 40.0, def_hours, step=0.5)
        
    with col_f2:
        st.subheader("LMS Features")
        g_logins = st.number_input("LMS Logins", min_value=0, max_value=500, value=def_logins)
        g_delay = st.slider("Assignment Submission Delay (Avg Days)", -7.0, 14.0, def_delay, step=0.5)

    st.subheader("Weekly Study Trend (12 Weeks)")
    st.markdown("Set the weekly study hours for the student (models sequential patterns).")
    
    if st.toggle("Use the same hours for every week", key=f"same_{profile_template}"):
        same = st.number_input("Study hours per week", 0.0, 50.0, float(def_hours), step=0.5, key=f"all_{profile_template}")
        weekly_hours_input = [same] * 12
    else:
        table = st.data_editor(
            pd.DataFrame([def_w_hours], columns=[f"W{i}" for i in range(1, 13)], index=["Hours"]),
            column_config={f"W{i}": st.column_config.NumberColumn(min_value=0.0, max_value=50.0, step=0.5, required=True) for i in range(1, 13)},
            use_container_width=True, key=f"weeks_{profile_template}"
        )
        weekly_hours_input = [float(v) for v in table.iloc[0]]

    # Process inputs when clicked
    trigger_eval = st.button("Predict risk", use_container_width=True)
    
    if trigger_eval or 'eval_completed' in st.session_state:
        st.session_state['eval_completed'] = True
        
        # Derive weekly logins proportionally from weekly study hours to keep CNN-LSTM pipeline functional
        sum_hours = sum(weekly_hours_input)
        if sum_hours > 0:
            weekly_logins_input = [(wh / sum_hours) * g_logins for wh in weekly_hours_input]
        else:
            weekly_logins_input = [g_logins / 12.0] * 12
            
        # Build student dictionary
        student_data = {
            'Gender': g_gender, 'Parental_Education': def_parent, 'Socioeconomic_Status': def_ses, 'Age': g_age,
            'Attendance_Rate': g_att, 'Study_Hours_Per_Week': g_hours, 'Past_Midterm_Score': g_mid, 'Quiz_Average': g_quiz,
            'LMS_Logins': g_logins, 'Forum_Posts': def_forum, 'Resource_Access_Frequency': def_access,
            'Assignment_Submission_Delay': g_delay
        }

        
        for w in range(12):
            student_data[f'W{w+1}_Study_Hours'] = weekly_hours_input[w]
            student_data[f'W{w+1}_LMS_Logins'] = weekly_logins_input[w]
            
        # Apply Feature Engineering
        student_df = pd.DataFrame([student_data])
        generator = StudentDataGenerator()
        student_engineered = generator.engineer_features(student_df)
        
        # 1. Preprocess for traditional ML (expects all columns, including weekly)
        X_inst_proc = ml_pipeline.preprocessor.transform(student_engineered)
        
        # 2. Get predictions from RandomForest (best ML)
        best_ml_model = ml_pipeline.models['Random Forest']
        probs_ml = best_ml_model.predict_proba(X_inst_proc)[0]
        pred_idx_ml = np.argmax(probs_ml)
        
        # 3. Preprocess for Hybrid DL (expects tabular-only, separating sequence)
        weekly_hours_cols = [f'W{i}_Study_Hours' for i in range(1, 13)]
        weekly_logins_cols = [f'W{i}_LMS_Logins' for i in range(1, 13)]
        weekly_cols = weekly_hours_cols + weekly_logins_cols
        
        tab_df_inst = student_engineered.drop(columns=weekly_cols, errors='ignore')
        dl_preprocessor = dl_results['tabular_preprocessor']
        X_inst_proc_dl = dl_preprocessor.transform(tab_df_inst)
        
        # Hybrid prediction sequence formatting
        hours_seq = np.array(weekly_hours_input)
        logins_seq = np.array(weekly_logins_input)
        seq_tensor = np.stack([hours_seq/20.0, logins_seq/30.0], axis=1).astype(np.float32)
        seq_tensor = torch.tensor([seq_tensor], dtype=torch.float32)
        
        tab_tensor = torch.tensor(X_inst_proc_dl, dtype=torch.float32)
        
        hybrid_model = dl_results['hybrid_model']
        hybrid_model.eval()
        with torch.no_grad():
            logits_dl = hybrid_model(tab_tensor, seq_tensor)
            probs_dl = torch.softmax(logits_dl, dim=1).numpy()[0]
            pred_idx_dl = np.argmax(probs_dl)
            
        classes = ['At Risk', 'Average Performer', 'High Performer']
        predicted_class_ml = classes[pred_idx_ml]
        predicted_class_dl = classes[pred_idx_dl]
        
        # Determine risk level and indicator
        if predicted_class_dl == "At Risk":
            risk_label = "HIGH RISK"
            risk_color = "#ef4444"
            risk_indicator = "🔴 High Risk"
            risk_description = "Active academic drop-out risk detected. Immediate pedagogical intervention recommended."
            conf = probs_dl[0] * 100
        elif predicted_class_dl == "Average Performer":
            risk_label = "MODERATE RISK"
            risk_color = "#f59e0b"
            risk_indicator = "🟡 Moderate"
            risk_description = "Monitoring recommended. Student is currently displaying stable baseline behavior."
            conf = probs_dl[1] * 100
        else:
            risk_label = "SAFE"
            risk_color = "#10b981"
            risk_indicator = "🟢 Safe"
            risk_description = "Consistent academic growth. Eligible for advanced learning opportunities or peer mentoring."
            conf = probs_dl[2] * 100

        # Calculate consistency score
        weekly_std = np.std(weekly_hours_input)
        weekly_mean = np.mean(weekly_hours_input)
        consistency_index = 1.0 - (weekly_std / (weekly_mean + 0.1))
        consistency_index = min(1.0, max(0.0, consistency_index))
        consistency_score = consistency_index * 100

        # Student engagement level
        engagement_score = (g_logins/200.0 * 0.4 + g_hours/25.0 * 0.4 + g_quiz/100.0 * 0.2) * 100
        engagement_score = min(100.0, max(0.0, engagement_score))
        if engagement_score > 70:
            engagement_level = "🟢 HIGH"
        elif engagement_score > 40:
            engagement_level = "🟡 MEDIUM"
        else:
            engagement_level = "🔴 LOW"

        # Risk trend slope calculation
        x = np.arange(12)
        y = np.array(weekly_hours_input)
        slope = np.polyfit(x, y, 1)[0] if len(y) == 12 else 0.0
        if slope > 0.15:
            risk_trend = "⬇ Decreasing Risk"
            trend_color = "#10b981"
        elif slope < -0.15:
            risk_trend = "⬆ Increasing Risk"
            trend_color = "#ef4444"
        else:
            risk_trend = "➡ Stable"
            trend_color = "#f59e0b"

        # Probability numbers
        prob_risk = probs_dl[0] * 100
        prob_avg = probs_dl[1] * 100
        prob_high = probs_dl[2] * 100

        # Google Sheets logging trigger
        if trigger_eval:
            success, msg = log_prediction_to_gsheets(
                student_name=g_name,
                student_data=student_data,
                predicted_class_ml=predicted_class_ml,
                predicted_class_dl=predicted_class_dl,
                confidence=conf,
                engagement_level=engagement_level,
                consistency_score=consistency_score
            )
            st.session_state['logging_status'] = (success, msg)



        # Why is student at risk factors
        risk_bullets = []
        if g_att < 80.0:
            risk_bullets.append("Low attendance rate (below recommended 80%).")
        if g_delay > 1.0:
            risk_bullets.append("Delayed assignment submissions (avg delay > 1 day).")
        if g_logins < 40:
            risk_bullets.append("Low LMS platform login frequency.")
        if weekly_std > 3.0:
            risk_bullets.append("Reduced weekly study consistency (high variance in hours).")
        if g_quiz < 65.0 or g_mid < 65.0:
            risk_bullets.append("Underperforming midterm/quiz assessments.")
            
        if not risk_bullets:
            risk_bullets.append("No notable risk factors. Behavior is stable and consistent.")
            
        risk_bullets_html = "".join([f"<li style='margin-bottom: 8px;'>{bullet}</li>" for bullet in risk_bullets])

        # Personalized recommendations list
        rec_bullets = []
        if g_hours < 12.0:
            rec_bullets.append("Increase weekly study hours (aim for at least 12-15 hours).")
        if g_delay > 0.0:
            rec_bullets.append("Reduce assignment submission delays to zero or early submission.")
        if g_logins < 60:
            rec_bullets.append("Improve LMS participation (aim for 60+ logins).")
        if g_att < 85.0:
            rec_bullets.append("Raise attendance rate to at least 85-90%.")
        if g_quiz < 70.0 or g_mid < 70.0:
            rec_bullets.append("Participate in peer study groups to raise exam scores.")
            
        if not rec_bullets:
            rec_bullets.append("Maintain the current excellent learning routine.")
            
        rec_html = "".join([f"<li style='margin-bottom: 8px;'>{bullet}</li>" for bullet in rec_bullets])

        # Run local explainer using LIME to extract dynamic SHAP values
        fig_lime, lime_exp_list = xai_engine.explain_instance_lime(X_inst_proc[0], class_idx=0)

        # Dynamic SHAP Top Factors
        feature_label_map = {
            'Attendance_Rate': 'Attendance Rate',
            'Assignment_Submission_Delay': 'Assignment Submission Delay',
            'LMS_Logins': 'LMS Logins Count',
            'Quiz_Average': 'Quiz Scores Average',
            'Past_Midterm_Score': 'Midterm Exam Score',
            'Study_Hours_Per_Week': 'Study Hours per Week',
            'Consistency_Index': 'Weekly Learning Consistency',
            'LMS_Efficiency_Score': 'LMS Efficiency Score',
            'LMS_Engagement_Rate': 'LMS Engagement Rate'
        }
        
        top_factors = []
        for exp_item in lime_exp_list:
            feat_str = exp_item[0]
            matched_label = None
            for key, val in feature_label_map.items():
                if key in feat_str:
                    matched_label = val
                    break
            if matched_label and matched_label not in top_factors:
                top_factors.append(matched_label)
            if len(top_factors) == 3:
                break
                
        while len(top_factors) < 3:
            top_factors.append("Academic behavior consistency")
            
        top_factors_html = "".join([f"<li style='margin-bottom: 6px;'>{factor}</li>" for factor in top_factors])

        # Build dummy rec_results for report generator compatibility
        engineered_dict = student_engineered.to_dict(orient='records')[0]
        rec_results = {
            'interventions': [
                {
                    'title': item.split("(")[0].strip() if "(" in item else item.split(".")[0].strip(),
                    'priority': 'High' if 'At Risk' in predicted_class_dl else 'Medium',
                    'timeline': 'Immediate' if 'At Risk' in predicted_class_dl else '1-2 Weeks',
                    'action': item
                }
                for item in rec_bullets
            ]
        }

        # Auto-generated line graph of 12-week hours
        fig_weekly = go.Figure()
        fig_weekly.add_trace(go.Scatter(
            x=[f"W{i}" for i in range(1, 13)],
            y=weekly_hours_input,
            mode='lines+markers',
            line=dict(color='#3b82f6', width=3),
            marker=dict(size=8, color='#60a5fa'),
            name="Study Hours"
        ))
        fig_weekly.update_layout(
            title="Weekly Study Hours Trend (12 Weeks)",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#e2e8f0'),
            xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
            yaxis=dict(gridcolor='rgba(255,255,255,0.05)', title="Hours"),
            height=200,
            margin=dict(l=40, r=20, t=30, b=30)
        )

        st.markdown("## 📊 Artificial Intelligence Diagnostics")
        
        # Display Google Sheets connection status if available
        if 'logging_status' in st.session_state:
            success, msg = st.session_state['logging_status']
            if success:
                st.toast(msg, icon="✅")
            else:
                with st.expander("⚠️ Google Sheets Logging Status (Click to expand setup guide)", expanded=False):
                    st.warning(msg)
                    st.markdown("""
                    **How to set up Google Sheets Logging:**
                    1. Go to the [Google Cloud Console](https://console.cloud.google.com/).
                    2. Create a project, enable the **Google Sheets API** and **Google Drive API**.
                    3. Go to **APIs & Services > Credentials** and create a **Service Account**. Generate and download its JSON private key file.
                    4. Create a new Google Sheet in your Google Drive and share it with the service account's email address (giving it **Editor** access).
                    5. Open the folder `.streamlit/secrets.toml` in this project and paste your Service Account credentials and Spreadsheet URL into the placeholders.
                    """)
        
        col_res1, col_res2 = st.columns(2)

        
        with col_res1:
            # 1. Prediction summary card
            st.markdown(f"""
            <div class="glass-card" style="padding: 20px; margin-bottom: 16px;">
                <h3 style="margin-top: 0; color: #ffffff; font-size: 1.1rem; border-bottom: 1px solid rgba(212, 175, 55, 0.4); padding-bottom: 6px;">🎯 Prediction Summary</h3>
                <div style="display: flex; justify-content: space-between; margin-top: 10px;">
                    <span style="color: #94a3b8;">Risk Level Prediction:</span>
                    <strong style="color: {risk_color};">{risk_indicator}</strong>
                </div>
                <div style="display: flex; justify-content: space-between; margin-top: 8px;">
                    <span style="color: #94a3b8;">Confidence Score:</span>
                    <strong style="color: #ffffff;">{conf:.1f}%</strong>
                </div>
                <div style="display: flex; justify-content: space-between; margin-top: 8px;">
                    <span style="color: #94a3b8;">Risk Trend:</span>
                    <strong style="color: {trend_color};">{risk_trend}</strong>
                </div>
                <div style="display: flex; justify-content: space-between; margin-top: 8px;">
                    <span style="color: #94a3b8;">Engagement Level:</span>
                    <strong style="color: #ffffff;">{engagement_level}</strong>
                </div>
                <div style="display: flex; justify-content: space-between; margin-top: 8px;">
                    <span style="color: #94a3b8;">Consistency Score:</span>
                    <strong style="color: #d4af37;">{consistency_score:.0f}%</strong>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # 8. Probability Scores progress bars
            st.markdown(f"""
            <div class="glass-card" style="padding: 20px; margin-bottom: 16px;">
                <h3 style="margin-top: 0; color: #ffffff; font-size: 1.1rem; border-bottom: 1px solid rgba(212, 175, 55, 0.4); padding-bottom: 6px;">📊 Category Probabilities</h3>
                <div style="margin-top: 10px;">
                    <div style="display: flex; justify-content: space-between; font-size: 0.85rem; color: #cbd5e1; margin-bottom: 2px;">
                        <span>At Risk</span>
                        <span>{prob_risk:.1f}%</span>
                    </div>
                    <div style="background-color: rgba(255, 255, 255, 0.1); height: 6px; border-radius: 3px;">
                        <div style="background-color: #ef4444; width: {prob_risk}%; height: 6px; border-radius: 3px;"></div>
                    </div>
                </div>
                <div style="margin-top: 10px;">
                    <div style="display: flex; justify-content: space-between; font-size: 0.85rem; color: #cbd5e1; margin-bottom: 2px;">
                        <span>Average Performer</span>
                        <span>{prob_avg:.1f}%</span>
                    </div>
                    <div style="background-color: rgba(255, 255, 255, 0.1); height: 6px; border-radius: 3px;">
                        <div style="background-color: #f59e0b; width: {prob_avg}%; height: 6px; border-radius: 3px;"></div>
                    </div>
                </div>
                <div style="margin-top: 10px;">
                    <div style="display: flex; justify-content: space-between; font-size: 0.85rem; color: #cbd5e1; margin-bottom: 2px;">
                        <span>High Performer</span>
                        <span>{prob_high:.1f}%</span>
                    </div>
                    <div style="background-color: rgba(255, 255, 255, 0.1); height: 6px; border-radius: 3px;">
                        <div style="background-color: #10b981; width: {prob_high}%; height: 6px; border-radius: 3px;"></div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col_res2:
            # 2 & 9. Why is Student at Risk & SHAP top factors
            st.markdown(f"""
            <div class="glass-card" style="padding: 20px; margin-bottom: 16px;">
                <h3 style="margin-top: 0; color: #ffffff; font-size: 1.1rem; border-bottom: 1px solid rgba(212, 175, 55, 0.4); padding-bottom: 6px;">🔍 Diagnostics (Why is student at risk?)</h3>
                <strong style="color: #ef4444; font-size: 0.85rem; text-transform: uppercase;">Main Risk Factors:</strong>
                <ul style="color: #cbd5e1; font-size: 0.9rem; padding-left: 15px; margin-top: 5px; margin-bottom: 12px;">
                    {risk_bullets_html}
                </ul>
                <strong style="color: #d4af37; font-size: 0.85rem; text-transform: uppercase;">Main factors the model looked at:</strong>
                <ol style="color: #cbd5e1; font-size: 0.9rem; padding-left: 15px; margin-top: 5px; margin-bottom: 0;">
                    {top_factors_html}
                </ol>
            </div>
            """, unsafe_allow_html=True)
            
            # 3. Personalized Recommendations
            st.markdown(f"""
            <div class="glass-card" style="padding: 20px; margin-bottom: 16px;">
                <h3 style="margin-top: 0; color: #ffffff; font-size: 1.1rem; border-bottom: 1px solid rgba(212, 175, 55, 0.4); padding-bottom: 6px;">📋 Recommended Actions</h3>
                <ul style="color: #cbd5e1; font-size: 0.9rem; padding-left: 15px; margin-top: 8px; margin-bottom: 0;">
                    {rec_html}
                </ul>
            </div>
            """, unsafe_allow_html=True)

        col_xai = st.container()
        
        # Customize LIME plot layout to fit clean SHAP style
        fig_lime.update_layout(
            title="🔍 Detailed SHAP/LIME Feature Contribution to Risk Score",
            xaxis_title="Contribution Weight (Positive = Increases Risk, Negative = Protects)",
            yaxis_title="",
            height=300,
            margin=dict(l=150, r=20, t=40, b=40)
        )
        
        with col_xai:
            st.plotly_chart(fig_weekly, use_container_width=True)
            with st.expander("Advanced: how each factor affected the result"):
                st.plotly_chart(fig_lime, use_container_width=True)
                
        # Download Academic Report Trigger
        st.markdown("<hr>", unsafe_allow_html=True)
        st.subheader("📥 Report Generation & Exports")
        
        html_report = AcademicReportGenerator.generate_html_report(
            student_id="999",
            features=engineered_dict,
            prediction=predicted_class_dl,
            probabilities=probs_dl,
            explanation_list=lime_exp_list,
            recommendations=rec_results
        )
        
        md_report = AcademicReportGenerator.generate_markdown_report(
            student_id="999",
            features=engineered_dict,
            prediction=predicted_class_dl,
            probabilities=probs_dl,
            recommendations=rec_results
        )
        
        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            st.download_button(
                label="📄 Download printable report",
                data=html_report,
                file_name=f"Student_999_Academic_Assessment.html",
                mime="text/html",
                use_container_width=True
            )
        with btn_col2:
            st.download_button(
                label="📝 Download text summary",
                data=md_report,
                file_name=f"Student_999_Report.md",
                mime="text/plain",
                use_container_width=True
            )

# --- PANEL: BULK CSV PREDICTOR ---
elif menu_selection == "📂 Check a class":
    render_bulk_panel(
        dl_results['hybrid_model'],
        dl_results['tabular_preprocessor'],
        sorted(df['Parental_Education'].dropna().unique())
    )