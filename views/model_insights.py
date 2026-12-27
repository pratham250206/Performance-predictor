"""Page 9: Model Insights — showcases verified Phase 3 Production Ensemble & independent 20k results."""

from typing import Any, Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.cards import (
    render_banner,
    render_kpi_card,
    render_section_header,
)
from components.charts import (
    plot_confusion_matrix,
    plot_model_leaderboard,
    restyle_xai_figure,
    style_plotly_fig,
)
from components.layout import render_model_init_panel
from components.theme import get_theme_tokens
from config.settings import MODEL_METRIC_DESCRIPTIONS, RISK_CLASSES
from services.model_service import get_cached_xai_explainer, get_phase3_production_metrics, load_model_bundle


def render(df: pd.DataFrame, model_status: Dict[str, Any]) -> None:
    p3_meta = get_phase3_production_metrics()

    if not p3_meta and not model_status.get("ml_ready") and not model_status.get("dl_ready"):
        render_model_init_panel(context_label="Model Insights", key_prefix="mi_init")
        return

    if p3_meta:
        wm = p3_meta["winner_independent_metrics"]
        bo = p3_meta["bayes_oracle_independent_20k"]
        ci = p3_meta["winner_bootstrap_95ci"]
        ens_cfg = p3_meta["ensemble_config"]

        render_banner(
            "Production model: Phase 3 Weighted Blend (ML+DL, Feature Set F, Calibrated T="
            f"{ens_cfg['temperature_scaling_T']:.4f}). All metrics below were computed on a fresh, untouched "
            "20,000-row synthetic test cohort (seed=202612). Visiting this page never triggers training.",
            tone="blue",
        )

        # KPI Strip (actual Phase 3 independent 20k results vs Bayes theoretical ceiling)
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card("Production Model", "Weighted Blend", "ML + DL · < 5 MB footprint", "green")
        with k2:
            render_kpi_card(
                "Ind. Test Macro F1",
                f"{wm['macro_f1'] * 100:.2f}%",
                f"95% CI [{ci['macro_f1_95ci'][0]*100:.1f}–{ci['macro_f1_95ci'][1]*100:.1f}%] · Bayes {bo['macro_f1']*100:.2f}%",
                "blue",
            )
        with k3:
            render_kpi_card(
                "Ind. Test Accuracy",
                f"{wm['accuracy'] * 100:.2f}%",
                f"Bayes Ceiling {bo['accuracy']*100:.2f}%",
                "blue",
            )
        with k4:
            render_kpi_card(
                "ROC-AUC (OvR Macro)",
                f"{wm['roc_auc_ovr_macro']:.4f}",
                f"Log Loss {wm['log_loss']:.4f} (Bayes {bo['log_loss']:.4f})",
                "green",
            )

        with st.expander("Why ~74.8% Macro F1? Theoretical Ceiling & Scientific Integrity", expanded=False):
            st.markdown(
                f"- **Synthetic dataset noise:** The frozen Phase 2 generator (`50,000` training+val records, seed `42`) applies irreducible Gaussian noise (`σ = 8.5`) to the underlying utility score; `66.4%` of students sit within 1σ of a class boundary.\n"
                f"- **Exact Bayes-Optimal Ceiling (20k Independent Cohort):** Accuracy **`{bo['accuracy']*100:.2f}%`**, Macro F1 **`{bo['macro_f1']*100:.2f}%`**, ROC-AUC **`{bo['roc_auc_ovr_macro']:.4f}`**, Log Loss **`{bo['log_loss']:.4f}`**. No algorithm can systematically exceed this on unseen data without altering the target definition.\n"
                f"- **Excluded Leakage Feature:** `Risk_Indication_Index` is strictly excluded from all training matrices.\n"
                f"- **Attribution Caution:** SHAP and LIME values show statistical associations used by the model — not causal effects."
            )
            for name, desc in MODEL_METRIC_DESCRIPTIONS.items():
                st.markdown(f"- **{name}:** {desc}")

        tabs = st.tabs([
            "Independent 20k Leaderboard",
            "Per-Class & Confusion Matrix",
            "Ensemble Weights & Features",
            "SHAP & LIME (Phase 3 XGBoost)",
            "Historical Phase 2 Comparison",
            "Model Controls",
        ])

        # Tab 1: Complete 20k Independent Test Leaderboard
        with tabs[0]:
            rows = []
            for name, m in p3_meta["all_independent_metrics"].items():
                rows.append({
                    "Model Name": name,
                    "Accuracy": m["accuracy"],
                    "Macro Precision": m["macro_precision"],
                    "Macro Recall": m["macro_recall"],
                    "Macro F1": m["macro_f1"],
                    "Weighted F1": m["weighted_f1"],
                    "ROC-AUC": m["roc_auc_ovr_macro"],
                    "Log Loss": m["log_loss"],
                    "F1-score": m["macro_f1"],
                })
            lb_df = pd.DataFrame(rows).sort_values("Macro F1", ascending=False).reset_index(drop=True)
            metric_pick = st.selectbox("Chart metric (20k Independent Cohort)", ["Macro F1", "Accuracy", "Weighted F1", "Macro Precision", "Macro Recall"], key="mi_p3_metric")
            st.plotly_chart(plot_model_leaderboard(lb_df[lb_df["Model Name"] != "Bayes Oracle (Ceiling)"], metric=metric_pick), width="stretch")

            disp = lb_df.drop(columns=["F1-score"]).copy()
            for col in ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "Weighted F1"]:
                disp[col] = disp[col].apply(lambda v: f"{v * 100:.2f}%")
            disp["ROC-AUC"] = disp["ROC-AUC"].apply(lambda v: f"{v:.4f}")
            disp["Log Loss"] = disp["Log Loss"].apply(lambda v: f"{v:.4f}")
            st.dataframe(disp, width="stretch", hide_index=True)

        # Tab 2: Winner Confusion Matrix & Per-Class Breakdown
        with tabs[1]:
            c1, c2 = st.columns([1.1, 1])
            with c1:
                st.plotly_chart(
                    plot_confusion_matrix(p3_meta["confusion_matrix_winner"], title="Weighted Blend (ML+DL) — 20k Independent Test"),
                    width="stretch",
                )
                st.caption("Only 26 out of 20,000 students (0.13%) were severely misclassified between At Risk and High Performer.")
            with c2:
                st.markdown("**Per-Class Metrics (20,000 Unseen Rows)**")
                pc_rows = [
                    {
                        "Class": cn,
                        "Precision": f"{pcm['precision'] * 100:.2f}%",
                        "Recall": f"{pcm['recall'] * 100:.2f}%",
                        "F1-Score": f"{pcm['f1'] * 100:.2f}%",
                        "ROC-AUC": f"{wm['roc_auc_per_class'][cn]:.4f}",
                        "Support": f"{pcm['support']:,}",
                    }
                    for cn, pcm in wm["per_class"].items()
                ]
                st.dataframe(pd.DataFrame(pc_rows), width="stretch", hide_index=True)
                st.caption(
                    f"Additional metrics — Balanced Accuracy: **{wm['balanced_accuracy']*100:.2f}%** · "
                    f"Cohen's Kappa: **{wm['cohen_kappa']:.4f}** · MCC: **{wm['mcc']:.4f}**"
                )

        # Tab 3: Ensemble Weights & XGBoost Feature Importance
        with tabs[2]:
            ec1, ec2 = st.columns(2)
            with ec1:
                w_items = sorted(
                    [(k, v) for k, v in ens_cfg["blend_weights"].items() if v > 0.0],
                    key=lambda kv: kv[1],
                )
                t = get_theme_tokens()
                fig_w = go.Figure(go.Bar(
                    y=[k for k, _ in w_items],
                    x=[v * 100 for _, v in w_items],
                    orientation="h",
                    marker=dict(color=t["primary"]),
                    text=[f"{v * 100:.1f}%" for _, v in w_items],
                    textposition="outside",
                ))
                style_plotly_fig(fig_w, title="Production Blend Weights (Tuned on 5k dl_val)", height=320)
                fig_w.update_layout(xaxis_title="Weight (%)", margin=dict(l=160, r=44, t=44, b=36))
                st.plotly_chart(fig_w, width="stretch")
                st.caption(f"Temperature scaling parameter: **T = {ens_cfg['temperature_scaling_T']:.4f}**")

            with ec2:
                fi = (p3_meta.get("feature_importance") or [])[:15][::-1]
                if fi:
                    t = get_theme_tokens()
                    fig_fi = go.Figure(go.Bar(
                        y=[x["feature"] for x in fi],
                        x=[x["importance"] for x in fi],
                        orientation="h",
                        marker=dict(color=t["primary"]),
                    ))
                    style_plotly_fig(fig_fi, title="Top 15 Features (Phase 3 XGBoost, Set F)", height=380)
                    fig_fi.update_layout(xaxis_title="Feature Importance", margin=dict(l=170, r=20, t=44, b=36))
                    st.plotly_chart(fig_fi, width="stretch")

        # Tab 4: On-Demand SHAP & LIME on ACTUAL Phase 3 XGBoost Member
        with tabs[3]:
            render_section_header(
                "Explainable AI Diagnostics (On Demand)",
                "Anchored directly to the actual Phase 3 XGBoost ensemble member on Feature Set F (76 engineered features). Attributions reflect statistical associations, not causation.",
            )
            bundle = load_model_bundle(include_legacy=False)
            if not bundle.get("phase3_ready") or bundle.get("X_test_proc") is None:
                st.info("XAI background arrays unavailable.")
            else:
                e1, e2 = st.columns(2)
                with e1:
                    with st.container(border=True):
                        st.markdown("**Global Feature Importance (SHAP)**")
                        shap_class = st.selectbox("Target class", RISK_CLASSES, index=0, key="mi_p3_shap_cls")
                        sample_n = st.slider("Held-out sample size", 20, min(150, len(bundle["X_test_proc"])), 50, key="mi_p3_shap_n")
                        if st.button("Compute Global SHAP Plot", key="mi_p3_shap_btn", type="primary", width="stretch"):
                            with st.spinner("Computing SHAP values on Phase 3 XGBoost..."):
                                explainer = get_cached_xai_explainer("phase3_xgb")
                                fig, _ = explainer.get_shap_global_plot(bundle["X_test_proc"][:sample_n], class_idx=RISK_CLASSES.index(shap_class))
                                st.session_state["mi_p3_shap_fig"] = restyle_xai_figure(fig, title=f"Global SHAP — '{shap_class}' (Phase 3 XGBoost)", height=400)
                        if "mi_p3_shap_fig" in st.session_state:
                            st.plotly_chart(st.session_state["mi_p3_shap_fig"], width="stretch")
                with e2:
                    with st.container(border=True):
                        st.markdown("**Individual Explanation (LIME)**")
                        lime_idx = st.number_input("Test sample index", 0, len(bundle["X_test_proc"]) - 1, 0, key="mi_p3_lime_idx")
                        lime_class = st.selectbox("Class to explain", RISK_CLASSES, index=0, key="mi_p3_lime_cls")
                        if st.button("Compute LIME Explanation", key="mi_p3_lime_btn", width="stretch"):
                            with st.spinner("Running LIME on Phase 3 XGBoost..."):
                                explainer = get_cached_xai_explainer("phase3_xgb")
                                fig, _ = explainer.explain_instance_lime(bundle["X_test_proc"][int(lime_idx)], class_idx=RISK_CLASSES.index(lime_class))
                                st.session_state["mi_p3_lime_fig"] = restyle_xai_figure(fig, title=f"LIME (Row {int(lime_idx)}) — '{lime_class}'", height=400)
                        if "mi_p3_lime_fig" in st.session_state:
                            st.plotly_chart(st.session_state["mi_p3_lime_fig"], width="stretch")

        # Tab 5: Historical Phase 2 Test Comparison (clearly labeled as historical benchmark)
        with tabs[4]:
            st.caption("Historical comparison on the **10,000-row Phase 2 test set (seed=42)** showing the gain from Feature Set F + Phase 3 optimization.")
            p2_rows = []
            for name, m in p3_meta["all_phase2_test_metrics"].items():
                p2_rows.append({
                    "Model": name,
                    "Accuracy": f"{m['accuracy']*100:.2f}%",
                    "Macro F1": f"{m['macro_f1']*100:.2f}%",
                    "ROC-AUC": f"{m['roc_auc_ovr_macro']:.4f}",
                    "Log Loss": f"{m['log_loss']:.4f}",
                })
            p2_rows.append({
                "Model": "Phase 2 Best: Hybrid CNN-LSTM (Original 39 features)",
                "Accuracy": "73.77%",
                "Macro F1": "73.83%",
                "ROC-AUC": "0.8913",
                "Log Loss": "0.5809 (val)",
            })
            st.dataframe(pd.DataFrame(p2_rows), width="stretch", hide_index=True)

        # Tab 6: Model Controls
        with tabs[5]:
            st.info("Phase 2 rollback backup is preserved safely at `backups/saved_phase2_backup/`. Phase 1 backup is at `backups/saved_phase1_backup/`.")
            render_model_init_panel(context_label="Legacy Retraining (Optional)", key_prefix="mi_p3_ctrl")
        return

    # Fallback view when only legacy models exist
    render_banner("Phase 3 ensemble artifacts not found; showing legacy model controls.", tone="amber")
    render_model_init_panel(context_label="Model Insights", key_prefix="mi_leg_ctrl")
