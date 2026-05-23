import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
from lime import lime_tabular

class XAIExplainer:
    """
    Explainable AI (XAI) wrapper containing SHAP and LIME methods.
    Converts raw explanation vectors into dark-themed, glassmorphic Plotly charts.
    """
    def __init__(self, model, X_train, feature_names, class_names=None):
        self.model = model
        self.X_train = X_train
        self.feature_names = feature_names
        self.class_names = class_names if class_names else ['At Risk', 'Average Performer', 'High Performer']
        
        # Initialize SHAP explainer
        # Using Random Forest / Gradient Boosting with TreeExplainer
        try:
            self.shap_explainer = shap.TreeExplainer(self.model)
        except Exception:
            # Fallback if model is not tree-based
            self.shap_explainer = shap.KernelExplainer(self.model.predict_proba, shap.sample(self.X_train, 30))

        # Initialize LIME explainer
        self.lime_explainer = lime_tabular.LimeTabularExplainer(
            training_data=self.X_train,
            feature_names=self.feature_names,
            class_names=self.class_names,
            mode='classification',
            random_state=42
        )

    def get_shap_global_plot(self, X_eval, class_idx=0):
        """
        Generates a global feature importance plot using mean absolute SHAP values,
        custom-rendered with Plotly to fit the dark futuristic dashboard theme.
        """
        # Calculate SHAP values
        shap_values = self.shap_explainer.shap_values(X_eval)
        
        # In multiclass, shap_values can be a list of arrays (one per class) or a 3D array
        if isinstance(shap_values, list):
            # TreeExplainer for scikit-learn RF returns a list of length 3
            # Index class_idx represents the target class (e.g. 0 = At Risk)
            class_shap = shap_values[class_idx]
        elif len(shap_values.shape) == 3:
            # For some versions/XGBoost, shape is (samples, features, classes) or similar
            # Let's handle different shapes robustly
            class_shap = shap_values[:, :, class_idx]
        else:
            class_shap = shap_values
            
        mean_abs_shap = np.abs(class_shap).mean(axis=0)
        
        # Create a DataFrame
        importance_df = pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': mean_abs_shap
        }).sort_values(by='Importance', ascending=True)
        
        # Take top 12 features for clean visualization
        importance_df = importance_df.tail(12)
        
        # Render Plotly bar chart
        fig = go.Figure()
        fig.add_trace(go.Bar(
            y=importance_df['Feature'],
            x=importance_df['Importance'],
            orientation='h',
            marker=dict(
                color=importance_df['Importance'],
                colorscale='Viridis',
                line=dict(color='rgba(255, 255, 255, 0.1)', width=1)
            )
        ))
        
        fig.update_layout(
            title=f"Global Feature Importance: Explaining '{self.class_names[class_idx]}'",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#e2e8f0'),
            xaxis=dict(gridcolor='rgba(255,255,255,0.05)', title="Mean |SHAP Value| (Impact on Model output)"),
            yaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
            margin=dict(l=150, r=20, t=50, b=50),
            height=400
        )
        return fig, shap_values

    def get_shap_local_plot(self, instance, shap_values_single, class_idx=0):
        """
        Creates a waterfall/bar-like Plotly explanation for a single student instance.
        """
        if isinstance(shap_values_single, list):
            class_single = shap_values_single[class_idx]
        elif len(shap_values_single.shape) == 2:
            class_single = shap_values_single[:, class_idx]
        else:
            class_single = shap_values_single
            
        # Get indices of top contributing features (excluding weekly sequences for brevity if possible,
        # or keeping top contributors)
        # Sort by magnitude of contribution
        sorted_indices = np.argsort(np.abs(class_single))[::-1]
        
        features_to_plot = []
        contributions = []
        
        # Show top 8 features
        for idx in sorted_indices[:8]:
            features_to_plot.append(self.feature_names[idx])
            contributions.append(class_single[idx])
            
        features_to_plot = features_to_plot[::-1]
        contributions = contributions[::-1]
        
        # Colors: Green for pushing score up (making Risk/Performer more likely), Red for pushing down
        colors = ['#10b981' if val >= 0 else '#ef4444' for val in contributions]
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            y=features_to_plot,
            x=contributions,
            orientation='h',
            marker=dict(
                color=colors,
                line=dict(color='rgba(255, 255, 255, 0.1)', width=1)
            )
        ))
        
        fig.update_layout(
            title=f"Local SHAP Impact on Class: '{self.class_names[class_idx]}'",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#e2e8f0'),
            xaxis=dict(gridcolor='rgba(255,255,255,0.05)', title="SHAP Value (Positive = Pushes towards class)"),
            yaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
            margin=dict(l=150, r=20, t=50, b=50),
            height=350
        )
        return fig

    def get_lime_local_plot(self, raw_instance_df, predict_fn, class_idx=0):
        """
        Explains a single prediction using LIME and converts it to a Plotly figure.
        """
        # Ensure raw_instance is a 1D array matching X_train's columns (preprocessed)
        # Note: LIME explainer runs on preprocessed data. So we transform first.
        # Let's get the 1D preprocessed feature array
        proc_instance = self.model.predict_proba # Wait, LIME takes the preprocessed input
        
        # Since self.lime_explainer was trained on X_train (which was passed as preprocessed),
        # the instance passed to explain_instance must be preprocessed as well.
        # Let's ensure instance is preprocessed.
        
        # Since raw_instance_df is a 1-row DataFrame, we preprocess it
        # We need the preprocessed numpy array
        # Let's do that
        preprocessed_instance = self.X_train[0] # Fallback placeholder structure
        
        # In practice: we will pass the preprocessed numpy array of the instance.
        # Let's write the code to take the preprocessed array.
        
        # Wait, let's look at how LIME explain_instance works:
        # explain_instance(data_row, predict_fn, num_features=10, labels=(class_idx,))
        pass

    def explain_instance_lime(self, preprocessed_instance, class_idx=0):
        """
        Generates local explanation using LIME for a preprocessed instance.
        """
        # explain instance
        exp = self.lime_explainer.explain_instance(
            data_row=preprocessed_instance,
            predict_fn=self.model.predict_proba,
            num_features=8,
            labels=(class_idx,)
        )
        
        # Extract features and weights
        exp_list = exp.as_list(label=class_idx)
        
        features = [item[0] for item in exp_list]
        weights = [item[1] for item in exp_list]
        
        # Reverse to have largest magnitude at the top
        features = features[::-1]
        weights = weights[::-1]
        
        colors = ['#10b981' if w >= 0 else '#ef4444' for w in weights]
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            y=features,
            x=weights,
            orientation='h',
            marker=dict(
                color=colors,
                line=dict(color='rgba(255, 255, 255, 0.1)', width=1)
            )
        ))
        
        fig.update_layout(
            title=f"LIME local explanation for Class: '{self.class_names[class_idx]}'",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#e2e8f0'),
            xaxis=dict(gridcolor='rgba(255,255,255,0.05)', title="Feature Weight (Positive = Increases class probability)"),
            yaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
            margin=dict(l=180, r=20, t=50, b=50),
            height=350
        )
        
        return fig, exp_list
