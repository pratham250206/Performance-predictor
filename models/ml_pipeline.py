import pandas as pd
import numpy as np
import time
import pickle
import os
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix

# Individual Model Imports
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

class MLPipeline:
    """
    Automated Machine Learning (AutoML) pipeline for training, evaluating,
    and comparing 7 traditional ML models on student performance risk prediction.
    """
    def __init__(self, data=None):
        self.data = data
        self.models = {}
        self.metrics = {}
        self.preprocessor = None
        self.label_encoder = LabelEncoder()
        
        # Define features
        self.cat_cols = ['Gender', 'Parental_Education', 'Socioeconomic_Status']
        # Target column
        self.target_col = 'Risk_Level'
        
        # Mapping labels explicitly
        # 0 = At Risk, 1 = Average Performer, 2 = High Performer
        self.label_mapping = {'At Risk': 0, 'Average Performer': 1, 'High Performer': 2}
        self.inverse_label_mapping = {0: 'At Risk', 1: 'Average Performer', 2: 'High Performer'}

    def preprocess_data(self):
        if self.data is None:
            raise ValueError("No data provided to pipeline.")
            
        df = self.data.copy()
        
        # Map target labels
        df[self.target_col] = df[self.target_col].map(self.label_mapping)
        
        X = df.drop(columns=[self.target_col])
        y = df[self.target_col].values
        
        # Categorical and numerical column separation
        num_cols = [col for col in X.columns if col not in self.cat_cols]
        
        # Set up standard preprocessor
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), num_cols),
                ('cat', OneHotEncoder(handle_unknown='ignore'), self.cat_cols)
            ]
        )
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Fit and transform
        X_train_proc = self.preprocessor.fit_transform(X_train)
        X_test_proc = self.preprocessor.transform(X_test)
        
        # Capture preprocessed feature names
        try:
            ohe = self.preprocessor.named_transformers_['cat']
            cat_features = list(ohe.get_feature_names_out(self.cat_cols))
            self.feature_names = num_cols + cat_features
        except:
            self.feature_names = [f"f{i}" for i in range(X_train_proc.shape[1])]
            
        return X_train, X_test, X_train_proc, X_test_proc, y_train, y_test

    def train_models(self, X_train_proc, X_test_proc, y_train, y_test):
        # Define the 7 traditional models
        raw_classifiers = {
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'Decision Tree': DecisionTreeClassifier(random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Gradient Boosting (XGBoost)': XGBClassifier(n_estimators=100, random_state=42, eval_metric='mlogloss'),
            'Support Vector Machine': SVC(probability=True, random_state=42),
            'Naive Bayes': GaussianNB(),
            'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5)
        }
        
        for name, clf in raw_classifiers.items():
            start_time = time.time()
            clf.fit(X_train_proc, y_train)
            train_time = time.time() - start_time
            
            # Predict
            y_pred = clf.predict(X_test_proc)
            y_proba = clf.predict_proba(X_test_proc)
            
            # Evaluate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='macro')
            
            # Multiclass ROC-AUC (One-vs-Rest)
            try:
                roc_auc = roc_auc_score(y_test, y_proba, multi_class='ovr', average='macro')
            except ValueError:
                roc_auc = 0.5
                
            conf_matrix = confusion_matrix(y_test, y_pred)
            
            # Cache the models and metrics
            self.models[name] = clf
            self.metrics[name] = {
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1-score': f1,
                'ROC-AUC': roc_auc,
                'Confusion Matrix': conf_matrix,
                'Training Time (s)': train_time
            }

    def compile_leaderboard(self):
        """
        Creates a clean AutoML leaderboard DataFrame sorted by F1-score.
        """
        leaderboard_data = []
        for name, m in self.metrics.items():
            leaderboard_data.append({
                'Model Name': name,
                'Accuracy': m['Accuracy'],
                'Precision': m['Precision'],
                'Recall': m['Recall'],
                'F1-score': m['F1-score'],
                'ROC-AUC': m['ROC-AUC'],
                'Training Time (s)': m['Training Time (s)']
            })
            
        leaderboard_df = pd.DataFrame(leaderboard_data)
        leaderboard_df = leaderboard_df.sort_values(by='F1-score', ascending=False).reset_index(drop=True)
        return leaderboard_df

    def get_interpretability_data(self):
        """
        Returns data representing the accuracy vs interpretability tradeoff
        for visualization purposes.
        """
        # Subjective but widely accepted research ranking: 10 = High, 1 = Low
        interpretability_scores = {
            'Logistic Regression': 9.5,
            'Decision Tree': 9.0,
            'Naive Bayes': 8.0,
            'K-Nearest Neighbors': 7.0,
            'Random Forest': 5.0,
            'Gradient Boosting (XGBoost)': 4.0,
            'Support Vector Machine': 3.0,
            'Hybrid Neural Network (CNN-LSTM)': 1.0 # Added for final research analysis
        }
        
        data = []
        for name, score in interpretability_scores.items():
            if name in self.metrics:
                data.append({
                    'Model': name,
                    'Interpretability Score (1-10)': score,
                    'Accuracy': self.metrics[name]['Accuracy'],
                    'F1-score': self.metrics[name]['F1-score'],
                    'Type': 'Machine Learning'
                })
        return pd.DataFrame(data)

    def save_pipeline(self, folder_path='models/saved'):
        os.makedirs(folder_path, exist_ok=True)
        # Save preprocessor
        with open(os.path.join(folder_path, 'preprocessor.pkl'), 'wb') as f:
            pickle.dump(self.preprocessor, f)
        # Save models
        for name, clf in self.models.items():
            filename = name.lower().replace(' ', '_').replace('(', '').replace(')', '') + '.pkl'
            with open(os.path.join(folder_path, filename), 'wb') as f:
                pickle.dump(clf, f)
        # Save feature names
        with open(os.path.join(folder_path, 'feature_names.pkl'), 'wb') as f:
            pickle.dump(self.feature_names, f)

    def load_pipeline(self, folder_path='models/saved'):
        if not os.path.exists(folder_path):
            return False
            
        with open(os.path.join(folder_path, 'preprocessor.pkl'), 'rb') as f:
            self.preprocessor = pickle.load(f)
            
        with open(os.path.join(folder_path, 'feature_names.pkl'), 'rb') as f:
            self.feature_names = pickle.load(f)
            
        # List files to load models
        files = os.listdir(folder_path)
        for file in files:
            if file.endswith('.pkl') and file != 'preprocessor.pkl' and file != 'feature_names.pkl':
                name_key = file.replace('.pkl', '').replace('_', ' ')
                # Re-map clean names back
                if 'logistic regression' in name_key:
                    name = 'Logistic Regression'
                elif 'decision tree' in name_key:
                    name = 'Decision Tree'
                elif 'random forest' in name_key:
                    name = 'Random Forest'
                elif 'xgboost' in name_key:
                    name = 'Gradient Boosting (XGBoost)'
                elif 'support vector' in name_key or 'svm' in name_key or 'svc' in name_key:
                    name = 'Support Vector Machine'
                elif 'naive bayes' in name_key:
                    name = 'Naive Bayes'
                elif 'neighbors' in name_key or 'knn' in name_key:
                    name = 'K-Nearest Neighbors'
                else:
                    name = name_key.title()
                    
                with open(os.path.join(folder_path, file), 'rb') as f:
                    self.models[name] = pickle.load(f)
        return True

if __name__ == '__main__':
    from data.student_data_generator import StudentDataGenerator
    gen = StudentDataGenerator()
    data = gen.get_processed_dataset(500)
    pipeline = MLPipeline(data)
    X_train, X_test, X_train_proc, X_test_proc, y_train, y_test = pipeline.preprocess_data()
    pipeline.train_models(X_train_proc, X_test_proc, y_train, y_test)
    leaderboard = pipeline.compile_leaderboard()
    print("AutoML Leaderboard:")
    print(leaderboard)
