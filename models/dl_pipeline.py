import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import os
import pickle
import time
from sklearn.preprocessing import StandardScaler

class StudentDataset(Dataset):
    """
    Custom PyTorch Dataset to separate tabular features and weekly temporal sequences.
    """
    def __init__(self, df, preprocessor, is_train=True, label_mapping=None):
        self.df = df.copy()
        self.preprocessor = preprocessor
        
        # 1. Target Label Extraction
        if label_mapping is None:
            label_mapping = {'At Risk': 0, 'Average Performer': 1, 'High Performer': 2}
        
        self.y = self.df['Risk_Level'].map(label_mapping).values
        
        # 2. Extract Temporal Sequences (12 weeks of Study Hours & LMS Logins)
        weekly_hours_cols = [f'W{i}_Study_Hours' for i in range(1, 13)]
        weekly_logins_cols = [f'W{i}_LMS_Logins' for i in range(1, 13)]
        
        # Extract sequences as arrays of shape (N, 12)
        hours_seq = self.df[weekly_hours_cols].values
        logins_seq = self.df[weekly_logins_cols].values
        
        # Combine into shape (N, 12, 2)
        # Channel 0: Hours, Channel 1: Logins
        self.sequences = np.stack([hours_seq, logins_seq], axis=2).astype(np.float32)
        
        # Simple scaling for sequence data
        self.sequences[:, :, 0] /= 20.0  # Scale study hours
        self.sequences[:, :, 1] /= 30.0  # Scale LMS logins
        
        # 3. Extract Tabular Static & Engineered Features (excluding target and weekly columns)
        weekly_cols = weekly_hours_cols + weekly_logins_cols
        tab_df = self.df.drop(columns=['Risk_Level'] + weekly_cols)
        
        # Preprocess tabular data using the fitted preprocessor
        self.cat_cols = ['Gender', 'Parental_Education', 'Socioeconomic_Status']
        self.num_cols = [c for c in tab_df.columns if c not in self.cat_cols]
        
        if is_train:
            from sklearn.compose import ColumnTransformer
            from sklearn.preprocessing import OneHotEncoder
            self.tabular_preprocessor = ColumnTransformer(
                transformers=[
                    ('num', StandardScaler(), self.num_cols),
                    ('cat', OneHotEncoder(handle_unknown='ignore'), self.cat_cols)
                ]
            )
            self.tabular_features = self.tabular_preprocessor.fit_transform(tab_df).astype(np.float32)
        else:
            # Try to use the passed preprocessor
            try:
                # Check if this preprocessor can transform tab_df directly
                self.tabular_features = preprocessor.transform(tab_df).astype(np.float32)
                self.tabular_preprocessor = preprocessor
            except Exception:
                # Mismatch fallback: fit and transform a local preprocessor to prevent crashes
                from sklearn.compose import ColumnTransformer
                from sklearn.preprocessing import OneHotEncoder
                self.tabular_preprocessor = ColumnTransformer(
                    transformers=[
                        ('num', StandardScaler(), self.num_cols),
                        ('cat', OneHotEncoder(handle_unknown='ignore'), self.cat_cols)
                    ]
                )
                self.tabular_features = self.tabular_preprocessor.fit_transform(tab_df).astype(np.float32)
            
    def __len__(self):
        return len(self.df)
        
    def __getitem__(self, idx):
        return {
            'tabular': torch.tensor(self.tabular_features[idx], dtype=torch.float32),
            'sequence': torch.tensor(self.sequences[idx], dtype=torch.float32),
            'label': torch.tensor(self.y[idx], dtype=torch.long)
        }

# ==========================================
# MODEL 1: STANDARD MULTI-LAYER PERCEPTRON (MLP)
# ==========================================
class MLPClassifier(nn.Module):
    def __init__(self, input_dim, num_classes=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, num_classes)
        )
        
    def forward(self, x_tab, x_seq=None):
        return self.net(x_tab)

# ==================================================
# MODEL 2: HYBRID SEQUENTIAL-TABULAR MODEL (CNN-LSTM)
# ==================================================
class HybridCNNLSTM(nn.Module):
    def __init__(self, tabular_dim, sequence_length=12, seq_channels=2, num_classes=3):
        super().__init__()
        
        # 1. Temporal Feature Extractor: 1D CNN
        # Sequence input shape: (Batch, 12, 2). PyTorch expects (Batch, Channels, Length) -> (Batch, 2, 12)
        self.conv1 = nn.Conv1d(in_channels=seq_channels, out_channels=16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2) # 12 -> 6
        
        # 2. Sequence Learner: LSTM
        # Input to LSTM will be (Batch, Length, Channels) -> (Batch, 6, 32)
        self.lstm = nn.LSTM(input_size=32, hidden_size=48, num_layers=1, batch_first=True)
        
        # 3. Tabular Feature Network (MLP)
        self.tab_net = nn.Sequential(
            nn.Linear(tabular_dim, 48),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # 4. Joint Classification Head
        # Concatenated vector size = LSTM Hidden (48) + Tabular output (48) = 96
        self.classifier = nn.Sequential(
            nn.Linear(96, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, num_classes)
        )
        
    def forward(self, x_tab, x_seq):
        # x_seq size: (Batch, Length=12, Channels=2)
        # Permute for CNN: (Batch, Channels=2, Length=12)
        x_seq_t = x_seq.permute(0, 2, 1)
        
        # CNN forward pass
        out_seq = self.relu(self.conv1(x_seq_t))
        out_seq = self.pool(self.relu(self.conv2(out_seq))) # Shape: (Batch, 32, 6)
        
        # LSTM expects (Batch, Seq_Len, Input_Size) -> Permute: (Batch, 6, 32)
        out_seq = out_seq.permute(0, 2, 1)
        lstm_out, (hn, cn) = self.lstm(out_seq) # hn shape: (1, Batch, 48)
        seq_features = hn.squeeze(0) # Shape: (Batch, 48)
        
        # Tabular forward pass
        tab_features = self.tab_net(x_tab) # Shape: (Batch, 48)
        
        # Concatenate features
        combined = torch.cat([tab_features, seq_features], dim=1) # Shape: (Batch, 96)
        
        # Classify
        logits = self.classifier(combined)
        return logits

def train_dl_model(model, train_loader, val_loader, epochs=50, lr=0.001):
    os.makedirs('models/saved', exist_ok=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    
    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc': [], 'val_acc': []
    }
    
    best_loss = float('inf')
    patience = 8
    patience_counter = 0
    
    for epoch in range(epochs):
        model.train()
        train_loss, train_correct = 0.0, 0
        total_train = 0
        
        for batch in train_loader:
            x_tab = batch['tabular']
            x_seq = batch['sequence']
            labels = batch['label']
            
            optimizer.zero_grad()
            logits = model(x_tab, x_seq)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * len(labels)
            _, preds = torch.max(logits, 1)
            train_correct += (preds == labels).sum().item()
            total_train += len(labels)
            
        train_loss /= total_train
        train_acc = train_correct / total_train
        
        # Validation pass
        model.eval()
        val_loss, val_correct = 0.0, 0
        total_val = 0
        
        with torch.no_grad():
            for batch in val_loader:
                x_tab = batch['tabular']
                x_seq = batch['sequence']
                labels = batch['label']
                
                logits = model(x_tab, x_seq)
                loss = criterion(logits, labels)
                
                val_loss += loss.item() * len(labels)
                _, preds = torch.max(logits, 1)
                val_correct += (preds == labels).sum().item()
                total_val += len(labels)
                
        val_loss /= total_val
        val_acc = val_correct / total_val
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        # Early Stopping check
        if val_loss < best_loss:
            best_loss = val_loss
            patience_counter = 0
            # Save best state dict
            torch.save(model.state_dict(), 'models/saved/best_model_weights.pt')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                # print(f"Early stopping at epoch {epoch+1}")
                break
                
    # Restore best weights
    if os.path.exists('models/saved/best_model_weights.pt'):
        model.load_state_dict(torch.load('models/saved/best_model_weights.pt'))
        
    return history

def evaluate_dl_model(model, dataloader):
    model.eval()
    all_preds = []
    all_labels = []
    all_probas = []
    
    with torch.no_grad():
        for batch in dataloader:
            x_tab = batch['tabular']
            x_seq = batch['sequence']
            labels = batch['label']
            
            logits = model(x_tab, x_seq)
            probas = torch.softmax(logits, dim=1)
            _, preds = torch.max(logits, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probas.extend(probas.cpu().numpy())
            
    return np.array(all_labels), np.array(all_preds), np.array(all_probas)

if __name__ == '__main__':
    from data.student_data_generator import StudentDataGenerator
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
    
    # Generate data
    generator = StudentDataGenerator()
    data = generator.get_processed_dataset(400)
    
    # Quick Preprocessor setup
    cat_cols = ['Gender', 'Parental_Education', 'Socioeconomic_Status']
    num_cols = [c for c in data.columns if c not in cat_cols + ['Risk_Level'] and not c.startswith('W')]
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(), cat_cols)
        ]
    )
    
    # Split
    train_df = data.iloc[:320]
    val_df = data.iloc[320:]
    
    # Datasets
    train_ds = StudentDataset(train_df, preprocessor, is_train=True)
    val_ds = StudentDataset(val_df, preprocessor, is_train=False)
    
    # Dataloaders
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    
    # Model
    tabular_dim = train_ds.tabular_features.shape[1]
    hybrid_model = HybridCNNLSTM(tabular_dim=tabular_dim)
    
    print(f"Training Hybrid CNN-LSTM. Tabular Dim: {tabular_dim}")
    history = train_dl_model(hybrid_model, train_loader, val_loader, epochs=5)
    print("Training finished. Final val loss:", history['val_loss'][-1])
