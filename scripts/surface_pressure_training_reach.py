#!/usr/bin/env python3
"""
Surface + Pressure Runoff Forecasting Training Script with Enhanced Visualization
This script trains deep learning models and creates enhanced plots showing train/val/test on continuous timeline
"""
import random
import numpy as np
import torch

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import warnings
warnings.filterwarnings('ignore')

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=50, num_layers=2, dropout=0.2):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                           batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)
        
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        lstm_out = self.dropout(lstm_out[:, -1, :])  # Take last output
        output = self.fc(lstm_out)
        return output

class SurfaceRunoffTrainer:
    def __init__(self, base_dir, sequence_length=90, forecast_horizon=45):
        """
        Initialize the trainer
        
        Args:
            base_dir (str): Base directory containing preprocessed data
            sequence_length (int): Length of input sequences
            forecast_horizon (int): Number of days to forecast ahead
        """
        self.base_dir = base_dir
        self.sequence_length = sequence_length
        self.forecast_horizon = forecast_horizon
        self.device = device
        
        # Define paths - Updated to match preprocessing output
        self.paths = {
            "scaler_x": os.path.join(base_dir, f"input_scaler_{sequence_length}day_{forecast_horizon}ahead.pkl"),
            "scaler_y": os.path.join(base_dir, f"discharge_scaler_{sequence_length}day_{forecast_horizon}ahead.pkl"),
            "norm_constants": os.path.join(base_dir, f"runoff_norm_constants_{sequence_length}day_{forecast_horizon}ahead.pkl"),
            "models": os.path.join(base_dir, "models"),
            "results": os.path.join(base_dir, "results")
        }
        self.norm_constants = None
        
        # Create directories
        os.makedirs(self.paths["models"], exist_ok=True)
        os.makedirs(self.paths["results"], exist_ok=True)
        
        # CHANGED: Discharge removed as an input feature. Subcatchments without a
        # gauge have no discharge to feed in, so the model predicts runoff from
        # weather alone -- required for it to be applicable anywhere in the network.
        # Target is now normalized runoff (see preprocessing_catchment_reach.py),
        # not raw discharge, so the same trained weights are meaningful when later
        # applied to a subcatchment of a different size.
        self.input_variables = ['t2m', 'u10', 'v10', 'tp', 'q', 'swvl1']
        
        # Initialize data containers
        self.X_train, self.X_val, self.X_test = None, None, None
        self.y_train, self.y_val, self.y_test = None, None, None
        self.dates_train, self.dates_val, self.dates_test = None, None, None
        self.scaler_x, self.scaler_y = None, None
    
    def load_split_sequences(self):
        """
        Load pre-split, pre-normalized sequence files for train/val/test and load scalers.
        """
        print("=" * 50)
        print("LOADING PRE-SPLIT, PRE-NORMALIZED SEQUENCES")
        print("=" * 50)
        base_proc = os.path.join(self.base_dir, "processed")
        self.X_train = np.load(os.path.join(base_proc, "X_train.npy"))
        self.y_train = np.load(os.path.join(base_proc, "Y_train.npy"))
        self.dates_train = np.load(os.path.join(base_proc, "Y_dates_train.npy"), allow_pickle=True)
        self.X_val = np.load(os.path.join(base_proc, "X_val.npy"))
        self.y_val = np.load(os.path.join(base_proc, "Y_val.npy"))
        self.dates_val = np.load(os.path.join(base_proc, "Y_dates_val.npy"), allow_pickle=True)
        # Optional: test set
        test_files = [
            os.path.join(base_proc, "X_test.npy"),
            os.path.join(base_proc, "Y_test.npy"),
            os.path.join(base_proc, "Y_dates_test.npy")
        ]
        if all(os.path.exists(f) for f in test_files):
            self.X_test = np.load(test_files[0])
            self.y_test = np.load(test_files[1])
            self.dates_test = np.load(test_files[2], allow_pickle=True)
        else:
            self.X_test = self.y_test = self.dates_test = None
        # Load scalers
        self.scaler_x = joblib.load(self.paths["scaler_x"])
        self.scaler_y = joblib.load(self.paths["scaler_y"])
        self.norm_constants = joblib.load(self.paths["norm_constants"])
        print(f"✅ Loaded normalization constants: area={self.norm_constants['catchment_area_km2']} km2, "
              f"mean_precip_train={self.norm_constants['mean_precip_train']:.4f} mm/day")
        print(f"✅ Loaded: X_train {self.X_train.shape}, X_val {self.X_val.shape}")
        if self.X_test is not None:
            print(f"✅ Loaded: X_test {self.X_test.shape}")

    def create_data_loaders(self, batch_size=32):
        """Create PyTorch data loaders"""
        # Convert to tensors
        X_train_tensor = torch.FloatTensor(self.X_train).to(self.device)
        y_train_tensor = torch.FloatTensor(self.y_train.reshape(-1, 1)).to(self.device)
        
        X_val_tensor = torch.FloatTensor(self.X_val).to(self.device)
        y_val_tensor = torch.FloatTensor(self.y_val.reshape(-1, 1)).to(self.device)
        
        # Create datasets
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # Test loader (only if test data exists)
        test_loader = None
        if self.X_test is not None and self.y_test is not None:
            X_test_tensor = torch.FloatTensor(self.X_test).to(self.device)
            y_test_tensor = torch.FloatTensor(self.y_test.reshape(-1, 1)).to(self.device)
            test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
            test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        return train_loader, val_loader, test_loader
    
    def train_model(self, model, train_loader, val_loader, model_name, epochs=100, learning_rate=0.001):
        """Train a PyTorch model"""
        print(f"=" * 50)
        print(f"TRAINING {model_name.upper()} MODEL")
        print(f"=" * 50)
        
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=10, factor=0.5, min_lr=1e-7)
        
        train_losses = []
        val_losses = []
        best_val_loss = float('inf')
        patience = 15
        patience_counter = 0
        
        print(f"✅ {model_name} Model Architecture:")
        print(model)
        print(f"Total parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
        
        for epoch in range(epochs):
            # Training
            model.train()
            train_loss = 0.0
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            
            # Validation
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    outputs = model(batch_X)
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item()
            
            train_loss /= len(train_loader)
            val_loss /= len(val_loader)
            
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            
            scheduler.step(val_loss)
            
            if epoch % 10 == 0:
                print(f'Epoch [{epoch+1}/{epochs}], Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}')
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                }, os.path.join(self.paths["models"], f"{model_name}_{self.forecast_horizon}day.pt"))
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
        
        # Load best model
        checkpoint = torch.load(os.path.join(self.paths["models"], f"{model_name}_{self.forecast_horizon}day.pt"))
        model.load_state_dict(checkpoint['model_state_dict'])
        
        history = {'loss': train_losses, 'val_loss': val_losses}
        return model, history
    
    def predict_split(self, model, X_data, y_data):
        """Make predictions for a data split"""
        X_tensor = torch.FloatTensor(X_data).to(self.device)
        y_tensor = torch.FloatTensor(y_data.reshape(-1, 1)).to(self.device)
        
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=32, shuffle=False)
        
        all_predictions = []
        all_actuals = []
        
        with torch.no_grad():
            for batch_X, batch_y in loader:
                outputs = model(batch_X)
                all_predictions.extend(outputs.cpu().numpy())
                all_actuals.extend(batch_y.cpu().numpy())
        
        y_pred = np.array(all_predictions).flatten()
        y_actual = np.array(all_actuals).flatten()
        
        # Inverse transform: scaler_y undoes the 0-1 scaling, giving back Discharge_norm.
        # Multiplying by norm_denominator converts that back to physical discharge (m3/s)
        # for THIS catchment specifically -- a subcatchment would use its own denominator.
        y_actual_norm = self.scaler_y.inverse_transform(y_actual.reshape(-1, 1)).flatten()
        y_pred_norm = self.scaler_y.inverse_transform(y_pred.reshape(-1, 1)).flatten()

        denom = self.norm_constants["norm_denominator"]
        y_actual_orig = y_actual_norm * denom
        y_pred_orig = y_pred_norm * denom
        
        # Clip negative predictions
        y_pred_orig[y_pred_orig < 0] = 0
        
        return y_actual_orig, y_pred_orig

    def evaluate_all_splits(self, model, train_loader, val_loader, test_loader, model_name):
        """Evaluate model performance on all data splits"""
        print(f"=" * 50)
        print(f"EVALUATING {model_name.upper()} MODEL ON ALL SPLITS")
        print(f"=" * 50)
        
        model.eval()
        all_metrics = {}
        
        # Evaluate on each split
        for split_name, loader, y_true in [
            ('train', train_loader, self.y_train),
            ('val', val_loader, self.y_val),
            ('test', test_loader, self.y_test)
        ]:
            if loader is None:
                print(f"⚠️  Skipping {split_name} (no data)")
                continue
            all_predictions = []
            all_actuals = []
            
            with torch.no_grad():
                for batch_X, batch_y in loader:
                    outputs = model(batch_X)
                    all_predictions.extend(outputs.cpu().numpy())
                    all_actuals.extend(batch_y.cpu().numpy())
            
            # Convert to numpy arrays
            y_pred = np.array(all_predictions).flatten()
            y_actual = np.array(all_actuals).flatten()
            
            # Inverse transform predictions and actual values, then convert back
            # to physical discharge (m3/s) using this catchment's norm_denominator
            y_actual_norm = self.scaler_y.inverse_transform(y_actual.reshape(-1, 1)).flatten()
            y_pred_norm = self.scaler_y.inverse_transform(y_pred.reshape(-1, 1)).flatten()
            denom = self.norm_constants["norm_denominator"]
            y_actual_orig = y_actual_norm * denom
            y_pred_orig = y_pred_norm * denom

            # Clip negative predictions to zero
            y_pred_orig[y_pred_orig < 0] = 0
            
            # Calculate metrics
            metrics = {
                'mse': mean_squared_error(y_actual_orig, y_pred_orig),
                'rmse': np.sqrt(mean_squared_error(y_actual_orig, y_pred_orig)),
                'mae': mean_absolute_error(y_actual_orig, y_pred_orig),
                'r2': r2_score(y_actual_orig, y_pred_orig)
            }
            
            all_metrics[split_name] = metrics
            
            print(f"✅ {model_name} {split_name.capitalize()} Metrics:")
            print(f"     RMSE: {metrics['rmse']:.4f}")
            print(f"     MAE:  {metrics['mae']:.4f}")
            print(f"     R²:   {metrics['r2']:.4f}")
        
        return all_metrics

    def plot_training_history(self, history, model_name):
        """Plot training history"""
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        
        # Loss plot
        ax.plot(history['loss'], label='Training Loss', linewidth=2)
        ax.plot(history['val_loss'], label='Validation Loss', linewidth=2)
        ax.set_title(f'{model_name} - Training History', fontsize=14, fontweight='bold')
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.paths["results"], f"{model_name}_training_history.png"), dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_continuous_timeline(self, model, model_name):
        """
        Plot train/val/test predictions on a single continuous timeline (ENHANCED)
        """
        print("=" * 70)
        print("CREATING CONTINUOUS TIMELINE PLOT (ENHANCED)")
        print("=" * 70)
        
        # Get predictions for all splits
        train_actual, train_pred = self.predict_split(model, self.X_train, self.y_train)
        val_actual, val_pred = self.predict_split(model, self.X_val, self.y_val)
        has_test = self.X_test is not None and self.y_test is not None
        if has_test:
            test_actual, test_pred = self.predict_split(model, self.X_test, self.y_test)
        
        # Convert dates to datetime
        train_dates = pd.to_datetime(self.dates_train)
        val_dates = pd.to_datetime(self.dates_val)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(20, 8))
        
        # Plot actual values (continuous line)
        all_dates = np.concatenate([train_dates, val_dates] + ([pd.to_datetime(self.dates_test)] if has_test else []))
        all_actuals = np.concatenate([train_actual, val_actual] + ([test_actual] if has_test else []))
        ax.plot(all_dates, all_actuals, 'k-', label='Actual Discharge', linewidth=1.5, alpha=0.8)
        
        # Plot predictions for each split with different colors
        ax.plot(train_dates, train_pred, 'b-', label='Train Predictions', linewidth=1.2, alpha=0.7)
        ax.plot(val_dates, val_pred, 'g-', label='Validation Predictions', linewidth=1.2, alpha=0.7)
        if has_test:
            test_dates = pd.to_datetime(self.dates_test)
            ax.plot(test_dates, test_pred, 'r-', label='Test Predictions', linewidth=1.2, alpha=0.7)
        
        # Add vertical lines to separate splits
        ax.axvline(x=train_dates.iloc[-1] if hasattr(train_dates, 'iloc') else train_dates[-1], 
                   color='gray', linestyle='--', alpha=0.5, linewidth=1)
        ax.axvline(x=val_dates.iloc[-1] if hasattr(val_dates, 'iloc') else val_dates[-1], 
                   color='gray', linestyle='--', alpha=0.5, linewidth=1)
        
        # Add text labels for splits
        train_mid = train_dates[len(train_dates)//2]
        val_mid = val_dates[len(val_dates)//2]
        test_mid = test_dates[len(test_dates)//2] if has_test else None
        
        y_max = ax.get_ylim()[1]
        ax.text(train_mid, y_max * 0.95, 'TRAIN', ha='center', va='top', 
                fontsize=10, fontweight='bold', color='blue', alpha=0.6)
        ax.text(val_mid, y_max * 0.95, 'VAL', ha='center', va='top', 
                fontsize=10, fontweight='bold', color='green', alpha=0.6)
        if test_mid is not None:
            ax.text(test_mid, y_max * 0.95, 'TEST', ha='center', va='top', 
                    fontsize=10, fontweight='bold', color='red', alpha=0.6)
        
        # Formatting
        ax.set_title(f'{model_name} - Continuous Timeline: Train/Val/Test Predictions ({self.forecast_horizon} days ahead)', 
                     fontsize=14, fontweight='bold', pad=20)
        ax.set_xlabel('Date', fontsize=12, fontweight='bold')
        ax.set_ylabel('Discharge', fontsize=12, fontweight='bold')
        ax.legend(loc='upper left', fontsize=10, framealpha=0.9)
        ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
        
        # Rotate x-axis labels
        plt.xticks(rotation=45, ha='right')
        
        plt.tight_layout()
        
        # Save
        output_path = os.path.join(self.paths["results"], 
                                   f"{model_name}_continuous_timeline_{self.forecast_horizon}day.png")
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✅ Saved continuous timeline: {output_path}")
        plt.show()
    
    def save_combined_predictions_csv(self, model, model_name):
        """Save all predictions to a single CSV file"""
        print("=" * 70)
        print("SAVING COMBINED PREDICTIONS TO CSV")
        print("=" * 70)
        
        # Get predictions for all splits
        train_actual, train_pred = self.predict_split(model, self.X_train, self.y_train)
        val_actual, val_pred = self.predict_split(model, self.X_val, self.y_val)
        
        # Create dataframes for each split
        train_df = pd.DataFrame({
            'date': self.dates_train,
            'actual': train_actual,
            'predicted': train_pred,
            'split': 'train'
        })
        
        val_df = pd.DataFrame({
            'date': self.dates_val,
            'actual': val_actual,
            'predicted': val_pred,
            'split': 'validation'
        })
        
        dfs_to_concat = [train_df, val_df]
        if self.X_test is not None and self.y_test is not None:
            test_actual, test_pred = self.predict_split(model, self.X_test, self.y_test)
            test_df = pd.DataFrame({
                'date': self.dates_test,
                'actual': test_actual,
                'predicted': test_pred,
                'split': 'test'
            })
            dfs_to_concat.append(test_df)
        
        # Combine all
        combined_df = pd.concat(dfs_to_concat, ignore_index=True)
        
        # Save
        output_path = os.path.join(self.paths["results"], 
                                   f"{model_name}_all_predictions_{self.forecast_horizon}day.csv")
        combined_df.to_csv(output_path, index=False)
        print(f"✅ Saved combined predictions: {output_path}")
    
    def train_all_models(self):
        print("🚀 Starting Surface + Pressure Runoff Forecasting Training")
        print(f"📊 Dataset: {len(self.input_variables)} variables (4 surface + 1 pressure + 1 soil moisture +1 discharge)")
        print(f"📊 Variables: {', '.join(self.input_variables)}")
        print(f"📅 Forecast horizon: {self.forecast_horizon} days ahead")
        print()
        # Load pre-split, pre-normalized data
        self.load_split_sequences()
        # Create data loaders
        train_loader, val_loader, test_loader = self.create_data_loaders(batch_size=32)
        
        # Model configurations
        input_size = len(self.input_variables)
        models_config = {
            'LSTM': LSTMModel(input_size, hidden_size=64, num_layers=2, dropout=0.2).to(self.device),
        }
        
        all_metrics = {}
        
        # Train each model
        for model_name, model in models_config.items():
            try:
                print(f"\n🔄 Training {model_name}...")
                
                # Train model
                trained_model, history = self.train_model(
                    model, train_loader, val_loader, model_name, epochs=100, learning_rate=0.001
                )
                
                # Evaluate model on all splits
                metrics = self.evaluate_all_splits(trained_model, train_loader, val_loader, test_loader, model_name)
                all_metrics[model_name] = metrics
                
                # Plot training history
                self.plot_training_history(history, model_name)
                
                # ENHANCED: Plot continuous timeline
                self.plot_continuous_timeline(trained_model, model_name)
                
                # ENHANCED: Save combined predictions CSV
                self.save_combined_predictions_csv(trained_model, model_name)
                
                print(f"✅ {model_name} training completed! Model saved as {model_name}_{self.forecast_horizon}day.pt")
                
            except Exception as e:
                print(f"❌ Error training {model_name}: {e}")
                continue
        
        # Compare all models
        self.compare_models(all_metrics)
        
        print("\n🎉 All models training and enhanced plotting completed!")
    
    def compare_models(self, all_metrics):
        """Compare performance of all models"""
        print("=" * 50)
        print("MODEL COMPARISON")
        print("=" * 50)
        
        comparison_df = pd.DataFrame()
        for model_name, metrics in all_metrics.items():
            for split in ['train', 'val', 'test']:
                if split in metrics:
                    for metric in ['rmse', 'mae', 'r2']:
                        comparison_df.loc[f"{model_name}_{split}", metric] = metrics[split][metric]
        
        # Save comparison
        comparison_df.to_csv(os.path.join(self.paths["results"], "model_comparison.csv"))
        
        # Plot comparison - only for test metrics
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        metrics_to_plot = ['rmse', 'mae', 'r2']
        
        for i, metric in enumerate(metrics_to_plot):
            test_data = comparison_df[comparison_df.index.str.endswith('_test')][metric]
            if not test_data.empty:
                test_data.index = test_data.index.str.replace('_test', '')
                
                test_data.plot(kind='bar', ax=axes[i])
                axes[i].set_title(f'Test {metric.upper()} Comparison')
                axes[i].set_ylabel(metric.upper())
                axes[i].tick_params(axis='x', rotation=45)
                axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.paths["results"], "model_comparison.png"), dpi=300, bbox_inches='tight')
        plt.show()
        
        # Print best model based on test RMSE
        test_rmse = {}
        for model_name, metrics in all_metrics.items():
            if 'test' in metrics:
                test_rmse[model_name] = metrics['test']['rmse']
        
        if test_rmse:
            best_model = min(test_rmse, key=test_rmse.get)
            print(f"🏆 Best model: {best_model} (Test RMSE: {test_rmse[best_model]:.4f})")
        
        # Print comparison table
        print("\n📊 Model Comparison Summary:")
        print(comparison_df.round(4))

# Example usage
if __name__ == "__main__":
    # Configuration
    config = {
        "base_dir": r"C:\Users\Dell\SDAP\Runoff\RAPID_Model\UM",
        "sequence_length": 365,
        "forecast_horizon": 45
    }

    # Create trainer
    trainer = SurfaceRunoffTrainer(
        base_dir=config["base_dir"],
        sequence_length=config["sequence_length"],
        forecast_horizon=config["forecast_horizon"]
    )
    
    # Train all models with enhanced plotting
    trainer.train_all_models()
