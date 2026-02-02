"""
Visualization for Model A (Judge Score Regression)
MCM 2026 - Problem C, Task 3
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class ModelAVisualizer:
    """
    Create visualizations for Model A results.
    """
    
    def __init__(self, model_results: Dict, model_data: pd.DataFrame, output_dir: str):
        """
        Initialize visualizer.
        
        Parameters
        ----------
        model_results : Dict
            Results from JudgeScoreModel
        model_data : pd.DataFrame
            Model training data
        output_dir : str
            Directory to save visualizations
        """
        self.results = model_results
        self.model_data = model_data
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def plot_coefficients(self):
        """Plot regression coefficients with confidence intervals."""
        sig_tests = self.results['significance_tests']
        
        features = sig_tests['features'][1:]  # Exclude intercept
        coefs = sig_tests['coefficients'][1:]
        std_errors = sig_tests['std_errors'][1:]
        p_values = sig_tests['p_values'][1:]
        
        # Sort by absolute coefficient value
        sorted_indices = np.argsort(np.abs(coefs))[::-1]
        features = [features[i] for i in sorted_indices]
        coefs = coefs[sorted_indices]
        std_errors = std_errors[sorted_indices]
        p_values = p_values[sorted_indices]
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 8))
        
        y_pos = np.arange(len(features))
        
        # Color by significance
        colors = ['#e74c3c' if p < 0.001 else 
                 '#f39c12' if p < 0.01 else
                 '#3498db' if p < 0.05 else
                 '#95a5a6' for p in p_values]
        
        # Plot coefficients with error bars
        ax.barh(y_pos, coefs, xerr=1.96*std_errors, 
               color=colors, alpha=0.7, edgecolor='black')
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(features, fontsize=10)
        ax.set_xlabel('Coefficient Value', fontsize=12, fontweight='bold')
        ax.set_title('Model A: Regression Coefficients\n(Judge Score Model)', 
                    fontsize=14, fontweight='bold')
        ax.axvline(x=0, color='black', linestyle='--', linewidth=1)
        ax.grid(axis='x', alpha=0.3)
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#e74c3c', alpha=0.7, label='p < 0.001 ***'),
            Patch(facecolor='#f39c12', alpha=0.7, label='p < 0.01 **'),
            Patch(facecolor='#3498db', alpha=0.7, label='p < 0.05 *'),
            Patch(facecolor='#95a5a6', alpha=0.7, label='Not significant')
        ]
        ax.legend(handles=legend_elements, loc='best', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'model_a_coefficients.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: model_a_coefficients.png")
    
    def plot_feature_importance(self):
        """Plot feature importance ranking."""
        importance = self.results['feature_importance']
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        features = importance['features']
        importances = importance['importance']
        
        y_pos = np.arange(len(features))
        
        bars = ax.barh(y_pos, importances, color='steelblue', alpha=0.7, edgecolor='black')
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(features, fontsize=10)
        ax.set_xlabel('Importance (|Standardized Coefficient|)', fontsize=12, fontweight='bold')
        ax.set_title('Model A: Feature Importance Ranking', 
                    fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height()/2.,
                   f'{width:.4f}',
                   ha='left', va='center', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'model_a_feature_importance.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: model_a_feature_importance.png")
    
    def plot_model_fit(self, model, scaler, feature_names):
        """Plot actual vs predicted values."""
        # Prepare data
        X = self.model_data[feature_names].values
        y = self.model_data['judge_score'].values
        X_scaled = scaler.transform(X)
        y_pred = model.predict(X_scaled)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Scatter plot
        ax1.scatter(y, y_pred, alpha=0.3, s=20, color='steelblue')
        
        # Perfect prediction line
        min_val = min(y.min(), y_pred.min())
        max_val = max(y.max(), y_pred.max())
        ax1.plot([min_val, max_val], [min_val, max_val], 
                'r--', linewidth=2, label='Perfect Prediction')
        
        # Add R² text
        r2 = self.results['r_squared']
        ax1.text(0.05, 0.95, f'R² = {r2:.4f}',
                transform=ax1.transAxes, fontsize=12,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        ax1.set_xlabel('Actual Judge Score', fontsize=12)
        ax1.set_ylabel('Predicted Judge Score', fontsize=12)
        ax1.set_title('Actual vs Predicted Scores', fontsize=13, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(alpha=0.3)
        
        # Residual plot
        residuals = y - y_pred
        ax2.scatter(y_pred, residuals, alpha=0.3, s=20, color='steelblue')
        ax2.axhline(y=0, color='r', linestyle='--', linewidth=2)
        
        ax2.set_xlabel('Predicted Judge Score', fontsize=12)
        ax2.set_ylabel('Residuals', fontsize=12)
        ax2.set_title('Residual Plot', fontsize=13, fontweight='bold')
        ax2.grid(alpha=0.3)
        
        plt.suptitle('Model A: Fit Quality Assessment', 
                    fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'model_a_fit_quality.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: model_a_fit_quality.png")
    
    def plot_residual_analysis(self, model, scaler, feature_names):
        """Plot comprehensive residual analysis."""
        # Prepare data
        X = self.model_data[feature_names].values
        y = self.model_data['judge_score'].values
        X_scaled = scaler.transform(X)
        y_pred = model.predict(X_scaled)
        residuals = y - y_pred
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Residual histogram
        ax = axes[0, 0]
        ax.hist(residuals, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
        ax.axvline(x=0, color='r', linestyle='--', linewidth=2)
        ax.set_xlabel('Residuals', fontsize=11)
        ax.set_ylabel('Frequency', fontsize=11)
        ax.set_title('Distribution of Residuals', fontsize=12, fontweight='bold')
        ax.grid(alpha=0.3)
        
        # Q-Q plot
        ax = axes[0, 1]
        from scipy import stats as sp_stats
        sp_stats.probplot(residuals, dist="norm", plot=ax)
        ax.set_title('Q-Q Plot (Normality Test)', fontsize=12, fontweight='bold')
        ax.grid(alpha=0.3)
        
        # Residuals vs fitted
        ax = axes[1, 0]
        ax.scatter(y_pred, residuals, alpha=0.3, s=20, color='steelblue')
        ax.axhline(y=0, color='r', linestyle='--', linewidth=2)
        ax.set_xlabel('Fitted Values', fontsize=11)
        ax.set_ylabel('Residuals', fontsize=11)
        ax.set_title('Residuals vs Fitted Values', fontsize=12, fontweight='bold')
        ax.grid(alpha=0.3)
        
        # Scale-location plot
        ax = axes[1, 1]
        standardized_residuals = residuals / np.std(residuals)
        ax.scatter(y_pred, np.abs(standardized_residuals), 
                  alpha=0.3, s=20, color='steelblue')
        ax.set_xlabel('Fitted Values', fontsize=11)
        ax.set_ylabel('|Standardized Residuals|', fontsize=11)
        ax.set_title('Scale-Location Plot', fontsize=12, fontweight='bold')
        ax.grid(alpha=0.3)
        
        plt.suptitle('Model A: Residual Analysis', 
                    fontsize=14, fontweight='bold', y=1.0)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'model_a_residual_analysis.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: model_a_residual_analysis.png")
    
    def plot_cross_validation_results(self):
        """Plot cross-validation results."""
        cv_results = self.results['cross_validation']
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # R² scores across folds
        r2_scores = cv_results['r2_scores']
        folds = range(1, len(r2_scores) + 1)
        
        ax1.plot(folds, r2_scores, 'o-', linewidth=2, markersize=8, 
                color='steelblue', label='R² Score')
        ax1.axhline(y=cv_results['r2_mean'], color='r', linestyle='--', 
                   linewidth=2, label=f"Mean: {cv_results['r2_mean']:.4f}")
        ax1.fill_between(folds, 
                        cv_results['r2_mean'] - cv_results['r2_std'],
                        cv_results['r2_mean'] + cv_results['r2_std'],
                        alpha=0.2, color='steelblue')
        ax1.set_xlabel('Fold', fontsize=12)
        ax1.set_ylabel('R² Score', fontsize=12)
        ax1.set_title('Cross-Validation: R² Scores', fontsize=13, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(alpha=0.3)
        ax1.set_xticks(folds)
        
        # RMSE scores across folds
        rmse_scores = cv_results['rmse_scores']
        
        ax2.plot(folds, rmse_scores, 'o-', linewidth=2, markersize=8,
                color='#e74c3c', label='RMSE')
        ax2.axhline(y=cv_results['rmse_mean'], color='darkred', linestyle='--',
                   linewidth=2, label=f"Mean: {cv_results['rmse_mean']:.4f}")
        ax2.fill_between(folds,
                        cv_results['rmse_mean'] - cv_results['rmse_std'],
                        cv_results['rmse_mean'] + cv_results['rmse_std'],
                        alpha=0.2, color='#e74c3c')
        ax2.set_xlabel('Fold', fontsize=12)
        ax2.set_ylabel('RMSE', fontsize=12)
        ax2.set_title('Cross-Validation: RMSE', fontsize=13, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(alpha=0.3)
        ax2.set_xticks(folds)
        
        plt.suptitle('Model A: Cross-Validation Results',
                    fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'model_a_cross_validation.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: model_a_cross_validation.png")
    
    def plot_age_effect(self, model, scaler, feature_names):
        """Plot the effect of age on judge scores."""
        # Create age range for prediction
        age_range = np.linspace(
            self.model_data['age'].min(),
            self.model_data['age'].max(),
            100
        )
        
        # Keep other features at their mean
        X_mean = self.model_data[feature_names].mean().values
        
        # Find age index
        age_idx = feature_names.index('age')
        
        # Generate predictions
        predictions = []
        for age in age_range:
            X_temp = X_mean.copy()
            X_temp[age_idx] = age
            X_scaled = scaler.transform(X_temp.reshape(1, -1))
            pred = model.predict(X_scaled)[0]
            predictions.append(pred)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Plot prediction line
        ax.plot(age_range, predictions, linewidth=3, color='#e74c3c',
               label='Predicted Effect')
        
        # Add confidence band (simplified)
        std = np.std(predictions)
        ax.fill_between(age_range,
                       np.array(predictions) - std,
                       np.array(predictions) + std,
                       alpha=0.2, color='#e74c3c')
        
        # Scatter actual data
        ax.scatter(self.model_data['age'], 
                  self.model_data['judge_score'],
                  alpha=0.1, s=10, color='steelblue',
                  label='Actual Data')
        
        ax.set_xlabel('Age', fontsize=12, fontweight='bold')
        ax.set_ylabel('Judge Score', fontsize=12, fontweight='bold')
        ax.set_title('Effect of Age on Judge Scores', 
                    fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'model_a_age_effect.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: model_a_age_effect.png")
    
    def create_all_visualizations(self, model, scaler, feature_names):
        """Create all visualizations."""
        print("\nCreating Model A visualizations...")
        
        self.plot_coefficients()
        self.plot_feature_importance()
        self.plot_model_fit(model, scaler, feature_names)
        self.plot_residual_analysis(model, scaler, feature_names)
        self.plot_cross_validation_results()
        self.plot_age_effect(model, scaler, feature_names)
        
        print("\nAll visualizations created successfully!")


if __name__ == "__main__":
    print("This module should be imported and used with JudgeScoreModel results")
