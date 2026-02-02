"""
Visualization for Random Forest Feature Importance
MCM 2026 - Problem C, Task 3
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class RFVisualizer:
    """
    Create visualizations for Random Forest analysis.
    """
    
    def __init__(self, results: Dict, output_dir: str):
        """
        Initialize visualizer.
        
        Parameters
        ----------
        results : Dict
            Results from RandomForestFeatureImportance
        output_dir : str
            Directory to save visualizations
        """
        self.results = results
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def plot_feature_importance_comparison(self):
        """Plot feature importance comparison between judge and fan models."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Judge model
        judge_importance = self.results['judge_model']['feature_importance']
        features_judge = list(judge_importance.keys())
        importance_judge = list(judge_importance.values())
        
        sorted_idx = np.argsort(importance_judge)
        
        ax1.barh(range(len(features_judge)), [importance_judge[i] for i in sorted_idx],
                color='steelblue', alpha=0.7, edgecolor='black')
        ax1.set_yticks(range(len(features_judge)))
        ax1.set_yticklabels([features_judge[i] for i in sorted_idx], fontsize=10)
        ax1.set_xlabel('Feature Importance', fontsize=12, fontweight='bold')
        ax1.set_title('Random Forest Feature Importance\n(Judge Score Model)',
                     fontsize=13, fontweight='bold')
        ax1.grid(axis='x', alpha=0.3)
        
        # Fan model
        fan_importance = self.results['fan_model']['feature_importance']
        features_fan = list(fan_importance.keys())
        importance_fan = list(fan_importance.values())
        
        sorted_idx = np.argsort(importance_fan)
        
        ax2.barh(range(len(features_fan)), [importance_fan[i] for i in sorted_idx],
                color='#e74c3c', alpha=0.7, edgecolor='black')
        ax2.set_yticks(range(len(features_fan)))
        ax2.set_yticklabels([features_fan[i] for i in sorted_idx], fontsize=10)
        ax2.set_xlabel('Feature Importance', fontsize=12, fontweight='bold')
        ax2.set_title('Random Forest Feature Importance\n(Fan Vote Model)',
                     fontsize=13, fontweight='bold')
        ax2.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'rf_feature_importance_comparison.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: rf_feature_importance_comparison.png")
    
    def plot_permutation_importance(self):
        """Plot permutation importance with error bars."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Judge model
        judge_perm_mean = self.results['judge_model']['permutation_importance_mean']
        judge_perm_std = self.results['judge_model']['permutation_importance_std']
        features_judge = list(judge_perm_mean.keys())
        importance_mean_judge = list(judge_perm_mean.values())
        importance_std_judge = list(judge_perm_std.values())
        
        sorted_idx = np.argsort(importance_mean_judge)
        
        ax1.barh(range(len(features_judge)),
                [importance_mean_judge[i] for i in sorted_idx],
                xerr=[importance_std_judge[i] for i in sorted_idx],
                color='steelblue', alpha=0.7, edgecolor='black',
                error_kw={'linewidth': 1.5})
        ax1.set_yticks(range(len(features_judge)))
        ax1.set_yticklabels([features_judge[i] for i in sorted_idx], fontsize=10)
        ax1.set_xlabel('Permutation Importance', fontsize=12, fontweight='bold')
        ax1.set_title('Permutation Feature Importance\n(Judge Score Model)',
                     fontsize=13, fontweight='bold')
        ax1.grid(axis='x', alpha=0.3)
        
        # Fan model
        fan_perm_mean = self.results['fan_model']['permutation_importance_mean']
        fan_perm_std = self.results['fan_model']['permutation_importance_std']
        features_fan = list(fan_perm_mean.keys())
        importance_mean_fan = list(fan_perm_mean.values())
        importance_std_fan = list(fan_perm_std.values())
        
        sorted_idx = np.argsort(importance_mean_fan)
        
        ax2.barh(range(len(features_fan)),
                [importance_mean_fan[i] for i in sorted_idx],
                xerr=[importance_std_fan[i] for i in sorted_idx],
                color='#e74c3c', alpha=0.7, edgecolor='black',
                error_kw={'linewidth': 1.5})
        ax2.set_yticks(range(len(features_fan)))
        ax2.set_yticklabels([features_fan[i] for i in sorted_idx], fontsize=10)
        ax2.set_xlabel('Permutation Importance', fontsize=12, fontweight='bold')
        ax2.set_title('Permutation Feature Importance\n(Fan Vote Model)',
                     fontsize=13, fontweight='bold')
        ax2.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'rf_permutation_importance.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: rf_permutation_importance.png")
    
    def plot_model_performance(self):
        """Plot model performance metrics."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))
        
        # Judge model R² scores
        judge_cv_scores = self.results['judge_model']['cv_r2_scores']
        ax1.bar(range(1, len(judge_cv_scores)+1), judge_cv_scores,
               color='steelblue', alpha=0.7, edgecolor='black')
        ax1.axhline(y=np.mean(judge_cv_scores), color='red', linestyle='--',
                   linewidth=2, label=f'Mean: {np.mean(judge_cv_scores):.4f}')
        ax1.set_xlabel('Fold', fontsize=11, fontweight='bold')
        ax1.set_ylabel('R² Score', fontsize=11, fontweight='bold')
        ax1.set_title('Judge Model Cross-Validation R²', fontsize=12, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(axis='y', alpha=0.3)
        
        # Fan model R² scores
        fan_cv_scores = self.results['fan_model']['cv_r2_scores']
        ax2.bar(range(1, len(fan_cv_scores)+1), fan_cv_scores,
               color='#e74c3c', alpha=0.7, edgecolor='black')
        ax2.axhline(y=np.mean(fan_cv_scores), color='red', linestyle='--',
                   linewidth=2, label=f'Mean: {np.mean(fan_cv_scores):.4f}')
        ax2.set_xlabel('Fold', fontsize=11, fontweight='bold')
        ax2.set_ylabel('R² Score', fontsize=11, fontweight='bold')
        ax2.set_title('Fan Model Cross-Validation R²', fontsize=12, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(axis='y', alpha=0.3)
        
        # Performance comparison
        metrics = ['Train R²', 'CV R²', 'RMSE', 'MAE']
        judge_values = [
            self.results['judge_model']['train_r2'],
            self.results['judge_model']['cv_r2_mean'],
            self.results['judge_model']['train_rmse'],
            self.results['judge_model']['train_mae']
        ]
        fan_values = [
            self.results['fan_model']['train_r2'],
            self.results['fan_model']['cv_r2_mean'],
            self.results['fan_model']['train_rmse'],
            self.results['fan_model']['train_mae']
        ]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        ax3.bar(x - width/2, judge_values, width, label='Judge Model',
               color='steelblue', alpha=0.7, edgecolor='black')
        ax3.bar(x + width/2, fan_values, width, label='Fan Model',
               color='#e74c3c', alpha=0.7, edgecolor='black')
        ax3.set_ylabel('Value', fontsize=11, fontweight='bold')
        ax3.set_title('Model Performance Comparison', fontsize=12, fontweight='bold')
        ax3.set_xticks(x)
        ax3.set_xticklabels(metrics, fontsize=10)
        ax3.legend(fontsize=10)
        ax3.grid(axis='y', alpha=0.3)
        
        # Summary text
        ax4.axis('off')
        summary_text = f"""
        Random Forest Analysis Summary
        
        Judge Score Model:
        • Training R²: {self.results['judge_model']['train_r2']:.4f}
        • CV R²: {self.results['judge_model']['cv_r2_mean']:.4f} ± {self.results['judge_model']['cv_r2_std']:.4f}
        • RMSE: {self.results['judge_model']['train_rmse']:.4f}
        • MAE: {self.results['judge_model']['train_mae']:.4f}
        
        Fan Vote Model:
        • Training R²: {self.results['fan_model']['train_r2']:.4f}
        • CV R²: {self.results['fan_model']['cv_r2_mean']:.4f} ± {self.results['fan_model']['cv_r2_std']:.4f}
        • RMSE: {self.results['fan_model']['train_rmse']:.4f}
        • MAE: {self.results['fan_model']['train_mae']:.4f}
        
        Key Insights:
        • Random Forest captures non-linear relationships
        • Generally higher R² than linear models
        • Provides robust feature importance ranking
        """
        ax4.text(0.1, 0.5, summary_text, fontsize=10, family='monospace',
                verticalalignment='center')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'rf_model_performance.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: rf_model_performance.png")
    
    def create_all_visualizations(self):
        """Create all visualizations."""
        print("\nCreating Random Forest visualizations...")
        
        self.plot_feature_importance_comparison()
        self.plot_permutation_importance()
        self.plot_model_performance()
        
        print("\nAll visualizations created successfully!")


if __name__ == "__main__":
    print("This module should be imported and used with RandomForestFeatureImportance results")
