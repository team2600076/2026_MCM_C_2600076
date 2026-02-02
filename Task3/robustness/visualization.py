"""
Visualization for Cross-Season Robustness Test
MCM 2026 - Problem C, Task 3
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class RobustnessVisualizer:
    """
    Create visualizations for robustness test results.
    """
    
    def __init__(self, results: Dict, output_dir: str):
        """
        Initialize visualizer.
        
        Parameters
        ----------
        results : Dict
            Results from CrossSeasonValidator
        output_dir : str
            Directory to save visualizations
        """
        self.results = results
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def plot_coefficient_stability(self):
        """Plot coefficient stability across seasons."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Model A coefficient stability
        model_a = self.results['model_a_robustness']
        features_a = model_a['features']
        coef_mean_a = [model_a['coefficient_mean'][f] for f in features_a]
        coef_std_a = [model_a['coefficient_std'][f] for f in features_a]
        
        y_pos = np.arange(len(features_a))
        ax1.barh(y_pos, coef_mean_a, xerr=coef_std_a,
                color='steelblue', alpha=0.7, edgecolor='black',
                error_kw={'linewidth': 1.5})
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(features_a, fontsize=10)
        ax1.set_xlabel('Coefficient Value', fontsize=12, fontweight='bold')
        ax1.set_title('Model A Coefficient Stability\n(Mean ± Std across seasons)',
                     fontsize=13, fontweight='bold')
        ax1.axvline(x=0, color='red', linestyle='--', linewidth=2)
        ax1.grid(axis='x', alpha=0.3)
        
        # Model B coefficient stability
        model_b = self.results['model_b_robustness']
        features_b = model_b['features']
        coef_mean_b = [model_b['coefficient_mean'][f] for f in features_b]
        coef_std_b = [model_b['coefficient_std'][f] for f in features_b]
        
        y_pos = np.arange(len(features_b))
        ax2.barh(y_pos, coef_mean_b, xerr=coef_std_b,
                color='#e74c3c', alpha=0.7, edgecolor='black',
                error_kw={'linewidth': 1.5})
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(features_b, fontsize=10)
        ax2.set_xlabel('Coefficient Value', fontsize=12, fontweight='bold')
        ax2.set_title('Model B Coefficient Stability\n(Mean ± Std across seasons)',
                     fontsize=13, fontweight='bold')
        ax2.axvline(x=0, color='red', linestyle='--', linewidth=2)
        ax2.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'robustness_coefficient_stability.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: robustness_coefficient_stability.png")
    
    def plot_performance_across_seasons(self):
        """Plot model performance across different test seasons."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))
        
        # Model A performance
        model_a = self.results['model_a_robustness']
        seasons_a = sorted(model_a['season_results'].keys())
        r2_values_a = [model_a['season_results'][s]['test_r2'] for s in seasons_a]
        rmse_values_a = [model_a['season_results'][s]['rmse'] for s in seasons_a]
        
        ax1.bar(range(len(seasons_a)), r2_values_a,
               color='steelblue', alpha=0.7, edgecolor='black')
        ax1.axhline(y=model_a['r2_mean'], color='red', linestyle='--',
                   linewidth=2, label=f"Mean: {model_a['r2_mean']:.4f}")
        ax1.set_xticks(range(len(seasons_a)))
        ax1.set_xticklabels([f"S{s}" for s in seasons_a], fontsize=7, rotation=45, ha='right')
        ax1.set_ylabel(r'Test $R^2$', fontsize=11, fontweight='bold')
        ax1.set_title(r'Model A: $R^2$ Across Test Seasons', fontsize=12, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(axis='y', alpha=0.3)
        
        ax2.bar(range(len(seasons_a)), rmse_values_a,
               color='steelblue', alpha=0.7, edgecolor='black')
        ax2.axhline(y=model_a['rmse_mean'], color='red', linestyle='--',
                   linewidth=2, label=f"Mean: {model_a['rmse_mean']:.4f}")
        ax2.set_xticks(range(len(seasons_a)))
        ax2.set_xticklabels([f"S{s}" for s in seasons_a], fontsize=7, rotation=45, ha='right')
        ax2.set_ylabel('RMSE', fontsize=11, fontweight='bold')
        ax2.set_title('Model A: RMSE Across Test Seasons', fontsize=12, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(axis='y', alpha=0.3)
        
        # Model B performance
        model_b = self.results['model_b_robustness']
        seasons_b = sorted(model_b['season_results'].keys())
        r2_values_b = [model_b['season_results'][s]['test_r2'] for s in seasons_b]
        rmse_values_b = [model_b['season_results'][s]['rmse'] for s in seasons_b]
        
        ax3.bar(range(len(seasons_b)), r2_values_b,
               color='#e74c3c', alpha=0.7, edgecolor='black')
        ax3.axhline(y=model_b['r2_mean'], color='red', linestyle='--',
                   linewidth=2, label=f"Mean: {model_b['r2_mean']:.4f}")
        ax3.set_xticks(range(len(seasons_b)))
        ax3.set_xticklabels([f"S{s}" for s in seasons_b], fontsize=7, rotation=45, ha='right')
        ax3.set_ylabel(r'Test $R^2$', fontsize=11, fontweight='bold')
        ax3.set_title(r'Model B: $R^2$ Across Test Seasons', fontsize=12, fontweight='bold')
        ax3.legend(fontsize=10)
        ax3.grid(axis='y', alpha=0.3)
        
        ax4.bar(range(len(seasons_b)), rmse_values_b,
               color='#e74c3c', alpha=0.7, edgecolor='black')
        ax4.axhline(y=model_b['rmse_mean'], color='red', linestyle='--',
                   linewidth=2, label=f"Mean: {model_b['rmse_mean']:.4f}")
        ax4.set_xticks(range(len(seasons_b)))
        ax4.set_xticklabels([f"S{s}" for s in seasons_b], fontsize=7, rotation=45, ha='right')
        ax4.set_ylabel('RMSE', fontsize=11, fontweight='bold')
        ax4.set_title('Model B: RMSE Across Test Seasons', fontsize=12, fontweight='bold')
        ax4.legend(fontsize=10)
        ax4.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'robustness_performance_seasons.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: robustness_performance_seasons.png")
    
    def plot_rf_importance_stability(self):
        """Plot Random Forest feature importance stability."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # RF Judge importance
        rf_judge = self.results['rf_judge_robustness']
        features_j = rf_judge['features']
        imp_mean_j = [rf_judge['importance_mean'][f] for f in features_j]
        imp_std_j = [rf_judge['importance_std'][f] for f in features_j]
        
        sorted_idx = np.argsort(imp_mean_j)
        
        ax1.barh(range(len(features_j)), [imp_mean_j[i] for i in sorted_idx],
                xerr=[imp_std_j[i] for i in sorted_idx],
                color='steelblue', alpha=0.7, edgecolor='black',
                error_kw={'linewidth': 1.5})
        ax1.set_yticks(range(len(features_j)))
        ax1.set_yticklabels([features_j[i] for i in sorted_idx], fontsize=10)
        ax1.set_xlabel('Feature Importance', fontsize=12, fontweight='bold')
        ax1.set_title('RF Judge: Feature Importance Stability\n(Mean ± Std across seasons)',
                     fontsize=13, fontweight='bold')
        ax1.grid(axis='x', alpha=0.3)
        
        # RF Fan importance
        rf_fan = self.results['rf_fan_robustness']
        features_f = rf_fan['features']
        imp_mean_f = [rf_fan['importance_mean'][f] for f in features_f]
        imp_std_f = [rf_fan['importance_std'][f] for f in features_f]
        
        sorted_idx = np.argsort(imp_mean_f)
        
        ax2.barh(range(len(features_f)), [imp_mean_f[i] for i in sorted_idx],
                xerr=[imp_std_f[i] for i in sorted_idx],
                color='#e74c3c', alpha=0.7, edgecolor='black',
                error_kw={'linewidth': 1.5})
        ax2.set_yticks(range(len(features_f)))
        ax2.set_yticklabels([features_f[i] for i in sorted_idx], fontsize=10)
        ax2.set_xlabel('Feature Importance', fontsize=12, fontweight='bold')
        ax2.set_title('RF Fan: Feature Importance Stability\n(Mean ± Std across seasons)',
                     fontsize=13, fontweight='bold')
        ax2.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'robustness_rf_importance.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: robustness_rf_importance.png")
    
    def create_all_visualizations(self):
        """Create all robustness visualizations."""
        print("\nCreating robustness test visualizations...")
        
        self.plot_coefficient_stability()
        self.plot_performance_across_seasons()
        self.plot_rf_importance_stability()
        
        print("\nAll visualizations created successfully!")


if __name__ == "__main__":
    print("This module should be imported and used with CrossSeasonValidator results")
