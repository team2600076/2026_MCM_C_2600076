"""
Visualization for Model B (Fan Vote Softmax Regression)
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


class ModelBVisualizer:
    """
    Create visualizations for Model B results.
    """
    
    def __init__(self, model_results: Dict, model_data: pd.DataFrame, output_dir: str):
        """
        Initialize visualizer.
        
        Parameters
        ----------
        model_results : Dict
            Results from FanVoteModel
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
        """Plot Softmax regression coefficients with significance."""
        wald_tests = self.results['wald_tests']
        
        features = wald_tests['features'][1:]  # Exclude intercept
        coefs = wald_tests['coefficients'][1:]
        std_errors = wald_tests['std_errors'][1:]
        p_values = wald_tests['p_values'][1:]
        
        # Sort by absolute coefficient value
        sorted_indices = np.argsort(np.abs(coefs))[::-1]
        features = [features[i] for i in sorted_indices]
        coefs = coefs[sorted_indices]
        std_errors = std_errors[sorted_indices]
        p_values = p_values[sorted_indices]
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        y_pos = np.arange(len(features))
        
        # Color by significance
        colors = ['#e74c3c' if p < 0.001 else 
                 '#f39c12' if p < 0.01 else
                 '#3498db' if p < 0.05 else
                 '#95a5a6' for p in p_values]
        
        ax.barh(y_pos, coefs, xerr=1.96*std_errors,
               color=colors, alpha=0.7, edgecolor='black')
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(features, fontsize=10)
        ax.set_xlabel('Coefficient Value', fontsize=12, fontweight='bold')
        ax.set_title('Model B: Softmax Regression Coefficients\n(Fan Vote Model)',
                    fontsize=14, fontweight='bold')
        ax.axvline(x=0, color='black', linestyle='--', linewidth=1)
        ax.grid(axis='x', alpha=0.3)
        
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#e74c3c', alpha=0.7, label='p < 0.001 ***'),
            Patch(facecolor='#f39c12', alpha=0.7, label='p < 0.01 **'),
            Patch(facecolor='#3498db', alpha=0.7, label='p < 0.05 *'),
            Patch(facecolor='#95a5a6', alpha=0.7, label='Not significant')
        ]
        ax.legend(handles=legend_elements, loc='best', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'model_b_coefficients.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: model_b_coefficients.png")
    
    def plot_feature_importance(self):
        """Plot feature importance ranking."""
        importance = self.results['feature_importance']
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        features = importance['features']
        importances = importance['importance']
        
        y_pos = np.arange(len(features))
        
        bars = ax.barh(y_pos, importances, color='#e74c3c', alpha=0.7, edgecolor='black')
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(features, fontsize=10)
        ax.set_xlabel('Importance (|Coefficient|)', fontsize=12, fontweight='bold')
        ax.set_title('Model B: Feature Importance Ranking',
                    fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height()/2.,
                   f'{width:.4f}',
                   ha='left', va='center', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'model_b_feature_importance.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: model_b_feature_importance.png")
    
    def create_all_visualizations(self):
        """Create all visualizations."""
        print("\nCreating Model B visualizations...")
        
        self.plot_coefficients()
        self.plot_feature_importance()
        
        print("\nAll visualizations created successfully!")


if __name__ == "__main__":
    print("This module should be imported and used with FanVoteModel results")
