"""
Model Comparison using Wald Test
MCM 2026 - Problem C, Task 3

Compare Model A (Judge Score) and Model B (Fan Vote) coefficients
to test if they influence differently.
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class ModelComparison:
    """
    Compare Model A and Model B using Wald test.
    
    Wald test: W = (β_A - γ_B)² / (SE_β² + SE_γ²)
    """
    
    def __init__(
        self,
        model_a_results_path: str,
        model_b_results_path: str,
        output_dir: str
    ):
        """
        Initialize model comparison.
        
        Parameters
        ----------
        model_a_results_path : str
            Path to Model A results
        model_b_results_path : str
            Path to Model B results
        output_dir : str
            Directory to save outputs
        """
        self.model_a_path = model_a_results_path
        self.model_b_path = model_b_results_path
        self.output_dir = output_dir
        
        os.makedirs(output_dir, exist_ok=True)
        
        self.model_a_results = None
        self.model_b_results = None
        self.comparison_results = {}
    
    def load_results(self):
        """Load results from both models."""
        print("Loading Model A results...")
        data_a = np.load(self.model_a_path, allow_pickle=True)
        self.model_a_results = data_a['results'].item()
        
        print("Loading Model B results...")
        data_b = np.load(self.model_b_path, allow_pickle=True)
        self.model_b_results = data_b['results'].item()
        
        print("Results loaded successfully")
    
    def perform_wald_test(self):
        """
        Perform Wald test to compare coefficients.
        
        Test: H0: β_A = γ_B (same influence)
              H1: β_A ≠ γ_B (different influence)
        """
        print("\nPerforming Wald tests for model comparison...")
        
        # Extract significance tests
        sig_a = self.model_a_results['significance_tests']
        sig_b = self.model_b_results['wald_tests']
        
        features_a = sig_a['features']
        coefs_a = sig_a['coefficients']
        se_a = sig_a['std_errors']
        
        features_b = sig_b['features']
        coefs_b = sig_b['coefficients']
        se_b = sig_b['std_errors']
        
        # Find common features (excluding intercept)
        common_features = []
        for feat in features_a[1:]:  # Skip intercept
            if feat in features_b:
                common_features.append(feat)
        
        print(f"  Found {len(common_features)} common features")
        
        # Perform Wald test for each common feature
        wald_statistics = []
        p_values = []
        coef_diffs = []
        
        for feature in common_features:
            idx_a = features_a.index(feature)
            idx_b = features_b.index(feature)
            
            beta_a = coefs_a[idx_a]
            beta_b = coefs_b[idx_b]
            se_a_feat = se_a[idx_a]
            se_b_feat = se_b[idx_b]
            
            # Coefficient difference
            diff = beta_a - beta_b
            
            # Wald statistic: W = (β_A - β_B)² / (SE_A² + SE_B²)
            se_diff = np.sqrt(se_a_feat**2 + se_b_feat**2)
            wald_stat = (diff / se_diff) ** 2
            
            # P-value (chi-square distribution with df=1)
            p_val = 1 - stats.chi2.cdf(wald_stat, df=1)
            
            wald_statistics.append(wald_stat)
            p_values.append(p_val)
            coef_diffs.append(diff)
        
        self.comparison_results = {
            'features': common_features,
            'model_a_coefs': [coefs_a[features_a.index(f)] for f in common_features],
            'model_b_coefs': [coefs_b[features_b.index(f)] for f in common_features],
            'coefficient_differences': coef_diffs,
            'wald_statistics': wald_statistics,
            'p_values': p_values,
            'significant_05': [p < 0.05 for p in p_values],
            'significant_01': [p < 0.01 for p in p_values]
        }
        
        # Display results
        print("\nWald Test Results (Model A vs Model B):")
        print(f"{'Feature':<20} {'β_A':<10} {'γ_B':<10} {'Diff':<10} {'Wald':<10} {'p-value':<12} {'Sig'}")
        print("-" * 82)
        
        for i, feature in enumerate(common_features):
            sig_marker = '***' if p_values[i] < 0.001 else \
                        '**' if p_values[i] < 0.01 else \
                        '*' if p_values[i] < 0.05 else ''
            
            print(f"{feature:<20} {self.comparison_results['model_a_coefs'][i]:<10.4f} "
                  f"{self.comparison_results['model_b_coefs'][i]:<10.4f} "
                  f"{coef_diffs[i]:<10.4f} {wald_statistics[i]:<10.4f} "
                  f"{p_values[i]:<12.6f} {sig_marker}")
        
        print("\nSignificance codes: *** p<0.001, ** p<0.01, * p<0.05")
        print("Significant differences indicate features influence judge scores and fan votes differently")
        
        return self.comparison_results
    
    def visualize_comparison(self, charts_dir):
        """Create visualizations comparing the two models."""
        print("\nCreating comparison visualizations...")
        
        # Ensure charts directory exists
        os.makedirs(charts_dir, exist_ok=True)
        
        # Plot 1: Coefficient comparison
        fig, ax = plt.subplots(figsize=(12, 8))
        
        features = self.comparison_results['features']
        coefs_a = self.comparison_results['model_a_coefs']
        coefs_b = self.comparison_results['model_b_coefs']
        p_values = self.comparison_results['p_values']
        
        x = np.arange(len(features))
        width = 0.35
        
        # Color by significance of difference
        colors_diff = ['#e74c3c' if p < 0.05 else '#95a5a6' for p in p_values]
        
        bars1 = ax.bar(x - width/2, coefs_a, width, label='Model A (Judge)',
                      color='#3498db', alpha=0.7)
        bars2 = ax.bar(x + width/2, coefs_b, width, label='Model B (Fan)',
                      color='#e74c3c', alpha=0.7)
        
        ax.set_xlabel('Features', fontsize=12, fontweight='bold')
        ax.set_ylabel('Coefficient Value', fontsize=12, fontweight='bold')
        ax.set_title('Model Comparison: Judge Score vs Fan Vote Coefficients',
                    fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(features, rotation=45, ha='right', fontsize=10)
        ax.legend(fontsize=11)
        ax.axhline(y=0, color='black', linestyle='--', linewidth=1)
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(charts_dir, 'model_comparison_coefficients.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: model_comparison_coefficients.png")
        
        # Plot 2: Coefficient differences with significance
        fig, ax = plt.subplots(figsize=(12, 8))
        
        diffs = self.comparison_results['coefficient_differences']
        colors = ['#e74c3c' if p < 0.05 else '#95a5a6' for p in p_values]
        
        bars = ax.barh(range(len(features)), diffs, color=colors, alpha=0.7, edgecolor='black')
        
        ax.set_yticks(range(len(features)))
        ax.set_yticklabels(features, fontsize=10)
        ax.set_xlabel('Coefficient Difference (β_A - γ_B)', fontsize=12, fontweight='bold')
        ax.set_title('Coefficient Differences Between Models\n(Red = Significantly Different)',
                    fontsize=14, fontweight='bold')
        ax.axvline(x=0, color='black', linestyle='--', linewidth=2)
        ax.grid(axis='x', alpha=0.3)
        
        # Add significance markers
        for i, (bar, p) in enumerate(zip(bars, p_values)):
            if p < 0.05:
                sig_marker = '***' if p < 0.001 else '**' if p < 0.01 else '*'
                ax.text(bar.get_width(), bar.get_y() + bar.get_height()/2,
                       f' {sig_marker}', ha='left', va='center', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(os.path.join(charts_dir, 'model_comparison_differences.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: model_comparison_differences.png")
        
        # Plot 3: Scatter plot of coefficients
        fig, ax = plt.subplots(figsize=(10, 10))
        
        ax.scatter(coefs_a, coefs_b, s=100, alpha=0.6, c='steelblue', edgecolor='black')
        
        # Add diagonal line (where β_A = γ_B)
        min_val = min(min(coefs_a), min(coefs_b))
        max_val = max(max(coefs_a), max(coefs_b))
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2,
               label='β_A = γ_B')
        
        # Label significant differences
        for i, (ca, cb, feat, p) in enumerate(zip(coefs_a, coefs_b, features, p_values)):
            if p < 0.05:
                ax.annotate(feat, (ca, cb), fontsize=9, alpha=0.7)
        
        ax.set_xlabel('Model A Coefficient (Judge Score)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Model B Coefficient (Fan Vote)', fontsize=12, fontweight='bold')
        ax.set_title('Coefficient Correlation Between Models',
                    fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(charts_dir, 'model_comparison_scatter.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: model_comparison_scatter.png")
    
    def save_results(self):
        """Save comparison results."""
        output_file = os.path.join(self.output_dir, 'model_comparison_results.npz')
        
        np.savez_compressed(
            output_file,
            comparison_results=self.comparison_results
        )
        
        print(f"\nResults saved to {output_file}")


if __name__ == "__main__":
    model_a_results = "../results/model_a_results.npz"
    model_b_results = "../results/model_b_results.npz"
    output_dir = "../results"
    charts_dir = "../charts"
    
    # Initialize comparison
    comparator = ModelComparison(
        model_a_results_path=model_a_results,
        model_b_results_path=model_b_results,
        output_dir=output_dir
    )
    
    # Load results
    comparator.load_results()
    
    # Perform Wald test
    comparator.perform_wald_test()
    
    # Visualize (save charts to charts folder)
    comparator.visualize_comparison(charts_dir)
    
    # Save results
    comparator.save_results()
    
    print("\n" + "="*80)
    print("Model Comparison Completed Successfully!")
    print("="*80)
