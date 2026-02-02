"""
Visualization for Voting Method Comparison Analysis
MCM 2026 - Problem C, Task 2
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class VotingMethodVisualizer:
    """
    Create visualizations for voting method comparison results.
    """
    
    def __init__(self, comparison_results: Dict, output_dir: str):
        """
        Initialize visualizer.
        
        Parameters
        ----------
        comparison_results : Dict
            Results from VotingMethodComparison
        output_dir : str
            Directory to save visualizations
        """
        self.results = comparison_results
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def plot_method_agreement(self, summary: Dict):
        """Plot agreement between voting methods."""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        agreement_rate = summary['agreement_rate']
        disagreement_rate = 1 - agreement_rate
        
        colors = ['#2ecc71', '#e74c3c']
        labels = ['Methods Agree', 'Methods Disagree']
        sizes = [agreement_rate, disagreement_rate]
        
        wedges, texts, autotexts = ax.pie(
            sizes, labels=labels, colors=colors,
            autopct='%1.1f%%', startangle=90,
            textprops={'fontsize': 12}
        )
        
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
        
        ax.set_title('Voting Method Agreement Rate\n(Rank vs Percentage Method)',
                    fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'method_agreement.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: method_agreement.png")
    
    def plot_method_bias(self, bias_analysis: Dict):
        """Plot bias analysis showing which method favors judges vs fans."""
        fig, ax = plt.subplots(figsize=(12, 7))
        
        methods = ['Rank Method', 'Percentage Method']
        judge_corrs = [
            bias_analysis['rank_method']['mean_judge_correlation'],
            bias_analysis['pct_method']['mean_judge_correlation']
        ]
        fan_corrs = [
            bias_analysis['rank_method']['mean_fan_correlation'],
            bias_analysis['pct_method']['mean_fan_correlation']
        ]
        
        x = np.arange(len(methods))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, judge_corrs, width, label='Judge Correlation',
                      color='#3498db', alpha=0.8)
        bars2 = ax.bar(x + width/2, fan_corrs, width, label='Fan Correlation',
                      color='#e74c3c', alpha=0.8)
        
        ax.set_ylabel('Spearman Correlation Coefficient', fontsize=12)
        ax.set_title('Voting Method Bias Analysis\n(Correlation with Judge Scores and Fan Votes)',
                    fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(methods, fontsize=11)
        ax.legend(fontsize=11)
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim(0, 1.0)
        
        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}',
                       ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'method_bias.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: method_bias.png")
    
    def plot_controversial_cases_distribution(self, summary: Dict):
        """Plot distribution of controversial cases across seasons."""
        controversial_cases = summary['controversial_cases']
        
        if not controversial_cases:
            print("  No controversial cases to plot")
            return
        
        season_counts = {}
        for season, week, result in controversial_cases:
            season_counts[season] = season_counts.get(season, 0) + 1
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        seasons = sorted(season_counts.keys())
        counts = [season_counts[s] for s in seasons]
        
        bars = ax.bar(seasons, counts, color='#e74c3c', alpha=0.7, edgecolor='black')
        
        ax.set_xlabel('Season', fontsize=12)
        ax.set_ylabel('Number of Controversial Cases', fontsize=12)
        ax.set_title('Distribution of Controversial Cases by Season\n' +
                    '(Judge and Fan Disagree on Elimination)',
                    fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{int(height)}',
                       ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'controversial_cases_distribution.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: controversial_cases_distribution.png")
    
    def plot_correlation_distributions(self, bias_analysis: Dict):
        """Plot distributions of correlations."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Distribution of Method Correlations with Judge and Fan Components',
                    fontsize=14, fontweight='bold')
        
        # Rank method - Judge correlation
        ax = axes[0, 0]
        data = bias_analysis['rank_method']['judge_correlations']
        ax.hist(data, bins=20, color='#3498db', alpha=0.7, edgecolor='black')
        ax.axvline(np.mean(data), color='red', linestyle='--', linewidth=2,
                  label=f'Mean: {np.mean(data):.3f}')
        ax.set_xlabel('Correlation Coefficient', fontsize=10)
        ax.set_ylabel('Frequency', fontsize=10)
        ax.set_title('Rank Method - Judge Correlation', fontsize=11, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
        
        # Rank method - Fan correlation
        ax = axes[0, 1]
        data = bias_analysis['rank_method']['fan_correlations']
        ax.hist(data, bins=20, color='#e74c3c', alpha=0.7, edgecolor='black')
        ax.axvline(np.mean(data), color='red', linestyle='--', linewidth=2,
                  label=f'Mean: {np.mean(data):.3f}')
        ax.set_xlabel('Correlation Coefficient', fontsize=10)
        ax.set_ylabel('Frequency', fontsize=10)
        ax.set_title('Rank Method - Fan Correlation', fontsize=11, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
        
        # Percentage method - Judge correlation
        ax = axes[1, 0]
        data = bias_analysis['pct_method']['judge_correlations']
        ax.hist(data, bins=20, color='#3498db', alpha=0.7, edgecolor='black')
        ax.axvline(np.mean(data), color='red', linestyle='--', linewidth=2,
                  label=f'Mean: {np.mean(data):.3f}')
        ax.set_xlabel('Correlation Coefficient', fontsize=10)
        ax.set_ylabel('Frequency', fontsize=10)
        ax.set_title('Percentage Method - Judge Correlation', fontsize=11, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
        
        # Percentage method - Fan correlation
        ax = axes[1, 1]
        data = bias_analysis['pct_method']['fan_correlations']
        ax.hist(data, bins=20, color='#e74c3c', alpha=0.7, edgecolor='black')
        ax.axvline(np.mean(data), color='red', linestyle='--', linewidth=2,
                  label=f'Mean: {np.mean(data):.3f}')
        ax.set_xlabel('Correlation Coefficient', fontsize=10)
        ax.set_ylabel('Frequency', fontsize=10)
        ax.set_title('Percentage Method - Fan Correlation', fontsize=11, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'correlation_distributions.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: correlation_distributions.png")
    
    def plot_bottom_two_impact(self, bottom_two_analysis: Dict):
        """Plot impact of bottom-two judge decision mechanism."""
        total_changes = bottom_two_analysis['total_changes']
        change_rate = bottom_two_analysis['change_rate']
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        categories = ['Would Change\nOutcome', 'No Change']
        values = [change_rate, 1 - change_rate]
        colors = ['#f39c12', '#2ecc71']
        
        bars = ax.bar(categories, values, color=colors, alpha=0.8, edgecolor='black')
        
        ax.set_ylabel('Proportion', fontsize=12)
        ax.set_title('Impact of Bottom-Two Judge Decision Mechanism\n' +
                    '(Percentage of Cases Where Outcome Would Change)',
                    fontsize=14, fontweight='bold')
        ax.set_ylim(0, 1.0)
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height*100:.1f}%\n({int(height*total_changes/change_rate) if change_rate > 0 else 0} cases)',
                   ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'bottom_two_impact.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: bottom_two_impact.png")
    
    def create_all_visualizations(
        self,
        summary: Dict,
        bias_analysis: Dict,
        bottom_two_analysis: Dict
    ):
        """Create all visualizations."""
        print("\nCreating visualizations...")
        
        self.plot_method_agreement(summary)
        self.plot_method_bias(bias_analysis)
        self.plot_controversial_cases_distribution(summary)
        self.plot_correlation_distributions(bias_analysis)
        self.plot_bottom_two_impact(bottom_two_analysis)
        
        print("\nAll visualizations created successfully!")


if __name__ == "__main__":
    print("This module should be imported and used with VotingMethodComparison results")
