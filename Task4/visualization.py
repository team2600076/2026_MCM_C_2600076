"""
Visualization for Fusion Scoring System and System Comparison
MCM 2026 - Problem C, Task 4
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class Task4Visualizer:
    """
    Create visualizations for fusion system and system comparison.
    """
    
    def __init__(
        self,
        fusion_results: Dict,
        comparison_results: Dict,
        output_dir: str
    ):
        """
        Initialize visualizer.
        
        Parameters
        ----------
        fusion_results : Dict
            Fusion system results
        comparison_results : Dict
            System comparison results
        output_dir : str
            Directory to save visualizations
        """
        self.fusion_results = fusion_results
        self.comparison_results = comparison_results
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def plot_weight_evolution(self, sample_seasons=[1, 10, 20, 30]):
        """Plot how weights evolve across weeks in sample seasons."""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flatten()
        
        for idx, season in enumerate(sample_seasons):
            if idx >= len(axes) or season not in self.fusion_results:
                continue
            
            ax = axes[idx]
            
            weeks = sorted(self.fusion_results[season].keys())
            alphas = []
            betas = []
            gammas = []
            
            for week in weeks:
                week_results = self.fusion_results[season][week]
                if week_results:
                    # Get weights from first contestant (same for all)
                    first_contestant = list(week_results.values())[0]
                    alphas.append(first_contestant['alpha'])
                    betas.append(first_contestant['beta'])
                    gammas.append(first_contestant['gamma'])
            
            ax.plot(weeks, alphas, 'o-', label='Judge Weight (α)', 
                   color='steelblue', linewidth=2, markersize=6)
            ax.plot(weeks, betas, 's-', label='Audience Weight (β)', 
                   color='#e74c3c', linewidth=2, markersize=6)
            ax.plot(weeks, gammas, '^-', label='Stability Weight (γ)', 
                   color='#2ecc71', linewidth=2, markersize=6)
            
            ax.set_xlabel('Week', fontsize=11, fontweight='bold')
            ax.set_ylabel('Weight', fontsize=11, fontweight='bold')
            ax.set_title(f'Season {season}: Dynamic Weight Evolution', 
                        fontsize=12, fontweight='bold')
            ax.legend(fontsize=10)
            ax.grid(alpha=0.3)
            ax.set_ylim([0, 1])
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'fusion_weight_evolution.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: fusion_weight_evolution.png")
    
    def plot_component_contributions(self, sample_season=20):
        """Plot component contributions for a sample season."""
        if sample_season not in self.fusion_results:
            sample_season = list(self.fusion_results.keys())[0]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Select 4 representative weeks
        all_weeks = sorted(self.fusion_results[sample_season].keys())
        if len(all_weeks) >= 4:
            sample_weeks = [all_weeks[0], all_weeks[len(all_weeks)//3], 
                           all_weeks[2*len(all_weeks)//3], all_weeks[-1]]
        else:
            sample_weeks = all_weeks
        
        for idx, week in enumerate(sample_weeks[:4]):
            ax = axes[idx // 2, idx % 2]
            
            week_results = self.fusion_results[sample_season][week]
            contestants = list(week_results.keys())
            
            judge_comps = [week_results[c]['judge_component'] for c in contestants]
            vote_comps = [week_results[c]['vote_component'] for c in contestants]
            stability_comps = [week_results[c]['stability_component'] for c in contestants]
            
            x = np.arange(len(contestants))
            width = 0.25
            
            ax.bar(x - width, judge_comps, width, label='Judge', 
                  color='steelblue', alpha=0.7)
            ax.bar(x, vote_comps, width, label='Audience', 
                  color='#e74c3c', alpha=0.7)
            ax.bar(x + width, stability_comps, width, label='Stability', 
                  color='#2ecc71', alpha=0.7)
            
            ax.set_xlabel('Contestants', fontsize=10, fontweight='bold')
            ax.set_ylabel('Component Score', fontsize=10, fontweight='bold')
            ax.set_title(f'Week {week}: Component Breakdown', 
                        fontsize=11, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels([f'C{i+1}' for i in range(len(contestants))], 
                              fontsize=8, rotation=45)
            ax.legend(fontsize=9)
            ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'fusion_component_contributions.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: fusion_component_contributions.png")
    
    def plot_system_comparison_overview(self):
        """Plot overall comparison of three systems."""
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # Extract aggregated data
        aggregated = self.comparison_results['aggregated']
        systems = ['rank', 'percent', 'fusion']
        system_labels = ['Rank-Based', 'Percent-Based', 'Fusion']
        colors = ['steelblue', '#e74c3c', '#2ecc71']
        
        # Plot 1: Fairness comparison
        fairness_means = [aggregated['fairness_avg'][s] for s in systems]
        fairness_stds = [aggregated['fairness_std'][s] for s in systems]
        
        axes[0].bar(range(3), fairness_means, yerr=fairness_stds,
                   color=colors, alpha=0.7, edgecolor='black',
                   error_kw={'linewidth': 1.5})
        axes[0].set_xticks(range(3))
        axes[0].set_xticklabels(system_labels, fontsize=10)
        axes[0].set_ylabel('Fairness Score', fontsize=12, fontweight='bold')
        axes[0].set_title('Fairness Comparison', fontsize=13, fontweight='bold')
        axes[0].grid(axis='y', alpha=0.3)
        axes[0].set_ylim([0, 1])
        
        # Plot 2: Excitement comparison
        excitement_means = [aggregated['excitement_avg'][s] for s in systems]
        excitement_stds = [aggregated['excitement_std'][s] for s in systems]
        
        axes[1].bar(range(3), excitement_means, yerr=excitement_stds,
                   color=colors, alpha=0.7, edgecolor='black',
                   error_kw={'linewidth': 1.5})
        axes[1].set_xticks(range(3))
        axes[1].set_xticklabels(system_labels, fontsize=10)
        axes[1].set_ylabel('Excitement Score', fontsize=12, fontweight='bold')
        axes[1].set_title('Excitement Comparison', fontsize=13, fontweight='bold')
        axes[1].grid(axis='y', alpha=0.3)
        axes[1].set_ylim([0, 2])
        
        # Plot 3: Balanced score comparison
        balanced_means = [aggregated['balanced_avg'][s] for s in systems]
        balanced_stds = [aggregated['balanced_std'][s] for s in systems]
        
        bars = axes[2].bar(range(3), balanced_means, yerr=balanced_stds,
                          color=colors, alpha=0.7, edgecolor='black',
                          error_kw={'linewidth': 1.5})
        
        # Highlight the best
        best_idx = np.argmax(balanced_means)
        bars[best_idx].set_edgecolor('gold')
        bars[best_idx].set_linewidth(3)
        
        axes[2].set_xticks(range(3))
        axes[2].set_xticklabels(system_labels, fontsize=10)
        axes[2].set_ylabel('Balanced Score', fontsize=12, fontweight='bold')
        axes[2].set_title('Overall Performance\n(Fairness + Excitement)', 
                         fontsize=13, fontweight='bold')
        axes[2].grid(axis='y', alpha=0.3)
        axes[2].set_ylim([0, 1])
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'system_comparison_overview.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: system_comparison_overview.png")
    
    def plot_fairness_excitement_tradeoff(self):
        """Plot fairness vs excitement tradeoff for all systems."""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        aggregated = self.comparison_results['aggregated']
        systems = ['rank', 'percent', 'fusion']
        system_labels = ['Rank-Based', 'Percent-Based', 'Fusion']
        colors = ['steelblue', '#e74c3c', '#2ecc71']
        markers = ['o', 's', '^']
        
        for idx, system in enumerate(systems):
            fairness = aggregated['fairness_avg'][system]
            excitement = aggregated['excitement_avg'][system]
            fairness_std = aggregated['fairness_std'][system]
            excitement_std = aggregated['excitement_std'][system]
            
            ax.errorbar(fairness, excitement, 
                       xerr=fairness_std, yerr=excitement_std,
                       marker=markers[idx], markersize=15, 
                       color=colors[idx], label=system_labels[idx],
                       capsize=5, capthick=2, linewidth=2, alpha=0.7)
        
        ax.set_xlabel('Fairness Score', fontsize=13, fontweight='bold')
        ax.set_ylabel('Excitement Score', fontsize=13, fontweight='bold')
        ax.set_title('Fairness vs Excitement Tradeoff\n(Ideal: Upper Right)', 
                    fontsize=14, fontweight='bold')
        ax.legend(fontsize=12, loc='best')
        ax.grid(alpha=0.3)
        
        # Add diagonal line representing equal balance
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        ax.plot([0, 1], [0, 2], 'k--', alpha=0.3, linewidth=1.5, 
               label='Equal Balance Line')
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'fairness_excitement_tradeoff.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: fairness_excitement_tradeoff.png")
    
    def plot_detailed_metrics(self):
        """Plot detailed fairness and excitement metrics breakdown."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Sample one season for detailed breakdown
        sample_season = list(self.comparison_results['comparison_results'].keys())[10]
        season_data = self.comparison_results['comparison_results'][sample_season]
        
        systems = ['rank', 'percent', 'fusion']
        system_labels = ['Rank', 'Percent', 'Fusion']
        
        # Fairness metrics
        fairness_metrics = ['F1_technical_consistency', 'F2_popularity_suppression', 
                           'F3_anomaly_elimination']
        fairness_labels = ['Technical\nConsistency', 'Popularity\nSuppression', 
                          'Anomaly\nElimination']
        
        x = np.arange(len(fairness_metrics))
        width = 0.25
        
        for idx, system in enumerate(systems):
            values = [season_data['systems'][system]['fairness'][m] 
                     for m in fairness_metrics]
            ax1.bar(x + idx*width, values, width, label=system_labels[idx],
                   alpha=0.7, edgecolor='black')
        
        ax1.set_xlabel('Fairness Metrics', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax1.set_title(f'Fairness Metrics Breakdown (Season {sample_season})', 
                     fontsize=13, fontweight='bold')
        ax1.set_xticks(x + width)
        ax1.set_xticklabels(fairness_labels, fontsize=10)
        ax1.legend(fontsize=10)
        ax1.grid(axis='y', alpha=0.3)
        ax1.set_ylim([0, 1])
        
        # Excitement metrics
        excitement_metrics = ['E1_vote_entropy', 'E2_suspense_index', 
                             'E3_topic_retention']
        excitement_labels = ['Vote\nEntropy', 'Suspense\nIndex', 
                            'Topic\nRetention']
        
        x = np.arange(len(excitement_metrics))
        
        for idx, system in enumerate(systems):
            values = [season_data['systems'][system]['excitement'][m] 
                     for m in excitement_metrics]
            # Normalize E1 to [0,1] range for visualization
            values[0] = values[0] / 2.5  # Typical max entropy ~2.5
            ax2.bar(x + idx*width, values, width, label=system_labels[idx],
                   alpha=0.7, edgecolor='black')
        
        ax2.set_xlabel('Excitement Metrics', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Score (Normalized)', fontsize=12, fontweight='bold')
        ax2.set_title(f'Excitement Metrics Breakdown (Season {sample_season})', 
                     fontsize=13, fontweight='bold')
        ax2.set_xticks(x + width)
        ax2.set_xticklabels(excitement_labels, fontsize=10)
        ax2.legend(fontsize=10)
        ax2.grid(axis='y', alpha=0.3)
        ax2.set_ylim([0, 1])
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'detailed_metrics_breakdown.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: detailed_metrics_breakdown.png")
    
    def create_all_visualizations(self):
        """Create all visualizations."""
        print("\nCreating Task4 visualizations...")
        
        self.plot_weight_evolution()
        self.plot_component_contributions()
        self.plot_system_comparison_overview()
        self.plot_fairness_excitement_tradeoff()
        self.plot_detailed_metrics()
        
        print("\nAll visualizations created successfully!")


if __name__ == "__main__":
    print("This module should be imported and used with fusion and comparison results")
