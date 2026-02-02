"""
Prior Sensitivity Test for MCMC Model
MCM 2026 - Problem C, Task 1

This module implements prior sensitivity analysis to test the robustness
of the MCMC model for estimating fan votes in Dancing with the Stars.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Any
from tqdm import tqdm

# Set matplotlib to use a font that supports Chinese characters
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# Add parent directory to path to import MCMC model
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'MCMC_model'))
from mcmc_model import DWTSMCMCModel


class PriorSensitivityTest:
    """
    Prior sensitivity analysis for MCMC model.
    
    This class tests how changes in prior distribution parameters (alpha values)
    affect the posterior estimates of fan votes.
    """
    
    def __init__(
        self,
        preprocessed_data_path: str,
        baseline_results_path: str,
        output_dir: str,
        charts_dir: str
    ):
        """
        Initialize the prior sensitivity test.
        
        Parameters
        ----------
        preprocessed_data_path : str
            Path to preprocessed data
        baseline_results_path : str
            Path to baseline MCMC results
        output_dir : str
            Directory to save test results
        charts_dir : str
            Directory to save charts
        """
        self.preprocessed_data_path = preprocessed_data_path
        self.baseline_results_path = baseline_results_path
        self.output_dir = output_dir
        self.charts_dir = charts_dir
        
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(charts_dir, exist_ok=True)
        
        self.baseline_results = None
        self.load_baseline_results()
        
        self.test_results = {}
        
    def load_baseline_results(self):
        """Load baseline MCMC results."""
        print(f"Loading baseline results from {self.baseline_results_path}")
        data = np.load(self.baseline_results_path, allow_pickle=True)
        self.baseline_results = data['results'].item()
        print("Baseline results loaded successfully")
    
    def define_prior_configurations(self) -> Dict[str, Dict[str, float]]:
        """
        Define different prior configurations for sensitivity testing.
        
        Returns
        -------
        Dict[str, Dict[str, float]]
            Dictionary of prior configurations
        """
        configs = {
            'baseline': {
                'description': 'Baseline Prior (Original Settings)',
                'athlete_factor': 1.2,
                'actor_factor': 1.1,
                'age_factor': 1.1,
                'country_factor': 1.05
            },
            'uniform': {
                'description': 'Uniform Prior (Uninformative)',
                'athlete_factor': 1.0,
                'actor_factor': 1.0,
                'age_factor': 1.0,
                'country_factor': 1.0
            },
            'strong': {
                'description': 'Strong Attribute Weights',
                'athlete_factor': 1.5,
                'actor_factor': 1.3,
                'age_factor': 1.2,
                'country_factor': 1.1
            },
            'weak': {
                'description': 'Weak Attribute Weights',
                'athlete_factor': 1.05,
                'actor_factor': 1.02,
                'age_factor': 1.02,
                'country_factor': 1.01
            },
            'athlete_only': {
                'description': 'Athlete Emphasis Only',
                'athlete_factor': 1.5,
                'actor_factor': 1.0,
                'age_factor': 1.0,
                'country_factor': 1.0
            },
            'age_only': {
                'description': 'Age Emphasis Only',
                'athlete_factor': 1.0,
                'actor_factor': 1.0,
                'age_factor': 1.3,
                'country_factor': 1.0
            }
        }
        return configs
    
    def run_mcmc_with_prior(
        self,
        prior_config: Dict[str, float],
        config_name: str,
        sample_seasons: List[int] = None
    ) -> Dict:
        """
        Run MCMC model with a specific prior configuration.
        
        Parameters
        ----------
        prior_config : Dict[str, float]
            Prior configuration parameters
        config_name : str
            Name of the configuration
        sample_seasons : List[int], optional
            List of seasons to sample (for faster testing)
            
        Returns
        -------
        Dict
            MCMC results
        """
        print(f"\n{'='*60}")
        print(f"Running MCMC with prior: {config_name}")
        print(f"Configuration: {prior_config}")
        print(f"{'='*60}")
        
        model = DWTSMCMCModelCustomPrior(
            preprocessed_data_path=self.preprocessed_data_path,
            output_dir=os.path.join(self.output_dir, config_name),
            n_iter=5000,
            burn_in=1000,
            prior_config=prior_config
        )
        
        model.load_data()
        
        if sample_seasons:
            model.run_model_on_seasons(sample_seasons)
        else:
            model.run_model()
        
        return model.mcmc_results
    
    def compare_results(
        self,
        baseline_results: Dict,
        test_results: Dict,
        config_name: str
    ) -> Dict[str, float]:
        """
        Compare baseline results with test results.
        
        Parameters
        ----------
        baseline_results : Dict
            Baseline MCMC results
        test_results : Dict
            Test MCMC results
        config_name : str
            Name of test configuration
            
        Returns
        -------
        Dict[str, float]
            Comparison metrics
        """
        differences = []
        correlations = []
        relative_errors = []
        
        for season in baseline_results.keys():
            if season not in test_results:
                continue
                
            for week in baseline_results[season].keys():
                if week not in test_results[season]:
                    continue
                
                baseline_week = baseline_results[season][week]
                test_week = test_results[season][week]
                
                baseline_votes = baseline_week['mean_votes']
                test_votes = test_week['mean_votes']
                
                common_contestants = set(baseline_votes.keys()) & set(test_votes.keys())
                
                if len(common_contestants) < 2:
                    continue
                
                baseline_vals = np.array([baseline_votes[c] for c in common_contestants])
                test_vals = np.array([test_votes[c] for c in common_contestants])
                
                diff = np.abs(baseline_vals - test_vals)
                differences.extend(diff)
                
                if len(baseline_vals) > 2:
                    corr = np.corrcoef(baseline_vals, test_vals)[0, 1]
                    correlations.append(corr)
                
                rel_error = diff / (baseline_vals + 1e-10)
                relative_errors.extend(rel_error)
        
        metrics = {
            'mean_absolute_difference': np.mean(differences) if differences else 0,
            'max_absolute_difference': np.max(differences) if differences else 0,
            'std_absolute_difference': np.std(differences) if differences else 0,
            'mean_correlation': np.mean(correlations) if correlations else 0,
            'min_correlation': np.min(correlations) if correlations else 0,
            'mean_relative_error': np.mean(relative_errors) if relative_errors else 0,
            'median_relative_error': np.median(relative_errors) if relative_errors else 0,
            'max_relative_error': np.max(relative_errors) if relative_errors else 0
        }
        
        return metrics
    
    def run_all_tests(self, sample_seasons: List[int] = None):
        """
        Run all prior sensitivity tests.
        
        Parameters
        ----------
        sample_seasons : List[int], optional
            Sample seasons for faster testing
        """
        configs = self.define_prior_configurations()
        
        print("\n" + "="*80)
        print("Starting Prior Sensitivity Analysis")
        print("="*80)
        
        for config_name, config in configs.items():
            if config_name == 'baseline':
                continue
            
            results = self.run_mcmc_with_prior(
                config, 
                config_name,
                sample_seasons
            )
            
            metrics = self.compare_results(
                self.baseline_results,
                results,
                config_name
            )
            
            self.test_results[config_name] = {
                'config': config,
                'results': results,
                'metrics': metrics
            }
            
            print(f"\n{config_name} - {config['description']}")
            print(f"  Mean Abs Diff: {metrics['mean_absolute_difference']:.4f}")
            print(f"  Max Abs Diff: {metrics['max_absolute_difference']:.4f}")
            print(f"  Mean Correlation: {metrics['mean_correlation']:.4f}")
            print(f"  Mean Rel Error: {metrics['mean_relative_error']:.4f}")
        
        print("\n" + "="*80)
        print("Prior Sensitivity Analysis Completed")
        print("="*80)
    
    def create_visualizations(self):
        """Create visualizations for sensitivity analysis."""
        print("\nCreating visualizations...")
        
        self._plot_metrics_comparison()
        self._plot_estimate_scatter()
        self._plot_distribution_comparison()
        self._plot_relative_error_distribution()
        
        print("Visualizations created successfully")
    
    def _plot_metrics_comparison(self):
        """Plot comparison of metrics across different priors."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Prior Sensitivity Test: Metrics Comparison', fontsize=16, fontweight='bold')
        
        configs = list(self.test_results.keys())
        metrics_to_plot = [
            ('mean_absolute_difference', 'Mean Absolute Difference'),
            ('mean_correlation', 'Mean Correlation'),
            ('mean_relative_error', 'Mean Relative Error (%)'),
            ('max_absolute_difference', 'Max Absolute Difference')
        ]
        
        for idx, (metric_name, metric_label) in enumerate(metrics_to_plot):
            ax = axes[idx // 2, idx % 2]
            
            values = [self.test_results[c]['metrics'][metric_name] for c in configs]
            
            if 'relative' in metric_name:
                values = [v * 100 for v in values]
            
            bars = ax.bar(range(len(configs)), values, color='steelblue', alpha=0.7)
            ax.set_xticks(range(len(configs)))
            ax.set_xticklabels(configs, rotation=45, ha='right')
            ax.set_ylabel(metric_label, fontsize=11)
            ax.set_title(metric_label, fontsize=12, fontweight='bold')
            ax.grid(axis='y', alpha=0.3)
            
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}',
                       ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.charts_dir, 'robustness_metrics_comparison.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: robustness_metrics_comparison.png")
    
    def _plot_estimate_scatter(self):
        """Create scatter plots comparing baseline and test estimates."""
        n_configs = len(self.test_results)
        
        # Use GridSpec for better control of subplot positions
        from matplotlib.gridspec import GridSpec
        
        fig = plt.figure(figsize=(18, 12))
        fig.suptitle('Prior Sensitivity Test: Estimate Comparison', fontsize=16, fontweight='bold')
        
        gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
        
        axes = []
        for idx, (config_name, test_data) in enumerate(self.test_results.items()):
            if idx >= 6:
                break
            
            # For the second row with only 2 plots, center them
            if n_configs == 5 and idx >= 3:
                # Place them in columns 0.5 and 2 (centered in a 3-column grid)
                if idx == 3:
                    ax = fig.add_subplot(gs[1, 0])
                else:  # idx == 4
                    ax = fig.add_subplot(gs[1, 2])
            else:
                row = idx // 3
                col = idx % 3
                ax = fig.add_subplot(gs[row, col])
            
            axes.append(ax)
            
            baseline_vals = []
            test_vals = []
            
            for season in self.baseline_results.keys():
                if season not in test_data['results']:
                    continue
                    
                for week in self.baseline_results[season].keys():
                    if week not in test_data['results'][season]:
                        continue
                    
                    baseline_week = self.baseline_results[season][week]
                    test_week = test_data['results'][season][week]
                    
                    baseline_votes = baseline_week['mean_votes']
                    test_votes = test_week['mean_votes']
                    
                    common = set(baseline_votes.keys()) & set(test_votes.keys())
                    
                    for contestant in common:
                        baseline_vals.append(baseline_votes[contestant])
                        test_vals.append(test_votes[contestant])
            
            ax.scatter(baseline_vals, test_vals, alpha=0.5, s=20, color='steelblue')
            
            min_val = min(min(baseline_vals), min(test_vals))
            max_val = max(max(baseline_vals), max(test_vals))
            ax.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.7, linewidth=2)
            
            if len(baseline_vals) > 0:
                corr = np.corrcoef(baseline_vals, test_vals)[0, 1]
                ax.text(0.05, 0.95, f'r = {corr:.4f}', 
                       transform=ax.transAxes, fontsize=11,
                       verticalalignment='top',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            
            ax.set_xlabel('Baseline Estimate', fontsize=10)
            ax.set_ylabel(f'{config_name}\nEstimate', fontsize=10)
            ax.set_title(test_data['config']['description'], fontsize=11, fontweight='bold')
            ax.grid(alpha=0.3)
        
        for idx in range(len(self.test_results), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.charts_dir, 'robustness_scatter_comparison.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: robustness_scatter_comparison.png")
    
    def _plot_distribution_comparison(self):
        """Plot distribution comparison using box plots."""
        fig, ax = plt.subplots(figsize=(14, 8))
        
        all_differences = []
        labels = []
        
        for config_name, test_data in self.test_results.items():
            differences = []
            
            for season in self.baseline_results.keys():
                if season not in test_data['results']:
                    continue
                    
                for week in self.baseline_results[season].keys():
                    if week not in test_data['results'][season]:
                        continue
                    
                    baseline_week = self.baseline_results[season][week]
                    test_week = test_data['results'][season][week]
                    
                    baseline_votes = baseline_week['mean_votes']
                    test_votes = test_week['mean_votes']
                    
                    common = set(baseline_votes.keys()) & set(test_votes.keys())
                    
                    for contestant in common:
                        diff = abs(baseline_votes[contestant] - test_votes[contestant])
                        differences.append(diff)
            
            all_differences.append(differences)
            labels.append(config_name)
        
        bp = ax.boxplot(all_differences, labels=labels, patch_artist=True,
                       showmeans=True, meanline=True)
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(labels)))
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax.set_ylabel('Absolute Difference', fontsize=12)
        ax.set_title('Prior Sensitivity Test: Distribution of Estimate Differences', 
                    fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        plt.xticks(rotation=45, ha='right')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.charts_dir, 'robustness_distribution_comparison.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: robustness_distribution_comparison.png")
    
    def _plot_relative_error_distribution(self):
        """Plot relative error distribution."""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Prior Sensitivity Test: Relative Error Distribution', 
                    fontsize=16, fontweight='bold')
        
        axes = axes.flatten()
        
        for idx, (config_name, test_data) in enumerate(self.test_results.items()):
            if idx >= len(axes):
                break
                
            ax = axes[idx]
            
            relative_errors = []
            
            for season in self.baseline_results.keys():
                if season not in test_data['results']:
                    continue
                    
                for week in self.baseline_results[season].keys():
                    if week not in test_data['results'][season]:
                        continue
                    
                    baseline_week = self.baseline_results[season][week]
                    test_week = test_data['results'][season][week]
                    
                    baseline_votes = baseline_week['mean_votes']
                    test_votes = test_week['mean_votes']
                    
                    common = set(baseline_votes.keys()) & set(test_votes.keys())
                    
                    for contestant in common:
                        baseline_val = baseline_votes[contestant]
                        test_val = test_votes[contestant]
                        rel_error = abs(baseline_val - test_val) / (baseline_val + 1e-10) * 100
                        relative_errors.append(rel_error)
            
            ax.hist(relative_errors, bins=30, color='steelblue', alpha=0.7, edgecolor='black')
            
            mean_error = np.mean(relative_errors)
            median_error = np.median(relative_errors)
            ax.axvline(mean_error, color='red', linestyle='--', linewidth=2, 
                      label=f'Mean: {mean_error:.2f}%')
            ax.axvline(median_error, color='green', linestyle='--', linewidth=2, 
                      label=f'Median: {median_error:.2f}%')
            
            ax.set_xlabel('Relative Error (%)', fontsize=10)
            ax.set_ylabel('Frequency', fontsize=10)
            ax.set_title(test_data['config']['description'], fontsize=11, fontweight='bold')
            ax.legend(fontsize=9)
            ax.grid(alpha=0.3)
        
        for idx in range(len(self.test_results), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.charts_dir, 'robustness_relative_error_distribution.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: robustness_relative_error_distribution.png")
    
    def save_results(self):
        """Save test results to file."""
        results_file = os.path.join(self.output_dir, 'sensitivity_test_results.npz')
        np.savez_compressed(results_file, test_results=self.test_results)
        print(f"\nTest results saved to: {results_file}")


class DWTSMCMCModelCustomPrior(DWTSMCMCModel):
    """
    Extended MCMC model with customizable prior configuration.
    """
    
    def __init__(
        self,
        preprocessed_data_path: str,
        output_dir: str,
        random_seed: int = 42,
        n_iter: int = 10000,
        burn_in: int = 2000,
        prior_config: Dict[str, float] = None
    ):
        """
        Initialize with custom prior configuration.
        
        Parameters
        ----------
        prior_config : Dict[str, float], optional
            Custom prior configuration
        """
        super().__init__(preprocessed_data_path, output_dir, random_seed, n_iter, burn_in)
        self.prior_config = prior_config if prior_config else {}
    
    def _calculate_prior_alphas(
        self,
        season: int,
        week: int,
        week_data: Dict[str, Any]
    ) -> np.ndarray:
        """
        Calculate Dirichlet prior alphas with custom configuration.
        """
        contestants = week_data['contestants_present']
        attributes = week_data['attributes']
        n_contestants = len(contestants)
        
        base_alpha = 1.0
        alphas = np.ones(n_contestants) * base_alpha
        
        athlete_factor = self.prior_config.get('athlete_factor', 1.2)
        actor_factor = self.prior_config.get('actor_factor', 1.1)
        age_factor = self.prior_config.get('age_factor', 1.1)
        country_factor = self.prior_config.get('country_factor', 1.05)
        
        for i, contestant in enumerate(contestants):
            contestant_attr = attributes.get(contestant, {})
            
            industry = contestant_attr.get('industry', '').lower()
            if 'athlete' in industry:
                alphas[i] *= athlete_factor
            elif 'actor' in industry or 'actress' in industry:
                alphas[i] *= actor_factor
            
            age = contestant_attr.get('age', 0)
            if 20 <= age <= 35:
                alphas[i] *= age_factor
            
            country = contestant_attr.get('country', '').lower()
            if 'united states' in country:
                alphas[i] *= country_factor
        
        return alphas
    
    def run_model_on_seasons(self, seasons: List[int]):
        """
        Run model on specific seasons only.
        
        Parameters
        ----------
        seasons : List[int]
            List of season numbers to process
        """
        print(f"Running MCMC model on seasons: {seasons}")
        
        for season in tqdm(seasons, desc="Seasons"):
            if season not in self.data['mcmc_data']:
                continue
                
            self.mcmc_results[season] = {}
            
            for week in sorted(self.data['mcmc_data'][season].keys()):
                week_data = self.data['mcmc_data'][season][week]
                
                if (len(week_data['eliminated']) == 0 or 
                    len(week_data['contestants_present']) <= 1):
                    continue
                
                print(f"Running MCMC for Season {season}, Week {week}")
                
                result = self._run_mcmc_for_week(season, week, week_data)
                self.mcmc_results[season][week] = result
        
        print("MCMC model execution completed for selected seasons")


if __name__ == "__main__":
    preprocessed_data = "../data_preprocessing/preprocessed_data.npz"
    baseline_results = "../MCMC_model/results/mcmc_results.npz"
    output_dir = "test_results"
    charts_dir = "../../charts"
    
    tester = PriorSensitivityTest(
        preprocessed_data_path=preprocessed_data,
        baseline_results_path=baseline_results,
        output_dir=output_dir,
        charts_dir=charts_dir
    )
    
    sample_seasons = [1, 5, 10, 15, 20, 25, 30, 34]
    
    tester.run_all_tests(sample_seasons=sample_seasons)
    
    tester.create_visualizations()
    
    tester.save_results()
    
    print("\nPrior sensitivity analysis completed successfully!")
