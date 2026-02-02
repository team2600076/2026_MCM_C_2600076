"""
Voting Method Comparison Analysis
MCM 2026 - Problem C, Task 2

This module compares different voting methods used in DWTS:
1. Rank-based method
2. Percentage-based method
3. Bottom-two judge decision method
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau
from typing import Dict, List, Tuple, Any
import matplotlib.pyplot as plt
import seaborn as sns

# Add Task1 to path to access MCMC results
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'Task1'))


class VotingMethodComparison:
    """
    Compare different voting methods in Dancing with the Stars.
    """
    
    def __init__(
        self,
        mcmc_results_path: str,
        preprocessed_data_path: str,
        output_dir: str
    ):
        """
        Initialize the comparison analysis.
        
        Parameters
        ----------
        mcmc_results_path : str
            Path to MCMC results
        preprocessed_data_path : str
            Path to preprocessed data
        output_dir : str
            Directory to save outputs
        """
        self.mcmc_results_path = mcmc_results_path
        self.preprocessed_data_path = preprocessed_data_path
        self.output_dir = output_dir
        
        os.makedirs(output_dir, exist_ok=True)
        
        self.mcmc_results = None
        self.preprocessed_data = None
        self.comparison_results = {}
        
    def load_data(self):
        """Load MCMC results and preprocessed data."""
        print("Loading MCMC results...")
        mcmc_data = np.load(self.mcmc_results_path, allow_pickle=True)
        self.mcmc_results = mcmc_data['results'].item()
        
        print("Loading preprocessed data...")
        prep_data = np.load(self.preprocessed_data_path, allow_pickle=True)
        self.preprocessed_data = {
            'judge_scores': prep_data['judge_scores'].item(),
            'eliminations': prep_data['eliminations'].item(),
            'mcmc_data': prep_data['mcmc_data'].item()
        }
        
        print("Data loaded successfully")
    
    def compare_methods_for_week(
        self,
        season: int,
        week: int,
        mcmc_week_data: Dict,
        prep_week_data: Dict
    ) -> Dict[str, Any]:
        """
        Compare voting methods for a specific week.
        
        Returns
        -------
        Dict with comparison results
        """
        contestants = mcmc_week_data['contestants']
        judge_scores = mcmc_week_data['judge_scores']
        judge_ranks = mcmc_week_data['judge_ranks']
        fan_votes = mcmc_week_data['mean_votes']
        eliminated = mcmc_week_data['eliminated']
        
        # Calculate fan ranks from estimated votes
        fan_ranks = self._calculate_ranks_from_values(fan_votes)
        
        # Method 1: Rank-based
        rank_method_result = self._apply_rank_method(
            judge_ranks, fan_ranks, contestants
        )
        
        # Method 2: Percentage-based
        pct_method_result = self._apply_percentage_method(
            judge_scores, fan_votes, contestants
        )
        
        # Check if methods agree
        agreement = (rank_method_result['eliminated'] == 
                    pct_method_result['eliminated'])
        
        # Calculate correlation with judge scores and fan votes
        rank_judge_corr = self._calculate_method_bias(
            rank_method_result['combined_scores'], judge_ranks, fan_ranks
        )
        
        pct_judge_corr = self._calculate_method_bias(
            pct_method_result['combined_scores'], 
            judge_scores, 
            fan_votes
        )
        
        return {
            'season': season,
            'week': week,
            'contestants': contestants,
            'eliminated_actual': eliminated[0] if eliminated else None,
            'rank_method': rank_method_result,
            'pct_method': pct_method_result,
            'methods_agree': agreement,
            'rank_method_correlations': rank_judge_corr,
            'pct_method_correlations': pct_judge_corr,
            'is_controversial': self._is_controversial_case(
                judge_ranks, fan_ranks, eliminated
            )
        }
    
    def _apply_rank_method(
        self,
        judge_ranks: Dict[str, int],
        fan_ranks: Dict[str, int],
        contestants: List[str]
    ) -> Dict:
        """
        Apply rank-based voting method.
        Combined rank = Judge rank + Fan rank (higher is worse)
        """
        combined_ranks = {}
        for c in contestants:
            j_rank = judge_ranks.get(c, len(contestants))
            f_rank = fan_ranks.get(c, len(contestants))
            combined_ranks[c] = j_rank + f_rank
        
        # Worst contestant (highest combined rank) is eliminated
        eliminated = max(combined_ranks.items(), key=lambda x: x[1])[0]
        
        return {
            'combined_scores': combined_ranks,
            'eliminated': eliminated,
            'method': 'rank'
        }
    
    def _apply_percentage_method(
        self,
        judge_scores: Dict[str, float],
        fan_votes: Dict[str, float],
        contestants: List[str]
    ) -> Dict:
        """
        Apply percentage-based voting method.
        Combined pct = (Judge pct + Fan pct) / 2 (lower is worse)
        """
        # Convert scores to percentages
        judge_total = sum(judge_scores.values())
        judge_pct = {c: judge_scores[c] / judge_total for c in contestants}
        
        combined_pct = {}
        for c in contestants:
            j_pct = judge_pct.get(c, 0)
            f_pct = fan_votes.get(c, 0)
            combined_pct[c] = (j_pct + f_pct) / 2
        
        # Worst contestant (lowest combined percentage) is eliminated
        eliminated = min(combined_pct.items(), key=lambda x: x[1])[0]
        
        return {
            'combined_scores': combined_pct,
            'eliminated': eliminated,
            'method': 'percentage'
        }
    
    def _calculate_ranks_from_values(
        self,
        values: Dict[str, float]
    ) -> Dict[str, int]:
        """
        Calculate ranks from values (higher value = better rank = lower number).
        """
        sorted_items = sorted(values.items(), key=lambda x: x[1], reverse=True)
        ranks = {}
        for i, (contestant, _) in enumerate(sorted_items):
            ranks[contestant] = i + 1
        return ranks
    
    def _calculate_method_bias(
        self,
        combined_scores: Dict[str, float],
        judge_component: Dict[str, float],
        fan_component: Dict[str, float]
    ) -> Dict[str, float]:
        """
        Calculate correlation between combined scores and each component.
        Uses Spearman rank correlation.
        """
        contestants = list(combined_scores.keys())
        
        combined_vals = [combined_scores[c] for c in contestants]
        judge_vals = [judge_component[c] for c in contestants]
        fan_vals = [fan_component[c] for c in contestants]
        
        # Calculate Spearman correlation
        judge_corr, judge_p = spearmanr(combined_vals, judge_vals)
        fan_corr, fan_p = spearmanr(combined_vals, fan_vals)
        
        # Calculate Kendall tau
        judge_kendall, judge_kendall_p = kendalltau(combined_vals, judge_vals)
        fan_kendall, fan_kendall_p = kendalltau(combined_vals, fan_vals)
        
        return {
            'judge_spearman': judge_corr,
            'judge_spearman_p': judge_p,
            'fan_spearman': fan_corr,
            'fan_spearman_p': fan_p,
            'judge_kendall': judge_kendall,
            'judge_kendall_p': judge_kendall_p,
            'fan_kendall': fan_kendall,
            'fan_kendall_p': fan_kendall_p
        }
    
    def _is_controversial_case(
        self,
        judge_ranks: Dict[str, int],
        fan_ranks: Dict[str, int],
        eliminated: List[str]
    ) -> bool:
        """
        Check if this is a controversial case where judge and fan disagree.
        """
        if not eliminated:
            return False
        
        eliminated_name = eliminated[0].split(" (")[0]
        
        # Find contestant with worst judge rank and worst fan rank
        worst_judge = max(judge_ranks.items(), key=lambda x: x[1])[0]
        worst_fan = max(fan_ranks.items(), key=lambda x: x[1])[0]
        
        # Controversial if judge and fan disagree on who should be eliminated
        return worst_judge != worst_fan
    
    def run_comparison_analysis(self):
        """
        Run comprehensive comparison analysis across all seasons.
        """
        print("\nRunning voting method comparison analysis...")
        
        agreement_count = 0
        total_count = 0
        controversial_cases = []
        
        for season in sorted(self.mcmc_results.keys()):
            self.comparison_results[season] = {}
            
            for week in sorted(self.mcmc_results[season].keys()):
                if week not in self.preprocessed_data['mcmc_data'].get(season, {}):
                    continue
                
                mcmc_week = self.mcmc_results[season][week]
                prep_week = self.preprocessed_data['mcmc_data'][season][week]
                
                result = self.compare_methods_for_week(
                    season, week, mcmc_week, prep_week
                )
                
                self.comparison_results[season][week] = result
                
                total_count += 1
                if result['methods_agree']:
                    agreement_count += 1
                
                if result['is_controversial']:
                    controversial_cases.append((season, week, result))
        
        agreement_rate = agreement_count / total_count if total_count > 0 else 0
        
        print(f"\nTotal weeks analyzed: {total_count}")
        print(f"Methods agree: {agreement_count} ({agreement_rate*100:.1f}%)")
        print(f"Methods disagree: {total_count - agreement_count} " +
              f"({(1-agreement_rate)*100:.1f}%)")
        print(f"Controversial cases: {len(controversial_cases)}")
        
        return {
            'total_weeks': total_count,
            'agreement_count': agreement_count,
            'agreement_rate': agreement_rate,
            'controversial_cases': controversial_cases
        }
    
    def analyze_method_bias(self) -> Dict:
        """
        Analyze which method favors judges vs fans more.
        """
        rank_judge_corrs = []
        rank_fan_corrs = []
        pct_judge_corrs = []
        pct_fan_corrs = []
        
        for season in self.comparison_results:
            for week in self.comparison_results[season]:
                result = self.comparison_results[season][week]
                
                rank_corr = result['rank_method_correlations']
                rank_judge_corrs.append(rank_corr['judge_spearman'])
                rank_fan_corrs.append(rank_corr['fan_spearman'])
                
                pct_corr = result['pct_method_correlations']
                pct_judge_corrs.append(pct_corr['judge_spearman'])
                pct_fan_corrs.append(pct_corr['fan_spearman'])
        
        return {
            'rank_method': {
                'mean_judge_correlation': np.mean(rank_judge_corrs),
                'mean_fan_correlation': np.mean(rank_fan_corrs),
                'judge_correlations': rank_judge_corrs,
                'fan_correlations': rank_fan_corrs
            },
            'pct_method': {
                'mean_judge_correlation': np.mean(pct_judge_corrs),
                'mean_fan_correlation': np.mean(pct_fan_corrs),
                'judge_correlations': pct_judge_corrs,
                'fan_correlations': pct_fan_corrs
            }
        }
    
    def analyze_bottom_two_impact(self) -> Dict:
        """
        Analyze the impact of bottom-two judge decision mechanism.
        """
        # This would be implemented by simulating bottom-two for all seasons
        # and comparing with actual/standard methods
        print("\nAnalyzing bottom-two judge decision impact...")
        
        changed_results = []
        
        for season in self.comparison_results:
            for week in self.comparison_results[season]:
                result = self.comparison_results[season][week]
                
                # Simulate bottom-two mechanism
                rank_eliminated = result['rank_method']['eliminated']
                pct_eliminated = result['pct_method']['eliminated']
                
                # If methods disagree, bottom-two would apply
                if rank_eliminated != pct_eliminated:
                    changed_results.append({
                        'season': season,
                        'week': week,
                        'original': rank_eliminated,
                        'alternative': pct_eliminated
                    })
        
        return {
            'total_changes': len(changed_results),
            'change_rate': len(changed_results) / len(self.comparison_results) if self.comparison_results else 0,
            'changed_results': changed_results
        }
    
    def save_results(self):
        """Save comparison results to file."""
        output_file = os.path.join(self.output_dir, 'voting_comparison_results.npz')
        np.savez_compressed(
            output_file,
            comparison_results=self.comparison_results
        )
        print(f"\nResults saved to {output_file}")


if __name__ == "__main__":
    mcmc_results = "../Task1/MCMC_model/results/mcmc_results.npz"
    preprocessed_data = "../Task1/data_preprocessing/preprocessed_data.npz"
    output_dir = "analysis_results"
    
    comparator = VotingMethodComparison(
        mcmc_results_path=mcmc_results,
        preprocessed_data_path=preprocessed_data,
        output_dir=output_dir
    )
    
    comparator.load_data()
    summary = comparator.run_comparison_analysis()
    bias_analysis = comparator.analyze_method_bias()
    bottom_two = comparator.analyze_bottom_two_impact()
    comparator.save_results()
    
    print("\n" + "="*80)
    print("Voting Method Comparison Analysis Completed")
    print("="*80)
