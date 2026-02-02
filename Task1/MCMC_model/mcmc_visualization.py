"""
Visualization Module for MCMC Results in Dancing with the Stars Analysis
MCM 2026 - Problem C, Task 1

This module creates visualizations based on the MCMC model results for 
inclusion in the academic paper and presentations.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import MaxNLocator
import matplotlib.colors as mcolors
from typing import Dict, List, Tuple, Any, Optional
from scipy import stats

# Set style for academic paper quality plots
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

class MCMCVisualizer:
    """
    Visualization class for MCMC results from DWTS analysis.
    """
    
    def __init__(
        self,
        mcmc_results_path: str,
        preprocessed_data_path: str,
        output_dir: str
    ):
        """
        Initialize the visualizer.
        
        Parameters
        ----------
        mcmc_results_path : str
            Path to the MCMC results file (.npz)
        preprocessed_data_path : str
            Path to the preprocessed data file (.npz)
        output_dir : str
            Directory to save visualizations
        """
        self.mcmc_results_path = mcmc_results_path
        self.preprocessed_data_path = preprocessed_data_path
        self.output_dir = output_dir
        self.mcmc_results = None
        self.preprocessed_data = None
        
        # Create output directory if it doesn't exist
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            print(f"Created directory: {output_dir}")
    
    def load_data(self) -> None:
        """
        Load MCMC results and preprocessed data.
        """
        print(f"Loading MCMC results from {self.mcmc_results_path}")
        mcmc_data = np.load(self.mcmc_results_path, allow_pickle=True)
        self.mcmc_results = mcmc_data['results'].item()
        
        print(f"Loading preprocessed data from {self.preprocessed_data_path}")
        preproc_data = np.load(self.preprocessed_data_path, allow_pickle=True)
        self.preprocessed_data = {
            'judge_scores': preproc_data['judge_scores'].item(),
            'eliminations': preproc_data['eliminations'].item(),
            'consistency': preproc_data['consistency'].item(),
            'mcmc_data': preproc_data['mcmc_data'].item(),
            'season_structure': preproc_data['season_structure'].item()
        }
        
        print("Data loaded successfully")
    
    def create_all_visualizations(self) -> None:
        """
        Create all visualizations.
        """
        if self.mcmc_results is None or self.preprocessed_data is None:
            self.load_data()
        
        print("Creating fan vote distribution visualizations...")
        self.visualize_fan_vote_distributions()
        
        print("Creating certainty measure visualizations...")
        self.visualize_certainty_measures()
        
        print("Creating vote method comparison visualizations...")
        self.visualize_vote_method_comparison()
        
        print("Creating important case study visualizations...")
        self.visualize_case_studies()
        
        print("Creating judge vs fan impact visualizations...")
        self.visualize_judge_fan_impact()
        
        print("Creating factor analysis visualizations...")
        self.visualize_factor_analysis()
        
        print(f"All visualizations saved to {self.output_dir}")
    
    def visualize_fan_vote_distributions(self) -> None:
        """
        Create visualizations of fan vote distributions.
        """
        # Select a few interesting seasons/weeks for visualization
        interesting_cases = [
            (1, 2),  # Season 1, Week 2
            (10, 4),  # Season 10, Week 4
            (20, 7),  # Season 20, Week 7 
            (28, 6)   # Season 28, Week 6 (with bottom two judgement)
        ]
        
        for season, week in interesting_cases:
            if (season not in self.mcmc_results or 
                week not in self.mcmc_results[season]):
                continue
            
            result = self.mcmc_results[season][week]
            contestants = result['contestants']
            mean_votes = result['mean_votes']
            std_votes = result['std_votes']
            hdi_95 = result['hdi_95']
            
            # Sort contestants by mean vote percentage
            sorted_contestants = sorted(mean_votes.items(), key=lambda x: x[1], reverse=True)
            
            # Plot 1: Bar plot of mean vote percentages with error bars
            plt.figure(figsize=(12, 8))
            
            # Extract data in sorted order
            names = [c for c, _ in sorted_contestants]
            values = [v * 100 for _, v in sorted_contestants]  # Convert to percentages
            
            # Get standard deviations in the same order
            stds = [std_votes[c] * 100 for c, _ in sorted_contestants]
            
            # Create bar plot
            bars = plt.bar(names, values, yerr=stds, capsize=5, 
                          color='skyblue', edgecolor='navy', alpha=0.7)
            
            # Highlight eliminated contestant
            eliminated = result['eliminated'][0].split(" (")[0]  # Remove any parenthetical
            for i, name in enumerate(names):
                if name == eliminated:
                    bars[i].set_color('red')
                    bars[i].set_edgecolor('darkred')
            
            plt.title(f'Estimated Fan Vote Percentages for Season {season}, Week {week}')
            plt.xlabel('Contestant')
            plt.ylabel('Fan Vote Percentage (%)')
            plt.xticks(rotation=45, ha='right')
            plt.ylim(0, max(values) * 1.2)  # Leave room for error bars
            
            # Add value labels
            for i, v in enumerate(values):
                plt.text(i, v + stds[i] + 1, f"{v:.1f}%", 
                        ha='center', va='bottom', fontsize=9)
            
            plt.tight_layout()
            plt.savefig(f"{self.output_dir}/fan_votes_s{season}w{week}_bar.png", dpi=300)
            plt.close()
            
            # Plot 2: Density plots for selected contestants (top 3 and eliminated)
            plt.figure(figsize=(12, 6))
            
            # Select contestants to visualize
            contestants_to_plot = names[:3]  # Top 3
            if eliminated not in contestants_to_plot:
                contestants_to_plot.append(eliminated)
            
            # Get the samples for these contestants
            samples = result['samples']
            
            # Create density plots
            for name in contestants_to_plot:
                idx = contestants.index(name)
                contestant_samples = samples[:, idx] * 100  # Convert to percentages
                
                color = 'red' if name == eliminated else None
                sns.kdeplot(contestant_samples, label=name, color=color)
            
            plt.title(f'Fan Vote Distribution for Selected Contestants (Season {season}, Week {week})')
            plt.xlabel('Fan Vote Percentage (%)')
            plt.ylabel('Density')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(f"{self.output_dir}/fan_votes_s{season}w{week}_density.png", dpi=300)
            plt.close()
            
            # Plot 3: HDI intervals for all contestants
            plt.figure(figsize=(12, 8))
            
            # Extract data for HDI plot
            names = [c for c, _ in sorted_contestants]
            means = [v * 100 for _, v in sorted_contestants]
            hdis = [hdi_95[c] for c, _ in sorted_contestants]
            
            # Plot HDI intervals
            y_positions = range(len(names))
            
            for i, (name, mean, hdi) in enumerate(zip(names, means, hdis)):
                lower, upper = hdi
                lower *= 100  # Convert to percentage
                upper *= 100  # Convert to percentage
                
                # Plot interval
                plt.plot([lower, upper], [i, i], 'o-', 
                        markersize=8, linewidth=2,
                        color='red' if name == eliminated else 'blue')
                
                # Add mean marker
                plt.plot(mean, i, 'o', markersize=10, 
                        color='red' if name == eliminated else 'darkblue')
            
            plt.yticks(y_positions, names)
            plt.title(f'95% Highest Density Intervals for Fan Votes (Season {season}, Week {week})')
            plt.xlabel('Fan Vote Percentage (%)')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(f"{self.output_dir}/fan_votes_s{season}w{week}_hdi.png", dpi=300)
            plt.close()
    
    def visualize_certainty_measures(self) -> None:
        """
        Create visualizations of certainty measures (std dev, HDI width, entropy).
        """
        # Aggregate certainty measures across all seasons/weeks
        std_dev_data = []
        hdi_width_data = []
        entropy_data = []
        
        for season in self.mcmc_results:
            for week in self.mcmc_results[season]:
                result = self.mcmc_results[season][week]
                contestants = result['contestants']
                
                for idx, contestant in enumerate(contestants):
                    # Standard deviation
                    std_dev = result['std_votes'][contestant] * 100  # As percentage
                    
                    # HDI width
                    lower, upper = result['hdi_95'][contestant]
                    hdi_width = (upper - lower) * 100  # As percentage
                    
                    # Entropy
                    entropy = result['entropy'][contestant]
                    
                    # Is this contestant eliminated?
                    eliminated = contestant in [e.split(" (")[0] for e in result['eliminated']]
                    
                    # Save data for plotting
                    std_dev_data.append((season, week, contestant, std_dev, eliminated))
                    hdi_width_data.append((season, week, contestant, hdi_width, eliminated))
                    entropy_data.append((season, week, contestant, entropy, eliminated))
        
        # Convert to DataFrames
        std_df = pd.DataFrame(std_dev_data, 
                             columns=['Season', 'Week', 'Contestant', 'StdDev', 'Eliminated'])
        hdi_df = pd.DataFrame(hdi_width_data, 
                             columns=['Season', 'Week', 'Contestant', 'HDIWidth', 'Eliminated'])
        entropy_df = pd.DataFrame(entropy_data, 
                                 columns=['Season', 'Week', 'Contestant', 'Entropy', 'Eliminated'])
        
        # Plot 1: Distribution of standard deviations
        plt.figure(figsize=(10, 6))
        sns.histplot(std_df['StdDev'], kde=True, bins=30, color='skyblue')
        plt.axvline(std_df['StdDev'].mean(), color='red', linestyle='dashed', 
                   label=f'Mean: {std_df["StdDev"].mean():.2f}%')
        plt.title('Distribution of Standard Deviations in Fan Vote Estimates')
        plt.xlabel('Standard Deviation (%)')
        plt.ylabel('Count')
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/certainty_std_dev_distribution.png", dpi=300)
        plt.close()
        
        # Plot 2: Certainty by position (rank)
        # Create position data
        position_data = []
        
        for season in self.mcmc_results:
            for week in self.mcmc_results[season]:
                result = self.mcmc_results[season][week]
                
                if len(result['contestants']) <= 1:
                    continue
                
                # Get mean votes and sort contestants
                mean_votes = result['mean_votes']
                sorted_contestants = sorted(mean_votes.items(), key=lambda x: x[1], reverse=True)
                
                # Assign positions (1 = highest votes, etc.)
                for position, (contestant, _) in enumerate(sorted_contestants, 1):
                    std_dev = result['std_votes'][contestant] * 100
                    lower, upper = result['hdi_95'][contestant]
                    hdi_width = (upper - lower) * 100
                    entropy = result['entropy'][contestant]
                    
                    position_data.append((
                        season, week, contestant, position, len(sorted_contestants),
                        std_dev, hdi_width, entropy
                    ))
        
        pos_df = pd.DataFrame(
            position_data, 
            columns=['Season', 'Week', 'Contestant', 'Position', 'TotalContestants',
                    'StdDev', 'HDIWidth', 'Entropy']
        )
        
        # Normalize position to be 0-1 (0 = first, 1 = last)
        pos_df['NormalizedPosition'] = (pos_df['Position'] - 1) / (pos_df['TotalContestants'] - 1)
        
        # Group by normalized position bins
        pos_df['PositionBin'] = pd.cut(pos_df['NormalizedPosition'], bins=5,
                                      labels=['Top 20%', '20-40%', '40-60%', '60-80%', 'Bottom 20%'])
        
        # Calculate mean certainty measures by position bin
        pos_summary = pos_df.groupby('PositionBin')[['StdDev', 'HDIWidth', 'Entropy']].mean().reset_index()
        
        # Plot certainty by position
        plt.figure(figsize=(12, 6))
        
        ax1 = plt.subplot(131)
        sns.barplot(x='PositionBin', y='StdDev', data=pos_summary, ax=ax1)
        ax1.set_title('Std Dev by Position')
        ax1.set_xlabel('Position')
        ax1.set_ylabel('Mean Std Dev (%)')
        ax1.tick_params(axis='x', rotation=45)
        
        ax2 = plt.subplot(132)
        sns.barplot(x='PositionBin', y='HDIWidth', data=pos_summary, ax=ax2)
        ax2.set_title('HDI Width by Position')
        ax2.set_xlabel('Position')
        ax2.set_ylabel('Mean HDI Width (%)')
        ax2.tick_params(axis='x', rotation=45)
        
        ax3 = plt.subplot(133)
        sns.barplot(x='PositionBin', y='Entropy', data=pos_summary, ax=ax3)
        ax3.set_title('Entropy by Position')
        ax3.set_xlabel('Position')
        ax3.set_ylabel('Mean Entropy')
        ax3.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/certainty_by_position.png", dpi=300)
        plt.close()
        
        # Plot 3: Certainty over time (seasons)
        time_summary = pos_df.groupby('Season')[['StdDev', 'HDIWidth', 'Entropy']].mean().reset_index()
        
        plt.figure(figsize=(10, 6))
        plt.plot(time_summary['Season'], time_summary['StdDev'], 'o-', label='Std Dev (%)')
        
        # Add trend line
        z = np.polyfit(time_summary['Season'], time_summary['StdDev'], 1)
        p = np.poly1d(z)
        plt.plot(time_summary['Season'], p(time_summary['Season']), 'r--', 
                label=f'Trend (Slope: {z[0]:.4f})')
        
        plt.title('Mean Standard Deviation of Fan Vote Estimates Across Seasons')
        plt.xlabel('Season')
        plt.ylabel('Mean Standard Deviation (%)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/certainty_across_seasons.png", dpi=300)
        plt.close()
    
    def visualize_vote_method_comparison(self) -> None:
        """
        Create visualizations comparing rank-based and percentage-based voting methods.
        """
        # Gather data for comparison
        comparison_data = []
        
        for season in self.mcmc_results:
            for week in self.mcmc_results[season]:
                result = self.mcmc_results[season][week]
                
                if len(result['contestants']) <= 1:
                    continue
                
                # Get original voting method for this season/week
                original_method = self.preprocessed_data['mcmc_data'][season][week]['voting_method']
                bottom_two_judgement = self.preprocessed_data['mcmc_data'][season][week]['bottom_two_judgement']
                
                # Get judge scores and fan votes
                judge_scores = result['judge_scores']
                fan_votes = result['mean_votes']
                contestants = result['contestants']
                
                # Calculate ranks for both
                judge_ranks = self._calculate_ranks(judge_scores)
                fan_ranks = self._calculate_ranks(fan_votes)
                
                # Simulate both voting methods
                # 1. Rank-based method
                combined_ranks = {}
                for c in contestants:
                    j_rank = judge_ranks.get(c, len(contestants))
                    f_rank = fan_ranks.get(c, len(contestants))
                    combined_ranks[c] = j_rank + f_rank
                
                # Find the contestant with the highest (worst) combined rank
                rank_eliminated = max(combined_ranks.items(), key=lambda x: x[1])[0]
                
                # 2. Percentage-based method
                judge_total = sum(judge_scores.values())
                judge_pct = {c: s / judge_total for c, s in judge_scores.items()}
                
                combined_pct = {}
                for c in contestants:
                    j_pct = judge_pct.get(c, 0)
                    f_pct = fan_votes.get(c, 0)
                    combined_pct[c] = (j_pct + f_pct) / 2
                
                # Find the contestant with the lowest combined percentage
                pct_eliminated = min(combined_pct.items(), key=lambda x: x[1])[0]
                
                # Check if methods agree
                methods_agree = (rank_eliminated == pct_eliminated)
                
                # Check actual eliminated contestant
                actual_eliminated = result['eliminated'][0].split(" (")[0] if result['eliminated'] else None
                
                comparison_data.append((
                    season, week, original_method, bottom_two_judgement,
                    rank_eliminated, pct_eliminated, methods_agree,
                    actual_eliminated
                ))
        
        # Convert to DataFrame
        comp_df = pd.DataFrame(
            comparison_data,
            columns=['Season', 'Week', 'OriginalMethod', 'BottomTwoJudgement',
                    'RankEliminated', 'PctEliminated', 'MethodsAgree',
                    'ActualEliminated']
        )
        
        # Calculate agreement rate
        agreement_rate = comp_df['MethodsAgree'].mean() * 100
        
        # Plot 1: Agreement between methods
        plt.figure(figsize=(8, 6))
        counts = comp_df['MethodsAgree'].value_counts()
        plt.pie(counts, labels=['Methods Disagree', 'Methods Agree'],
               autopct='%1.1f%%', colors=['crimson', 'forestgreen'],
               startangle=90, explode=[0.05, 0])
        plt.title('Agreement Between Rank-Based and Percentage-Based Voting Methods')
        plt.axis('equal')
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/voting_methods_agreement.png", dpi=300)
        plt.close()
        
        # Plot 2: Agreement by season
        season_agreement = comp_df.groupby('Season')['MethodsAgree'].mean() * 100
        
        plt.figure(figsize=(14, 6))
        bars = plt.bar(season_agreement.index, season_agreement, color='steelblue')
        
        # Add horizontal line at overall agreement rate
        plt.axhline(y=agreement_rate, color='r', linestyle='-', 
                   label=f'Overall: {agreement_rate:.1f}%')
        
        # Highlight seasons with voting method changes
        for s in [3, 28]:  # Seasons where voting method changed
            if s in season_agreement.index:
                idx = list(season_agreement.index).index(s)
                bars[idx].set_color('orange')
        
        plt.title('Agreement Rate Between Voting Methods by Season')
        plt.xlabel('Season')
        plt.ylabel('Agreement Rate (%)')
        plt.ylim(0, 100)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/voting_methods_by_season.png", dpi=300)
        plt.close()
        
        # Plot 3: Which method favors fan votes more?
        # Calculate Spearman correlation between judge ranks and elimination ranks
        # for both methods
        method_correlations = []
        
        for season in self.mcmc_results:
            for week in self.mcmc_results[season]:
                result = self.mcmc_results[season][week]
                
                if len(result['contestants']) <= 3:  # Need at least a few contestants
                    continue
                
                judge_scores = result['judge_scores']
                fan_votes = result['mean_votes']
                
                # Calculate ranks
                judge_ranks = self._calculate_ranks(judge_scores)
                fan_ranks = self._calculate_ranks(fan_votes)
                
                # Calculate combined ranks for both methods
                # 1. Rank-based
                rank_combined_ranks = {}
                for c in result['contestants']:
                    j_rank = judge_ranks.get(c, 0)
                    f_rank = fan_ranks.get(c, 0)
                    rank_combined_ranks[c] = j_rank + f_rank
                
                # 2. Percentage-based
                judge_total = sum(judge_scores.values())
                judge_pct = {c: s / judge_total for c, s in judge_scores.items()}
                
                pct_combined = {}
                for c in result['contestants']:
                    j_pct = judge_pct.get(c, 0)
                    f_pct = fan_votes.get(c, 0)
                    pct_combined[c] = (j_pct + f_pct) / 2
                
                pct_combined_ranks = self._calculate_ranks(pct_combined)
                
                # Calculate correlation for both methods
                j_ranks_list = []
                f_ranks_list = []
                rank_combined_list = []
                pct_combined_list = []
                
                for c in result['contestants']:
                    j_ranks_list.append(judge_ranks.get(c, 0))
                    f_ranks_list.append(fan_ranks.get(c, 0))
                    rank_combined_list.append(rank_combined_ranks.get(c, 0))
                    pct_combined_list.append(pct_combined_ranks.get(c, 0))
                
                # Spearman correlation
                judge_rank_corr, _ = stats.spearmanr(j_ranks_list, rank_combined_list)
                judge_pct_corr, _ = stats.spearmanr(j_ranks_list, pct_combined_list)
                
                fan_rank_corr, _ = stats.spearmanr(f_ranks_list, rank_combined_list)
                fan_pct_corr, _ = stats.spearmanr(f_ranks_list, pct_combined_list)
                
                method_correlations.append((
                    season, week, judge_rank_corr, judge_pct_corr, 
                    fan_rank_corr, fan_pct_corr
                ))
        
        # Convert to DataFrame
        corr_df = pd.DataFrame(
            method_correlations,
            columns=['Season', 'Week', 'JudgeRankCorr', 'JudgePctCorr', 
                    'FanRankCorr', 'FanPctCorr']
        )
        
        # Calculate average correlations
        avg_judge_rank = corr_df['JudgeRankCorr'].mean()
        avg_judge_pct = corr_df['JudgePctCorr'].mean()
        avg_fan_rank = corr_df['FanRankCorr'].mean()
        avg_fan_pct = corr_df['FanPctCorr'].mean()
        
        # Plot correlation comparison
        plt.figure(figsize=(10, 6))
        
        # Create grouped bar chart
        labels = ['Judge Score', 'Fan Votes']
        rank_means = [avg_judge_rank, avg_fan_rank]
        pct_means = [avg_judge_pct, avg_fan_pct]
        
        x = np.arange(len(labels))
        width = 0.35
        
        plt.bar(x - width/2, rank_means, width, label='Rank Method', color='skyblue')
        plt.bar(x + width/2, pct_means, width, label='Percentage Method', color='salmon')
        
        plt.axhline(y=0.5, color='gray', linestyle='--', alpha=0.7)
        
        plt.xlabel('Score Component')
        plt.ylabel('Correlation with Final Results')
        plt.title('Which Method Favors Judge Scores vs Fan Votes More?')
        plt.xticks(x, labels)
        plt.ylim(0, 1)
        plt.legend()
        
        # Add value labels
        for i, v in enumerate(rank_means):
            plt.text(i - width/2, v + 0.02, f"{v:.2f}", ha='center')
        
        for i, v in enumerate(pct_means):
            plt.text(i + width/2, v + 0.02, f"{v:.2f}", ha='center')
        
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/method_correlation_comparison.png", dpi=300)
        plt.close()
    
    def visualize_case_studies(self) -> None:
        """
        Create visualizations for interesting case studies (controversial eliminations).
        """
        # List of controversial eliminations to study
        # Based on instances where methods disagree or elimination seems inconsistent
        case_studies = [
            # Format: (season, week, contestant_name, description)
            (3, 7, "Willa Ford", "Early shocking elimination"),
            (8, 9, "Ty Murray", "Surprising survivor"),
            (11, 8, "Brandy", "Controversial elimination"),
            (13, 8, "Chynna Phillips", "Surprising elimination"),
            (28, 5, "James Van Der Beek", "Shocking elimination with bottom two judgement")
        ]
        
        for season, week, target_contestant, description in case_studies:
            if (season not in self.mcmc_results or 
                week not in self.mcmc_results[season]):
                continue
            
            result = self.mcmc_results[season][week]
            
            if target_contestant not in result['contestants']:
                continue
            
            # Get data for this case
            contestants = result['contestants']
            judge_scores = result['judge_scores']
            fan_votes = result['mean_votes']
            eliminated = result['eliminated'][0].split(" (")[0] if result['eliminated'] else None
            
            # Calculate ranks
            judge_ranks = self._calculate_ranks(judge_scores)
            fan_ranks = self._calculate_ranks(fan_votes)
            
            # Calculate combined ranks and percentages
            # 1. Rank-based
            combined_ranks = {}
            for c in contestants:
                j_rank = judge_ranks.get(c, len(contestants))
                f_rank = fan_ranks.get(c, len(contestants))
                combined_ranks[c] = j_rank + f_rank
            
            # 2. Percentage-based
            judge_total = sum(judge_scores.values())
            judge_pct = {c: s / judge_total for c, s in judge_scores.items()}
            
            combined_pct = {}
            for c in contestants:
                j_pct = judge_pct.get(c, 0)
                f_pct = fan_votes.get(c, 0)
                combined_pct[c] = (j_pct + f_pct) / 2
            
            # Create DataFrame for visualization
            case_data = []
            for c in contestants:
                case_data.append((
                    c, 
                    judge_scores[c], 
                    judge_ranks[c], 
                    fan_votes[c] * 100,  # To percentage
                    fan_ranks[c],
                    combined_ranks[c],
                    combined_pct[c] * 100,  # To percentage
                    c == eliminated
                ))
            
            case_df = pd.DataFrame(
                case_data,
                columns=['Contestant', 'JudgeScore', 'JudgeRank', 
                        'FanVotes', 'FanRank', 'CombinedRank', 
                        'CombinedPct', 'IsEliminated']
            )
            
            # Sort by combined percentage (higher is better)
            case_df = case_df.sort_values('CombinedPct', ascending=False)
            
            # Create side-by-side comparison of different scoring methods
            plt.figure(figsize=(14, 10))
            
            # Plot 1: Judge scores vs Fan votes
            plt.subplot(2, 2, 1)
            plt.scatter(case_df['JudgeScore'], case_df['FanVotes'], 
                       s=100, alpha=0.7, c=case_df['IsEliminated'].map({True: 'red', False: 'blue'}))
            
            # Add contestant names as annotations
            for i, row in case_df.iterrows():
                plt.annotate(row['Contestant'], 
                            (row['JudgeScore'], row['FanVotes']), 
                            fontsize=8, ha='center')
            
            # Highlight target contestant
            target_row = case_df[case_df['Contestant'] == target_contestant].iloc[0]
            plt.scatter(target_row['JudgeScore'], target_row['FanVotes'], 
                       s=150, edgecolor='green', linewidth=2, facecolor='none')
            
            plt.xlabel('Judge Score')
            plt.ylabel('Fan Vote Percentage')
            plt.title('Judge Scores vs. Fan Votes')
            plt.grid(True, alpha=0.3)
            
            # Plot 2: Rankings
            plt.subplot(2, 2, 2)
            x = np.arange(len(contestants))
            width = 0.35
            
            judge_ranks_sorted = case_df['JudgeRank'].values
            fan_ranks_sorted = case_df['FanRank'].values
            
            plt.bar(x - width/2, judge_ranks_sorted, width, label='Judge Rank', color='blue', alpha=0.7)
            plt.bar(x + width/2, fan_ranks_sorted, width, label='Fan Rank', color='orange', alpha=0.7)
            
            plt.xlabel('Contestant')
            plt.ylabel('Rank (lower is better)')
            plt.title('Judge vs. Fan Rankings')
            plt.xticks(x, case_df['Contestant'], rotation=45, ha='right')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # Plot 3: Comparison of voting methods
            plt.subplot(2, 1, 2)
            
            # Create a new comparison DataFrame
            method_comp = pd.DataFrame({
                'Contestant': case_df['Contestant'],
                'Judge Score': case_df['JudgeScore'],
                'Fan Vote %': case_df['FanVotes'],
                'Rank Method': case_df['CombinedRank'],
                'Percentage Method': case_df['CombinedPct']
            })
            
            # Melt for easier plotting
            method_comp_melted = pd.melt(
                method_comp, 
                id_vars=['Contestant'], 
                value_vars=['Judge Score', 'Fan Vote %', 'Percentage Method'],
                var_name='Method', 
                value_name='Score'
            )
            
            # Create a grouped bar chart
            sns.barplot(x='Contestant', y='Score', hue='Method', data=method_comp_melted)
            plt.axhline(y=method_comp_melted['Score'].mean(), color='gray', linestyle='--')
            
            # Highlight eliminated contestant
            plt.xlabel('Contestant')
            plt.ylabel('Score')
            plt.title(f'Method Comparison for Season {season}, Week {week} - {description}')
            plt.xticks(rotation=45, ha='right')
            plt.legend(loc='upper left')
            
            plt.tight_layout()
            plt.savefig(f"{self.output_dir}/case_study_s{season}w{week}_{target_contestant.replace(' ', '_')}.png", dpi=300)
            plt.close()
    
    def visualize_judge_fan_impact(self) -> None:
        """
        Create visualizations comparing the impact of judge scores vs fan votes.
        """
        # Analyze the relative impact of judge scores vs fan votes across all seasons
        impact_data = []
        
        for season in self.mcmc_results:
            for week in self.mcmc_results[season]:
                result = self.mcmc_results[season][week]
                
                if len(result['contestants']) <= 3:  # Need at least a few contestants
                    continue
                
                # Get voting method used
                voting_method = self.preprocessed_data['mcmc_data'][season][week]['voting_method']
                
                # Get judge scores and fan votes
                judge_scores = result['judge_scores']
                fan_votes = result['mean_votes']
                eliminated = result['eliminated'][0].split(" (")[0] if result['eliminated'] else None
                
                # Skip weeks with no elimination
                if not eliminated:
                    continue
                
                # Calculate what would happen if only judge scores were used
                judge_winner = min(judge_scores.items(), key=lambda x: judge_scores.get(x[0]))[0]
                
                # Calculate what would happen if only fan votes were used
                fan_winner = min(fan_votes.items(), key=lambda x: fan_votes.get(x[0]))[0]
                
                # Check if either method alone would pick the same eliminated contestant
                judge_correct = (judge_winner == eliminated)
                fan_correct = (fan_winner == eliminated)
                
                impact_data.append((
                    season, week, voting_method, 
                    judge_correct, fan_correct,
                    judge_correct and fan_correct,  # Both agree
                    judge_correct and not fan_correct,  # Only judge correct
                    not judge_correct and fan_correct,  # Only fan correct
                    not judge_correct and not fan_correct  # Neither correct
                ))
        
        # Convert to DataFrame
        impact_df = pd.DataFrame(
            impact_data,
            columns=['Season', 'Week', 'VotingMethod', 
                    'JudgeCorrect', 'FanCorrect',
                    'BothCorrect', 'OnlyJudgeCorrect', 
                    'OnlyFanCorrect', 'NeitherCorrect']
        )
        
        # Plot 1: Overall agreement with actual elimination
        plt.figure(figsize=(10, 6))
        
        # Calculate percentages
        judge_pct = impact_df['JudgeCorrect'].mean() * 100
        fan_pct = impact_df['FanCorrect'].mean() * 100
        both_pct = impact_df['BothCorrect'].mean() * 100
        
        # Create bar chart
        plt.bar(['Judge Scores', 'Fan Votes', 'Both Agree'], 
               [judge_pct, fan_pct, both_pct],
               color=['blue', 'orange', 'green'])
        
        plt.title('Percentage of Eliminations Correctly Predicted by Each Component')
        plt.ylabel('Percentage (%)')
        plt.ylim(0, 100)
        
        # Add value labels
        for i, v in enumerate([judge_pct, fan_pct, both_pct]):
            plt.text(i, v + 1, f"{v:.1f}%", ha='center')
        
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/judge_fan_overall_impact.png", dpi=300)
        plt.close()
        
        # Plot 2: Agreement by season
        # Group by season and calculate agreement rates
        season_impact = impact_df.groupby('Season')[
            ['JudgeCorrect', 'FanCorrect', 'BothCorrect']
        ].mean() * 100
        
        plt.figure(figsize=(14, 6))
        
        season_impact.plot(kind='line', marker='o')
        
        plt.title('Judge vs Fan Impact by Season')
        plt.xlabel('Season')
        plt.ylabel('Correct Prediction Rate (%)')
        plt.grid(True, alpha=0.3)
        plt.legend(['Judge Scores', 'Fan Votes', 'Both Agree'])
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/judge_fan_impact_by_season.png", dpi=300)
        plt.close()
        
        # Plot 3: Venn diagram of correct eliminations
        try:
            from matplotlib_venn import venn2
            
            plt.figure(figsize=(8, 8))
            
            # Calculate counts
            judge_only = impact_df['OnlyJudgeCorrect'].sum()
            fan_only = impact_df['OnlyFanCorrect'].sum()
            both = impact_df['BothCorrect'].sum()
            
            # Create Venn diagram
            venn2(subsets=(judge_only, fan_only, both), 
                 set_labels=('Judge Scores', 'Fan Votes'))
            
            plt.title('Overlap in Correct Elimination Predictions')
            plt.tight_layout()
            plt.savefig(f"{self.output_dir}/judge_fan_venn_diagram.png", dpi=300)
            plt.close()
        except ImportError:
            # If matplotlib_venn is not available, create a regular bar chart
            plt.figure(figsize=(8, 6))
            
            counts = [
                impact_df['OnlyJudgeCorrect'].sum(),
                impact_df['OnlyFanCorrect'].sum(),
                impact_df['BothCorrect'].sum()
            ]
            
            plt.bar(['Only Judge\nCorrect', 'Only Fan\nCorrect', 'Both\nCorrect'], 
                   counts, color=['blue', 'orange', 'green'])
            
            plt.title('Distribution of Correct Elimination Predictions')
            plt.ylabel('Number of Eliminations')
            
            # Add value labels
            for i, v in enumerate(counts):
                plt.text(i, v + 0.5, str(v), ha='center')
            
            plt.tight_layout()
            plt.savefig(f"{self.output_dir}/judge_fan_prediction_counts.png", dpi=300)
            plt.close()
    
    def visualize_factor_analysis(self) -> None:
        """
        Create visualizations analyzing factors that affect fan votes.
        """
        # Aggregate data for factor analysis
        factor_data = []
        
        for season in self.mcmc_results:
            for week in self.mcmc_results[season]:
                result = self.mcmc_results[season][week]
                mcmc_week_data = self.preprocessed_data['mcmc_data'][season][week]
                
                contestants = result['contestants']
                attributes = mcmc_week_data['attributes']
                
                for contestant in contestants:
                    # Get contestant attributes
                    attr = attributes.get(contestant, {})
                    industry = attr.get('industry', 'Unknown')
                    age = attr.get('age', 0)
                    country = attr.get('country', 'Unknown')
                    
                    # Get scores and ranks
                    judge_score = result['judge_scores'].get(contestant, 0)
                    judge_rank = result['judge_ranks'].get(contestant, 0)
                    fan_vote = result['mean_votes'].get(contestant, 0) * 100  # As percentage
                    
                    # Store data
                    factor_data.append((
                        season, week, contestant, 
                        industry, age, country,
                        judge_score, judge_rank, fan_vote
                    ))
        
        # Convert to DataFrame
        factor_df = pd.DataFrame(
            factor_data,
            columns=['Season', 'Week', 'Contestant', 
                    'Industry', 'Age', 'Country',
                    'JudgeScore', 'JudgeRank', 'FanVotePercentage']
        )
        
        # Categorize age
        factor_df['AgeGroup'] = pd.cut(
            factor_df['Age'], 
            bins=[0, 25, 35, 45, 55, 100],
            labels=['18-25', '26-35', '36-45', '46-55', '56+']
        )
        
        # Plot 1: Fan vote percentage by industry
        plt.figure(figsize=(14, 8))
        
        # Group by industry and calculate mean fan vote
        industry_votes = factor_df.groupby('Industry')['FanVotePercentage'].mean().sort_values(ascending=False)
        industry_counts = factor_df['Industry'].value_counts()
        
        # Filter to top 10 industries by count
        top_industries = industry_counts.head(10).index
        top_industry_votes = industry_votes[industry_votes.index.isin(top_industries)]
        
        # Create horizontal bar chart
        ax = plt.barh(top_industry_votes.index, top_industry_votes, color='skyblue')
        
        # Add count labels
        for i, industry in enumerate(top_industry_votes.index):
            count = industry_counts[industry]
            plt.text(top_industry_votes[industry] + 0.2, i, f"n={count}", va='center')
        
        plt.title('Average Fan Vote Percentage by Industry')
        plt.xlabel('Fan Vote Percentage (%)')
        plt.ylabel('Industry')
        plt.xlim(0, max(top_industry_votes) * 1.2)
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/factor_industry_fan_votes.png", dpi=300)
        plt.close()
        
        # Plot 2: Fan vote percentage by age group
        plt.figure(figsize=(10, 6))
        
        age_votes = factor_df.groupby('AgeGroup')['FanVotePercentage'].mean()
        age_counts = factor_df['AgeGroup'].value_counts()
        
        ax = plt.bar(age_votes.index, age_votes, color='lightgreen')
        
        # Add count labels
        for i, v in enumerate(age_votes):
            age_group = age_votes.index[i]
            count = age_counts[age_group]
            plt.text(i, v + 0.2, f"n={count}", ha='center')
        
        plt.title('Average Fan Vote Percentage by Age Group')
        plt.xlabel('Age Group')
        plt.ylabel('Fan Vote Percentage (%)')
        plt.ylim(0, max(age_votes) * 1.2)
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/factor_age_fan_votes.png", dpi=300)
        plt.close()
        
        # Plot 3: Relationship between judge scores and fan votes
        plt.figure(figsize=(10, 6))
        
        plt.scatter(factor_df['JudgeScore'], factor_df['FanVotePercentage'], 
                   alpha=0.5, s=50, c='blue')
        
        # Add trend line
        z = np.polyfit(factor_df['JudgeScore'], factor_df['FanVotePercentage'], 1)
        p = np.poly1d(z)
        plt.plot(
            sorted(factor_df['JudgeScore']), 
            p(sorted(factor_df['JudgeScore'])), 
            'r--', 
            linewidth=2,
            label=f"Correlation: {np.corrcoef(factor_df['JudgeScore'], factor_df['FanVotePercentage'])[0, 1]:.2f}"
        )
        
        plt.title('Relationship Between Judge Scores and Fan Votes')
        plt.xlabel('Judge Score')
        plt.ylabel('Fan Vote Percentage (%)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/factor_judge_score_fan_votes.png", dpi=300)
        plt.close()
        
        # Plot 4: Compare judge ranks vs fan vote by industry
        plt.figure(figsize=(14, 8))
        
        # Group by industry and calculate mean judge rank and fan vote
        industry_comparison = factor_df.groupby('Industry').agg({
            'JudgeRank': 'mean',
            'FanVotePercentage': 'mean'
        }).sort_values('FanVotePercentage', ascending=False)
        
        # Filter to top 10 industries
        industry_comparison = industry_comparison[industry_comparison.index.isin(top_industries)]
        
        # Normalize judge rank (lower is better, so invert) to compare with fan vote percentage
        max_rank = factor_df['JudgeRank'].max()
        industry_comparison['NormalizedJudgeRank'] = (max_rank - industry_comparison['JudgeRank']) / max_rank * 10
        
        # Create the plot
        x = np.arange(len(industry_comparison))
        width = 0.35
        
        fig, ax1 = plt.subplots(figsize=(14, 8))
        
        # Fan vote percentage on primary y-axis
        bars1 = ax1.bar(x - width/2, industry_comparison['FanVotePercentage'], width, 
                       label='Fan Vote %', color='skyblue')
        ax1.set_ylabel('Fan Vote Percentage (%)', color='blue')
        ax1.tick_params(axis='y', labelcolor='blue')
        
        # Judge rank on secondary y-axis (inverted so higher is better)
        ax2 = ax1.twinx()
        bars2 = ax2.bar(x + width/2, industry_comparison['NormalizedJudgeRank'], width, 
                       label='Judge Rank (Normalized)', color='salmon')
        ax2.set_ylabel('Normalized Judge Rank (Higher is Better)', color='red')
        ax2.tick_params(axis='y', labelcolor='red')
        
        # Set x-axis
        ax1.set_xticks(x)
        ax1.set_xticklabels(industry_comparison.index, rotation=45, ha='right')
        
        # Add legend
        handles1, labels1 = ax1.get_legend_handles_labels()
        handles2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(handles1 + handles2, labels1 + labels2, loc='upper right')
        
        plt.title('Fan Votes vs Judge Ranks by Industry')
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/factor_industry_comparison.png", dpi=300)
        plt.close()
    
    def _calculate_ranks(self, value_dict: Dict[str, float]) -> Dict[str, int]:
        """
        Calculate ranks from values (higher value = better rank = lower number).
        
        Parameters
        ----------
        value_dict : Dict[str, float]
            Dictionary of values
            
        Returns
        -------
        Dict[str, int]
            Dictionary of ranks
        """
        # Sort items by value in descending order
        sorted_items = sorted(value_dict.items(), key=lambda x: x[1], reverse=True)
        
        ranks = {}
        current_rank = 1
        previous_value = None
        
        for i, (item, value) in enumerate(sorted_items):
            if previous_value is not None and value < previous_value:
                current_rank = i + 1
            ranks[item] = current_rank
            previous_value = value
        
        return ranks


def main():
    """
    Main function to run the MCMC visualization.
    """
    # Define paths
    mcmc_results_path = "Task1/MCMC_model/results/mcmc_results.npz"
    preprocessed_data_path = "Task1/data_preprocessing/preprocessed_data.npz"
    output_dir = "charts"
    
    # Create and run the visualizer
    visualizer = MCMCVisualizer(
        mcmc_results_path=mcmc_results_path,
        preprocessed_data_path=preprocessed_data_path,
        output_dir=output_dir
    )
    
    visualizer.create_all_visualizations()


if __name__ == "__main__":
    main()
