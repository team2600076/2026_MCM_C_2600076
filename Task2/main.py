"""
Main script for Task 2: Voting Method Comparison Analysis
MCM 2026 - Problem C
"""

import os
import sys
from voting_method_comparison import VotingMethodComparison
from visualization import VotingMethodVisualizer


def main():
    """
    Main function to run voting method comparison analysis.
    """
    print("="*80)
    print("Task 2: Voting Method Comparison Analysis".center(80))
    print("Dancing with the Stars - Fan Vote Estimation".center(80))
    print("="*80)
    
    # Define paths
    mcmc_results = "../results/mcmc_results.npz"
    preprocessed_data = "../Task1/data_preprocessing/preprocessed_data.npz"
    output_dir = "analysis_results"
    charts_dir = "../charts"
    
    print("\n" + "="*80)
    print("Step 1: Initialize Comparison Analysis")
    print("="*80)
    
    comparator = VotingMethodComparison(
        mcmc_results_path=mcmc_results,
        preprocessed_data_path=preprocessed_data,
        output_dir=output_dir
    )
    
    print("\n" + "="*80)
    print("Step 2: Load Data")
    print("="*80)
    comparator.load_data()
    
    print("\n" + "="*80)
    print("Step 3: Run Comparison Analysis")
    print("="*80)
    summary = comparator.run_comparison_analysis()
    
    print("\n" + "="*80)
    print("Step 4: Analyze Method Bias")
    print("="*80)
    bias_analysis = comparator.analyze_method_bias()
    
    print("\nMethod Bias Results:")
    print(f"  Rank Method:")
    print(f"    - Judge Correlation: {bias_analysis['rank_method']['mean_judge_correlation']:.4f}")
    print(f"    - Fan Correlation: {bias_analysis['rank_method']['mean_fan_correlation']:.4f}")
    print(f"  Percentage Method:")
    print(f"    - Judge Correlation: {bias_analysis['pct_method']['mean_judge_correlation']:.4f}")
    print(f"    - Fan Correlation: {bias_analysis['pct_method']['mean_fan_correlation']:.4f}")
    
    print("\n" + "="*80)
    print("Step 5: Analyze Bottom-Two Impact")
    print("="*80)
    bottom_two = comparator.analyze_bottom_two_impact()
    
    print(f"\nBottom-Two Mechanism Analysis:")
    print(f"  Total cases where outcome would change: {bottom_two['total_changes']}")
    print(f"  Change rate: {bottom_two['change_rate']*100:.2f}%")
    
    print("\n" + "="*80)
    print("Step 6: Save Analysis Results")
    print("="*80)
    comparator.save_results()
    
    print("\n" + "="*80)
    print("Step 7: Create Visualizations")
    print("="*80)
    
    visualizer = VotingMethodVisualizer(
        comparison_results=comparator.comparison_results,
        output_dir=charts_dir
    )
    
    visualizer.create_all_visualizations(
        summary=summary,
        bias_analysis=bias_analysis,
        bottom_two_analysis=bottom_two
    )
    
    print("\n" + "="*80)
    print("Task 2 Analysis Completed Successfully!".center(80))
    print("="*80)
    
    print("\nGenerated Files:")
    print(f"  - Analysis results: {output_dir}/voting_comparison_results.npz")
    print(f"  - Visualizations: {charts_dir}/")
    print(f"    * method_agreement.png")
    print(f"    * method_bias.png")
    print(f"    * controversial_cases_distribution.png")
    print(f"    * correlation_distributions.png")
    print(f"    * bottom_two_impact.png")


if __name__ == "__main__":
    main()
