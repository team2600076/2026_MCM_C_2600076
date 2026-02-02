"""
Main script for running robustness tests
MCM 2026 - Problem C, Task 1
"""

import os
import sys
from prior_sensitivity_test import PriorSensitivityTest


def main():
    """
    Main function to run robustness analysis.
    """
    print("="*80)
    print("MCMC Model Robustness Analysis".center(80))
    print("Dancing with the Stars - Fan Vote Estimation".center(80))
    print("="*80)
    
    preprocessed_data = "data_preprocessing/preprocessed_data.npz"
    baseline_results = "../results/mcmc_results.npz"
    output_dir = "test_results"
    charts_dir = "../charts"
    
    print("\nInitializing prior sensitivity test...")
    tester = PriorSensitivityTest(
        preprocessed_data_path=preprocessed_data,
        baseline_results_path=baseline_results,
        output_dir=output_dir,
        charts_dir=charts_dir
    )
    
    sample_seasons = [1, 5, 10, 15, 20, 25, 30, 34]
    print(f"\nTesting on sample seasons: {sample_seasons}")
    print("(Using sample seasons for faster testing)")
    
    print("\n" + "="*80)
    print("Step 1: Running Prior Sensitivity Tests")
    print("="*80)
    tester.run_all_tests(sample_seasons=sample_seasons)
    
    print("\n" + "="*80)
    print("Step 2: Creating Visualizations")
    print("="*80)
    tester.create_visualizations()
    
    print("\n" + "="*80)
    print("Step 3: Saving Results")
    print("="*80)
    tester.save_results()
    
    print("\n" + "="*80)
    print("Robustness Analysis Completed Successfully!".center(80))
    print("="*80)
    
    print("\nGenerated files:")
    print(f"  - Charts: {charts_dir}/robustness_*.png")
    print(f"  - Results: {output_dir}/sensitivity_test_results.npz")


if __name__ == "__main__":
    main()
