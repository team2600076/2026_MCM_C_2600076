"""
Main script for Model B (Fan Vote Softmax Regression)
MCM 2026 - Problem C, Task 3
"""

import os
import sys
import pickle
from model_b_fan_vote import FanVoteModel
from visualization import ModelBVisualizer


def main():
    """
    Main function to train Model B and create visualizations.
    """
    print("="*80)
    print("Model B: Fan Vote Softmax Regression Analysis".center(80))
    print("Dancing with the Stars - Fan Vote Prediction".center(80))
    print("="*80)
    
    # Define paths
    mcmc_results = "../results/mcmc_results.npz"
    preprocessed_data = "../Task1/data_preprocessing/preprocessed_data.npz"
    output_dir = "../results"  # Save to project root results folder
    charts_dir = "../charts"
    
    print("\n" + "="*80)
    print("Step 1: Initialize Model")
    print("="*80)
    
    model = FanVoteModel(
        mcmc_results_path=mcmc_results,
        preprocessed_data_path=preprocessed_data,
        output_dir=output_dir
    )
    
    print("\n" + "="*80)
    print("Step 2: Load and Prepare Data")
    print("="*80)
    
    model.load_data()
    model.prepare_model_data()
    
    print("\n" + "="*80)
    print("Step 3: Train Softmax Regression Model")
    print("="*80)
    
    results = model.train_model(lambda_reg=0.01, max_iter=1000)
    
    print("\n" + "="*80)
    print("Step 4: Perform Wald Tests")
    print("="*80)
    
    wald_tests = model.perform_wald_test()
    
    print("\n" + "="*80)
    print("Step 5: Feature Importance Analysis")
    print("="*80)
    
    importance = model.analyze_feature_importance()
    
    print("\n" + "="*80)
    print("Step 6: Save Model and Results")
    print("="*80)
    
    model.save_results()
    
    print("\n" + "="*80)
    print("Step 7: Create Visualizations")
    print("="*80)
    
    visualizer = ModelBVisualizer(
        model_results=model.results,
        model_data=model.model_data,
        output_dir=charts_dir
    )
    
    visualizer.create_all_visualizations()
    
    print("\n" + "="*80)
    print("Model B Analysis Completed Successfully!".center(80))
    print("="*80)
    
    print("\nModel Performance Summary:")
    print(f"  Pseudo R²: {results['r_squared']:.4f}")
    print(f"  RMSE: {results['rmse']:.4f}")
    print(f"  Optimization converged: {results['optimization_success']}")
    print(f"  Iterations: {results['n_iterations']}")
    
    print("\nGenerated Files:")
    print(f"  - Model: {output_dir}/model_b.pkl")
    print(f"  - Results: {output_dir}/model_b_results.npz")
    print(f"  - Visualizations: {charts_dir}/model_b_*.png")
    print(f"    * model_b_coefficients.png")
    print(f"    * model_b_feature_importance.png")


if __name__ == "__main__":
    main()
