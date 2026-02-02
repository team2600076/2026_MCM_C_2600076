"""
Main script for Random Forest Feature Importance Analysis
MCM 2026 - Problem C, Task 3
"""

import os
import sys
from random_forest_analysis import RandomForestFeatureImportance
from visualization import RFVisualizer


def main():
    """
    Main function to run Random Forest analysis.
    """
    print("="*80)
    print("Random Forest Feature Importance Analysis".center(80))
    print("Quantifying Feature Contributions (Non-linear Perspective)".center(80))
    print("="*80)
    
    # Define paths
    preprocessed_data = "../Task1/data_preprocessing/preprocessed_data.npz"
    mcmc_results = "../results/mcmc_results.npz"
    output_dir = "../results"
    charts_dir = "../charts"
    
    print("\n" + "="*80)
    print("Step 1: Initialize Analysis")
    print("="*80)
    
    rf_analysis = RandomForestFeatureImportance(
        preprocessed_data_path=preprocessed_data,
        mcmc_results_path=mcmc_results,
        output_dir=output_dir
    )
    
    print("\n" + "="*80)
    print("Step 2: Load Data")
    print("="*80)
    
    rf_analysis.load_data()
    
    print("\n" + "="*80)
    print("Step 3: Prepare Datasets")
    print("="*80)
    
    rf_analysis.prepare_datasets()
    
    print("\n" + "="*80)
    print("Step 4: Train Random Forest for Judge Scores")
    print("="*80)
    
    judge_results = rf_analysis.train_judge_model(
        n_estimators=500,
        max_depth=10,
        random_state=42
    )
    
    print("\n" + "="*80)
    print("Step 5: Train Random Forest for Fan Votes")
    print("="*80)
    
    fan_results = rf_analysis.train_fan_model(
        n_estimators=500,
        max_depth=10,
        random_state=42
    )
    
    print("\n" + "="*80)
    print("Step 6: Save Models and Results")
    print("="*80)
    
    rf_analysis.save_results()
    
    print("\n" + "="*80)
    print("Step 7: Create Visualizations")
    print("="*80)
    
    visualizer = RFVisualizer(
        results=rf_analysis.results,
        output_dir=charts_dir
    )
    
    visualizer.create_all_visualizations()
    
    print("\n" + "="*80)
    print("Random Forest Analysis Completed Successfully!".center(80))
    print("="*80)
    
    print("\nJudge Model Performance:")
    print(f"  Training R²: {judge_results['train_r2']:.4f}")
    print(f"  CV R²: {judge_results['cv_r2_mean']:.4f} ± {judge_results['cv_r2_std']:.4f}")
    print(f"  RMSE: {judge_results['train_rmse']:.4f}")
    print(f"  MAE: {judge_results['train_mae']:.4f}")
    
    print("\nFan Model Performance:")
    print(f"  Training R²: {fan_results['train_r2']:.4f}")
    print(f"  CV R²: {fan_results['cv_r2_mean']:.4f} ± {fan_results['cv_r2_std']:.4f}")
    print(f"  RMSE: {fan_results['train_rmse']:.4f}")
    print(f"  MAE: {fan_results['train_mae']:.4f}")
    
    print("\nTop 3 Important Features (Judge Model):")
    judge_importance = judge_results['feature_importance']
    sorted_features = sorted(judge_importance.items(), key=lambda x: x[1], reverse=True)
    for i, (feat, imp) in enumerate(sorted_features[:3], 1):
        print(f"  {i}. {feat}: {imp:.4f}")
    
    print("\nTop 3 Important Features (Fan Model):")
    fan_importance = fan_results['feature_importance']
    sorted_features = sorted(fan_importance.items(), key=lambda x: x[1], reverse=True)
    for i, (feat, imp) in enumerate(sorted_features[:3], 1):
        print(f"  {i}. {feat}: {imp:.4f}")
    
    print("\nGenerated Files:")
    print(f"  - Judge Model: {output_dir}/rf_judge_model.pkl")
    print(f"  - Fan Model: {output_dir}/rf_fan_model.pkl")
    print(f"  - Results: {output_dir}/rf_results.npz")
    print(f"  - Visualizations: {charts_dir}/rf_*.png")
    print(f"    * rf_feature_importance_comparison.png")
    print(f"    * rf_permutation_importance.png")
    print(f"    * rf_model_performance.png")


if __name__ == "__main__":
    main()
