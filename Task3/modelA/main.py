"""
Main script for Model A (Judge Score Regression)
MCM 2026 - Problem C, Task 3
"""

import os
import sys
import pickle
from model_a_judge_score import JudgeScoreModel
from visualization import ModelAVisualizer


def main():
    """
    Main function to train Model A and create visualizations.
    """
    print("="*80)
    print("Model A: Judge Score Regression Analysis".center(80))
    print("Dancing with the Stars - Contestant Attribute Impact".center(80))
    print("="*80)
    
    # Define paths
    preprocessed_data = "../Task1/data_preprocessing/preprocessed_data.npz"
    output_dir = "../results"  # Save to project root results folder
    charts_dir = "../charts"
    
    print("\n" + "="*80)
    print("Step 1: Initialize Model")
    print("="*80)
    
    model = JudgeScoreModel(
        preprocessed_data_path=preprocessed_data,
        output_dir=output_dir
    )
    
    print("\n" + "="*80)
    print("Step 2: Load and Prepare Data")
    print("="*80)
    
    model.load_data()
    model.prepare_model_data()
    
    print("\n" + "="*80)
    print("Step 3: Train Regression Model")
    print("="*80)
    
    results = model.train_model(model_type='ols')
    
    print("\n" + "="*80)
    print("Step 4: Perform Significance Tests")
    print("="*80)
    
    sig_tests = model.perform_significance_test()
    
    print("\n" + "="*80)
    print("Step 5: Cross-Validation")
    print("="*80)
    
    cv_results = model.cross_validate(cv_folds=5)
    
    print("\n" + "="*80)
    print("Step 6: Feature Importance Analysis")
    print("="*80)
    
    importance = model.analyze_feature_importance()
    
    print("\n" + "="*80)
    print("Step 7: Save Model and Results")
    print("="*80)
    
    model.save_results()
    
    print("\n" + "="*80)
    print("Step 8: Create Visualizations")
    print("="*80)
    
    # Load saved model for visualization
    model_file = os.path.join(output_dir, 'model_a.pkl')
    with open(model_file, 'rb') as f:
        saved_model = pickle.load(f)
    
    visualizer = ModelAVisualizer(
        model_results=model.results,
        model_data=model.model_data,
        output_dir=charts_dir
    )
    
    visualizer.create_all_visualizations(
        model=saved_model['model'],
        scaler=saved_model['scaler'],
        feature_names=saved_model['feature_names']
    )
    
    print("\n" + "="*80)
    print("Model A Analysis Completed Successfully!".center(80))
    print("="*80)
    
    print("\nModel Performance Summary:")
    print(f"  R² Score: {results['r_squared']:.4f}")
    print(f"  Adjusted R²: {results['adj_r_squared']:.4f}")
    print(f"  RMSE: {results['rmse']:.4f}")
    print(f"  MAE: {results['mae']:.4f}")
    print(f"  Cross-Validation R²: {cv_results['r2_mean']:.4f} ± {cv_results['r2_std']:.4f}")
    
    print("\nGenerated Files:")
    print(f"  - Model: {output_dir}/model_a.pkl")
    print(f"  - Results: {output_dir}/model_a_results.npz")
    print(f"  - Visualizations: {charts_dir}/model_a_*.png")
    print(f"    * model_a_coefficients.png")
    print(f"    * model_a_feature_importance.png")
    print(f"    * model_a_fit_quality.png")
    print(f"    * model_a_residual_analysis.png")
    print(f"    * model_a_cross_validation.png")
    print(f"    * model_a_age_effect.png")


if __name__ == "__main__":
    main()
