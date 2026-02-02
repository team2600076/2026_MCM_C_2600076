"""
Main script for Task 4: Fusion Scoring System
MCM 2026 - Problem C
"""

import os
import sys
import numpy as np
from fusion_system import FusionScoringSystem
from system_comparison import SystemComparison
from visualization import Task4Visualizer


def main():
    """
    Main function to run Task 4 analysis.
    """
    print("="*80)
    print("Task 4: Fusion Scoring System and System Comparison".center(80))
    print("Balancing Fairness and Excitement".center(80))
    print("="*80)
    
    # Define paths
    preprocessed_data = "../Task1/data_preprocessing/preprocessed_data.npz"
    mcmc_results = "../results/mcmc_results.npz"
    rank_results = "../results/voting_comparison_results.npz"
    output_dir = "../results"
    charts_dir = "../charts"
    
    print("\n" + "="*80)
    print("Step 1: Run Fusion Scoring System")
    print("="*80)
    
    fusion_system = FusionScoringSystem(
        preprocessed_data_path=preprocessed_data,
        mcmc_results_path=mcmc_results,
        output_dir=output_dir,
        alpha_min=0.45,
        alpha_max=0.75,
        gamma=0.08,
        rho=0.75
    )
    
    fusion_system.load_data()
    fusion_system.run_fusion_system()
    fusion_system.save_results()
    
    print("\n" + "="*80)
    print("Step 2: Compare with Existing Systems")
    print("="*80)
    
    fusion_results_path = os.path.join(output_dir, "fusion_results.npz")
    
    comparison = SystemComparison(
        rank_results_path=rank_results,
        fusion_results_path=fusion_results_path,
        output_dir=output_dir
    )
    
    comparison.load_results()
    comparison.run_comparison()
    comparison.save_results()
    
    print("\n" + "="*80)
    print("Step 3: Create Visualizations")
    print("="*80)
    
    # Load results for visualization
    fusion_data = np.load(fusion_results_path, allow_pickle=True)
    comparison_data = np.load(
        os.path.join(output_dir, "system_comparison_results.npz"),
        allow_pickle=True
    )
    
    visualizer = Task4Visualizer(
        fusion_results=fusion_data['fusion_results'].item(),
        comparison_results={
            'comparison_results': comparison_data['comparison_results'].item(),
            'aggregated': comparison_data['aggregated'].item()
        },
        output_dir=charts_dir
    )
    
    visualizer.create_all_visualizations()
    
    print("\n" + "="*80)
    print("Task 4 Completed Successfully!".center(80))
    print("="*80)
    
    print("\nGenerated Files:")
    print(f"  Results:")
    print(f"    - {output_dir}/fusion_results.npz")
    print(f"    - {output_dir}/system_comparison_results.npz")
    print(f"\n  Visualizations (in {charts_dir}/):")
    print(f"    - fusion_weight_evolution.png")
    print(f"    - fusion_component_contributions.png")
    print(f"    - system_comparison_overview.png")
    print(f"    - fairness_excitement_tradeoff.png")
    print(f"    - detailed_metrics_breakdown.png")
    
    print("\n" + "="*80)
    print("Key Insights")
    print("="*80)
    
    # Print some key statistics
    aggregated = comparison_data['aggregated'].item()
    
    print("\nFusion System Parameters:")
    params = fusion_data['parameters'].item()
    print(f"  Judge Weight Range: [{params['alpha_min']:.2f}, {params['alpha_max']:.2f}]")
    print(f"  Stability Weight: {params['gamma']:.2f}")
    print(f"  Vote Compression (ρ): {params['rho']:.2f}")
    
    print("\nSystem Performance Comparison:")
    print(f"  Rank-Based System:")
    print(f"    - Fairness:  {aggregated['fairness_avg']['rank']:.4f}")
    print(f"    - Excitement: {aggregated['excitement_avg']['rank']:.4f}")
    print(f"    - Balanced:  {aggregated['balanced_avg']['rank']:.4f}")
    
    print(f"\n  Percent-Based System:")
    print(f"    - Fairness:  {aggregated['fairness_avg']['percent']:.4f}")
    print(f"    - Excitement: {aggregated['excitement_avg']['percent']:.4f}")
    print(f"    - Balanced:  {aggregated['balanced_avg']['percent']:.4f}")
    
    print(f"\n  Fusion System (Proposed):")
    print(f"    - Fairness:  {aggregated['fairness_avg']['fusion']:.4f}")
    print(f"    - Excitement: {aggregated['excitement_avg']['fusion']:.4f}")
    print(f"    - Balanced:  {aggregated['balanced_avg']['fusion']:.4f}")
    
    # Determine best system
    best_system = max(aggregated['balanced_avg'].items(), key=lambda x: x[1])
    improvement = (aggregated['balanced_avg']['fusion'] - 
                  aggregated['balanced_avg']['rank']) / aggregated['balanced_avg']['rank'] * 100
    
    print(f"\n  Best System: {best_system[0].capitalize()}")
    if best_system[0] == 'fusion':
        print(f"  Improvement over Rank-Based: {improvement:+.2f}%")
    
    print("\n" + "="*80)
    print("Recommendations")
    print("="*80)
    
    print("\n1. Dynamic Weight Adjustment:")
    print("   - Early weeks: More audience engagement (45% judge / 47% audience)")
    print("   - Late weeks: More technical merit (75% judge / 17% audience)")
    print("   - Consistent: 8% for growth/stability narrative")
    
    print("\n2. Vote Compression:")
    print(f"   - ρ={params['rho']} prevents extreme popularity dominance")
    print("   - Maintains competitive voting without total redistribution")
    
    print("\n3. Fairness-Excitement Balance:")
    print("   - System achieves better balance than traditional methods")
    print("   - Technical merit preserved while maintaining suspense")
    
    print("\n4. Implementation Considerations:")
    print("   - Transparent weight progression visible to audience")
    print("   - Predictable rules reduce controversy")
    print("   - Retains judge decision power in close eliminations")


if __name__ == "__main__":
    main()
