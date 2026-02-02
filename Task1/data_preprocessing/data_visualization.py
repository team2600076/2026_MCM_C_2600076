"""
Data Visualization for Dancing with the Stars (DWTS) Analysis
MCM 2026 - Problem C, Task 1

This script creates visualizations based on the preprocessed data for
inclusion in the academic paper and presentations.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import MaxNLocator
import matplotlib.colors as mcolors
from typing import Dict, List, Tuple, Optional, Any, Union

# Set style for academic paper quality plots
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['axes.labelsize'] = 24
plt.rcParams['axes.titlesize'] = 28
plt.rcParams['xtick.labelsize'] = 20
plt.rcParams['ytick.labelsize'] = 20
plt.rcParams['legend.fontsize'] = 20
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

def load_data(csv_path: str, npz_path: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Load both the original CSV data and preprocessed NPZ data
    
    Parameters
    ----------
    csv_path : str
        Path to the preprocessed CSV file
    npz_path : str
        Path to the preprocessed NPZ file
        
    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, Any]]
        DataFrame and dictionary of preprocessed data
    """
    # Load CSV data
    df = pd.read_csv(csv_path)
    
    # Load NPZ data
    npz_data = np.load(npz_path, allow_pickle=True)
    
    # Convert to dictionary
    data_dict = {
        'judge_scores': npz_data['judge_scores'].item(),
        'eliminations': npz_data['eliminations'].item(),
        'consistency': npz_data['consistency'].item(),
        'mcmc_data': npz_data['mcmc_data'].item(),
        'season_structure': npz_data['season_structure'].item()
    }
    
    return df, data_dict

def create_output_dir(dir_path: str) -> None:
    """
    Create output directory if it doesn't exist
    
    Parameters
    ----------
    dir_path : str
        Path to the directory to create
    """
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
        print(f"Created directory: {dir_path}")

def plot_contestant_demographics(df: pd.DataFrame, output_dir: str) -> None:
    """
    Create visualizations of contestant demographics
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the DWTS data
    output_dir : str
        Directory to save the plots
    """
    # Plot 1: Distribution by industry
    plt.figure(figsize=(12, 8))
    industry_counts = df['celebrity_industry'].value_counts().head(10)
    sns.barplot(x=industry_counts.values, y=industry_counts.index, palette='viridis')
    plt.title('Top 10 Celebrity Industries in Dancing with the Stars')
    plt.xlabel('Number of Contestants')
    plt.ylabel('Industry')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/industry_distribution.png", dpi=300)
    plt.close()
    
    # Plot 2: Distribution by country/region
    plt.figure(figsize=(12, 8))
    country_counts = df['celebrity_homecountry/region'].value_counts().head(10)
    sns.barplot(x=country_counts.values, y=country_counts.index, palette='magma')
    plt.title('Top 10 Countries/Regions of DWTS Contestants')
    plt.xlabel('Number of Contestants')
    plt.ylabel('Country/Region')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/country_distribution.png", dpi=300)
    plt.close()
    
    # Plot 3: Age distribution
    plt.figure(figsize=(12, 6))
    sns.histplot(df['celebrity_age_during_season'], bins=20, kde=True, color='steelblue')
    plt.title('Age Distribution of DWTS Contestants')
    plt.xlabel('Age')
    plt.ylabel('Count')
    plt.axvline(df['celebrity_age_during_season'].mean(), color='red', linestyle='dashed', linewidth=1, 
                label=f'Mean Age: {df["celebrity_age_during_season"].mean():.1f}')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{output_dir}/age_distribution.png", dpi=300)
    plt.close()
    
    # Plot 4: Age distribution by industry (top 5 industries)
    plt.figure(figsize=(14, 8))
    top_industries = df['celebrity_industry'].value_counts().head(5).index.tolist()
    industry_df = df[df['celebrity_industry'].isin(top_industries)]
    sns.violinplot(x='celebrity_industry', y='celebrity_age_during_season', data=industry_df, palette='Set2')
    plt.title('Age Distribution by Top 5 Industries')
    plt.xlabel('Industry')
    plt.ylabel('Age')
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/age_by_industry.png", dpi=300)
    plt.close()
    
    # Plot 5: Contestant count by season
    plt.figure(figsize=(14, 6))
    season_counts = df['season'].value_counts().sort_index()
    season_counts.plot(kind='bar', color='skyblue')
    plt.title('Number of Contestants per Season')
    plt.xlabel('Season')
    plt.ylabel('Number of Contestants')
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/contestants_per_season.png", dpi=300)
    plt.close()

def plot_judge_consistency(data_dict: Dict[str, Any], output_dir: str) -> None:
    """
    Create visualizations of judge score consistency with eliminations
    
    Parameters
    ----------
    data_dict : Dict[str, Any]
        Dictionary of preprocessed data
    output_dir : str
        Directory to save the plots
    """
    consistency = data_dict['consistency']
    
    # Calculate consistency percentage by season
    season_consistency = {}
    for season, weeks in consistency.items():
        consistent_count = sum(1 for is_consistent in weeks.values() if is_consistent)
        total_count = len(weeks)
        if total_count > 0:
            season_consistency[season] = consistent_count / total_count * 100
    
    # Plot consistency by season
    plt.figure(figsize=(14, 6))
    seasons = sorted(season_consistency.keys())
    consistency_values = [season_consistency[s] for s in seasons]
    
    bars = plt.bar(seasons, consistency_values, color='cornflowerblue')
    
    # Add trend line
    z = np.polyfit(seasons, consistency_values, 1)
    p = np.poly1d(z)
    plt.plot(seasons, p(seasons), "r--", linewidth=2)
    
    # Highlight seasons with voting method changes
    for s in [3, 28]:  # Seasons where voting method changed
        if s in seasons:
            idx = seasons.index(s)
            bars[idx].set_color('crimson')
    
    plt.axhline(y=50, color='gray', linestyle='--', alpha=0.7)
    plt.title('Judge Rankings Consistency with Eliminations by Season')
    plt.xlabel('Season')
    plt.ylabel('Consistency Percentage (%)')
    plt.xticks(seasons)
    plt.ylim(0, 100)
    plt.grid(True, alpha=0.3)
    
    # Add annotation for voting method changes
    plt.annotate('Changed to Percentage', xy=(3, 30), xytext=(5, 20),
                arrowprops=dict(facecolor='black', shrink=0.05))
    plt.annotate('Back to Rank + Bottom Two', xy=(28, 30), xytext=(25, 20),
                arrowprops=dict(facecolor='black', shrink=0.05))
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/consistency_by_season.png", dpi=300)
    plt.close()
    
    # Plot heatmap of consistency by season and week
    # Prepare data for heatmap
    max_season = max(consistency.keys())
    max_week = max(max(weeks.keys()) for weeks in consistency.values())
    
    heatmap_data = np.zeros((max_season, max_week))
    heatmap_data.fill(np.nan)  # Fill with NaN to distinguish from 0
    
    for season in consistency:
        for week, is_consistent in consistency[season].items():
            heatmap_data[season-1, week-1] = 1 if is_consistent else 0
    
    # Create the heatmap
    plt.figure(figsize=(16, 10))
    
    # Create custom colormap with white for NaN values
    cmap = mcolors.ListedColormap(['red', 'green'])
    bounds = [0, 0.5, 1]
    norm = mcolors.BoundaryNorm(bounds, cmap.N)
    
    ax = plt.gca()
    im = ax.imshow(heatmap_data, cmap=cmap, norm=norm, aspect='auto', interpolation='none')
    
    # Create custom legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='green', label='Consistent with Judge Ranking'),
        Patch(facecolor='red', label='Inconsistent with Judge Ranking'),
    ]
    plt.legend(handles=legend_elements, loc='upper right')
    
    # Add labels and title
    plt.title('Consistency of Eliminations with Judge Rankings by Season and Week')
    plt.xlabel('Week')
    plt.ylabel('Season')
    
    # Set tick labels
    ax.set_xticks(np.arange(max_week))
    ax.set_yticks(np.arange(max_season))
    ax.set_xticklabels(np.arange(1, max_week+1))
    ax.set_yticklabels(np.arange(1, max_season+1))
    
    # Add gridlines
    ax.set_xticks(np.arange(-0.5, max_week, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, max_season, 1), minor=True)
    ax.grid(which='minor', color='w', linestyle='-', linewidth=2)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/consistency_heatmap.png", dpi=300)
    plt.close()
    
def plot_performance_by_attributes(df: pd.DataFrame, output_dir: str) -> None:
    """
    Create visualizations of contestant performance based on attributes
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the DWTS data
    output_dir : str
        Directory to save the plots
    """
    # Convert placement to numeric (smaller is better)
    df['placement_numeric'] = pd.to_numeric(df['placement'])
    
    # Plot 1: Average placement by industry (top 10 industries)
    plt.figure(figsize=(12, 8))
    top_industries = df['celebrity_industry'].value_counts().head(10).index
    industry_df = df[df['celebrity_industry'].isin(top_industries)]
    
    avg_placement = industry_df.groupby('celebrity_industry')['placement_numeric'].mean().sort_values()
    industry_counts = industry_df['celebrity_industry'].value_counts()
    
    # Create a bar plot with color based on count
    bars = plt.barh(avg_placement.index, avg_placement, color='lightblue')
    
    # Add the count as text on each bar
    for i, (industry, placement) in enumerate(avg_placement.items()):
        count = industry_counts[industry]
        plt.text(placement + 0.1, i, f"n={count}", va='center')
    
    plt.title('Average Placement by Industry (Top 10 Industries)')
    plt.xlabel('Average Placement (Lower is Better)')
    plt.ylabel('Industry')
    plt.xlim(0, df['placement_numeric'].max() * 0.8)  # Leave space for counts
    plt.grid(axis='x')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/placement_by_industry.png", dpi=300)
    plt.close()
    
    # Plot 2: Performance by age group
    plt.figure(figsize=(10, 6))
    df['age_group'] = pd.cut(df['celebrity_age_during_season'], 
                             bins=[0, 25, 35, 45, 55, 100],
                             labels=['18-25', '26-35', '36-45', '46-55', '56+'])
    
    avg_placement_by_age = df.groupby('age_group')['placement_numeric'].mean()
    age_counts = df['age_group'].value_counts()
    
    ax = avg_placement_by_age.plot(kind='bar', color='lightgreen')
    plt.title('Average Placement by Age Group')
    plt.xlabel('Age Group')
    plt.ylabel('Average Placement (Lower is Better)')
    plt.grid(axis='y')
    
    # Add count labels
    for i, p in enumerate(ax.patches):
        age_group = avg_placement_by_age.index[i]
        count = age_counts[age_group]
        ax.annotate(f"n={count}", (i, p.get_height() + 0.1), ha='center')
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/placement_by_age.png", dpi=300)
    plt.close()
    
    # Plot 3: Finalists by industry
    plt.figure(figsize=(12, 8))
    finalists = df[df['placement_numeric'] <= 3]
    industry_finalists = finalists['celebrity_industry'].value_counts().head(10)
    
    # Calculate percentage of finalists for each industry
    industry_percentages = {}
    for industry in industry_finalists.index:
        total_in_industry = len(df[df['celebrity_industry'] == industry])
        finalists_in_industry = industry_finalists[industry]
        industry_percentages[industry] = (finalists_in_industry / total_in_industry) * 100
    
    industry_percentages = pd.Series(industry_percentages).sort_values(ascending=False)
    
    # Create bar plot
    ax = sns.barplot(x=industry_percentages.index, y=industry_percentages.values, palette='rocket')
    plt.title('Percentage of Contestants who Became Finalists by Industry (Top 10)')
    plt.xlabel('Industry')
    plt.ylabel('Percentage of Finalists (%)')
    plt.xticks(rotation=45, ha='right')
    
    # Add count labels
    for i, p in enumerate(ax.patches):
        industry = industry_percentages.index[i]
        count = len(finalists[finalists['celebrity_industry'] == industry])
        total = len(df[df['celebrity_industry'] == industry])
        ax.annotate(f"{count}/{total}", (i, p.get_height() + 1), ha='center')
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/finalists_by_industry.png", dpi=300)
    plt.close()
    
    # Plot 4: Top professional dancers by win rate
    plt.figure(figsize=(12, 8))
    # Count only partners with at least 3 appearances
    partner_counts = df['ballroom_partner'].value_counts()
    qualified_partners = partner_counts[partner_counts >= 3].index
    
    partner_df = df[df['ballroom_partner'].isin(qualified_partners)]
    
    # Calculate win rates
    win_rates = {}
    for partner in qualified_partners:
        partner_entries = partner_df[partner_df['ballroom_partner'] == partner]
        wins = len(partner_entries[partner_entries['placement_numeric'] == 1])
        total = len(partner_entries)
        win_rates[partner] = (wins / total) * 100
    
    win_rates = pd.Series(win_rates).sort_values(ascending=False).head(15)  # Top 15
    
    # Create bar plot
    ax = sns.barplot(x=win_rates.index, y=win_rates.values, palette='Blues_d')
    plt.title('Win Rate of Professional Dancers (Minimum 3 Seasons)')
    plt.xlabel('Professional Dancer')
    plt.ylabel('Win Rate (%)')
    plt.xticks(rotation=45, ha='right')
    
    # Add count labels
    for i, p in enumerate(ax.patches):
        partner = win_rates.index[i]
        wins = len(df[(df['ballroom_partner'] == partner) & (df['placement_numeric'] == 1)])
        total = len(df[df['ballroom_partner'] == partner])
        ax.annotate(f"{wins}/{total}", (i, p.get_height() + 1), ha='center')
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/dancer_win_rates.png", dpi=300)
    plt.close()

def plot_seasonal_trends(df: pd.DataFrame, data_dict: Dict[str, Any], output_dir: str) -> None:
    """
    Create visualizations of seasonal trends in the competition
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the DWTS data
    data_dict : Dict[str, Any]
        Dictionary of preprocessed data
    output_dir : str
        Directory to save the plots
    """
    # Calculate average judge scores by season
    judge_scores = data_dict['judge_scores']
    season_avg_scores = {}
    
    for season in sorted(judge_scores.keys()):
        season_scores = []
        for week in judge_scores[season]:
            week_scores = judge_scores[season][week]['scores']
            season_scores.extend(week_scores.values())
        if season_scores:
            season_avg_scores[season] = sum(season_scores) / len(season_scores)
    
    # Plot 1: Average judge scores over seasons
    plt.figure(figsize=(14, 6))
    seasons = sorted(season_avg_scores.keys())
    avg_scores = [season_avg_scores[s] for s in seasons]
    
    bars = plt.bar(seasons, avg_scores, color='lightseagreen')
    
    # Add trend line
    z = np.polyfit(seasons, avg_scores, 1)
    p = np.poly1d(z)
    plt.plot(seasons, p(seasons), "r--", linewidth=2)
    
    # Highlight seasons with voting method changes
    for s in [3, 28]:  # Seasons where voting method changed
        if s in seasons:
            idx = seasons.index(s)
            bars[idx].set_color('darkorange')
    
    plt.title('Average Judge Scores by Season')
    plt.xlabel('Season')
    plt.ylabel('Average Score')
    plt.xticks(seasons)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/avg_scores_by_season.png", dpi=300)
    plt.close()
    
    # Plot 2: Score inflation analysis
    plt.figure(figsize=(14, 6))
    
    # Calculate week 1 average scores by season
    week1_avg_scores = {}
    for season in sorted(judge_scores.keys()):
        if 1 in judge_scores[season]:
            week_scores = judge_scores[season][1]['scores']
            if week_scores:
                week1_avg_scores[season] = sum(week_scores.values()) / len(week_scores)
    
    seasons = sorted(week1_avg_scores.keys())
    avg_scores = [week1_avg_scores[s] for s in seasons]
    
    plt.plot(seasons, avg_scores, 'o-', color='purple', label='Week 1 Average')
    
    # Add overall trend
    z = np.polyfit(seasons, avg_scores, 1)
    p = np.poly1d(z)
    plt.plot(seasons, p(seasons), "r--", linewidth=2, label=f'Trend (Slope: {z[0]:.3f})')
    
    plt.title('First Week Average Score by Season (Score Inflation Analysis)')
    plt.xlabel('Season')
    plt.ylabel('Average Score in Week 1')
    plt.xticks(seasons[::2])  # Show every other season for clarity
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{output_dir}/score_inflation.png", dpi=300)
    plt.close()

def create_judge_fan_impact_visualization(data_dict: Dict[str, Any], output_dir: str) -> None:
    """
    Create visualization comparing the impact of judge scores vs fan votes
    
    Parameters
    ----------
    data_dict : Dict[str, Any]
        Dictionary of preprocessed data
    output_dir : str
        Directory to save the plots
    """
    consistency = data_dict['consistency']
    
    # Calculate cumulative consistency percentage by week across all seasons
    week_consistency = {}
    for season in consistency:
        for week, is_consistent in consistency[season].items():
            if week not in week_consistency:
                week_consistency[week] = {'consistent': 0, 'total': 0}
            
            week_consistency[week]['total'] += 1
            if is_consistent:
                week_consistency[week]['consistent'] += 1
    
    # Calculate percentages
    for week in week_consistency:
        week_consistency[week]['percentage'] = (
            week_consistency[week]['consistent'] / week_consistency[week]['total'] * 100
        )
    
    # Prepare data for plotting
    weeks = sorted(week_consistency.keys())
    consistent_pct = [week_consistency[w]['percentage'] for w in weeks]
    fan_impact_pct = [100 - pct for pct in consistent_pct]
    
    # Create the plot
    plt.figure(figsize=(12, 7))
    
    plt.plot(weeks, consistent_pct, 'o-', color='blue', linewidth=2, markersize=8,
             label='Judge Scores Impact')
    plt.plot(weeks, fan_impact_pct, 'o-', color='red', linewidth=2, markersize=8,
             label='Fan Votes Impact')
    
    plt.title('Relative Impact of Judge Scores vs. Fan Votes by Week')
    plt.xlabel('Week in Competition')
    plt.ylabel('Impact Percentage (%)')
    plt.xticks(weeks)
    plt.ylim(0, 100)
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Add annotations
    for i, week in enumerate(weeks):
        judge_pct = consistent_pct[i]
        fan_pct = fan_impact_pct[i]
        
        # Add values on the lines
        plt.annotate(f"{judge_pct:.1f}%", (week, judge_pct + 3), ha='center')
        plt.annotate(f"{fan_pct:.1f}%", (week, fan_pct - 6), ha='center')
        
        # Add sample size
        plt.annotate(f"n={week_consistency[week]['total']}", 
                     (week, 50), ha='center', bbox=dict(boxstyle="round,pad=0.3", 
                                                       fc="white", ec="gray", alpha=0.7))
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/judge_vs_fan_impact.png", dpi=300)
    plt.close()

def main():
    """
    Main function to create all visualizations
    """
    # Define paths to data files and output directory
    data_preprocessing_dir = "data_preprocessing"
    csv_path = f"{data_preprocessing_dir}/preprocessed_data.csv"
    npz_path = f"{data_preprocessing_dir}/preprocessed_data.npz"
    output_dir = "../charts"
    
    # Create output directory
    create_output_dir(output_dir)
    
    # Load data
    print("Loading preprocessed data...")
    df, data_dict = load_data(csv_path, npz_path)
    print("Data loaded successfully")
    
    # Create visualizations
    print("Creating contestant demographics visualizations...")
    plot_contestant_demographics(df, output_dir)
    
    print("Creating judge consistency visualizations...")
    plot_judge_consistency(data_dict, output_dir)
    
    print("Creating performance by attributes visualizations...")
    plot_performance_by_attributes(df, output_dir)
    
    print("Creating seasonal trend visualizations...")
    plot_seasonal_trends(df, data_dict, output_dir)
    
    print("Creating judge vs fan impact visualizations...")
    create_judge_fan_impact_visualization(data_dict, output_dir)
    
    print(f"All visualizations saved to '{output_dir}' directory")

if __name__ == "__main__":
    main()
