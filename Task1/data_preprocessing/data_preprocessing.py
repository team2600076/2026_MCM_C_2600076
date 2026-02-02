"""
Data Preprocessing Module for Dancing with the Stars (DWTS) Analysis
MCM 2026 - Problem C, Task 1

This module handles data loading, cleaning, and preprocessing of the DWTS dataset.
It prepares the data for subsequent modeling and analysis tasks.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any, Union


def load_data(file_path: str) -> pd.DataFrame:
    """
    Load the DWTS competition data from CSV file.
    
    Parameters
    ----------
    file_path : str
        Path to the CSV file containing DWTS data
    
    Returns
    -------
    pd.DataFrame
        DataFrame containing the competition data
    """
    df = pd.read_csv(file_path)
    print(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def examine_data(df: pd.DataFrame) -> None:
    """
    Perform basic data exploration and print summary statistics.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the DWTS data
    """
    print("\nData overview:")
    print(df.info())
    
    print("\nFirst 5 rows:")
    print(df.head())
    
    print("\nSummary statistics:")
    print(df.describe())
    
    # Check for missing values
    missing_values = df.isnull().sum()
    print("\nMissing values count:")
    print(missing_values[missing_values > 0])
    
    # Check unique values for categorical variables
    print("\nUnique values for categorical variables:")
    categorical_cols = ['celebrity_industry', 'celebrity_homecountry/region', 'results']
    for col in categorical_cols:
        print(f"\n{col}: {df[col].nunique()} unique values")
        print(df[col].value_counts().head())


def calculate_judge_scores(df: pd.DataFrame) -> Dict[int, Dict[int, Dict[str, Any]]]:
    """
    Calculate total judge scores, rankings and percentages for each contestant by week and season.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the DWTS data
    
    Returns
    -------
    Dict[int, Dict[int, Dict[str, Any]]]
        Nested dictionary with structure:
        {season: {week: {'scores': {contestant: score}, 
                         'rankings': {contestant: rank}, 
                         'percentages': {contestant: percentage}}}}
    """
    seasons = sorted(df['season'].unique())
    results = {}
    
    # Find the maximum number of weeks across all seasons
    max_week = max(int(col.split('_')[0].replace('week', '')) 
                  for col in df.columns if col.startswith('week'))
    
    for season in seasons:
        season_df = df[df['season'] == season]
        season_results = {}
        
        # Process each week in the season
        for week in range(1, max_week + 1):
            week_scores = {}
            contestants_present = set()
            
            for _, contestant in season_df.iterrows():
                contestant_name = contestant['celebrity_name']
                judge_scores = []
                
                # Collect all valid judge scores for this week
                for j in range(1, 5):  # Assuming maximum 4 judges
                    score_col = f'week{week}_judge{j}_score'
                    if score_col in df.columns and pd.notna(contestant[score_col]):
                        score = contestant[score_col]
                        # A score of 0 typically means the contestant was eliminated
                        if score > 0:
                            judge_scores.append(score)
                            contestants_present.add(contestant_name)
                
                # Calculate total score if contestant was present this week
                if judge_scores:
                    week_scores[contestant_name] = sum(judge_scores)
            
            # If we have scores for this week, calculate rankings and percentages
            if week_scores:
                # Calculate rankings (higher score = better rank)
                sorted_contestants = sorted(week_scores.items(), key=lambda x: x[1], reverse=True)
                rankings = {}
                
                # Handle ties by assigning the same rank
                current_rank = 1
                previous_score = None
                
                for i, (name, score) in enumerate(sorted_contestants):
                    if previous_score is not None and score < previous_score:
                        current_rank = i + 1
                    rankings[name] = current_rank
                    previous_score = score
                
                # Calculate percentages
                total_score = sum(week_scores.values())
                percentages = {name: score / total_score * 100 
                              for name, score in week_scores.items()}
                
                season_results[week] = {
                    'scores': week_scores,
                    'rankings': rankings,
                    'percentages': percentages,
                    'contestants_present': list(contestants_present)
                }
        
        results[season] = season_results
    
    return results


def identify_eliminated_contestants(df: pd.DataFrame) -> Dict[int, Dict[int, List[str]]]:
    """
    Identify contestants eliminated each week across all seasons.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the DWTS data
    
    Returns
    -------
    Dict[int, Dict[int, List[str]]]
        Nested dictionary with structure: {season: {week: [eliminated_contestants]}}
    """
    seasons = sorted(df['season'].unique())
    eliminations = {}
    
    for season in seasons:
        season_df = df[df['season'] == season]
        season_eliminations = {}
        
        # Process each contestant in this season
        for _, contestant in season_df.iterrows():
            result = str(contestant['results'])
            name = contestant['celebrity_name']
            
            # Check if the contestant was eliminated in a specific week
            if 'Eliminated Week' in result:
                try:
                    # Extract week number from result string
                    week = int(result.split('Week')[1].strip().split()[0])
                    
                    if week not in season_eliminations:
                        season_eliminations[week] = []
                    
                    season_eliminations[week].append(name)
                except (IndexError, ValueError):
                    # Handle exceptions in parsing result string
                    print(f"Could not parse elimination week for {name}, result: {result}")
            
            # Handle withdrawals and other special cases
            elif 'Withdrew' in result:
                # Find the last week with scores and use that as withdrawal week
                max_week = 0
                for col in df.columns:
                    if col.startswith('week') and '_judge' in col:
                        week_num = int(col.split('_')[0].replace('week', ''))
                        score = contestant[col]
                        if pd.notna(score) and score > 0 and week_num > max_week:
                            max_week = week_num
                
                if max_week > 0:
                    if max_week not in season_eliminations:
                        season_eliminations[max_week] = []
                    season_eliminations[max_week].append(f"{name} (Withdrew)")
        
        eliminations[season] = season_eliminations
    
    return eliminations


def verify_elimination_consistency(
    df: pd.DataFrame, 
    judge_scores: Dict[int, Dict[int, Dict[str, Any]]],
    eliminations: Dict[int, Dict[int, List[str]]]
) -> Dict[int, Dict[int, bool]]:
    """
    Verify if the lowest-ranked contestant by judge scores was eliminated each week.
    This helps understand when fan votes likely had a significant impact.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the DWTS data
    judge_scores : Dict
        Dictionary with judge scores, rankings, and percentages
    eliminations : Dict
        Dictionary with eliminated contestants by week and season
    
    Returns
    -------
    Dict[int, Dict[int, bool]]
        Nested dictionary with structure: {season: {week: consistency_flag}}
        where consistency_flag is True if lowest judge-ranked contestant was eliminated
    """
    consistency = {}
    
    for season in judge_scores:
        season_consistency = {}
        
        for week in judge_scores[season]:
            # Skip if no eliminations this week
            if season not in eliminations or week not in eliminations[season]:
                continue
            
            rankings = judge_scores[season][week]['rankings']
            eliminated = eliminations[season][week]
            
            # Find contestants with lowest rank (highest numerical value)
            lowest_rank = max(rankings.values())
            lowest_ranked = [name for name, rank in rankings.items() if rank == lowest_rank]
            
            # Check if any eliminated contestant was among the lowest ranked
            is_consistent = any(name.split(' (')[0] in eliminated for name in lowest_ranked)
            
            season_consistency[week] = is_consistent
        
        consistency[season] = season_consistency
    
    return consistency


def prepare_data_for_mcmc(
    df: pd.DataFrame,
    judge_scores: Dict[int, Dict[int, Dict[str, Any]]],
    eliminations: Dict[int, Dict[int, List[str]]]
) -> Dict[int, Dict[int, Dict[str, Any]]]:
    """
    Prepare data structure for MCMC fan vote estimation.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the DWTS data
    judge_scores : Dict
        Dictionary with judge scores, rankings, and percentages
    eliminations : Dict
        Dictionary with eliminated contestants by week and season
        
    Returns
    -------
    Dict[int, Dict[int, Dict[str, Any]]]
        Data structure with all necessary information for MCMC modeling
    """
    mcmc_data = {}
    
    # Extract celebrity attributes for prior distributions
    celebrity_attributes = {}
    for _, row in df.iterrows():
        name = row['celebrity_name']
        celebrity_attributes[name] = {
            'industry': row['celebrity_industry'],
            'age': row['celebrity_age_during_season'],
            'country': row['celebrity_homecountry/region'],
            'partner': row['ballroom_partner']
        }
    
    # Prepare data for each season and week
    for season in judge_scores:
        season_data = {}
        
        for week in judge_scores[season]:
            # Get judge scores and eliminations for this week
            week_data = judge_scores[season][week].copy()
            week_data['eliminated'] = eliminations.get(season, {}).get(week, [])
            
            # Add celebrity attributes for all contestants present this week
            week_data['attributes'] = {
                name: celebrity_attributes.get(name, {})
                for name in week_data['contestants_present']
            }
            
            # Add voting method information based on season
            if season <= 2 or season >= 28:
                week_data['voting_method'] = 'rank'
            else:
                week_data['voting_method'] = 'percentage'
            
            # Add bottom-two judgement flag for seasons 28+
            week_data['bottom_two_judgement'] = season >= 28
            
            season_data[week] = week_data
        
        mcmc_data[season] = season_data
    
    return mcmc_data


def analyze_season_structure(df: pd.DataFrame) -> Dict[int, Dict[str, Any]]:
    """
    Analyze the structure of each season (number of weeks, contestants, etc.)
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the DWTS data
        
    Returns
    -------
    Dict[int, Dict[str, Any]]
        Dictionary with season structure information
    """
    seasons = sorted(df['season'].unique())
    season_structure = {}
    
    for season in seasons:
        season_df = df[df['season'] == season]
        
        # Count contestants and find max week with valid scores
        contestant_count = len(season_df)
        max_week = 0
        
        for col in df.columns:
            if col.startswith('week') and '_judge' in col:
                week_num = int(col.split('_')[0].replace('week', ''))
                
                # Check if there are valid scores for this week
                if any(pd.notna(score) and score > 0 for score in season_df[col]):
                    max_week = max(max_week, week_num)
        
        # Find finalists
        finalists = season_df[season_df['placement'].isin([1, 2, 3])]['celebrity_name'].tolist()
        
        # Collect information
        season_structure[season] = {
            'contestant_count': contestant_count,
            'duration_weeks': max_week,
            'winner': season_df[season_df['placement'] == 1]['celebrity_name'].iloc[0],
            'runner_up': season_df[season_df['placement'] == 2]['celebrity_name'].iloc[0],
            'finalists': finalists,
            'voting_method': 'rank' if season <= 2 or season >= 28 else 'percentage',
            'bottom_two_judgement': season >= 28
        }
    
    return season_structure


def export_preprocessed_data(
    df: pd.DataFrame,
    judge_scores: Dict[int, Dict[int, Dict[str, Any]]],
    eliminations: Dict[int, Dict[int, List[str]]],
    consistency: Dict[int, Dict[int, bool]],
    mcmc_data: Dict[int, Dict[int, Dict[str, Any]]],
    season_structure: Dict[int, Dict[str, Any]],
    output_path: str = 'data_preprocessing/preprocessed_data.npz'
) -> None:
    """
    Export all preprocessed data structures to a compressed file.
    
    Parameters
    ----------
    df : pd.DataFrame
        Original DataFrame
    judge_scores : Dict
        Dictionary with judge scores and rankings
    eliminations : Dict
        Dictionary with eliminated contestants
    consistency : Dict
        Dictionary with elimination consistency flags
    mcmc_data : Dict
        Data prepared for MCMC analysis
    season_structure : Dict
        Season structure information
    output_path : str
        Path for the output file
    """
    # Convert to numpy arrays or pickle-compatible format
    data_to_save = {
        'judge_scores': judge_scores,
        'eliminations': eliminations,
        'consistency': consistency,
        'mcmc_data': mcmc_data,
        'season_structure': season_structure
    }
    
    # Save as compressed numpy file
    np.savez_compressed(output_path, **data_to_save)
    print(f"Preprocessed data exported to {output_path}")
    
    # Also save DataFrame as CSV for easy reference
    df_path = output_path.replace('.npz', '.csv')
    df.to_csv(df_path, index=False)
    print(f"Original data exported to {df_path}")


if __name__ == "__main__":
    # Path to the dataset
    data_path = "../datasets/2026_MCM_Problem_C_Data.csv"
    
    # Load and examine the data
    df = load_data(data_path)
    examine_data(df)
    
    # Process the data
    judge_scores = calculate_judge_scores(df)
    eliminations = identify_eliminated_contestants(df)
    consistency = verify_elimination_consistency(df, judge_scores, eliminations)
    mcmc_data = prepare_data_for_mcmc(df, judge_scores, eliminations)
    season_structure = analyze_season_structure(df)
    
    # Export the preprocessed data
    export_preprocessed_data(
        df, judge_scores, eliminations, 
        consistency, mcmc_data, season_structure
    )
    
    # Print some sample results
    print("\nSample of judge scores for Season 1, Week 1:")
    if 1 in judge_scores and 1 in judge_scores[1]:
        for contestant, score in judge_scores[1][1]['scores'].items():
            rank = judge_scores[1][1]['rankings'][contestant]
            pct = judge_scores[1][1]['percentages'][contestant]
            print(f"{contestant}: Score={score}, Rank={rank}, Percentage={pct:.2f}%")
    
    print("\nConsistency of eliminations with judge rankings:")
    consistent_count = 0
    inconsistent_count = 0
    
    for season in consistency:
        for week, is_consistent in consistency[season].items():
            if is_consistent:
                consistent_count += 1
            else:
                inconsistent_count += 1
                print(f"Season {season}, Week {week}: Judge rankings inconsistent with elimination")
    
    total = consistent_count + inconsistent_count
    if total > 0:
        print(f"\nOverall consistency: {consistent_count}/{total} weeks ({consistent_count/total*100:.1f}%)")
        print(f"This suggests fan votes likely had significant impact in {inconsistent_count} weeks.")
