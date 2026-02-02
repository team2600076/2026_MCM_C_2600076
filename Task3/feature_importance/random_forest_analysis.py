"""
Random Forest Feature Importance Analysis
MCM 2026 - Problem C, Task 3

This module uses Random Forest to quantify feature importance
for both judge scores and fan votes, providing a non-linear
perspective complementary to Model A and Model B.
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, KFold
from sklearn.inspection import permutation_importance
import pickle
from typing import Dict, Any

# Add Task1 to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', 'Task1'))


class RandomForestFeatureImportance:
    """
    Random Forest analysis for feature importance quantification.
    
    Provides two models:
    - RF_Judge: Predict judge scores
    - RF_Fan: Predict fan vote percentages
    """
    
    def __init__(
        self,
        preprocessed_data_path: str,
        mcmc_results_path: str,
        output_dir: str
    ):
        """
        Initialize Random Forest analysis.
        
        Parameters
        ----------
        preprocessed_data_path : str
            Path to preprocessed data
        mcmc_results_path : str
            Path to MCMC results
        output_dir : str
            Directory to save outputs
        """
        self.preprocessed_data_path = preprocessed_data_path
        self.mcmc_results_path = mcmc_results_path
        self.output_dir = output_dir
        
        os.makedirs(output_dir, exist_ok=True)
        
        self.data = None
        self.mcmc_data = None
        self.judge_model = None
        self.fan_model = None
        self.scaler = StandardScaler()
        self.results = {}
        
    def load_data(self):
        """Load preprocessed data and MCMC results."""
        print("Loading data...")
        
        # Load preprocessed data
        prep_data = np.load(self.preprocessed_data_path, allow_pickle=True)
        self.data = {
            'judge_scores': prep_data['judge_scores'].item(),
            'mcmc_data': prep_data['mcmc_data'].item()
        }
        
        # Load MCMC results
        mcmc_data = np.load(self.mcmc_results_path, allow_pickle=True)
        self.mcmc_data = mcmc_data['results'].item()
        
        print("Data loaded successfully")
    
    def prepare_datasets(self):
        """Prepare datasets for both judge and fan models."""
        print("\nPreparing datasets...")
        
        judge_records = []
        fan_records = []
        
        for season in sorted(self.data['mcmc_data'].keys()):
            for week in sorted(self.data['mcmc_data'][season].keys()):
                prep_week = self.data['mcmc_data'][season][week]
                
                contestants = prep_week['contestants_present']
                attributes = prep_week['attributes']
                scores = prep_week['scores']
                
                # Get fan votes from MCMC if available
                fan_votes = {}
                fan_ranks = {}
                if season in self.mcmc_data and week in self.mcmc_data[season]:
                    mcmc_week = self.mcmc_data[season][week]
                    fan_votes = mcmc_week.get('mean_votes', {})
                    fan_ranks = mcmc_week.get('judge_ranks', {})
                
                for contestant in contestants:
                    if contestant not in scores:
                        continue
                    
                    attr = attributes.get(contestant, {})
                    
                    # Common features
                    base_record = {
                        'contestant': contestant,
                        'season': season,
                        'week': week,
                        'age': attr.get('age', np.nan),
                        'industry': attr.get('industry', 'Unknown'),
                        'country': attr.get('country', 'Unknown'),
                    }
                    
                    # Judge model record
                    judge_record = base_record.copy()
                    judge_record['judge_score'] = scores[contestant]
                    judge_records.append(judge_record)
                    
                    # Fan model record (if fan vote available)
                    if contestant in fan_votes:
                        fan_record = base_record.copy()
                        fan_record['fan_vote_pct'] = fan_votes[contestant]
                        fan_record['judge_rank'] = fan_ranks.get(contestant, len(contestants))
                        fan_records.append(fan_record)
        
        self.judge_data = pd.DataFrame(judge_records)
        self.fan_data = pd.DataFrame(fan_records)
        
        # Clean data
        self.judge_data = self.judge_data.dropna(subset=['judge_score', 'age'])
        self.fan_data = self.fan_data.dropna(subset=['fan_vote_pct', 'age'])
        
        print(f"Judge model: {len(self.judge_data)} records")
        print(f"Fan model: {len(self.fan_data)} records")
        
        # Create dummy variables
        self._create_dummy_variables()
    
    def _create_dummy_variables(self):
        """Create dummy variables for categorical features."""
        print("\nCreating dummy variables...")
        
        # Industry mapping
        def map_industry(industry_str):
            industry_lower = str(industry_str).lower()
            if 'athlete' in industry_lower:
                return 'athlete'
            elif 'actor' in industry_lower or 'actress' in industry_lower:
                return 'actor'
            elif 'singer' in industry_lower or 'music' in industry_lower:
                return 'singer'
            elif 'model' in industry_lower:
                return 'model'
            else:
                return 'other'
        
        # Process judge data
        self.judge_data['industry_category'] = self.judge_data['industry'].apply(map_industry)
        industry_dummies_judge = pd.get_dummies(
            self.judge_data['industry_category'],
            prefix='industry',
            drop_first=True
        )
        self.judge_data = pd.concat([self.judge_data, industry_dummies_judge], axis=1)
        self.judge_data['is_us'] = self.judge_data['country'].str.contains(
            'United States', case=False, na=False
        ).astype(int)
        
        # Process fan data
        self.fan_data['industry_category'] = self.fan_data['industry'].apply(map_industry)
        industry_dummies_fan = pd.get_dummies(
            self.fan_data['industry_category'],
            prefix='industry',
            drop_first=True
        )
        self.fan_data = pd.concat([self.fan_data, industry_dummies_fan], axis=1)
        self.fan_data['is_us'] = self.fan_data['country'].str.contains(
            'United States', case=False, na=False
        ).astype(int)
        
        print("Dummy variables created")
    
    def train_judge_model(self, n_estimators=500, max_depth=10, random_state=42):
        """
        Train Random Forest for judge scores.
        
        Parameters
        ----------
        n_estimators : int
            Number of trees
        max_depth : int
            Maximum tree depth
        random_state : int
            Random seed
        """
        print("\n" + "="*80)
        print("Training Random Forest for Judge Scores")
        print("="*80)
        
        # Prepare features
        feature_cols = ['age', 'week', 'is_us']
        industry_cols = [col for col in self.judge_data.columns 
                        if col.startswith('industry_') and 
                        self.judge_data[col].dtype in ['int64', 'float64', 'uint8']]
        feature_cols.extend(industry_cols)
        
        X = self.judge_data[feature_cols].astype(float).values
        y = self.judge_data['judge_score'].astype(float).values
        
        # Standardize features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train model
        self.judge_model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1
        )
        
        print(f"Training with {n_estimators} trees, max_depth={max_depth}...")
        self.judge_model.fit(X_scaled, y)
        
        # Calculate metrics
        train_score = self.judge_model.score(X_scaled, y)
        y_pred = self.judge_model.predict(X_scaled)
        rmse = np.sqrt(np.mean((y - y_pred) ** 2))
        mae = np.mean(np.abs(y - y_pred))
        
        print(f"\nTraining Results:")
        print(f"  R² Score: {train_score:.4f}")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  MAE: {mae:.4f}")
        
        # Cross-validation
        print("\nPerforming 5-fold cross-validation...")
        kfold = KFold(n_splits=5, shuffle=True, random_state=random_state)
        cv_scores = cross_val_score(
            self.judge_model, X_scaled, y, cv=kfold, scoring='r2'
        )
        
        print(f"Cross-validation R²: {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}")
        
        # Feature importance
        importance = self.judge_model.feature_importances_
        
        # Permutation importance
        print("\nCalculating permutation importance...")
        perm_importance = permutation_importance(
            self.judge_model, X_scaled, y,
            n_repeats=10, random_state=random_state, n_jobs=-1
        )
        
        self.results['judge_model'] = {
            'feature_names': feature_cols,
            'train_r2': train_score,
            'train_rmse': rmse,
            'train_mae': mae,
            'cv_r2_mean': np.mean(cv_scores),
            'cv_r2_std': np.std(cv_scores),
            'cv_r2_scores': cv_scores,
            'feature_importance': dict(zip(feature_cols, importance)),
            'permutation_importance_mean': dict(zip(feature_cols, perm_importance.importances_mean)),
            'permutation_importance_std': dict(zip(feature_cols, perm_importance.importances_std))
        }
        
        # Display feature importance
        print("\nFeature Importance (Gini-based):")
        sorted_idx = np.argsort(importance)[::-1]
        for idx in sorted_idx:
            print(f"  {feature_cols[idx]:<20}: {importance[idx]:.4f}")
        
        return self.results['judge_model']
    
    def train_fan_model(self, n_estimators=500, max_depth=10, random_state=42):
        """
        Train Random Forest for fan votes.
        
        Parameters
        ----------
        n_estimators : int
            Number of trees
        max_depth : int
            Maximum tree depth
        random_state : int
            Random seed
        """
        print("\n" + "="*80)
        print("Training Random Forest for Fan Votes")
        print("="*80)
        
        # Prepare features (including judge_rank)
        feature_cols = ['age', 'week', 'judge_rank', 'is_us']
        industry_cols = [col for col in self.fan_data.columns 
                        if col.startswith('industry_') and 
                        self.fan_data[col].dtype in ['int64', 'float64', 'uint8']]
        feature_cols.extend(industry_cols)
        
        X = self.fan_data[feature_cols].astype(float).values
        y = self.fan_data['fan_vote_pct'].astype(float).values
        
        # Standardize features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train model
        self.fan_model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1
        )
        
        print(f"Training with {n_estimators} trees, max_depth={max_depth}...")
        self.fan_model.fit(X_scaled, y)
        
        # Calculate metrics
        train_score = self.fan_model.score(X_scaled, y)
        y_pred = self.fan_model.predict(X_scaled)
        rmse = np.sqrt(np.mean((y - y_pred) ** 2))
        mae = np.mean(np.abs(y - y_pred))
        
        print(f"\nTraining Results:")
        print(f"  R² Score: {train_score:.4f}")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  MAE: {mae:.4f}")
        
        # Cross-validation
        print("\nPerforming 5-fold cross-validation...")
        kfold = KFold(n_splits=5, shuffle=True, random_state=random_state)
        cv_scores = cross_val_score(
            self.fan_model, X_scaled, y, cv=kfold, scoring='r2'
        )
        
        print(f"Cross-validation R²: {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}")
        
        # Feature importance
        importance = self.fan_model.feature_importances_
        
        # Permutation importance
        print("\nCalculating permutation importance...")
        perm_importance = permutation_importance(
            self.fan_model, X_scaled, y,
            n_repeats=10, random_state=random_state, n_jobs=-1
        )
        
        self.results['fan_model'] = {
            'feature_names': feature_cols,
            'train_r2': train_score,
            'train_rmse': rmse,
            'train_mae': mae,
            'cv_r2_mean': np.mean(cv_scores),
            'cv_r2_std': np.std(cv_scores),
            'cv_r2_scores': cv_scores,
            'feature_importance': dict(zip(feature_cols, importance)),
            'permutation_importance_mean': dict(zip(feature_cols, perm_importance.importances_mean)),
            'permutation_importance_std': dict(zip(feature_cols, perm_importance.importances_std))
        }
        
        # Display feature importance
        print("\nFeature Importance (Gini-based):")
        sorted_idx = np.argsort(importance)[::-1]
        for idx in sorted_idx:
            print(f"  {feature_cols[idx]:<20}: {importance[idx]:.4f}")
        
        return self.results['fan_model']
    
    def save_results(self):
        """Save models and results."""
        # Save models
        judge_model_file = os.path.join(self.output_dir, 'rf_judge_model.pkl')
        fan_model_file = os.path.join(self.output_dir, 'rf_fan_model.pkl')
        
        with open(judge_model_file, 'wb') as f:
            pickle.dump({
                'model': self.judge_model,
                'scaler': self.scaler,
                'feature_names': self.results['judge_model']['feature_names']
            }, f)
        
        with open(fan_model_file, 'wb') as f:
            pickle.dump({
                'model': self.fan_model,
                'scaler': self.scaler,
                'feature_names': self.results['fan_model']['feature_names']
            }, f)
        
        # Save results
        results_file = os.path.join(self.output_dir, 'rf_results.npz')
        np.savez_compressed(
            results_file,
            results=self.results
        )
        
        print(f"\nModels saved to:")
        print(f"  {judge_model_file}")
        print(f"  {fan_model_file}")
        print(f"\nResults saved to: {results_file}")


if __name__ == "__main__":
    preprocessed_data = "../../Task1/data_preprocessing/preprocessed_data.npz"
    mcmc_results = "../../Task1/MCMC_model/results/mcmc_results.npz"
    output_dir = "../../results"
    
    # Initialize analysis
    rf_analysis = RandomForestFeatureImportance(
        preprocessed_data_path=preprocessed_data,
        mcmc_results_path=mcmc_results,
        output_dir=output_dir
    )
    
    # Load data
    rf_analysis.load_data()
    
    # Prepare datasets
    rf_analysis.prepare_datasets()
    
    # Train judge model
    rf_analysis.train_judge_model(n_estimators=500, max_depth=10)
    
    # Train fan model
    rf_analysis.train_fan_model(n_estimators=500, max_depth=10)
    
    # Save results
    rf_analysis.save_results()
    
    print("\n" + "="*80)
    print("Random Forest Analysis Completed Successfully!")
    print("="*80)
