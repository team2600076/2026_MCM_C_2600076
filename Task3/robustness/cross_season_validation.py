"""
Cross-Season Robustness Test for Task 3 Models
MCM 2026 - Problem C

Test model robustness using Leave-One-Season-Out Cross-Validation.
Compare coefficients and performance across different seasons.
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import pickle
from typing import Dict, List, Tuple

# Add paths
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', 'Task1'))


class CrossSeasonValidator:
    """
    Perform leave-one-season-out cross-validation for robustness testing.
    
    Tests:
    1. Model A (Judge Score Linear Regression)
    2. Model B (Fan Vote - simplified linear for comparison)
    3. Random Forest (both Judge and Fan)
    """
    
    def __init__(
        self,
        preprocessed_data_path: str,
        mcmc_results_path: str,
        output_dir: str
    ):
        """
        Initialize cross-season validator.
        
        Parameters
        ----------
        preprocessed_data_path : str
            Path to preprocessed data
        mcmc_results_path : str
            Path to MCMC results
        output_dir : str
            Directory to save results
        """
        self.preprocessed_data_path = preprocessed_data_path
        self.mcmc_results_path = mcmc_results_path
        self.output_dir = output_dir
        
        os.makedirs(output_dir, exist_ok=True)
        
        self.data = None
        self.mcmc_data = None
        self.seasons = []
        self.results = {
            'model_a_robustness': {},
            'model_b_robustness': {},
            'rf_judge_robustness': {},
            'rf_fan_robustness': {}
        }
    
    def load_data(self):
        """Load data and identify seasons."""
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
        
        # Identify seasons
        self.seasons = sorted(list(self.data['mcmc_data'].keys()))
        
        print(f"Data loaded successfully")
        print(f"Found {len(self.seasons)} seasons: {self.seasons}")
    
    def prepare_judge_data(self, exclude_season=None):
        """
        Prepare judge score data.
        
        Parameters
        ----------
        exclude_season : int, optional
            Season to exclude (for test set)
        
        Returns
        -------
        X_train, y_train, X_test, y_test, feature_names
        """
        records = []
        
        for season in self.seasons:
            for week in sorted(self.data['mcmc_data'][season].keys()):
                prep_week = self.data['mcmc_data'][season][week]
                
                contestants = prep_week['contestants_present']
                attributes = prep_week['attributes']
                scores = prep_week['scores']
                
                for contestant in contestants:
                    if contestant not in scores:
                        continue
                    
                    attr = attributes.get(contestant, {})
                    
                    record = {
                        'season': season,
                        'age': attr.get('age', np.nan),
                        'industry': attr.get('industry', 'Unknown'),
                        'country': attr.get('country', 'Unknown'),
                        'week': week,
                        'judge_score': scores[contestant]
                    }
                    records.append(record)
        
        df = pd.DataFrame(records)
        df = df.dropna(subset=['judge_score', 'age'])
        
        # Create dummy variables
        df['industry_category'] = df['industry'].apply(self._map_industry)
        industry_dummies = pd.get_dummies(
            df['industry_category'],
            prefix='industry',
            drop_first=True
        )
        df = pd.concat([df, industry_dummies], axis=1)
        df['is_us'] = df['country'].str.contains(
            'United States', case=False, na=False
        ).astype(int)
        
        # Feature columns
        feature_cols = ['age', 'week', 'is_us']
        industry_cols = [col for col in df.columns 
                        if col.startswith('industry_') and 
                        df[col].dtype in ['int64', 'float64', 'uint8']]
        feature_cols.extend(industry_cols)
        
        # Split by season
        if exclude_season is not None:
            train_df = df[df['season'] != exclude_season]
            test_df = df[df['season'] == exclude_season]
            
            X_train = train_df[feature_cols].astype(float).values
            y_train = train_df['judge_score'].astype(float).values
            X_test = test_df[feature_cols].astype(float).values
            y_test = test_df['judge_score'].astype(float).values
            
            return X_train, y_train, X_test, y_test, feature_cols
        else:
            X = df[feature_cols].astype(float).values
            y = df['judge_score'].astype(float).values
            return X, y, None, None, feature_cols
    
    def prepare_fan_data(self, exclude_season=None):
        """
        Prepare fan vote data.
        
        Parameters
        ----------
        exclude_season : int, optional
            Season to exclude (for test set)
        
        Returns
        -------
        X_train, y_train, X_test, y_test, feature_names
        """
        records = []
        
        for season in self.seasons:
            for week in sorted(self.data['mcmc_data'][season].keys()):
                prep_week = self.data['mcmc_data'][season][week]
                
                contestants = prep_week['contestants_present']
                attributes = prep_week['attributes']
                scores = prep_week['scores']
                
                # Get fan votes from MCMC
                fan_votes = {}
                fan_ranks = {}
                if season in self.mcmc_data and week in self.mcmc_data[season]:
                    mcmc_week = self.mcmc_data[season][week]
                    fan_votes = mcmc_week.get('mean_votes', {})
                    fan_ranks = mcmc_week.get('judge_ranks', {})
                
                for contestant in contestants:
                    if contestant not in scores or contestant not in fan_votes:
                        continue
                    
                    attr = attributes.get(contestant, {})
                    
                    record = {
                        'season': season,
                        'age': attr.get('age', np.nan),
                        'industry': attr.get('industry', 'Unknown'),
                        'country': attr.get('country', 'Unknown'),
                        'week': week,
                        'judge_rank': fan_ranks.get(contestant, len(contestants)),
                        'fan_vote_pct': fan_votes[contestant]
                    }
                    records.append(record)
        
        df = pd.DataFrame(records)
        df = df.dropna(subset=['fan_vote_pct', 'age'])
        
        # Create dummy variables
        df['industry_category'] = df['industry'].apply(self._map_industry)
        industry_dummies = pd.get_dummies(
            df['industry_category'],
            prefix='industry',
            drop_first=True
        )
        df = pd.concat([df, industry_dummies], axis=1)
        df['is_us'] = df['country'].str.contains(
            'United States', case=False, na=False
        ).astype(int)
        
        # Feature columns
        feature_cols = ['age', 'week', 'judge_rank', 'is_us']
        industry_cols = [col for col in df.columns 
                        if col.startswith('industry_') and 
                        df[col].dtype in ['int64', 'float64', 'uint8']]
        feature_cols.extend(industry_cols)
        
        # Split by season
        if exclude_season is not None:
            train_df = df[df['season'] != exclude_season]
            test_df = df[df['season'] == exclude_season]
            
            X_train = train_df[feature_cols].astype(float).values
            y_train = train_df['fan_vote_pct'].astype(float).values
            X_test = test_df[feature_cols].astype(float).values
            y_test = test_df['fan_vote_pct'].astype(float).values
            
            return X_train, y_train, X_test, y_test, feature_cols
        else:
            X = df[feature_cols].astype(float).values
            y = df['fan_vote_pct'].astype(float).values
            return X, y, None, None, feature_cols
    
    def _map_industry(self, industry_str):
        """Map industry to categories."""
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
    
    def test_model_a_robustness(self):
        """Test Model A robustness across seasons."""
        print("\n" + "="*80)
        print("Testing Model A (Judge Score) Robustness")
        print("="*80)
        
        season_results = {}
        all_coefficients = []
        
        for test_season in self.seasons:
            print(f"\nTest Season: {test_season}")
            print(f"Training on: {[s for s in self.seasons if s != test_season]}")
            
            # Prepare data
            X_train, y_train, X_test, y_test, features = self.prepare_judge_data(test_season)
            
            # Standardize
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Train model
            model = LinearRegression()
            model.fit(X_train_scaled, y_train)
            
            # Evaluate
            train_r2 = model.score(X_train_scaled, y_train)
            test_r2 = model.score(X_test_scaled, y_test)
            
            y_pred = model.predict(X_test_scaled)
            rmse = np.sqrt(np.mean((y_test - y_pred) ** 2))
            mae = np.mean(np.abs(y_test - y_pred))
            
            print(f"  Train R²: {train_r2:.4f}")
            print(f"  Test R²: {test_r2:.4f}")
            print(f"  RMSE: {rmse:.4f}")
            print(f"  MAE: {mae:.4f}")
            
            # Store results
            season_results[test_season] = {
                'coefficients': dict(zip(features, model.coef_)),
                'intercept': model.intercept_,
                'train_r2': train_r2,
                'test_r2': test_r2,
                'rmse': rmse,
                'mae': mae,
                'n_train': len(y_train),
                'n_test': len(y_test)
            }
            
            all_coefficients.append(model.coef_)
        
        # Calculate coefficient stability
        coef_array = np.array(all_coefficients)
        coef_mean = np.mean(coef_array, axis=0)
        coef_std = np.std(coef_array, axis=0)
        coef_cv = coef_std / (np.abs(coef_mean) + 1e-10)  # Coefficient of variation
        
        self.results['model_a_robustness'] = {
            'season_results': season_results,
            'features': features,
            'coefficient_mean': dict(zip(features, coef_mean)),
            'coefficient_std': dict(zip(features, coef_std)),
            'coefficient_cv': dict(zip(features, coef_cv)),
            'r2_mean': np.mean([r['test_r2'] for r in season_results.values()]),
            'r2_std': np.std([r['test_r2'] for r in season_results.values()]),
            'rmse_mean': np.mean([r['rmse'] for r in season_results.values()]),
            'rmse_std': np.std([r['rmse'] for r in season_results.values()])
        }
        
        print("\n" + "-"*80)
        print("Coefficient Stability (across seasons):")
        print(f"{'Feature':<20} {'Mean':<12} {'Std':<12} {'CV'}")
        print("-"*80)
        for feat in features:
            print(f"{feat:<20} {coef_mean[features.index(feat)]:<12.4f} "
                  f"{coef_std[features.index(feat)]:<12.4f} "
                  f"{coef_cv[features.index(feat)]:.4f}")
        
        print(f"\nOverall Performance:")
        print(f"  Test R²: {self.results['model_a_robustness']['r2_mean']:.4f} ± "
              f"{self.results['model_a_robustness']['r2_std']:.4f}")
        print(f"  RMSE: {self.results['model_a_robustness']['rmse_mean']:.4f} ± "
              f"{self.results['model_a_robustness']['rmse_std']:.4f}")
        
        return self.results['model_a_robustness']
    
    def test_model_b_robustness(self):
        """Test Model B (Fan Vote) robustness across seasons."""
        print("\n" + "="*80)
        print("Testing Model B (Fan Vote) Robustness")
        print("="*80)
        
        season_results = {}
        all_coefficients = []
        
        for test_season in self.seasons:
            print(f"\nTest Season: {test_season}")
            print(f"Training on: {[s for s in self.seasons if s != test_season]}")
            
            # Prepare data
            X_train, y_train, X_test, y_test, features = self.prepare_fan_data(test_season)
            
            # Standardize
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Train model (linear approximation)
            model = LinearRegression()
            model.fit(X_train_scaled, y_train)
            
            # Evaluate
            train_r2 = model.score(X_train_scaled, y_train)
            test_r2 = model.score(X_test_scaled, y_test)
            
            y_pred = model.predict(X_test_scaled)
            rmse = np.sqrt(np.mean((y_test - y_pred) ** 2))
            mae = np.mean(np.abs(y_test - y_pred))
            
            print(f"  Train R²: {train_r2:.4f}")
            print(f"  Test R²: {test_r2:.4f}")
            print(f"  RMSE: {rmse:.4f}")
            print(f"  MAE: {mae:.4f}")
            
            # Store results
            season_results[test_season] = {
                'coefficients': dict(zip(features, model.coef_)),
                'intercept': model.intercept_,
                'train_r2': train_r2,
                'test_r2': test_r2,
                'rmse': rmse,
                'mae': mae,
                'n_train': len(y_train),
                'n_test': len(y_test)
            }
            
            all_coefficients.append(model.coef_)
        
        # Calculate coefficient stability
        coef_array = np.array(all_coefficients)
        coef_mean = np.mean(coef_array, axis=0)
        coef_std = np.std(coef_array, axis=0)
        coef_cv = coef_std / (np.abs(coef_mean) + 1e-10)
        
        self.results['model_b_robustness'] = {
            'season_results': season_results,
            'features': features,
            'coefficient_mean': dict(zip(features, coef_mean)),
            'coefficient_std': dict(zip(features, coef_std)),
            'coefficient_cv': dict(zip(features, coef_cv)),
            'r2_mean': np.mean([r['test_r2'] for r in season_results.values()]),
            'r2_std': np.std([r['test_r2'] for r in season_results.values()]),
            'rmse_mean': np.mean([r['rmse'] for r in season_results.values()]),
            'rmse_std': np.std([r['rmse'] for r in season_results.values()])
        }
        
        print("\n" + "-"*80)
        print("Coefficient Stability (across seasons):")
        print(f"{'Feature':<20} {'Mean':<12} {'Std':<12} {'CV'}")
        print("-"*80)
        for feat in features:
            print(f"{feat:<20} {coef_mean[features.index(feat)]:<12.4f} "
                  f"{coef_std[features.index(feat)]:<12.4f} "
                  f"{coef_cv[features.index(feat)]:.4f}")
        
        print(f"\nOverall Performance:")
        print(f"  Test R²: {self.results['model_b_robustness']['r2_mean']:.4f} ± "
              f"{self.results['model_b_robustness']['r2_std']:.4f}")
        print(f"  RMSE: {self.results['model_b_robustness']['rmse_mean']:.4f} ± "
              f"{self.results['model_b_robustness']['rmse_std']:.4f}")
        
        return self.results['model_b_robustness']
    
    def test_rf_robustness(self):
        """Test Random Forest robustness across seasons."""
        print("\n" + "="*80)
        print("Testing Random Forest Robustness")
        print("="*80)
        
        # Test Judge Model
        print("\nRandom Forest - Judge Score:")
        judge_results = {}
        judge_importance_list = []
        
        for test_season in self.seasons:
            print(f"\n  Test Season: {test_season}")
            
            X_train, y_train, X_test, y_test, features = self.prepare_judge_data(test_season)
            
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            model = RandomForestRegressor(
                n_estimators=500,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            )
            model.fit(X_train_scaled, y_train)
            
            train_r2 = model.score(X_train_scaled, y_train)
            test_r2 = model.score(X_test_scaled, y_test)
            
            judge_results[test_season] = {
                'train_r2': train_r2,
                'test_r2': test_r2,
                'feature_importance': dict(zip(features, model.feature_importances_))
            }
            judge_importance_list.append(model.feature_importances_)
            
            print(f"    Train R²: {train_r2:.4f}, Test R²: {test_r2:.4f}")
        
        importance_array = np.array(judge_importance_list)
        importance_mean = np.mean(importance_array, axis=0)
        importance_std = np.std(importance_array, axis=0)
        
        self.results['rf_judge_robustness'] = {
            'season_results': judge_results,
            'features': features,
            'importance_mean': dict(zip(features, importance_mean)),
            'importance_std': dict(zip(features, importance_std)),
            'r2_mean': np.mean([r['test_r2'] for r in judge_results.values()]),
            'r2_std': np.std([r['test_r2'] for r in judge_results.values()])
        }
        
        # Test Fan Model
        print("\nRandom Forest - Fan Vote:")
        fan_results = {}
        fan_importance_list = []
        
        for test_season in self.seasons:
            print(f"\n  Test Season: {test_season}")
            
            X_train, y_train, X_test, y_test, features = self.prepare_fan_data(test_season)
            
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            model = RandomForestRegressor(
                n_estimators=500,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            )
            model.fit(X_train_scaled, y_train)
            
            train_r2 = model.score(X_train_scaled, y_train)
            test_r2 = model.score(X_test_scaled, y_test)
            
            fan_results[test_season] = {
                'train_r2': train_r2,
                'test_r2': test_r2,
                'feature_importance': dict(zip(features, model.feature_importances_))
            }
            fan_importance_list.append(model.feature_importances_)
            
            print(f"    Train R²: {train_r2:.4f}, Test R²: {test_r2:.4f}")
        
        importance_array = np.array(fan_importance_list)
        importance_mean = np.mean(importance_array, axis=0)
        importance_std = np.std(importance_array, axis=0)
        
        self.results['rf_fan_robustness'] = {
            'season_results': fan_results,
            'features': features,
            'importance_mean': dict(zip(features, importance_mean)),
            'importance_std': dict(zip(features, importance_std)),
            'r2_mean': np.mean([r['test_r2'] for r in fan_results.values()]),
            'r2_std': np.std([r['test_r2'] for r in fan_results.values()])
        }
        
        print(f"\nRF Judge - Overall Test R²: "
              f"{self.results['rf_judge_robustness']['r2_mean']:.4f} ± "
              f"{self.results['rf_judge_robustness']['r2_std']:.4f}")
        print(f"RF Fan - Overall Test R²: "
              f"{self.results['rf_fan_robustness']['r2_mean']:.4f} ± "
              f"{self.results['rf_fan_robustness']['r2_std']:.4f}")
        
        return self.results['rf_judge_robustness'], self.results['rf_fan_robustness']
    
    def save_results(self):
        """Save robustness test results."""
        output_file = os.path.join(self.output_dir, 'robustness_results.npz')
        
        np.savez_compressed(
            output_file,
            results=self.results
        )
        
        print(f"\nRobustness test results saved to: {output_file}")


if __name__ == "__main__":
    preprocessed_data = "../../Task1/data_preprocessing/preprocessed_data.npz"
    mcmc_results = "../../Task1/MCMC_model/results/mcmc_results.npz"
    output_dir = "../../results"
    
    # Initialize validator
    validator = CrossSeasonValidator(
        preprocessed_data_path=preprocessed_data,
        mcmc_results_path=mcmc_results,
        output_dir=output_dir
    )
    
    # Load data
    validator.load_data()
    
    # Test Model A
    validator.test_model_a_robustness()
    
    # Test Model B
    validator.test_model_b_robustness()
    
    # Test Random Forest
    validator.test_rf_robustness()
    
    # Save results
    validator.save_results()
    
    print("\n" + "="*80)
    print("Cross-Season Robustness Testing Completed!")
    print("="*80)
