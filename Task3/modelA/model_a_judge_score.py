"""
Model A: Judge Score Regression Model
MCM 2026 - Problem C, Task 3

This module implements a multiple linear regression model to analyze
the impact of contestant attributes on judge scores.
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import cross_val_score, KFold
from scipy import stats
from typing import Dict, List, Tuple, Any

# Add Task1 to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', 'Task1'))


class JudgeScoreModel:
    """
    Multiple Linear Regression Model for Judge Scores.
    
    Model: S = β0 + β1*Age + β2*Industry + β3*Week + ε
    """
    
    def __init__(self, preprocessed_data_path: str, output_dir: str):
        """
        Initialize the judge score model.
        
        Parameters
        ----------
        preprocessed_data_path : str
            Path to preprocessed data
        output_dir : str
            Directory to save outputs
        """
        self.preprocessed_data_path = preprocessed_data_path
        self.output_dir = output_dir
        
        os.makedirs(output_dir, exist_ok=True)
        
        self.data = None
        self.model_data = None
        self.model = None
        self.scaler = StandardScaler()
        self.results = {}
        
    def load_data(self):
        """Load and prepare data for modeling."""
        print("Loading preprocessed data...")
        data = np.load(self.preprocessed_data_path, allow_pickle=True)
        
        self.data = {
            'judge_scores': data['judge_scores'].item(),
            'mcmc_data': data['mcmc_data'].item()
        }
        print("Data loaded successfully")
    
    def prepare_model_data(self):
        """
        Prepare data for regression modeling.
        Extract features and target variable.
        """
        print("\nPreparing model data...")
        
        records = []
        
        for season in sorted(self.data['mcmc_data'].keys()):
            for week in sorted(self.data['mcmc_data'][season].keys()):
                week_data = self.data['mcmc_data'][season][week]
                
                contestants = week_data['contestants_present']
                attributes = week_data['attributes']
                scores = week_data['scores']
                
                for contestant in contestants:
                    if contestant not in scores:
                        continue
                    
                    attr = attributes.get(contestant, {})
                    
                    record = {
                        'contestant': contestant,
                        'season': season,
                        'week': week,
                        'judge_score': scores[contestant],
                        'age': attr.get('age', np.nan),
                        'industry': attr.get('industry', 'Unknown'),
                        'country': attr.get('country', 'Unknown')
                    }
                    records.append(record)
        
        self.model_data = pd.DataFrame(records)
        
        # Clean data
        self.model_data = self.model_data.dropna(subset=['judge_score', 'age'])
        
        print(f"Prepared {len(self.model_data)} records")
        print(f"Unique contestants: {self.model_data['contestant'].nunique()}")
        print(f"Seasons: {self.model_data['season'].min()}-{self.model_data['season'].max()}")
        
        # Create dummy variables for categorical features
        self._create_dummy_variables()
    
    def _create_dummy_variables(self):
        """Create dummy variables for categorical features."""
        print("\nCreating dummy variables...")
        
        # Industry dummies
        industry_mapping = {
            'athlete': 1,
            'actor': 1,
            'actress': 1,
            'singer': 1,
            'model': 1,
            'other': 0
        }
        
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
        
        self.model_data['industry_category'] = self.model_data['industry'].apply(map_industry)
        
        # Create dummy variables
        industry_dummies = pd.get_dummies(
            self.model_data['industry_category'], 
            prefix='industry',
            drop_first=True  # Avoid multicollinearity
        )
        self.model_data = pd.concat([self.model_data, industry_dummies], axis=1)
        
        # Country dummy (US vs others)
        self.model_data['is_us'] = self.model_data['country'].str.contains(
            'United States', 
            case=False, 
            na=False
        ).astype(int)
        
        print(f"Industry categories: {self.model_data['industry_category'].unique()}")
        print(f"Dummy variables created: {industry_dummies.columns.tolist()}")
    
    def train_model(self, model_type='ols'):
        """
        Train the regression model.
        
        Parameters
        ----------
        model_type : str
            Type of model: 'ols', 'ridge', 'lasso'
        """
        print(f"\nTraining {model_type.upper()} model...")
        
        # Prepare features - only numeric columns
        feature_cols = ['age', 'week', 'is_us']
        
        # Add industry dummies (these are already numeric 0/1)
        industry_cols = [col for col in self.model_data.columns 
                        if col.startswith('industry_') and self.model_data[col].dtype in ['int64', 'float64']]
        feature_cols.extend(industry_cols)
        
        # Ensure all features are numeric
        X = self.model_data[feature_cols].astype(float).values
        y = self.model_data['judge_score'].astype(float).values
        
        # Standardize features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train model
        if model_type == 'ols':
            self.model = LinearRegression()
        elif model_type == 'ridge':
            self.model = Ridge(alpha=1.0)
        elif model_type == 'lasso':
            self.model = Lasso(alpha=0.1)
        
        self.model.fit(X_scaled, y)
        
        # Store feature names
        self.feature_names = feature_cols
        
        # Calculate statistics
        y_pred = self.model.predict(X_scaled)
        
        # R-squared
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r_squared = 1 - (ss_res / ss_tot)
        
        # Adjusted R-squared
        n = len(y)
        p = len(feature_cols)
        adj_r_squared = 1 - (1 - r_squared) * (n - 1) / (n - p - 1)
        
        # RMSE
        rmse = np.sqrt(np.mean((y - y_pred) ** 2))
        
        # MAE
        mae = np.mean(np.abs(y - y_pred))
        
        self.results = {
            'model_type': model_type,
            'coefficients': dict(zip(feature_cols, self.model.coef_)),
            'intercept': self.model.intercept_,
            'r_squared': r_squared,
            'adj_r_squared': adj_r_squared,
            'rmse': rmse,
            'mae': mae,
            'n_samples': n,
            'n_features': p
        }
        
        print(f"Model trained successfully")
        print(f"  R²: {r_squared:.4f}")
        print(f"  Adjusted R²: {adj_r_squared:.4f}")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  MAE: {mae:.4f}")
        
        return self.results
    
    def perform_significance_test(self):
        """
        Perform statistical significance tests for coefficients.
        """
        print("\nPerforming significance tests...")
        
        # Prepare data
        feature_cols = self.feature_names
        X = self.model_data[feature_cols].values
        y = self.model_data['judge_score'].values
        X_scaled = self.scaler.transform(X)
        
        # Add intercept column
        X_with_intercept = np.column_stack([np.ones(len(X_scaled)), X_scaled])
        
        # Calculate predictions
        y_pred = self.model.predict(X_scaled)
        residuals = y - y_pred
        
        # Degrees of freedom
        n = len(y)
        p = len(feature_cols)
        df = n - p - 1
        
        # Residual standard error
        rse = np.sqrt(np.sum(residuals ** 2) / df)
        
        # Standard errors of coefficients
        # SE = sqrt(diag((X'X)^-1 * MSE))
        try:
            XtX_inv = np.linalg.inv(X_with_intercept.T @ X_with_intercept)
            se = rse * np.sqrt(np.diag(XtX_inv))
        except np.linalg.LinAlgError:
            print("  Warning: Singular matrix, using pseudo-inverse")
            XtX_pinv = np.linalg.pinv(X_with_intercept.T @ X_with_intercept)
            se = rse * np.sqrt(np.diag(XtX_pinv))
        
        # Coefficients (intercept + features)
        all_coefs = np.concatenate([[self.model.intercept_], self.model.coef_])
        
        # t-statistics
        t_stats = all_coefs / se
        
        # p-values (two-tailed)
        p_values = 2 * (1 - stats.t.cdf(np.abs(t_stats), df))
        
        # Store results
        feature_names_with_intercept = ['Intercept'] + feature_cols
        
        self.results['significance_tests'] = {
            'features': feature_names_with_intercept,
            'coefficients': all_coefs,
            'std_errors': se,
            't_statistics': t_stats,
            'p_values': p_values,
            'significant_05': p_values < 0.05,
            'significant_01': p_values < 0.01
        }
        
        print("\nSignificance Test Results:")
        print(f"{'Feature':<20} {'Coef':<10} {'SE':<10} {'t-stat':<10} {'p-value':<12} {'Sig'}")
        print("-" * 72)
        
        for i, feature in enumerate(feature_names_with_intercept):
            sig_marker = '***' if p_values[i] < 0.001 else \
                        '**' if p_values[i] < 0.01 else \
                        '*' if p_values[i] < 0.05 else ''
            
            print(f"{feature:<20} {all_coefs[i]:<10.4f} {se[i]:<10.4f} "
                  f"{t_stats[i]:<10.4f} {p_values[i]:<12.6f} {sig_marker}")
        
        print("\nSignificance codes: *** p<0.001, ** p<0.01, * p<0.05")
        
        return self.results['significance_tests']
    
    def cross_validate(self, cv_folds=5):
        """
        Perform cross-validation to assess model robustness.
        
        Parameters
        ----------
        cv_folds : int
            Number of cross-validation folds
        """
        print(f"\nPerforming {cv_folds}-fold cross-validation...")
        
        # Prepare data
        feature_cols = self.feature_names
        X = self.model_data[feature_cols].values
        y = self.model_data['judge_score'].values
        X_scaled = self.scaler.transform(X)
        
        # Cross-validation
        kfold = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
        
        # R² scores
        r2_scores = cross_val_score(
            self.model, X_scaled, y, 
            cv=kfold, scoring='r2'
        )
        
        # Negative MSE (convert to RMSE)
        neg_mse_scores = cross_val_score(
            self.model, X_scaled, y, 
            cv=kfold, scoring='neg_mean_squared_error'
        )
        rmse_scores = np.sqrt(-neg_mse_scores)
        
        self.results['cross_validation'] = {
            'cv_folds': cv_folds,
            'r2_mean': np.mean(r2_scores),
            'r2_std': np.std(r2_scores),
            'r2_scores': r2_scores,
            'rmse_mean': np.mean(rmse_scores),
            'rmse_std': np.std(rmse_scores),
            'rmse_scores': rmse_scores
        }
        
        print(f"Cross-validation results:")
        print(f"  R² = {np.mean(r2_scores):.4f} ± {np.std(r2_scores):.4f}")
        print(f"  RMSE = {np.mean(rmse_scores):.4f} ± {np.std(rmse_scores):.4f}")
        
        return self.results['cross_validation']
    
    def analyze_feature_importance(self):
        """
        Analyze and rank feature importance.
        """
        print("\nAnalyzing feature importance...")
        
        # Get standardized coefficients (for comparison)
        std_coefs = np.abs(self.model.coef_)
        
        # Rank features
        importance_ranking = sorted(
            zip(self.feature_names, std_coefs),
            key=lambda x: x[1],
            reverse=True
        )
        
        self.results['feature_importance'] = {
            'features': [f[0] for f in importance_ranking],
            'importance': [f[1] for f in importance_ranking]
        }
        
        print("\nFeature Importance Ranking:")
        for i, (feature, importance) in enumerate(importance_ranking, 1):
            print(f"  {i}. {feature:<20}: {importance:.4f}")
        
        return self.results['feature_importance']
    
    def save_results(self):
        """Save model results to file."""
        output_file = os.path.join(self.output_dir, 'model_a_results.npz')
        
        # Save model
        model_file = os.path.join(self.output_dir, 'model_a.pkl')
        import pickle
        with open(model_file, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'scaler': self.scaler,
                'feature_names': self.feature_names
            }, f)
        
        # Save results
        np.savez_compressed(
            output_file,
            results=self.results,
            model_data=self.model_data.to_dict()
        )
        
        print(f"\nResults saved to {output_file}")
        print(f"Model saved to {model_file}")


if __name__ == "__main__":
    preprocessed_data = "../../Task1/data_preprocessing/preprocessed_data.npz"
    output_dir = "results"
    
    # Initialize model
    model = JudgeScoreModel(
        preprocessed_data_path=preprocessed_data,
        output_dir=output_dir
    )
    
    # Load data
    model.load_data()
    
    # Prepare data
    model.prepare_model_data()
    
    # Train model
    model.train_model(model_type='ols')
    
    # Significance tests
    model.perform_significance_test()
    
    # Cross-validation
    model.cross_validate(cv_folds=5)
    
    # Feature importance
    model.analyze_feature_importance()
    
    # Save results
    model.save_results()
    
    print("\n" + "="*80)
    print("Model A Training Completed Successfully!")
    print("="*80)
