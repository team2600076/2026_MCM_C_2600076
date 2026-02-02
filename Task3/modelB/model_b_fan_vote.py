"""
Model B: Fan Vote Prediction Model (Softmax Regression)
MCM 2026 - Problem C, Task 3

This module implements a Softmax multinomial logistic regression model
to analyze the impact of contestant attributes on fan voting.
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, KFold
from typing import Dict, List, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

# Add Task1 to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', 'Task1'))


class FanVoteModel:
    """
    Softmax Multinomial Logistic Regression Model for Fan Votes.
    
    Model: P_iw = exp(Z_iw) / Σ_j exp(Z_jw)
    where Z_iw = γ0 + γ1*Age + γ2*Industry + γ3*Week + γ4*Judge_Rank
    """
    
    def __init__(
        self,
        mcmc_results_path: str,
        preprocessed_data_path: str,
        output_dir: str
    ):
        """
        Initialize the fan vote model.
        
        Parameters
        ----------
        mcmc_results_path : str
            Path to MCMC results
        preprocessed_data_path : str
            Path to preprocessed data
        output_dir : str
            Directory to save outputs
        """
        self.mcmc_results_path = mcmc_results_path
        self.preprocessed_data_path = preprocessed_data_path
        self.output_dir = output_dir
        
        os.makedirs(output_dir, exist_ok=True)
        
        self.mcmc_data = None
        self.preprocessed_data = None
        self.model_data = None
        self.scaler = StandardScaler()
        self.coefficients = None
        self.results = {}
        
    def load_data(self):
        """Load MCMC results and preprocessed data."""
        print("Loading MCMC results...")
        mcmc_data = np.load(self.mcmc_results_path, allow_pickle=True)
        self.mcmc_data = mcmc_data['results'].item()
        
        print("Loading preprocessed data...")
        prep_data = np.load(self.preprocessed_data_path, allow_pickle=True)
        self.preprocessed_data = {
            'judge_scores': prep_data['judge_scores'].item(),
            'mcmc_data': prep_data['mcmc_data'].item()
        }
        
        print("Data loaded successfully")
    
    def prepare_model_data(self):
        """
        Prepare data for Softmax regression modeling.
        """
        print("\nPreparing model data...")
        
        records = []
        
        for season in sorted(self.mcmc_data.keys()):
            for week in sorted(self.mcmc_data[season].keys()):
                mcmc_week = self.mcmc_data[season][week]
                prep_week = self.preprocessed_data['mcmc_data'][season][week]
                
                contestants = mcmc_week['contestants']
                fan_votes = mcmc_week['mean_votes']  # From MCMC
                fan_std = mcmc_week['std_votes']  # Uncertainty from MCMC
                judge_ranks = mcmc_week['judge_ranks']
                attributes = prep_week['attributes']
                
                for contestant in contestants:
                    if contestant not in fan_votes:
                        continue
                    
                    attr = attributes.get(contestant, {})
                    
                    record = {
                        'contestant': contestant,
                        'season': season,
                        'week': week,
                        'fan_vote_pct': fan_votes[contestant],
                        'fan_vote_std': fan_std[contestant],
                        'weight': 1.0 / (fan_std[contestant] ** 2 + 1e-6),  # Inverse variance weighting
                        'judge_rank': judge_ranks.get(contestant, len(contestants)),
                        'age': attr.get('age', np.nan),
                        'industry': attr.get('industry', 'Unknown'),
                        'country': attr.get('country', 'Unknown')
                    }
                    records.append(record)
        
        self.model_data = pd.DataFrame(records)
        
        # Clean data
        self.model_data = self.model_data.dropna(subset=['fan_vote_pct', 'age'])
        
        print(f"Prepared {len(self.model_data)} records")
        print(f"Unique contestants: {self.model_data['contestant'].nunique()}")
        
        # Create dummy variables
        self._create_dummy_variables()
    
    def _create_dummy_variables(self):
        """Create dummy variables for categorical features."""
        print("\nCreating dummy variables...")
        
        # Industry mapping (same as Model A)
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
            drop_first=True
        )
        self.model_data = pd.concat([self.model_data, industry_dummies], axis=1)
        
        # Country dummy
        self.model_data['is_us'] = self.model_data['country'].str.contains(
            'United States',
            case=False,
            na=False
        ).astype(int)
        
        print(f"Industry categories: {self.model_data['industry_category'].unique()}")
        print(f"Dummy variables created: {industry_dummies.columns.tolist()}")
    
    def softmax(self, Z):
        """
        Compute softmax function with numerical stability.
        
        Parameters
        ----------
        Z : array-like, shape (n_samples,)
            Linear combination values
            
        Returns
        -------
        P : array-like, shape (n_samples,)
            Softmax probabilities
        """
        # Numerical stability: subtract max
        Z_stable = Z - np.max(Z)
        exp_Z = np.exp(Z_stable)
        return exp_Z / np.sum(exp_Z)
    
    def cross_entropy_loss(self, gamma, X, y, weights, lambda_reg=0.01):
        """
        Compute weighted cross-entropy loss with L2 regularization.
        
        Loss = -Σ_w Σ_i [weight_iw * y_iw * log(P_iw)] + λ * ||γ||²
        
        Parameters
        ----------
        gamma : array-like
            Coefficients
        X : array-like, shape (n_samples, n_features)
            Feature matrix
        y : array-like, shape (n_samples,)
            True fan vote percentages
        weights : array-like, shape (n_samples,)
            Sample weights (inverse variance)
        lambda_reg : float
            L2 regularization parameter
            
        Returns
        -------
        loss : float
            Total loss value
        """
        # Compute linear combination Z = X @ gamma
        Z = X @ gamma
        
        # Group by week for softmax computation
        unique_weeks = self.model_data[['season', 'week']].drop_duplicates()
        
        total_loss = 0.0
        
        for idx, (season, week) in enumerate(unique_weeks.values):
            # Get data for this week
            week_mask = (self.model_data['season'] == season) & (self.model_data['week'] == week)
            week_indices = np.where(week_mask)[0]
            
            if len(week_indices) == 0:
                continue
            
            Z_week = Z[week_indices]
            y_week = y[week_indices]
            w_week = weights[week_indices]
            
            # Compute softmax probabilities
            P_week = self.softmax(Z_week)
            
            # Weighted cross-entropy for this week
            # Avoid log(0)
            P_week_safe = np.clip(P_week, 1e-10, 1.0)
            loss_week = -np.sum(w_week * y_week * np.log(P_week_safe))
            
            total_loss += loss_week
        
        # Add L2 regularization (excluding intercept)
        l2_penalty = lambda_reg * np.sum(gamma[1:] ** 2)
        
        return total_loss + l2_penalty
    
    def cross_entropy_gradient(self, gamma, X, y, weights, lambda_reg=0.01):
        """
        Compute gradient of the loss function.
        
        Parameters
        ----------
        gamma : array-like
            Coefficients
        X : array-like, shape (n_samples, n_features)
            Feature matrix
        y : array-like, shape (n_samples,)
            True fan vote percentages
        weights : array-like, shape (n_samples,)
            Sample weights
        lambda_reg : float
            L2 regularization parameter
            
        Returns
        -------
        gradient : array-like
            Gradient vector
        """
        n_features = X.shape[1]
        gradient = np.zeros(n_features)
        
        # Compute Z = X @ gamma
        Z = X @ gamma
        
        # Group by week
        unique_weeks = self.model_data[['season', 'week']].drop_duplicates()
        
        for idx, (season, week) in enumerate(unique_weeks.values):
            week_mask = (self.model_data['season'] == season) & (self.model_data['week'] == week)
            week_indices = np.where(week_mask)[0]
            
            if len(week_indices) == 0:
                continue
            
            X_week = X[week_indices]
            Z_week = Z[week_indices]
            y_week = y[week_indices]
            w_week = weights[week_indices]
            
            # Compute softmax
            P_week = self.softmax(Z_week)
            
            # Gradient: Σ_i [weight_i * X_i * (P_i - y_i)]
            residual = P_week - y_week
            weighted_residual = w_week * residual
            
            gradient += X_week.T @ weighted_residual
        
        # Add L2 regularization gradient
        gradient[1:] += 2 * lambda_reg * gamma[1:]
        
        return gradient
    
    def train_model(self, lambda_reg=0.01, max_iter=1000):
        """
        Train Softmax regression model using L-BFGS-B optimization.
        
        Parameters
        ----------
        lambda_reg : float
            L2 regularization parameter
        max_iter : int
            Maximum number of iterations
        """
        print(f"\nTraining Softmax regression model...")
        print(f"  Regularization: λ = {lambda_reg}")
        print(f"  Max iterations: {max_iter}")
        
        # Prepare features
        feature_cols = ['age', 'week', 'judge_rank', 'is_us']
        
        # Add industry dummies
        industry_cols = [col for col in self.model_data.columns 
                        if col.startswith('industry_') and 
                        self.model_data[col].dtype in ['int64', 'float64', 'uint8']]
        feature_cols.extend(industry_cols)
        
        # Prepare data
        X = self.model_data[feature_cols].astype(float).values
        y = self.model_data['fan_vote_pct'].astype(float).values
        weights = self.model_data['weight'].astype(float).values
        
        # Add intercept
        X = np.column_stack([np.ones(len(X)), X])
        feature_cols = ['intercept'] + feature_cols
        
        # Standardize features (except intercept)
        X_scaled = X.copy()
        X_scaled[:, 1:] = self.scaler.fit_transform(X[:, 1:])
        
        # Initialize coefficients
        gamma_init = np.zeros(X_scaled.shape[1])
        
        # Optimize using L-BFGS-B
        print("\nOptimizing...")
        result = minimize(
            fun=self.cross_entropy_loss,
            x0=gamma_init,
            args=(X_scaled, y, weights, lambda_reg),
            method='L-BFGS-B',
            jac=self.cross_entropy_gradient,
            options={'maxiter': max_iter, 'disp': True}
        )
        
        self.coefficients = result.x
        self.feature_names = feature_cols
        
        # Compute predictions
        Z = X_scaled @ self.coefficients
        
        # Compute R² (pseudo R² for comparison)
        ss_res = np.sum(weights * (y - Z) ** 2)
        ss_tot = np.sum(weights * (y - np.mean(y)) ** 2)
        r_squared = 1 - (ss_res / ss_tot)
        
        # RMSE
        rmse = np.sqrt(np.mean(weights * (y - Z) ** 2))
        
        self.results = {
            'coefficients': dict(zip(feature_cols, self.coefficients)),
            'lambda_reg': lambda_reg,
            'r_squared': r_squared,
            'rmse': rmse,
            'n_samples': len(y),
            'n_features': len(feature_cols),
            'optimization_success': result.success,
            'n_iterations': result.nit,
            'final_loss': result.fun
        }
        
        print(f"\nModel trained successfully")
        print(f"  Pseudo R²: {r_squared:.4f}")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  Optimization converged: {result.success}")
        print(f"  Iterations: {result.nit}")
        
        return self.results
    
    def perform_wald_test(self):
        """
        Perform Wald test for coefficient significance.
        
        Approximates standard errors using the Hessian matrix.
        """
        print("\nPerforming Wald tests...")
        
        # Prepare data
        feature_cols = self.feature_names
        X = self.model_data[[col for col in feature_cols if col != 'intercept']].values
        X = np.column_stack([np.ones(len(X)), X])
        X_scaled = X.copy()
        X_scaled[:, 1:] = self.scaler.transform(X[:, 1:])
        
        y = self.model_data['fan_vote_pct'].values
        weights = self.model_data['weight'].values
        
        # Approximate Hessian using finite differences
        epsilon = 1e-5
        n_params = len(self.coefficients)
        hessian = np.zeros((n_params, n_params))
        
        print("  Computing Hessian (this may take a moment)...")
        for i in range(n_params):
            for j in range(i, n_params):
                gamma_pp = self.coefficients.copy()
                gamma_pp[i] += epsilon
                gamma_pp[j] += epsilon
                
                gamma_pm = self.coefficients.copy()
                gamma_pm[i] += epsilon
                gamma_pm[j] -= epsilon
                
                gamma_mp = self.coefficients.copy()
                gamma_mp[i] -= epsilon
                gamma_mp[j] += epsilon
                
                gamma_mm = self.coefficients.copy()
                gamma_mm[i] -= epsilon
                gamma_mm[j] -= epsilon
                
                loss_pp = self.cross_entropy_loss(gamma_pp, X_scaled, y, weights)
                loss_pm = self.cross_entropy_loss(gamma_pm, X_scaled, y, weights)
                loss_mp = self.cross_entropy_loss(gamma_mp, X_scaled, y, weights)
                loss_mm = self.cross_entropy_loss(gamma_mm, X_scaled, y, weights)
                
                hessian[i, j] = (loss_pp - loss_pm - loss_mp + loss_mm) / (4 * epsilon ** 2)
                hessian[j, i] = hessian[i, j]
        
        # Compute standard errors
        try:
            cov_matrix = np.linalg.inv(hessian)
            std_errors = np.sqrt(np.diag(cov_matrix))
        except np.linalg.LinAlgError:
            print("  Warning: Singular Hessian, using pseudo-inverse")
            cov_matrix = np.linalg.pinv(hessian)
            std_errors = np.sqrt(np.abs(np.diag(cov_matrix)))
        
        # Wald statistics
        wald_stats = self.coefficients / std_errors
        
        # P-values (two-tailed)
        p_values = 2 * (1 - stats.norm.cdf(np.abs(wald_stats)))
        
        self.results['wald_tests'] = {
            'features': feature_cols,
            'coefficients': self.coefficients,
            'std_errors': std_errors,
            'wald_statistics': wald_stats,
            'p_values': p_values,
            'significant_05': p_values < 0.05,
            'significant_01': p_values < 0.01
        }
        
        print("\nWald Test Results:")
        print(f"{'Feature':<20} {'Coef':<10} {'SE':<10} {'Wald':<10} {'p-value':<12} {'Sig'}")
        print("-" * 72)
        
        for i, feature in enumerate(feature_cols):
            sig_marker = '***' if p_values[i] < 0.001 else \
                        '**' if p_values[i] < 0.01 else \
                        '*' if p_values[i] < 0.05 else ''
            
            print(f"{feature:<20} {self.coefficients[i]:<10.4f} {std_errors[i]:<10.4f} "
                  f"{wald_stats[i]:<10.4f} {p_values[i]:<12.6f} {sig_marker}")
        
        print("\nSignificance codes: *** p<0.001, ** p<0.01, * p<0.05")
        
        return self.results['wald_tests']
    
    def analyze_feature_importance(self):
        """
        Analyze and rank feature importance based on standardized coefficients.
        """
        print("\nAnalyzing feature importance...")
        
        # Use absolute standardized coefficients
        std_coefs = np.abs(self.coefficients[1:])  # Exclude intercept
        features = self.feature_names[1:]
        
        # Rank features
        importance_ranking = sorted(
            zip(features, std_coefs),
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
        output_file = os.path.join(self.output_dir, 'model_b_results.npz')
        
        # Save model
        model_file = os.path.join(self.output_dir, 'model_b.pkl')
        import pickle
        with open(model_file, 'wb') as f:
            pickle.dump({
                'coefficients': self.coefficients,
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
    mcmc_results = "../../Task1/MCMC_model/results/mcmc_results.npz"
    preprocessed_data = "../../Task1/data_preprocessing/preprocessed_data.npz"
    output_dir = "results"
    
    # Initialize model
    model = FanVoteModel(
        mcmc_results_path=mcmc_results,
        preprocessed_data_path=preprocessed_data,
        output_dir=output_dir
    )
    
    # Load data
    model.load_data()
    
    # Prepare data
    model.prepare_model_data()
    
    # Train model
    model.train_model(lambda_reg=0.01, max_iter=1000)
    
    # Wald tests
    model.perform_wald_test()
    
    # Feature importance
    model.analyze_feature_importance()
    
    # Save results
    model.save_results()
    
    print("\n" + "="*80)
    print("Model B Training Completed Successfully!")
    print("="*80)
