"""
MCMC Model for Estimating Fan Votes in Dancing with the Stars
MCM 2026 - Problem C, Task 1

This module implements a Markov Chain Monte Carlo (MCMC) model
to estimate fan vote percentages for each contestant in DWTS.
"""

import os
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

class DWTSMCMCModel:
    """
    MCMC model for estimating fan votes in Dancing with the Stars.
    
    This class implements a Bayesian approach using Markov Chain Monte Carlo
    with Dirichlet priors to estimate fan vote percentages.
    """
    
    def __init__(
        self,
        preprocessed_data_path: str,
        output_dir: str,
        random_seed: int = 42,
        n_iter: int = 10000,
        burn_in: int = 2000
    ):
        """
        Initialize the MCMC model.
        
        Parameters
        ----------
        preprocessed_data_path : str
            Path to the preprocessed data file (.npz)
        output_dir : str
            Directory to save model outputs
        random_seed : int, optional
            Random seed for reproducibility, by default 42
        n_iter : int, optional
            Number of MCMC iterations, by default 10000
        burn_in : int, optional
            Number of burn-in iterations to discard, by default 2000
        """
        self.preprocessed_data_path = preprocessed_data_path
        self.output_dir = output_dir
        self.random_seed = random_seed
        self.n_iter = n_iter
        self.burn_in = burn_in
        self.data = None
        self.mcmc_results = {}
        
        # Create output directory if it doesn't exist
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            print(f"Created directory: {output_dir}")
        
        np.random.seed(random_seed)
    
    def load_data(self) -> None:
        """
        Load preprocessed data for MCMC analysis.
        """
        print(f"Loading preprocessed data from {self.preprocessed_data_path}")
        data = np.load(self.preprocessed_data_path, allow_pickle=True)
        
        self.data = {
            'judge_scores': data['judge_scores'].item(),
            'eliminations': data['eliminations'].item(),
            'consistency': data['consistency'].item(),
            'mcmc_data': data['mcmc_data'].item(),
            'season_structure': data['season_structure'].item()
        }
        print("Data loaded successfully")
    
    def run_model(self) -> None:
        """
        Run the MCMC model on all seasons and weeks.
        """
        print(f"Running MCMC model with {self.n_iter} iterations and {self.burn_in} burn-in...")
        
        for season in tqdm(sorted(self.data['mcmc_data'].keys()), desc="Seasons"):
            self.mcmc_results[season] = {}
            
            for week in sorted(self.data['mcmc_data'][season].keys()):
                week_data = self.data['mcmc_data'][season][week]
                
                # Skip weeks with no eliminations or only one contestant
                if (len(week_data['eliminated']) == 0 or 
                    len(week_data['contestants_present']) <= 1):
                    continue
                
                print(f"Running MCMC for Season {season}, Week {week}")
                
                # Run MCMC for this week
                result = self._run_mcmc_for_week(season, week, week_data)
                self.mcmc_results[season][week] = result
        
        print("MCMC model execution completed")
    
    def _run_mcmc_for_week(
        self,
        season: int,
        week: int,
        week_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Run MCMC for a specific season and week.
        
        Parameters
        ----------
        season : int
            Season number
        week : int
            Week number
        week_data : Dict[str, Any]
            Data for the specific week
            
        Returns
        -------
        Dict[str, Any]
            MCMC results for the week
        """
        # Get contestant information
        contestants = week_data['contestants_present']
        n_contestants = len(contestants)
        eliminated_contestants = week_data['eliminated']
        
        # Extract judge scores and calculate rankings
        judge_scores = {c: week_data['scores'].get(c, 0) for c in contestants}
        judge_ranks = {c: week_data['rankings'].get(c, 0) for c in contestants}
        
        # Create prior alphas based on contestant attributes
        prior_alphas = self._calculate_prior_alphas(season, week, week_data)
        
        # Initialize the MCMC chain
        # Start with the prior mean as the initial state
        initial_state = prior_alphas / np.sum(prior_alphas)
        
        # Storage for MCMC samples
        all_samples = np.zeros((self.n_iter, n_contestants))
        all_samples[0] = initial_state
        
        # Store acceptance rate
        acceptance_count = 0
        
        # Determine voting method for this season
        voting_method = week_data['voting_method']  # 'rank' or 'percentage'
        bottom_two_judgement = week_data['bottom_two_judgement']
        
        # Main MCMC loop
        for i in range(1, self.n_iter):
            current_sample = all_samples[i-1].copy()
            
            # Generate proposal from Dirichlet distribution
            # Use current sample as the base and scale down alpha for more movement
            proposal_alpha = current_sample * 100  # Adjust concentration for reasonable step size
            
            # Ensure all alpha values are positive (add small epsilon to avoid numerical issues)
            proposal_alpha = np.maximum(proposal_alpha, 1e-10)
            
            proposed_sample = np.random.dirichlet(proposal_alpha)
            
            # Calculate likelihood of current and proposed samples
            current_likelihood = self._calculate_likelihood(
                current_sample, judge_scores, judge_ranks, eliminated_contestants,
                voting_method, bottom_two_judgement, contestants
            )
            
            proposed_likelihood = self._calculate_likelihood(
                proposed_sample, judge_scores, judge_ranks, eliminated_contestants,
                voting_method, bottom_two_judgement, contestants
            )
            
            # Calculate acceptance ratio
            # Include prior probability (Dirichlet PDF) in the calculation
            current_prior = self._dirichlet_pdf(current_sample, prior_alphas)
            proposed_prior = self._dirichlet_pdf(proposed_sample, prior_alphas)
            
            # MH acceptance ratio
            if current_likelihood == 0:  # Avoid division by zero
                acceptance_ratio = 1.0 if proposed_likelihood > 0 else 0.0
            else:
                acceptance_ratio = min(
                    1.0, 
                    (proposed_likelihood / current_likelihood) * 
                    (proposed_prior / current_prior)
                )
            
            # Accept or reject the proposal
            if np.random.random() < acceptance_ratio:
                all_samples[i] = proposed_sample
                acceptance_count += 1
            else:
                all_samples[i] = current_sample
        
        # Discard burn-in samples
        samples = all_samples[self.burn_in:]
        
        # Calculate posterior statistics
        mean_votes = np.mean(samples, axis=0)
        std_votes = np.std(samples, axis=0)
        
        # Calculate HDI (Highest Density Interval)
        hdi_95 = self._calculate_hdi(samples, 0.95)
        
        # Calculate entropy for each contestant
        entropy = self._calculate_entropy(samples)
        
        # Map results back to contestant names
        results = {
            'samples': samples,
            'mean_votes': {contestants[i]: mean_votes[i] for i in range(n_contestants)},
            'std_votes': {contestants[i]: std_votes[i] for i in range(n_contestants)},
            'hdi_95': {contestants[i]: hdi_95[i] for i in range(n_contestants)},
            'entropy': {contestants[i]: entropy[i] for i in range(n_contestants)},
            'acceptance_rate': acceptance_count / self.n_iter,
            'contestants': contestants,
            'eliminated': eliminated_contestants,
            'judge_scores': judge_scores,
            'judge_ranks': judge_ranks
        }
        
        print(f"MCMC completed for Season {season}, Week {week}. Acceptance rate: {results['acceptance_rate']:.2f}")
        return results
    
    def _calculate_prior_alphas(
        self,
        season: int,
        week: int,
        week_data: Dict[str, Any]
    ) -> np.ndarray:
        """
        Calculate Dirichlet prior alphas based on contestant attributes.
        
        Parameters
        ----------
        season : int
            Season number
        week : int
            Week number
        week_data : Dict[str, Any]
            Data for the specific week
            
        Returns
        -------
        np.ndarray
            Alpha values for Dirichlet prior
        """
        contestants = week_data['contestants_present']
        attributes = week_data['attributes']
        n_contestants = len(contestants)
        
        # Base alpha (uninformative prior)
        base_alpha = 1.0
        alphas = np.ones(n_contestants) * base_alpha
        
        # Modify alphas based on attributes (optional)
        # This is where we can introduce prior knowledge
        for i, contestant in enumerate(contestants):
            contestant_attr = attributes.get(contestant, {})
            
            # Adjust alpha based on industry
            industry = contestant_attr.get('industry', '').lower()
            if 'athlete' in industry:
                alphas[i] *= 1.2  # Athletes might get more votes
            elif 'actor' in industry or 'actress' in industry:
                alphas[i] *= 1.1  # Actors might get more votes
            
            # Adjust alpha based on age
            age = contestant_attr.get('age', 0)
            if 20 <= age <= 35:  # Young contestants might be more popular
                alphas[i] *= 1.1
            
            # Adjust based on country
            country = contestant_attr.get('country', '').lower()
            if 'united states' in country:  # Home country advantage
                alphas[i] *= 1.05
        
        return alphas
    
    def _dirichlet_pdf(self, x: np.ndarray, alpha: np.ndarray) -> float:
        """
        Calculate Dirichlet PDF value for a sample.
        
        Parameters
        ----------
        x : np.ndarray
            Sample point
        alpha : np.ndarray
            Dirichlet parameters
            
        Returns
        -------
        float
            PDF value
        """
        # For MCMC, we only need the proportional value, not the full PDF
        # So we can ignore the normalization constant
        return np.prod(x ** (alpha - 1))
    
    def _calculate_likelihood(
        self,
        fan_votes: np.ndarray,
        judge_scores: Dict[str, float],
        judge_ranks: Dict[str, int],
        eliminated_contestants: List[str],
        voting_method: str,
        bottom_two_judgement: bool,
        contestants: List[str]
    ) -> float:
        """
        Calculate the likelihood of fan votes given the elimination results.
        
        Parameters
        ----------
        fan_votes : np.ndarray
            Array of fan vote percentages
        judge_scores : Dict[str, float]
            Dictionary of judge scores by contestant
        judge_ranks : Dict[str, int]
            Dictionary of judge rankings by contestant
        eliminated_contestants : List[str]
            List of contestants eliminated in this round
        voting_method : str
            'rank' or 'percentage'
        bottom_two_judgement : bool
            Whether bottom two judgement is used
        contestants : List[str]
            List of contestant names
            
        Returns
        -------
        float
            Likelihood value (0 to 1)
        """
        # Convert to fan vote ranks
        fan_vote_dict = {contestants[i]: fan_votes[i] for i in range(len(contestants))}
        fan_ranks = self._calculate_ranks(fan_vote_dict)
        
        if len(eliminated_contestants) == 0:
            return 1.0  # No elimination, all votes are equally likely
        
        # For each eliminated contestant, determine if the elimination is consistent with the votes
        eliminated_contestant = eliminated_contestants[0]  # Take the first one for simplicity
        
        # Handle cases where the eliminated contestant has withdrawn
        if "(Withdrew)" in eliminated_contestant:
            return 1.0  # Withdrawal is independent of voting
        
        # Strip any parenthetical notes from eliminated contestant name
        clean_eliminated = eliminated_contestant.split(" (")[0]
        
        # Compute combined ranks or percentages based on the voting method
        if voting_method == 'rank':
            # Combine judge and fan ranks (lower is better)
            combined_ranks = {}
            for c in contestants:
                judge_rank = judge_ranks.get(c, len(contestants))  # Default to last if missing
                fan_rank = fan_ranks.get(c, len(contestants))
                combined_ranks[c] = judge_rank + fan_rank
            
            # Find the contestant with the highest (worst) combined rank
            worst_contestant = max(combined_ranks.items(), key=lambda x: x[1])[0]
            
            if bottom_two_judgement:
                # Find the bottom two contestants
                sorted_contestants = sorted(combined_ranks.items(), key=lambda x: -x[1])
                bottom_two = [sorted_contestants[0][0], sorted_contestants[1][0]]
                
                # If eliminated contestant is in bottom two, it's plausible
                if clean_eliminated in bottom_two:
                    # Use a soft constraint with sigmoid for better MCMC convergence
                    return 1.0
                else:
                    return 0.0  # Hard constraint
            else:
                # Regular elimination - worst contestant should be the one eliminated
                if clean_eliminated == worst_contestant:
                    return 1.0
                else:
                    return 0.0  # Hard constraint
                
        elif voting_method == 'percentage':
            # Combine judge and fan percentages (higher is better)
            judge_pct = {c: judge_scores[c] / sum(judge_scores.values()) for c in contestants}
            combined_pct = {}
            for c in contestants:
                j_pct = judge_pct.get(c, 0)
                f_pct = fan_vote_dict.get(c, 0)
                combined_pct[c] = (j_pct + f_pct) / 2
            
            # Find the contestant with the lowest combined percentage
            worst_contestant = min(combined_pct.items(), key=lambda x: x[1])[0]
            
            if bottom_two_judgement:
                # Find the bottom two contestants
                sorted_contestants = sorted(combined_pct.items(), key=lambda x: x[1])
                bottom_two = [sorted_contestants[0][0], sorted_contestants[1][0]]
                
                # If eliminated contestant is in bottom two, it's plausible
                if clean_eliminated in bottom_two:
                    return 1.0
                else:
                    return 0.0  # Hard constraint
            else:
                # Regular elimination - worst contestant should be the one eliminated
                if clean_eliminated == worst_contestant:
                    return 1.0
                else:
                    return 0.0  # Hard constraint
        
        return 0.0  # Default case
    
    def _calculate_ranks(self, value_dict: Dict[str, float]) -> Dict[str, int]:
        """
        Calculate ranks from values (higher value = better rank = lower number).
        
        Parameters
        ----------
        value_dict : Dict[str, float]
            Dictionary of values
            
        Returns
        -------
        Dict[str, int]
            Dictionary of ranks
        """
        # Sort items by value in descending order
        sorted_items = sorted(value_dict.items(), key=lambda x: x[1], reverse=True)
        
        ranks = {}
        current_rank = 1
        previous_value = None
        
        for i, (item, value) in enumerate(sorted_items):
            if previous_value is not None and value < previous_value:
                current_rank = i + 1
            ranks[item] = current_rank
            previous_value = value
        
        return ranks
    
    def _calculate_hdi(self, samples: np.ndarray, prob_mass: float = 0.95) -> List[Tuple[float, float]]:
        """
        Calculate Highest Density Interval for each contestant.
        
        Parameters
        ----------
        samples : np.ndarray
            MCMC samples
        prob_mass : float, optional
            Probability mass to include in HDI, by default 0.95
            
        Returns
        -------
        List[Tuple[float, float]]
            List of (lower, upper) HDI bounds for each contestant
        """
        result = []
        n_contestants = samples.shape[1]
        
        for i in range(n_contestants):
            contestant_samples = samples[:, i]
            sorted_samples = np.sort(contestant_samples)
            n_samples = len(sorted_samples)
            
            # Calculate the number of samples to include in the HDI
            n_included = int(np.ceil(prob_mass * n_samples))
            n_ci = n_samples - n_included
            
            if n_ci < 1:
                result.append((sorted_samples[0], sorted_samples[-1]))
                continue
            
            # Find the shortest interval
            min_width = float('inf')
            min_start = 0
            
            for start in range(n_ci + 1):
                end = start + n_included - 1
                width = sorted_samples[end] - sorted_samples[start]
                
                if width < min_width:
                    min_width = width
                    min_start = start
            
            hdi_min = sorted_samples[min_start]
            hdi_max = sorted_samples[min_start + n_included - 1]
            
            result.append((hdi_min, hdi_max))
        
        return result
    
    def _calculate_entropy(self, samples: np.ndarray, bins: int = 20) -> List[float]:
        """
        Calculate entropy for each contestant's posterior distribution.
        
        Parameters
        ----------
        samples : np.ndarray
            MCMC samples
        bins : int, optional
            Number of bins for histogram, by default 20
            
        Returns
        -------
        List[float]
            Entropy values for each contestant
        """
        n_contestants = samples.shape[1]
        entropies = []
        
        for i in range(n_contestants):
            contestant_samples = samples[:, i]
            
            # Adjust bins if data range is too small
            data_range = np.ptp(contestant_samples)
            if data_range < 1e-10:
                entropies.append(0.0)
                continue
            
            # Use fewer bins if data range is small
            actual_bins = min(bins, max(5, int(len(contestant_samples) / 50)))
            
            try:
                hist, bin_edges = np.histogram(contestant_samples, bins=actual_bins, density=True)
            except ValueError:
                # If still fails, use very few bins
                hist, bin_edges = np.histogram(contestant_samples, bins=5, density=True)
            
            # Calculate bin widths
            bin_widths = np.diff(bin_edges)
            
            # Filter out zeros to avoid log(0)
            positive_hist = hist[hist > 0]
            positive_widths = bin_widths[hist > 0]
            
            # Calculate entropy
            if len(positive_hist) > 0:
                entropy = -np.sum(positive_hist * positive_widths * np.log(positive_hist))
                entropies.append(entropy)
            else:
                entropies.append(0.0)
        
        return entropies
    
    def save_results(self, output_file: str = "mcmc_results.npz") -> None:
        """
        Save MCMC results to file.
        
        Parameters
        ----------
        output_file : str, optional
            Output filename, by default "mcmc_results.npz"
        """
        output_path = os.path.join(self.output_dir, output_file)
        np.savez_compressed(output_path, results=self.mcmc_results)
        print(f"MCMC results saved to {output_path}")
    
    def load_results(self, input_file: str = "mcmc_results.npz") -> None:
        """
        Load MCMC results from file.
        
        Parameters
        ----------
        input_file : str, optional
            Input filename, by default "mcmc_results.npz"
        """
        input_path = os.path.join(self.output_dir, input_file)
        
        if not os.path.exists(input_path):
            print(f"Results file {input_path} not found.")
            return
        
        data = np.load(input_path, allow_pickle=True)
        self.mcmc_results = data['results'].item()
        print(f"MCMC results loaded from {input_path}")


if __name__ == "__main__":
    # Define paths
    data_path = "Task1/data_preprocessing/preprocessed_data.npz"
    output_dir = "Task1/MCMC_model/results"
    
    # Create and run the model
    model = DWTSMCMCModel(
        preprocessed_data_path=data_path,
        output_dir=output_dir,
        n_iter=10000,
        burn_in=2000
    )
    
    model.load_data()
    model.run_model()
    model.save_results()
