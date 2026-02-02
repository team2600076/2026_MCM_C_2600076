# Dancing with the Stars (DWTS) Analysis Project
## MCM 2026 - Problem C

A comprehensive mathematical modeling analysis of the "Dancing with the Stars" competition, implementing Bayesian inference, predictive modeling, and a novel hybrid scoring system.

## Project Overview

This project addresses the complex dynamics of competitive reality shows by analyzing judge scores and estimating fan votes to understand elimination patterns and propose an improved scoring system. The analysis employs advanced statistical methods including MCMC sampling, regression modeling, and machine learning techniques.

## Project Structure

```
2026_MCM_ProblemC/
├── datasets/                          # Raw competition data
│   └── 2026_MCM_Problem_C_Data.csv
├── Task1/                             # Data preprocessing and MCMC modeling
│   ├── data_preprocessing/            # Data cleaning and preparation
│   ├── MCMC_model/                    # Bayesian fan vote estimation
│   └── robustness/                    # Prior sensitivity analysis
├── Task2/                             # Voting method comparison
├── Task3/                             # Predictive modeling
│   ├── modelA/                        # Judge score regression
│   ├── modelB/                        # Fan vote softmax regression
│   ├── feature_importance/            # Random Forest analysis
│   ├── robustness/                    # Cross-season validation
│   └── wald test/                     # Model comparison
├── Task4/                             # Fusion scoring system
├── charts/                            # Generated visualizations
└── results/                           # Model outputs and results
```

## Key Features

### 1. MCMC Fan Vote Estimation (Task 1)
- **Bayesian Inference**: Estimates unobserved fan vote percentages using Markov Chain Monte Carlo
- **Prior Design**: Incorporates contestant attributes (age, industry, nationality) into Dirichlet priors
- **Likelihood Function**: Models elimination outcomes based on combined judge and fan voting
- **Uncertainty Quantification**: Provides posterior distributions with 95% HDI (Highest Density Intervals)

### 2. Voting Method Analysis (Task 2)
Compares three voting mechanisms:
- **Rank-based method**: Combines judge and fan ranks additively
- **Percentage-based method**: Averages judge and fan percentages
- **Bottom-two judge decision**: Allows judges to decide between bottom two contestants

Key findings:
- Method agreement analysis across seasons
- Correlation analysis to detect judge/fan bias
- Identification of controversial cases where methods disagree

### 3. Predictive Modeling (Task 3)

#### Model A: Judge Score Prediction
- **Type**: Multiple Linear Regression with Ridge/Lasso regularization
- **Features**: Contestant age, industry, nationality, week number
- **Statistical Tests**: Coefficient significance tests, cross-validation
- **Results**: R² scores, feature importance rankings, residual analysis

#### Model B: Fan Vote Prediction
- **Type**: Softmax Multinomial Logistic Regression
- **Features**: Same as Model A plus judge rankings
- **Optimization**: L-BFGS-B with L2 regularization
- **Statistical Tests**: Wald tests for coefficient significance
- **Weighting**: Inverse variance weighting based on MCMC uncertainty

#### Model Comparison
- Cross-season validation for robustness
- Random Forest benchmarking
- Permutation importance analysis
- Coefficient stability tests

### 4. Fusion Scoring System (Task 4)

A novel hybrid system balancing **fairness** and **excitement**:

**Fusion Score Formula:**
```
F_it = α_t · J_it + β_t · V_it + γ · S_it
```

Where:
- `J_it`: Normalized judge score for contestant i at week t
- `V_it`: Compressed fan vote share (with concave transformation)
- `S_it`: Growth and stability component
- `α_t, β_t, γ`: Dynamic weights adjusted by season progression and vote entropy

**Key Features:**
- **Dynamic Weighting**: Judge weight increases from 45% (early weeks) to 75% (finals)
- **Vote Compression**: Power transformation (ρ=0.75) prevents top-heavy dominance
- **Stability Bonus**: Rewards consistent improvement
- **Entropy Adjustment**: Adapts to competitiveness of voting

**Evaluation Metrics:**
- Fairness metrics (F1, F2, F3): Technical consistency, popularity suppression, anomaly elimination
- Excitement metrics (E1, E2, E3): Vote entropy, suspense index, topic retention

## Installation

### Requirements
```bash
Python 3.8+
numpy>=1.24.0
pandas>=2.0.0
scipy>=1.11.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
tqdm>=4.65.0
```

### Setup
```bash
# Clone or extract the project
cd 2026_MCM_ProblemC

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Run Complete Analysis Pipeline

```bash
# Task 1: Data preprocessing and MCMC estimation
cd Task1/data_preprocessing
python data_preprocessing.py

cd ../MCMC_model
python main.py

# Task 2: Voting method comparison
cd ../../Task2
python main.py

# Task 3: Predictive modeling
cd ../Task3/modelA
python main.py

cd ../modelB
python main.py

cd ../feature_importance
python main.py

# Task 4: Fusion scoring system
cd ../../Task4
python main.py
```

### Individual Components

**MCMC Model:**
```python
from Task1.MCMC_model.mcmc_model import DWTSMCMCModel

model = DWTSMCMCModel(
    preprocessed_data_path="path/to/data.npz",
    output_dir="results",
    n_iter=10000,
    burn_in=2000
)
model.load_data()
model.run_model()
model.save_results()
```

**Judge Score Model (Model A):**
```python
from Task3.modelA.model_a_judge_score import JudgeScoreModel

model = JudgeScoreModel(
    preprocessed_data_path="path/to/data.npz",
    output_dir="results"
)
model.load_data()
model.prepare_model_data()
model.train_model(model_type='ols')
model.perform_significance_test()
```

**Fusion Scoring System:**
```python
from Task4.fusion_system import FusionScoringSystem

system = FusionScoringSystem(
    preprocessed_data_path="path/to/data.npz",
    mcmc_results_path="path/to/mcmc_results.npz",
    output_dir="results",
    alpha_min=0.45,
    alpha_max=0.75,
    gamma=0.08,
    rho=0.75
)
system.load_data()
system.run_fusion_system()
system.save_results()
```

## Methodology Highlights

### MCMC Sampling Strategy
- **Algorithm**: Metropolis-Hastings with Dirichlet proposals
- **Convergence**: Burn-in period of 2,000 iterations
- **Diagnostics**: Acceptance rate monitoring, trace plot analysis
- **Constraint Handling**: Hard constraints on elimination consistency

### Feature Engineering
Contestant attributes processed:
- **Age groups**: Young (20-35), Middle (36-50), Senior (50+)
- **Industry categories**: Athletes, Actors, Singers, Models, Others
- **Nationality**: US vs. International
- **Week progression**: Linear encoding of competition advancement

### Model Selection Criteria
- **AIC/BIC**: Penalized likelihood for complexity
- **Cross-validation**: 5-fold CV with stratification by season
- **Residual analysis**: Normality tests, homoscedasticity checks
- **Out-of-sample performance**: Hold-out season validation

## Results and Insights

### MCMC Estimation Quality
- Average acceptance rate: 25-35%
- Posterior distributions show clear separation for most contestants
- HDI widths indicate reasonable uncertainty quantification

### Model Performance
- **Model A (Judge Scores)**: R² ≈ 0.65-0.75, RMSE ≈ 3-4 points
- **Model B (Fan Votes)**: Pseudo-R² ≈ 0.55-0.70
- **Random Forest Benchmark**: Similar performance, validates linear models

### Key Predictors
1. **Week number** (strongest): Later weeks = higher stakes
2. **Judge rankings**: Strong influence on fan perception
3. **Industry (Athletes)**: Slight advantage in both judge and fan scores
4. **Age**: Younger contestants show marginal advantage

### Fusion System Performance
- Balances technical merit with audience engagement
- Reduces extreme eliminations while maintaining excitement
- Adaptive weighting ensures fair progression throughout season

## Visualizations

The project generates 40+ visualization charts including:
- Score distributions and trends
- Correlation heatmaps
- Model coefficient plots
- Feature importance rankings
- Robustness analysis results
- System comparison metrics

All charts are saved in the `charts/` directory.

## File Outputs

- **preprocessed_data.npz**: Cleaned and structured competition data
- **mcmc_results.npz**: Posterior samples and fan vote estimates
- **model_a_results.npz**: Judge score regression outputs
- **model_b_results.npz**: Fan vote regression outputs
- **rf_results.npz**: Random Forest analysis
- **fusion_results.npz**: Hybrid scoring system results
- **\*.pkl**: Trained model objects for deployment

## Limitations and Future Work

### Current Limitations
- Fan vote ground truth unavailable (estimated via MCMC)
- Limited to observed seasons (no forward prediction)
- Simplified entropy-based competitiveness measure
- Placeholder values for some excitement metrics

### Future Enhancements
- Incorporate social media sentiment analysis
- Time-series forecasting for vote trends
- Deep learning models for complex interactions
- Real-time adaptive scoring during live shows
- A/B testing framework for system validation

## Technical Notes

### Computational Requirements
- MCMC: ~15-30 minutes for full dataset (10,000 iterations)
- Regression models: < 1 minute each
- Fusion system: < 5 minutes
- Total runtime: ~45-60 minutes for complete pipeline

### Reproducibility
- Fixed random seeds throughout (default: 42)
- Deterministic preprocessing steps
- Version-controlled dependencies
- Comprehensive logging of all operations

## Contributors

This project was developed for the Mathematical Contest in Modeling (MCM) 2026, Problem C.

## License

This project is submitted as part of the MCM 2026 competition.

## References

1. Gelman, A., et al. (2013). *Bayesian Data Analysis*. Chapman & Hall/CRC.
2. Hastie, T., et al. (2009). *The Elements of Statistical Learning*. Springer.
3. Murphy, K. P. (2012). *Machine Learning: A Probabilistic Perspective*. MIT Press.
4. Kruschke, J. K. (2014). *Doing Bayesian Data Analysis*. Academic Press.

---

**Note**: This README provides a comprehensive overview. For detailed implementation specifics, refer to individual module docstrings and inline comments in the source code.
