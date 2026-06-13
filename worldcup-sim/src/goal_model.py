"""
Goal Model: Convert Elo difference to expected goals (lambda) using Poisson regression.
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
from typing import Tuple, Optional
from scipy.optimize import minimize
import math


class GoalModel:
    """
    Maps Elo difference to expected goals using Poisson regression.
    
    lambda_home = exp(β₀ + β₁ × elo_diff + β₂ × home_adv)
    lambda_away = exp(β₀ - β₁ × elo_diff)  # Symmetric baseline
    """
    
    def __init__(self):
        self.beta0 = None  # Intercept (baseline log-goals)
        self.beta1 = None  # Elo diff coefficient
        self.beta_home = None  # Home advantage coefficient
        self.model = None
    
    def fit(self, df: pd.DataFrame):
        """
        Fit Poisson regression model.
        
        Args:
            df: DataFrame with columns:
                - home_goals, away_goals: Actual goals scored
                - elo_diff: home_elo - away_elo
                - is_home: Boolean for home advantage
        
        Uses GLM with Poisson family to fit:
        log(E[goals]) = β₀ + β₁ × elo_diff + β₂ × home_adv
        """
        # Prepare data for home team goals
        df_home = df[['home_goals', 'elo_diff']].copy()
        df_home['constant'] = 1
        df_home['is_home'] = 1
        
        # Prepare data for away team goals (negative elo_diff from away perspective)
        df_away = df[['away_goals', 'elo_diff']].copy()
        df_away['constant'] = 1
        df_away['is_home'] = 0
        df_away.rename(columns={'away_goals': 'goals'}, inplace=True)
        
        df_home.rename(columns={'home_goals': 'goals'}, inplace=True)
        
        # Combine both perspectives
        combined = pd.concat([
            df_home[['goals', 'constant', 'elo_diff', 'is_home']],
            df_away[['goals', 'constant', 'elo_diff', 'is_home']]
        ], ignore_index=True)
        
        X = combined[['constant', 'elo_diff', 'is_home']]
        y = combined['goals']
        
        # Fit Poisson GLM
        self.model = sm.GLM(y, X, family=sm.families.Poisson())
        result = self.model.fit()
        
        self.beta0 = result.params['constant']
        self.beta1 = result.params['elo_diff']
        self.beta_home = result.params['is_home']
        
        print(f"Goal Model Coefficients:")
        print(f"  β₀ (intercept): {self.beta0:.4f}")
        print(f"  β₁ (elo_diff):  {self.beta1:.6f}")
        print(f"  β₂ (home_adv):  {self.beta_home:.4f}")
        
        return result
    
    def predict_lambda(
        self, 
        elo_home: float, 
        elo_away: float,
        is_neutral: bool = False
    ) -> Tuple[float, float]:
        """
        Predict expected goals for both teams.
        
        Args:
            elo_home: Home team Elo rating
            elo_away: Away team Elo rating
            is_neutral: Whether match is at neutral venue
        
        Returns:
            (lambda_home, lambda_away): Expected goals for each team
        """
        if self.beta0 is None:
            raise ValueError("Model not fitted yet")
        
        elo_diff = elo_home - elo_away
        home_adv = 0 if is_neutral else 1
        
        # Log-linear model
        log_lambda_home = self.beta0 + self.beta1 * elo_diff + self.beta_home * home_adv
        log_lambda_away = self.beta0 - self.beta1 * elo_diff  # Symmetric baseline
        
        lambda_home = np.exp(log_lambda_home)
        lambda_away = np.exp(log_lambda_away)
        
        return lambda_home, lambda_away
    
    def set_coefficients(self, beta0: float, beta1: float, beta_home: float = 0.25):
        """
        Manually set coefficients (useful for calibration or literature values).
        
        Typical values from football analytics:
        - beta0 ≈ 0.3-0.4 (baseline ~1.3-1.5 goals per team)
        - beta1 ≈ 0.002-0.004 (400 Elo diff ≈ 2x goal expectation ratio)
        - beta_home ≈ 0.2-0.3 (~25% more goals at home)
        """
        self.beta0 = beta0
        self.beta1 = beta1
        self.beta_home = beta_home
    
    def score_probability(
        self,
        elo_home: float,
        elo_away: float,
        score_home: int,
        score_away: int,
        is_neutral: bool = False
    ) -> float:
        """
        Calculate probability of exact scoreline.
        
        P(score) = Poisson(score_home, λ_home) × Poisson(score_away, λ_away)
        """
        lambda_home, lambda_away = self.predict_lambda(elo_home, elo_away, is_neutral)
        
        # Poisson PMF: P(X=k) = λ^k * e^(-λ) / k!
        p_home = (lambda_home ** score_home) * np.exp(-lambda_home) / math.factorial(score_home)
        p_away = (lambda_away ** score_away) * np.exp(-lambda_away) / math.factorial(score_away)
        
        return p_home * p_away
    
    def match_probabilities(
        self,
        elo_home: float,
        elo_away: float,
        max_goals: int = 10,
        is_neutral: bool = False
    ) -> dict:
        """
        Calculate win/draw/loss and over/under probabilities.
        
        Returns:
            Dictionary with:
            - home_win, draw, away_win probabilities
            - over_2_5, under_2_5 probabilities
            - btts (both teams to score) probability
            - score_matrix: 2D array of score probabilities
        """
        lambda_home, lambda_away = self.predict_lambda(elo_home, elo_away, is_neutral)
        
        # Build score probability matrix
        scores = range(max_goals + 1)
        score_probs = np.zeros((max_goals + 1, max_goals + 1))
        
        for h in scores:
            for a in scores:
                p_home = (lambda_home ** h) * np.exp(-lambda_home) / math.factorial(h)
                p_away = (lambda_away ** a) * np.exp(-lambda_away) / math.factorial(a)
                score_probs[h, a] = p_home * p_away
        
        # Win/Draw/Loss
        home_win = sum(score_probs[h, a] for h in scores for a in scores if h > a)
        draw = sum(score_probs[h, a] for h in scores for a in scores if h == a)
        away_win = sum(score_probs[h, a] for h in scores for a in scores if h < a)
        
        # Over/Under 2.5
        total_goals = sum((h + a) * score_probs[h, a] for h in scores for a in scores)
        over_2_5 = sum(score_probs[h, a] for h in scores for a in scores if h + a > 2.5)
        under_2_5 = 1 - over_2_5
        
        # BTTS
        btts = (1 - np.exp(-lambda_home)) * (1 - np.exp(-lambda_away))
        
        return {
            'home_win': home_win,
            'draw': draw,
            'away_win': away_win,
            'over_2_5': over_2_5,
            'under_2_5': under_2_5,
            'btts': btts,
            'expected_goals_home': lambda_home,
            'expected_goals_away': lambda_away,
            'total_expected': total_goals,
            'score_matrix': score_probs
        }


if __name__ == '__main__':
    # Test with synthetic data
    np.random.seed(42)
    
    # Generate synthetic matches
    n_matches = 1000
    elo_diffs = np.random.normal(0, 200, n_matches)
    
    # True parameters
    true_beta0 = 0.35
    true_beta1 = 0.003
    true_beta_home = 0.25
    
    home_goals = []
    away_goals = []
    
    for i in range(n_matches):
        is_home = np.random.choice([0, 1])
        log_lambda_home = true_beta0 + true_beta1 * elo_diffs[i] + true_beta_home * is_home
        log_lambda_away = true_beta0 - true_beta1 * elo_diffs[i]
        
        home_goals.append(np.random.poisson(np.exp(log_lambda_home)))
        away_goals.append(np.random.poisson(np.exp(log_lambda_away)))
    
    df = pd.DataFrame({
        'home_goals': home_goals,
        'away_goals': away_goals,
        'elo_diff': elo_diffs
    })
    
    # Fit model
    model = GoalModel()
    model.fit(df)
    
    # Test predictions
    print("\nTest Predictions:")
    for elo_diff in [-400, -200, 0, 200, 400]:
        l_h, l_a = model.predict_lambda(1800, 1800 - elo_diff)
        print(f"  Elo diff {elo_diff:+4d}: λ_home={l_h:.2f}, λ_away={l_a:.2f}")
    
    # Show match probabilities for equal teams
    print("\nMatch Probabilities (Equal Teams, Neutral):")
    probs = model.match_probabilities(1800, 1800, is_neutral=True)
    print(f"  Home Win: {probs['home_win']:.1%}")
    print(f"  Draw:     {probs['draw']:.1%}")
    print(f"  Away Win: {probs['away_win']:.1%}")
    print(f"  Over 2.5: {probs['over_2_5']:.1%}")
