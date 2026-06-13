"""
Match Simulator: Generate scorelines from Poisson distributions.
Handles regular time, extra time, and penalties for knockout matches.
"""

import numpy as np
from typing import Tuple, Optional


class MatchSimulator:
    """
    Simulates individual matches using Poisson goal model.
    """
    
    def __init__(self, goal_model=None):
        self.goal_model = goal_model
    
    def simulate_score(
        self,
        elo_home: float,
        elo_away: float,
        is_neutral: bool = False,
        n_sims: int = 1
    ) -> np.ndarray:
        """
        Simulate match scoreline(s) using Poisson distribution.
        
        Args:
            elo_home, elo_away: Team Elo ratings
            is_neutral: Whether match is at neutral venue
            n_sims: Number of simulations to run
        
        Returns:
            Array of shape (n_sims, 2) with [home_goals, away_goals]
        """
        if self.goal_model is None:
            raise ValueError("Goal model not set")
        
        lambda_home, lambda_away = self.goal_model.predict_lambda(
            elo_home, elo_away, is_neutral
        )
        
        # Vectorized Poisson sampling
        home_goals = np.random.poisson(lambda_home, n_sims)
        away_goals = np.random.poisson(lambda_away, n_sims)
        
        return np.column_stack([home_goals, away_goals])
    
    def simulate_match_outcome(
        self,
        elo_home: float,
        elo_away: float,
        is_neutral: bool = False,
        knockout: bool = False,
        penalty_skill_factor: float = 0.55
    ) -> dict:
        """
        Simulate a complete match including extra time and penalties if needed.
        
        Args:
            elo_home, elo_away: Team Elo ratings
            is_neutral: Whether match is at neutral venue
            knockout: If True, resolve draws with ET + penalties
            penalty_skill_factor: Base probability for higher-rated team in penalties (0.5-1.0)
        
        Returns:
            Dictionary with:
            - ft_score: Full-time score [home, away]
            - et_score: Extra-time score (only if knockout and drawn at FT)
            - final_score: Final score after ET if applicable
            - winner: 'home', 'away', or 'draw'
            - penalty_shootout: Whether decided by penalties
            - penalty_winner: Winner of penalty shootout (if applicable)
        """
        # Regular time
        ft_scores = self.simulate_score(elo_home, elo_away, is_neutral, n_sims=1)[0]
        ft_home, ft_away = int(ft_scores[0]), int(ft_scores[1])
        
        result = {
            'ft_score': (ft_home, ft_away),
            'et_score': None,
            'final_score': (ft_home, ft_away),
            'winner': None,
            'penalty_shootout': False,
            'penalty_winner': None
        }
        
        # Determine winner at full time
        if ft_home > ft_away:
            result['winner'] = 'home'
            return result
        elif ft_away > ft_home:
            result['winner'] = 'away'
            return result
        
        # Draw at full time
        if not knockout:
            result['winner'] = 'draw'
            return result
        
        # Knockout match: go to extra time
        # Extra time: ~1/3 of regular time, use same lambdas scaled down
        lambda_home, lambda_away = self.goal_model.predict_lambda(
            elo_home, elo_away, is_neutral
        )
        
        et_goals_home = np.random.poisson(lambda_home / 3)
        et_goals_away = np.random.poisson(lambda_away / 3)
        
        result['et_score'] = (et_goals_home, et_goals_away)
        
        et_home = ft_home + et_goals_home
        et_away = ft_away + et_goals_away
        result['final_score'] = (et_home, et_away)
        
        if et_home > et_away:
            result['winner'] = 'home'
            return result
        elif et_away > et_home:
            result['winner'] = 'away'
            return result
        
        # Still drawn: penalty shootout
        result['penalty_shootout'] = True
        
        # Simplified penalty model: base 50/50 adjusted by Elo difference
        elo_diff = elo_home - elo_away
        # Each 100 Elo points gives ~5% advantage in penalties, capped at ±20%
        penalty_prob_home = np.clip(0.5 + elo_diff * 0.0005, 0.3, 0.7)
        
        # Simulate penalty shootout (best of 5, then sudden death)
        home_penalties = 0
        away_penalties = 0
        
        for round_num in range(5):
            if np.random.random() < penalty_prob_home:
                home_penalties += 1
            if np.random.random() < (1 - penalty_prob_home):
                away_penalties += 1
            
            # Early termination check (not strictly necessary but realistic)
            remaining = 4 - round_num
            if home_penalties > away_penalties + remaining:
                break
            if away_penalties > home_penalties + remaining:
                break
        
        # Sudden death if still tied after 5 rounds
        round_num = 5
        while home_penalties == away_penalties:
            if np.random.random() < penalty_prob_home:
                home_penalties += 1
            if np.random.random() < (1 - penalty_prob_home):
                away_penalties += 1
            round_num += 1
        
        if home_penalties > away_penalties:
            result['winner'] = 'home'
            result['penalty_winner'] = 'home'
        else:
            result['winner'] = 'away'
            result['penalty_winner'] = 'away'
        
        result['penalty_score'] = (home_penalties, away_penalties)
        
        return result
    
    def simulate_batch(
        self,
        elo_ratings_home: np.ndarray,
        elo_ratings_away: np.ndarray,
        is_neutral: bool = False,
        knockout: bool = False
    ) -> np.ndarray:
        """
        Vectorized simulation of many matches at once.
        
        Args:
            elo_ratings_home: Array of home team Elo ratings
            elo_ratings_away: Array of away team Elo ratings
            is_neutral: Whether matches are at neutral venue
            knockout: If True, resolve draws (simplified: higher Elo wins)
        
        Returns:
            Array of shape (n_matches, 2) with final scores
        """
        if self.goal_model is None:
            raise ValueError("Goal model not set")
        
        n_matches = len(elo_ratings_home)
        
        # Get lambdas for all matches
        lambdas_h = []
        lambdas_a = []
        for eh, ea in zip(elo_ratings_home, elo_ratings_away):
            lh, la = self.goal_model.predict_lambda(eh, ea, is_neutral)
            lambdas_h.append(lh)
            lambdas_a.append(la)
        
        lambdas_h = np.array(lambdas_h)
        lambdas_a = np.array(lambdas_a)
        
        # Sample all goals at once
        home_goals = np.random.poisson(lambdas_h)
        away_goals = np.random.poisson(lambdas_a)
        
        scores = np.column_stack([home_goals, away_goals])
        
        if knockout:
            # For draws, give win to higher Elo (simplified, no ET/penalties in batch mode)
            draws = home_goals == away_goals
            better_home = elo_ratings_home > elo_ratings_away
            better_away = elo_ratings_away > elo_ratings_home
            
            # Mark draws where we need to determine winner
            draw_idx = np.where(draws)[0]
            for idx in draw_idx:
                if elo_ratings_home[idx] > elo_ratings_away[idx]:
                    scores[idx, 0] += 1  # Home wins in ET
                elif elo_ratings_away[idx] > elo_ratings_home[idx]:
                    scores[idx, 1] += 1  # Away wins in ET
                else:
                    # Exactly equal: random
                    if np.random.random() < 0.5:
                        scores[idx, 0] += 1
                    else:
                        scores[idx, 1] += 1
        
        return scores


if __name__ == '__main__':
    # Test the simulator
    from goal_model import GoalModel
    
    # Create a simple goal model with reasonable coefficients
    model = GoalModel()
    model.set_coefficients(beta0=0.35, beta1=0.003, beta_home=0.25)
    
    simulator = MatchSimulator(goal_model=model)
    
    print("Single Match Simulation Tests:")
    print("=" * 50)
    
    # Test 1: Equal teams at neutral venue
    print("\n1. Equal teams (1800 vs 1800), neutral:")
    for i in range(5):
        result = simulator.simulate_match_outcome(1800, 1800, is_neutral=True)
        print(f"   FT: {result['ft_score'][0]}-{result['ft_score'][1]}, Winner: {result['winner']}")
    
    # Test 2: Strong favorite
    print("\n2. Strong favorite (2100 vs 1600), neutral:")
    for i in range(5):
        result = simulator.simulate_match_outcome(2100, 1600, is_neutral=True)
        print(f"   FT: {result['ft_score'][0]}-{result['ft_score'][1]}, Winner: {result['winner']}")
    
    # Test 3: Knockout match with close teams
    print("\n3. Knockout: Close teams (1900 vs 1850):")
    knockout_wins = {'home': 0, 'away': 0, 'penalties': 0}
    for i in range(100):
        result = simulator.simulate_match_outcome(1900, 1850, knockout=True)
        if result['winner'] == 'home':
            knockout_wins['home'] += 1
        else:
            knockout_wins['away'] += 1
        if result['penalty_shootout']:
            knockout_wins['penalties'] += 1
    
    print(f"   Home wins: {knockout_wins['home']}, Away wins: {knockout_wins['away']}")
    print(f"   Decided by penalties: {knockout_wins['penalties']}")
    
    # Test 4: Batch simulation
    print("\n4. Batch simulation (10 matches):")
    elo_h = np.array([1800, 2000, 1700, 1900, 1850, 1750, 1950, 1800, 1700, 1850])
    elo_a = np.array([1750, 1950, 1800, 1850, 1900, 1800, 1800, 1850, 1750, 1800])
    scores = simulator.simulate_batch(elo_h, elo_a)
    for i, (h, a) in enumerate(scores):
        print(f"   Match {i+1}: {elo_h[i]} vs {elo_a[i]} → {h}-{a}")
