"""
Elo Rating Engine for International Football
Based on eloratings.net methodology
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional
from datetime import datetime


def goal_multiplier(goal_diff: int) -> float:
    """
    Calculate goal difference multiplier G.
    From eloratings.net: G increases with goal difference but caps at 2.0+
    """
    if goal_diff == 0:
        return 1.0
    elif goal_diff == 1:
        return 1.0
    elif goal_diff == 2:
        return 1.5
    else:
        # For 3+ goals: (goal_diff + 1) * 0.5, capped around 2.5
        return min(2.5, (goal_diff + 1) * 0.5)


def expected_score(r_a: float, r_b: float, home_adv: float = 0) -> float:
    """
    Calculate expected score for team A given ratings.
    
    E_A = 1 / (1 + 10^((R_B - R_A + H) / 400))
    
    Args:
        r_a: Team A rating
        r_b: Team B rating
        home_adv: Home advantage in rating points (default 0 for neutral)
    
    Returns:
        Expected probability of A winning (with draws as 0.5)
    """
    return 1 / (1 + 10 ** ((r_b - r_a + home_adv) / 400))


def update_elo(
    r_a: float,
    r_b: float,
    score_a: int,
    score_b: int,
    k: float = 40,
    home_adv: float = 0
) -> Tuple[float, float]:
    """
    Update Elo ratings after a match.
    
    R_new = R_old + K × G × (W - E)
    
    Args:
        r_a, r_b: Pre-match ratings
        score_a, score_b: Final scores
        k: Weight factor (60 for World Cup, 40 for qualifiers, 20 for friendlies)
        home_adv: Home advantage in rating points
    
    Returns:
        (new_r_a, new_r_b): Updated ratings
    """
    # Expected scores
    e_a = expected_score(r_a, r_b, home_adv)
    e_b = expected_score(r_b, r_a, -home_adv)  # Symmetric
    
    # Actual results
    if score_a > score_b:
        w_a, w_b = 1.0, 0.0
    elif score_a < score_b:
        w_a, w_b = 0.0, 1.0
    else:
        w_a, w_b = 0.5, 0.5
    
    # Goal multiplier
    g = goal_multiplier(abs(score_a - score_b))
    
    # Rating changes
    delta_a = k * g * (w_a - e_a)
    delta_b = k * g * (w_b - e_b)
    
    return r_a + delta_a, r_b + delta_b


class EloEngine:
    """
    Main Elo rating engine that processes historical matches.
    """
    
    def __init__(self, initial_rating: float = 1500):
        self.ratings = {}  # team_name -> current_rating
        self.history = []  # Track all rating changes
        self.initial_rating = initial_rating
    
    def get_rating(self, team: str) -> float:
        """Get current rating for a team, initializing if needed."""
        if team not in self.ratings:
            self.ratings[team] = self.initial_rating
        return self.ratings[team]
    
    def process_match(
        self,
        team_a: str,
        team_b: str,
        score_a: int,
        score_b: int,
        k: float = 40,
        home_adv: float = 0,
        date: Optional[str] = None
    ):
        """Process a single match and update ratings."""
        r_a = self.get_rating(team_a)
        r_b = self.get_rating(team_b)
        
        new_r_a, new_r_b = update_elo(r_a, r_b, score_a, score_b, k, home_adv)
        
        self.ratings[team_a] = new_r_a
        self.ratings[team_b] = new_r_b
        
        self.history.append({
            'date': date,
            'team_a': team_a,
            'team_b': team_b,
            'score_a': score_a,
            'score_b': score_b,
            'r_a_before': r_a,
            'r_b_before': r_b,
            'r_a_after': new_r_a,
            'r_b_after': new_r_b,
            'k': k,
            'home_adv': home_adv
        })
    
    def load_results_csv(self, filepath: str, k_func=None):
        """
        Load and process historical results from CSV.
        
        Expected columns: date, home_team, away_team, home_goals, away_goals, 
                         competition (optional), neutral (optional)
        
        k_func: Function to determine K based on match properties
        """
        df = pd.read_csv(filepath)
        
        # Sort by date to process chronologically
        if 'date' in df.columns:
            df = df.sort_values('date').reset_index(drop=True)
        
        for idx, row in df.iterrows():
            # Determine home advantage
            if row.get('neutral', False):
                home_adv = 0
            else:
                home_adv = 100  # Standard home advantage
            
            # Determine K factor
            if k_func:
                k = k_func(row)
            else:
                k = 40  # Default
            
            self.process_match(
                team_a=row['home_team'],
                team_b=row['away_team'],
                score_a=row['home_goals'],
                score_b=row['away_goals'],
                k=k,
                home_adv=home_adv,
                date=row.get('date')
            )
    
    def get_rankings(self, min_matches: int = 0) -> pd.DataFrame:
        """
        Get current rankings as DataFrame.
        
        Args:
            min_matches: Only include teams with at least this many matches
        
        Returns:
            DataFrame with team, rating, sorted by rating descending
        """
        # Count matches per team
        team_counts = {}
        for h in self.history:
            team_counts[h['team_a']] = team_counts.get(h['team_a'], 0) + 1
            team_counts[h['team_b']] = team_counts.get(h['team_b'], 0) + 1
        
        rankings = []
        for team, rating in self.ratings.items():
            if team_counts.get(team, 0) >= min_matches:
                rankings.append({
                    'team': team,
                    'rating': round(rating, 1),
                    'matches': team_counts.get(team, 0)
                })
        
        df = pd.DataFrame(rankings)
        return df.sort_values('rating', ascending=False).reset_index(drop=True)
    
    def save_ratings(self, filepath: str):
        """Save current ratings to YAML file."""
        import yaml
        with open(filepath, 'w') as f:
            yaml.dump({
                'ratings': self.ratings,
                'last_updated': datetime.now().isoformat()
            }, f)
    
    def load_ratings(self, filepath: str):
        """Load ratings from YAML file."""
        import yaml
        with open(filepath, 'r') as f:
            data = yaml.safe_load(f)
            self.ratings = data['ratings']


if __name__ == '__main__':
    # Quick test
    engine = EloEngine()
    
    # Simulate a few matches
    engine.process_match('Brazil', 'Canada', 3, 0, k=40, home_adv=0)
    engine.process_match('France', 'Argentina', 2, 1, k=60, home_adv=0)
    engine.process_match('Brazil', 'France', 1, 1, k=60, home_adv=0)
    
    print("Test Rankings:")
    print(engine.get_rankings())
