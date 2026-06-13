"""
Monte Carlo Simulator: Run tournament many times to get probability distributions.
Uses NumPy vectorization for speed.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from collections import defaultdict
import yaml
from datetime import datetime

from elo import EloEngine
from goal_model import GoalModel
from match import MatchSimulator
from tournament import TournamentEngine, load_default_teams


class MonteCarloSimulator:
    """
    Runs Monte Carlo simulations of the entire tournament.
    """
    
    def __init__(self, goal_model: GoalModel = None):
        self.goal_model = goal_model or GoalModel()
        self.match_simulator = MatchSimulator(self.goal_model)
        self.tournament_engine = TournamentEngine()
        
        # Results storage
        self.champion_counts = defaultdict(int)
        self.runner_up_counts = defaultdict(int)
        self.finalist_counts = defaultdict(int)
        self.semi_finalist_counts = defaultdict(int)
        self.quarter_finalist_counts = defaultdict(int)
        self.round_of_16_counts = defaultdict(int)
        self.group_stage_exit_counts = defaultdict(int)
        
        # Detailed stats
        self.team_stats = {}  # team -> various metrics
    
    def setup_tournament(self, teams_config: Dict[str, List[Dict]]):
        """Setup tournament with given teams."""
        self.tournament_engine.setup_groups(teams_config)
        self.teams_config = teams_config
        
        # Initialize counters
        all_teams = set()
        for group_teams in teams_config.values():
            for t in group_teams:
                all_teams.add(t['name'])
        
        for team in all_teams:
            self.team_stats[team] = {
                'championships': 0,
                'finals': 0,
                'semi_finals': 0,
                'quarter_finals': 0,
                'round_of_16': 0,
                'group_exits': 0,
                'goals_scored': 0,
                'goals_conceded': 0,
                'matches_played': 0
            }
    
    def simulate_single_tournament(self, seed: int = None) -> Dict:
        """
        Simulate one complete tournament.
        
        Returns dict with results and detailed stats.
        """
        if seed is not None:
            np.random.seed(seed)
        
        # Reset tournament engine
        self.tournament_engine = TournamentEngine()
        self.tournament_engine.setup_groups(self.teams_config)
        
        # Group stage
        tables = self.tournament_engine.simulate_group_stage(self.match_simulator)
        
        # Track group stage stats
        goals_scored = defaultdict(int)
        goals_conceded = defaultdict(int)
        
        for group_name, table in tables.items():
            for _, row in table.iterrows():
                team = row['team']
                goals_scored[team] += row['gf']
                goals_conceded[team] += row['ga']
        
        # Third place ranking
        third_ranking = self.tournament_engine.get_third_place_ranking(tables)
        
        # Round of 32
        r32_fixtures = self.tournament_engine.build_round_of_32(tables, third_ranking)
        
        # Knockout stage
        knockout_results = self.tournament_engine.simulate_knockout_stage(
            r32_fixtures, self.match_simulator, verbose=False
        )
        
        # Compile results
        result = {
            'champion': knockout_results['champion'],
            'runner_up': knockout_results['runner_up'],
            'finalists': [knockout_results['champion'], knockout_results['runner_up']],
            'semi_finalists': [],
            'quarter_finalists': [],
            'round_of_16': [],
            'third_place': knockout_results['third_place']['winner'] if knockout_results['third_place'] else None,
            'goals_scored': dict(goals_scored),
            'goals_conceded': dict(goals_conceded)
        }
        
        # Extract semi-finalists (losers of semi-finals)
        for sf_match in knockout_results['semi_finals']:
            loser = sf_match['team2'] if sf_match['winner'] == sf_match['team1'] else sf_match['team1']
            result['semi_finalists'].append(loser)
        
        # Extract quarter-finalists
        for qf_match in knockout_results['quarter_finals']:
            loser = qf_match['team2'] if qf_match['winner'] == qf_match['team1'] else qf_match['team1']
            result['quarter_finalists'].append(loser)
        
        # Extract round of 16 losers
        for r16_match in knockout_results['round_of_16']:
            loser = r16_match['team2'] if r16_match['winner'] == r16_match['team1'] else r16_match['team1']
            result['round_of_16'].append(loser)
        
        # Group stage exits (4th place teams + non-qualifying 3rd place teams)
        qualified_teams = set(result['finalists'] + result['semi_finalists'] + 
                             result['quarter_finalists'] + result['round_of_16'])
        
        for group_name, table in tables.items():
            fourth_team = table[table['position'] == 4].iloc[0]['team']
            result.setdefault('group_stage_exits', []).append(fourth_team)
            
            # Check if 3rd place was eliminated
            third_team = table[table['position'] == 3].iloc[0]['team']
            if third_team not in qualified_teams and third_team != result['third_place']:
                result['group_stage_exits'].append(third_team)
        
        return result
    
    def run_simulations(self, n_sims: int = 10000, verbose: bool = True) -> Dict:
        """
        Run multiple tournament simulations.
        
        Args:
            n_sims: Number of simulations
            verbose: Print progress
        
        Returns:
            DataFrame with probabilities for each team
        """
        if verbose:
            print(f"Running {n_sims:,} tournament simulations...")
        
        # Reset counters
        self.champion_counts = defaultdict(int)
        self.runner_up_counts = defaultdict(int)
        self.finalist_counts = defaultdict(int)
        self.semi_finalist_counts = defaultdict(int)
        self.quarter_finalist_counts = defaultdict(int)
        self.round_of_16_counts = defaultdict(int)
        self.group_stage_exit_counts = defaultdict(int)
        
        total_goals_scored = defaultdict(int)
        total_goals_conceded = defaultdict(int)
        total_matches = defaultdict(int)
        
        batch_size = max(1, n_sims // 10)
        
        for sim_idx in range(n_sims):
            result = self.simulate_single_tournament()
            
            # Update counters
            self.champion_counts[result['champion']] += 1
            self.runner_up_counts[result['runner_up']] += 1
            
            for finalist in result['finalists']:
                self.finalist_counts[finalist] += 1
            
            for sf in result['semi_finalists']:
                self.semi_finalist_counts[sf] += 1
            
            for qf in result['quarter_finalists']:
                self.quarter_finalist_counts[qf] += 1
            
            for r16 in result['round_of_16']:
                self.round_of_16_counts[r16] += 1
            
            for gs_exit in result.get('group_stage_exits', []):
                self.group_stage_exit_counts[gs_exit] += 1
            
            # Goals and matches
            for team, goals in result['goals_scored'].items():
                total_goals_scored[team] += goals
            for team, goals in result['goals_conceded'].items():
                total_goals_conceded[team] += goals
            
            # Count matches played (approximate from progression)
            for team in result['finalists']:
                total_matches[team] += 7  # Champion/runner-up plays 7 matches
            for sf in result['semi_finalists']:
                total_matches[sf] += 6
            for qf in result['quarter_finalists']:
                total_matches[qf] += 5
            for r16 in result['round_of_16']:
                total_matches[r16] += 4
            for gs_exit in result.get('group_stage_exits', []):
                total_matches[gs_exit] += 3
            
            if verbose and (sim_idx + 1) % batch_size == 0:
                progress = (sim_idx + 1) / n_sims * 100
                print(f"  Progress: {sim_idx + 1:,}/{n_sims:,} ({progress:.1f}%)")
        
        # Build results DataFrame
        all_teams = set(self.champion_counts.keys()) | set(self.runner_up_counts.keys())
        
        results = []
        for team in sorted(all_teams):
            results.append({
                'team': team,
                'champion_prob': self.champion_counts[team] / n_sims,
                'runner_up_prob': self.runner_up_counts[team] / n_sims,
                'finalist_prob': self.finalist_counts[team] / n_sims,
                'semi_final_prob': self.semi_finalist_counts[team] / n_sims,
                'quarter_final_prob': self.quarter_finalist_counts[team] / n_sims,
                'round_of_16_prob': self.round_of_16_counts[team] / n_sims,
                'group_exit_prob': self.group_stage_exit_counts[team] / n_sims,
                'avg_goals_scored': total_goals_scored[team] / n_sims,
                'avg_goals_conceded': total_goals_conceded[team] / n_sims,
                'avg_matches': total_matches[team] / n_sims
            })
        
        df = pd.DataFrame(results)
        df = df.sort_values('champion_prob', ascending=False).reset_index(drop=True)
        
        if verbose:
            print("\n" + "=" * 80)
            print("SIMULATION COMPLETE")
            print("=" * 80)
            print(f"\nTop 10 Championship Probabilities:")
            print(df[['team', 'champion_prob']].head(10).to_string(index=False, float_format=lambda x: f'{x:.2%}'))
        
        return df
    
    def save_results(self, df: pd.DataFrame, output_dir: str = 'outputs'):
        """Save simulation results to CSV."""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filepath = f"{output_dir}/simulation_results_{timestamp}.csv"
        df.to_csv(filepath, index=False, float_format='%.6f')
        print(f"\nResults saved to: {filepath}")
        
        # Also save summary
        summary = {
            'timestamp': timestamp,
            'n_simulations': len(df),
            'top_champion': df.iloc[0]['team'] if len(df) > 0 else None,
            'top_champion_prob': df.iloc[0]['champion_prob'] if len(df) > 0 else None
        }
        
        with open(f"{output_dir}/summary_{timestamp}.yaml", 'w') as f:
            yaml.dump(summary, f)


def main():
    """Main entry point for Monte Carlo simulation."""
    import argparse
    
    parser = argparse.ArgumentParser(description='World Cup Monte Carlo Simulation')
    parser.add_argument('--n-sims', type=int, default=1000, help='Number of simulations')
    parser.add_argument('--output-dir', type=str, default='outputs', help='Output directory')
    parser.add_argument('--quiet', action='store_true', help='Suppress progress output')
    
    args = parser.parse_args()
    
    # Setup goal model with reasonable coefficients
    goal_model = GoalModel()
    goal_model.set_coefficients(beta0=0.35, beta1=0.003, beta_home=0.25)
    
    # Create simulator
    sim = MonteCarloSimulator(goal_model)
    
    # Load teams
    teams_config = load_default_teams()
    sim.setup_tournament(teams_config)
    
    # Run simulations
    results_df = sim.run_simulations(n_sims=args.n_sims, verbose=not args.quiet)
    
    # Save results
    sim.save_results(results_df, args.output_dir)
    
    return results_df


if __name__ == '__main__':
    main()
