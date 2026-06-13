"""
Tournament Engine: 2026 World Cup Format
- 48 teams, 12 groups of 4
- Top 2 from each group + 8 best third-placed teams advance to Round of 32
- Single-elimination knockout stage
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field


@dataclass
class Team:
    name: str
    elo: float
    group: str = None
    position: int = None  # Seeding position in group (1-4)
    
    def __repr__(self):
        return f"{self.name} ({self.elo:.1f})"


@dataclass
class GroupStandings:
    group_name: str
    teams: List[Team]
    results: List[Dict] = field(default_factory=list)  # Match results
    
    def compute_table(self) -> pd.DataFrame:
        """Compute group table from match results."""
        stats = {team.name: {'team': team.name, 'played': 0, 'won': 0, 
                            'drawn': 0, 'lost': 0, 'gf': 0, 'ga': 0, 
                            'gd': 0, 'points': 0}
                for team in self.teams}
        
        for result in self.results:
            home, away = result['home'], result['away']
            score_home, score_away = result['score_home'], result['score_away']
            
            stats[home]['played'] += 1
            stats[away]['played'] += 1
            stats[home]['gf'] += score_home
            stats[home]['ga'] += score_away
            stats[away]['gf'] += score_away
            stats[away]['ga'] += score_home
            stats[home]['gd'] = stats[home]['gf'] - stats[home]['ga']
            stats[away]['gd'] = stats[away]['gf'] - stats[away]['ga']
            
            if score_home > score_away:
                stats[home]['won'] += 1
                stats[home]['points'] += 3
                stats[away]['lost'] += 1
            elif score_away > score_home:
                stats[away]['won'] += 1
                stats[away]['points'] += 3
                stats[home]['lost'] += 1
            else:
                stats[home]['drawn'] += 1
                stats[away]['drawn'] += 1
                stats[home]['points'] += 1
                stats[away]['points'] += 1
        
        df = pd.DataFrame(stats.values())
        # Sort by: points > gd > gf > head-to-head (simplified: use alphabetical as tiebreaker)
        df = df.sort_values(['points', 'gd', 'gf', 'team'], ascending=False)
        df['position'] = range(1, len(df) + 1)
        return df
    
    def get_ranked_teams(self) -> List[Team]:
        """Return teams sorted by group position."""
        table = self.compute_table()
        team_map = {t.name: t for t in self.teams}
        return [team_map[row['team']] for _, row in table.iterrows()]


class TournamentEngine:
    """
    Manages 2026 World Cup structure and progression rules.
    """
    
    # 2026 World Cup Groups (to be filled with actual qualified teams)
    GROUP_NAMES = [f'Group {chr(65+i)}' for i in range(12)]  # A-L
    
    # Round of 32 bracket structure
    # Format: (group_winner, runner_up/third) -> match slot
    ROUND_OF_32_FIXTURES = [
        ('A1', 'B3'),  # Match 1
        ('C1', 'D3'),  # Match 2
        ('E1', 'F3'),  # Match 3
        ('G1', 'H3'),  # Match 4
        ('I1', 'J3'),  # Match 5
        ('K1', 'L3'),  # Match 6
        ('B1', 'A3'),  # Match 7
        ('D1', 'C3'),  # Match 8
        ('F1', 'E3'),  # Match 9
        ('H1', 'G3'),  # Match 10
        ('J1', 'I3'),  # Match 11
        ('L1', 'K3'),  # Match 12
        ('A2', 'B2'),  # Match 13
        ('C2', 'D2'),  # Match 14
        ('E2', 'F2'),  # Match 15
        ('G2', 'H2'),  # Match 16
        ('I2', 'J2'),  # Match 17
        ('K2', 'L2'),  # Match 18
        # Best third-placed teams fill remaining slots based on ranking
        # Slots 19-24 depend on which groups have best 3rd place teams
        # Simplified: use predefined mapping
    ]
    
    def __init__(self):
        self.groups = {}  # group_name -> GroupStandings
        self.teams = {}   # team_name -> Team
        self.knockout_bracket = {}  # round -> list of matches
        self.match_results = []  # All match results
        
    def setup_groups(self, teams_config: Dict[str, List[Dict]]):
        """
        Initialize groups with teams.
        
        Args:
            teams_config: Dict like {'Group A': [{'name': 'Canada', 'elo': 1750, 'pos': 1}, ...]}
        """
        for group_name, team_list in teams_config.items():
            teams = [Team(t['name'], t['elo'], group_name, t.get('position', i+1)) 
                    for i, t in enumerate(team_list)]
            self.groups[group_name] = GroupStandings(group_name, teams)
            for t in teams:
                self.teams[t.name] = t
    
    def simulate_group_stage(self, match_simulator) -> Dict[str, pd.DataFrame]:
        """
        Simulate all group stage matches.
        
        Each group has 6 matches (round-robin).
        """
        tables = {}
        
        for group_name, group in self.groups.items():
            # Generate all fixtures (each team plays every other once)
            fixtures = []
            team_list = group.teams
            for i in range(len(team_list)):
                for j in range(i+1, len(team_list)):
                    # Alternate home/away for balance (though all neutral in WC)
                    fixtures.append((team_list[i], team_list[j]))
            
            # Simulate each match
            for team_a, team_b in fixtures:
                result = match_simulator.simulate_match_outcome(
                    team_a.elo, team_b.elo, 
                    is_neutral=True,  # World Cup is neutral venue
                    knockout=False
                )
                
                group.results.append({
                    'home': team_a.name,
                    'away': team_b.name,
                    'score_home': result['ft_score'][0],
                    'score_away': result['ft_score'][1]
                })
            
            tables[group_name] = group.compute_table()
        
        return tables
    
    def get_third_place_ranking(self, tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Rank all third-placed teams to determine which 8 advance.
        
        Tie-breaking: points > gd > gf > fair play > drawing of lots
        (We use alphabetical as final tiebreaker for simplicity)
        """
        third_places = []
        
        for group_name, table in tables.items():
            third_row = table[table['position'] == 3].iloc[0]
            third_places.append({
                'group': group_name,
                'team': third_row['team'],
                'points': third_row['points'],
                'gd': third_row['gd'],
                'gf': third_row['gf'],
                'elo': self.teams[third_row['team']].elo
            })
        
        df = pd.DataFrame(third_places)
        df = df.sort_values(['points', 'gd', 'gf', 'team'], ascending=False)
        df['rank'] = range(1, len(df) + 1)
        df['qualified'] = df['rank'] <= 8
        
        return df
    
    def build_round_of_32(self, tables: Dict[str, pd.DataFrame], 
                         third_place_ranking: pd.DataFrame) -> List[Tuple[str, str]]:
        """
        Build Round of 32 fixtures.
        
        Returns list of (team1_name, team2_name) tuples for each match.
        """
        # Get qualified teams
        group_winners = {}
        group_runners = {}
        
        for group_name, table in tables.items():
            winner = table[table['position'] == 1].iloc[0]['team']
            runner = table[table['position'] == 2].iloc[0]['team']
            group_winners[group_name] = winner
            group_runners[group_name] = runner
        
        # Get third place teams (top 8 qualify)
        third_place_teams = third_place_ranking[third_place_ranking['qualified']]['team'].tolist()
        
        # Sort groups alphabetically for consistent bracket
        sorted_groups = sorted(group_winners.keys())
        
        fixtures = []
        
        # Build 16 fixtures:
        # - 8 group winners vs third-place teams (or runners if not enough thirds)
        # - 8 runners vs runners
        
        # First 8: Winners vs Third places (with fallback to runners)
        for i, group in enumerate(sorted_groups[:8]):
            winner = group_winners[group]
            if i < len(third_place_teams):
                opponent = third_place_teams[i]
            else:
                # Fallback: play another runner
                opponent_group = sorted_groups[(i + 6) % 12]  # Different group
                opponent = group_runners.get(opponent_group, list(group_runners.values())[0])
            fixtures.append((winner, opponent))
        
        # Next 8: Runners vs Runners (from different groups)
        runner_list = [(g, group_runners[g]) for g in sorted_groups]
        for i in range(8):
            g1, r1 = runner_list[i]
            g2, r2 = runner_list[(i + 6) % 12]  # Pair with different group
            fixtures.append((r1, r2))
        
        return fixtures[:16]
    
    def simulate_knockout_stage(self, round_of_32_fixtures: List[Tuple[str, str]], 
                               match_simulator, verbose: bool = False) -> Dict:
        """
        Simulate entire knockout stage.
        
        Returns dict with round-by-round results and champion.
        """
        results = {
            'round_of_32': [],
            'round_of_16': [],
            'quarter_finals': [],
            'semi_finals': [],
            'third_place': None,
            'final': None,
            'champion': None,
            'runner_up': None
        }
        
        current_round_teams = round_of_32_fixtures
        
        rounds = [
            ('round_of_32', 16),
            ('round_of_16', 8),
            ('quarter_finals', 4),
            ('semi_finals', 2)
        ]
        
        for round_name, n_matches in rounds:
            next_round = []
            
            for i in range(n_matches):
                if i < len(current_round_teams):
                    team1, team2 = current_round_teams[i]
                else:
                    break
                
                t1_obj = self.teams[team1]
                t2_obj = self.teams[team2]
                
                result = match_simulator.simulate_match_outcome(
                    t1_obj.elo, t2_obj.elo,
                    is_neutral=True,
                    knockout=True
                )
                
                winner = team1 if result['winner'] == 'home' else team2
                loser = team2 if result['winner'] == 'home' else team1
                
                results[round_name].append({
                    'match': i + 1,
                    'team1': team1,
                    'team2': team2,
                    'score': result['final_score'],
                    'winner': winner,
                    'penalty': result['penalty_shootout']
                })
                
                if verbose:
                    pen_str = " (pens)" if result['penalty_shootout'] else ""
                    print(f"  {round_name}: {team1} {result['final_score'][0]}-{result['final_score'][1]} {team2}{pen_str} → {winner}")
                
                next_round.append(winner)
            
            # Pair up for next round
            current_round_teams = [(next_round[i], next_round[i+1]) 
                                  for i in range(0, len(next_round), 2)]
        
        # Semi-final losers play for third place
        if len(results['semi_finals']) >= 2:
            sf1 = results['semi_finals'][0]
            sf2 = results['semi_finals'][1]
            
            loser1 = sf2['team1'] if sf1['winner'] == sf1['team1'] else sf1['team2']
            loser2 = sf2['team2'] if sf2['winner'] == sf2['team1'] else sf2['team1']
            
            t1_obj = self.teams[loser1]
            t2_obj = self.teams[loser2]
            
            result = match_simulator.simulate_match_outcome(
                t1_obj.elo, t2_obj.elo,
                is_neutral=True,
                knockout=False  # Third place match can end in draw (or we simulate ET/pens)
            )
            
            results['third_place'] = {
                'team1': loser1,
                'team2': loser2,
                'score': result['ft_score'],
                'winner': loser1 if result['winner'] == 'home' else loser2
            }
        
        # Final
        if len(current_round_teams) >= 1:
            finalists = current_round_teams[0]
            t1_obj = self.teams[finalists[0]]
            t2_obj = self.teams[finalists[1]]
            
            result = match_simulator.simulate_match_outcome(
                t1_obj.elo, t2_obj.elo,
                is_neutral=True,
                knockout=True
            )
            
            champion = finalists[0] if result['winner'] == 'home' else finalists[1]
            runner_up = finalists[1] if result['winner'] == 'home' else finalists[0]
            
            results['final'] = {
                'team1': finalists[0],
                'team2': finalists[1],
                'score': result['final_score'],
                'winner': champion,
                'penalty': result['penalty_shootout']
            }
            results['champion'] = champion
            results['runner_up'] = runner_up
            
            if verbose:
                pen_str = " (pens)" if result['penalty_shootout'] else ""
                print(f"  FINAL: {finalists[0]} {result['final_score'][0]}-{result['final_score'][1]} {finalists[1]}{pen_str} → 🏆 {champion}")
        
        return results


def load_default_teams() -> Dict[str, List[Dict]]:
    """
    Load placeholder teams for 2026 World Cup.
    In practice, this would come from teams_2026.yaml with actual qualified teams.
    """
    # Placeholder: 48 teams with realistic Elo ratings
    teams_data = [
        # Top seeds (Elo 2000+)
        ('Argentina', 2085), ('France', 2045), ('Brazil', 2020), ('England', 1995),
        ('Belgium', 1980), ('Portugal', 1975), ('Netherlands', 1960), ('Spain', 1955),
        ('Italy', 1940), ('Germany', 1935), ('Croatia', 1920), ('Uruguay', 1905),
        # Second tier (Elo 1850-2000)
        ('Colombia', 1895), ('Morocco', 1885), ('Japan', 1870), ('Senegal', 1865),
        ('USA', 1855), ('Switzerland', 1850), ('Denmark', 1845), ('Mexico', 1840),
        ('Iran', 1830), ('Korea Republic', 1825), ('Australia', 1815), ('Poland', 1810),
        ('Ukraine', 1805), ('Sweden', 1800), ('Turkey', 1795), ('Chile', 1790),
        # Third tier (Elo 1750-1850)
        ('Egypt', 1785), ('Nigeria', 1780), ('Algeria', 1775), ('Tunisia', 1770),
        ('Saudi Arabia', 1765), ('Ecuador', 1760), ('Peru', 1755), ('Paraguay', 1750),
        ('Canada', 1745), ('Costa Rica', 1740), ('Serbia', 1735), ('Czech Republic', 1730),
        ('Austria', 1725), ('Wales', 1720), ('Scotland', 1715), ('Norway', 1710),
        # Fourth tier (Elo < 1750)
        ('South Africa', 1705), ('Cameroon', 1700), ('Ghana', 1695), ('Mali', 1690),
        ('Jamaica', 1685), ('Panama', 1680), ('New Zealand', 1675), ('Qatar', 1670),
    ]
    
    # Distribute into 12 groups of 4
    config = {}
    for i in range(12):
        group_name = f'Group {chr(65+i)}'
        start_idx = i * 4
        config[group_name] = [
            {'name': teams_data[start_idx][0], 'elo': teams_data[start_idx][1], 'position': 1},
            {'name': teams_data[start_idx+1][0], 'elo': teams_data[start_idx+1][1], 'position': 2},
            {'name': teams_data[start_idx+2][0], 'elo': teams_data[start_idx+2][1], 'position': 3},
            {'name': teams_data[start_idx+3][0], 'elo': teams_data[start_idx+3][1], 'position': 4},
        ]
    
    return config


if __name__ == '__main__':
    from goal_model import GoalModel
    from match import MatchSimulator
    
    # Setup
    goal_model = GoalModel()
    goal_model.set_coefficients(beta0=0.35, beta1=0.003, beta_home=0.25)
    match_sim = MatchSimulator(goal_model)
    
    tournament = TournamentEngine()
    teams_config = load_default_teams()
    tournament.setup_groups(teams_config)
    
    print("=" * 60)
    print("2026 WORLD CUP SIMULATION")
    print("=" * 60)
    
    # Group stage
    print("\n📊 GROUP STAGE")
    print("-" * 60)
    tables = tournament.simulate_group_stage(match_sim)
    
    for group_name in sorted(tables.keys()):
        print(f"\n{group_name}:")
        print(tables[group_name][['team', 'played', 'won', 'drawn', 'lost', 'gd', 'points']].to_string(index=False))
    
    # Third place ranking
    print("\n📋 THIRD PLACE RANKING:")
    third_ranking = tournament.get_third_place_ranking(tables)
    print(third_ranking[['team', 'group', 'points', 'gd', 'gf', 'qualified']].to_string(index=False))
    
    # Round of 32
    print("\n🔥 ROUND OF 32 FIXTURES:")
    r32_fixtures = tournament.build_round_of_32(tables, third_ranking)
    for i, (t1, t2) in enumerate(r32_fixtures):
        print(f"  Match {i+1}: {t1} vs {t2}")
    
    # Knockout stage
    print("\n🏆 KNOCKOUT STAGE:")
    knockout_results = tournament.simulate_knockout_stage(r32_fixtures, match_sim, verbose=True)
    
    print("\n" + "=" * 60)
    print(f"🏆 CHAMPION: {knockout_results['champion']}")
    print(f"🥈 Runner-up: {knockout_results['runner_up']}")
    if knockout_results['third_place']:
        print(f"🥉 Third place: {knockout_results['third_place']['winner']}")
    print("=" * 60)
