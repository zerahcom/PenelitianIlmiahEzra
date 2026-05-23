import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import pickle

def compute_streak(series):
    shifted = series.shift(1).fillna(0)
    streak = []
    curr = 0
    for val in shifted:
        if val == 1:
            if curr >= 0:
                curr += 1
            else:
                curr = 1
        else:
            if curr <= 0:
                curr -= 1
            else:
                curr = -1
        streak.append(curr)
    return pd.Series(streak, index=series.index)

def prepare_data():
    print("[*] Loading Games.csv...")
    if not os.path.exists('Games.csv'):
        print("[!] Games.csv not found!")
        return
        
    df = pd.read_csv('Games.csv', low_memory=False)
    df['gameDateTimeEst'] = pd.to_datetime(df['gameDateTimeEst'])
    df = df.sort_values('gameDateTimeEst').reset_index(drop=True)
    df['home_team_won'] = (df['homeScore'] > df['awayScore']).astype(int)

    print("[*] Engineering features...")
    home_records = df[['gameId', 'gameDateTimeEst', 'hometeamId', 'awayteamId', 'homeScore', 'awayScore', 'hometeamName']].copy()
    home_records.columns = ['gameId', 'gameDateTime', 'teamId', 'opponentId', 'teamScore', 'opponentScore', 'teamName']
    home_records['isHome'] = 1

    away_records = df[['gameId', 'gameDateTimeEst', 'awayteamId', 'hometeamId', 'awayScore', 'homeScore', 'awayteamName']].copy()
    away_records.columns = ['gameId', 'gameDateTime', 'teamId', 'opponentId', 'teamScore', 'opponentScore', 'teamName']
    away_records['isHome'] = 0

    team_games = pd.concat([home_records, away_records]).sort_values(['teamId', 'gameDateTime']).reset_index(drop=True)
    team_games['teamWon'] = (team_games['teamScore'] > team_games['opponentScore']).astype(int)

    team_games['win_pct_5'] = team_games.groupby('teamId')['teamWon'].transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
    team_games['win_pct_10'] = team_games.groupby('teamId')['teamWon'].transform(lambda x: x.shift(1).rolling(10, min_periods=1).mean())
    team_games['win_pct_20'] = team_games.groupby('teamId')['teamWon'].transform(lambda x: x.shift(1).rolling(20, min_periods=1).mean())

    team_games['pts_scored_10'] = team_games.groupby('teamId')['teamScore'].transform(lambda x: x.shift(1).rolling(10, min_periods=1).mean())
    team_games['pts_conceded_10'] = team_games.groupby('teamId')['opponentScore'].transform(lambda x: x.shift(1).rolling(10, min_periods=1).mean())

    team_games['prev_gameDateTime'] = team_games.groupby('teamId')['gameDateTime'].shift(1)
    team_games['rest_days'] = (team_games['gameDateTime'] - team_games['prev_gameDateTime']).dt.total_seconds() / (24 * 3600)
    team_games['rest_days'] = team_games['rest_days'].clip(upper=10).fillna(4)

    team_games['streak'] = team_games.groupby('teamId')['teamWon'].transform(compute_streak)

    feature_cols = ['win_pct_5', 'win_pct_10', 'win_pct_20', 'pts_scored_10', 'pts_conceded_10', 'rest_days', 'streak']

    home_features = team_games[team_games['isHome'] == 1][['gameId'] + feature_cols].rename(
        columns={col: 'home_' + col for col in feature_cols}
    )
    away_features = team_games[team_games['isHome'] == 0][['gameId'] + feature_cols].rename(
        columns={col: 'away_' + col for col in feature_cols}
    )

    df_fe = df.merge(home_features, on='gameId', how='left')
    df_fe = df_fe.merge(away_features, on='gameId', how='left')
    
    df_fe = df_fe[df_fe['gameDateTimeEst'].dt.year >= 2010].dropna(
        subset=[f'home_{c}' for c in feature_cols] + [f'away_{c}' for c in feature_cols]
    )

    print("[*] Fitting StandardScaler...")
    features = [
        'home_win_pct_5', 'home_win_pct_10', 'home_win_pct_20', 'home_pts_scored_10', 'home_pts_conceded_10', 'home_rest_days', 'home_streak',
        'away_win_pct_5', 'away_win_pct_10', 'away_win_pct_20', 'away_pts_scored_10', 'away_pts_conceded_10', 'away_rest_days', 'away_streak'
    ]
    train_df = df_fe[df_fe['gameDateTimeEst'].dt.year < 2011]
    X_train = train_df[features]
    
    scaler = StandardScaler()
    scaler.fit(X_train)
    
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    print("[+] Saved scaler.pkl")

    print("[*] Extracting latest team stats and names...")
    # Get last known stat for each team
    latest_stats = team_games.groupby('teamId').tail(1).copy()
    latest_stats.to_csv('latest_team_stats.csv', index=False)
    print("[+] Saved latest_team_stats.csv")

    # Get team list
    teams = latest_stats[['teamId', 'teamName']].drop_duplicates().sort_values('teamName')
    teams.to_csv('teams.csv', index=False)
    print("[+] Saved teams.csv")

if __name__ == "__main__":
    prepare_data()
