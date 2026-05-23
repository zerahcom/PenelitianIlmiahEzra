import os
import time
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


def load_data(games_path="Games.csv"):
    """
    Memuat dan mengurutkan dataset secara kronologis.
    Mendukung pengunduhan otomatis via kagglehub jika file lokal tidak ditemukan.
    """
    if not os.path.exists(games_path):
        print("[!] File Games.csv tidak ditemukan secara lokal.")
        print("[*] Menghubungi kagglehub untuk mengunduh dataset secara otomatis...")
        try:
            import kagglehub
            dataset_path = kagglehub.dataset_download("eoinamoore/historical-nba-data-and-player-box-scores")
            games_path = os.path.join(dataset_path, "Games.csv")
            print(f"[+] Dataset berhasil diunduh ke: {games_path}")
        except ImportError:
            raise ImportError("Kagglehub tidak terinstall. Silakan jalankan 'pip install kagglehub' terlebih dahulu.")

    print(f"[*] Memuat data dari: {games_path}...")
    df = pd.read_csv(games_path, low_memory=False)

    # Konversi waktu dan urutkan secara kronologis (wajib untuk data beruntun/time-series)
    df['gameDateTimeEst'] = pd.to_datetime(df['gameDateTimeEst'])
    df = df.sort_values('gameDateTimeEst').reset_index(drop=True)

    # Target: 1 jika Home Team menang, 0 jika kalah
    df['home_team_won'] = (df['homeScore'] > df['awayScore']).astype(int)

    print(f"[+] Berhasil memuat {len(df)} pertandingan.")
    return df


def compute_streak(series):
    """
    Menghitung rekor kemenangan/kekalahan berurutan (streak) untuk suatu tim.
    Output bernilai positif untuk win streak, dan negatif untuk loss streak.
    Nilai di-shift 1 agar tidak membocorkan pertandingan hari ini.
    """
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


def engineer_features(games_df):
    """
    Melakukan Feature Engineering menggunakan rolling window pada data longitudinal tim
    untuk menghindari kebocoran data (data leakage) dan mensimulasikan kondisi sebelum pertandingan.
    """
    print("[*] Memulai proses Feature Engineering...")
    start_fe = time.time()

    # Membuat format panjang (long format) per tim
    home_records = games_df[['gameId', 'gameDateTimeEst', 'hometeamId', 'awayteamId', 'homeScore', 'awayScore']].copy()
    home_records.columns = ['gameId', 'gameDateTime', 'teamId', 'opponentId', 'teamScore', 'opponentScore']
    home_records['isHome'] = 1

    away_records = games_df[['gameId', 'gameDateTimeEst', 'awayteamId', 'hometeamId', 'awayScore', 'homeScore']].copy()
    away_records.columns = ['gameId', 'gameDateTime', 'teamId', 'opponentId', 'teamScore', 'opponentScore']
    away_records['isHome'] = 0

    team_games = pd.concat([home_records, away_records]).sort_values(['teamId', 'gameDateTime']).reset_index(drop=True)
    team_games['teamWon'] = (team_games['teamScore'] > team_games['opponentScore']).astype(int)

    # 1. Rolling Win Percentage (5, 10, 20 pertandingan sebelumnya)
    print("    -> Menghitung rolling win percentage...")
    team_games['win_pct_5'] = team_games.groupby('teamId')['teamWon'].transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
    team_games['win_pct_10'] = team_games.groupby('teamId')['teamWon'].transform(lambda x: x.shift(1).rolling(10, min_periods=1).mean())
    team_games['win_pct_20'] = team_games.groupby('teamId')['teamWon'].transform(lambda x: x.shift(1).rolling(20, min_periods=1).mean())

    # 2. Rolling Average Points Scored & Conceded (last 10 games)
    print("    -> Menghitung rolling poin dicetak & kemasukan...")
    team_games['pts_scored_10'] = team_games.groupby('teamId')['teamScore'].transform(lambda x: x.shift(1).rolling(10, min_periods=1).mean())
    team_games['pts_conceded_10'] = team_games.groupby('teamId')['opponentScore'].transform(lambda x: x.shift(1).rolling(10, min_periods=1).mean())

    # 3. Rest Days (Jumlah hari istirahat sejak pertandingan sebelumnya)
    print("    -> Menghitung tingkat kelelahan tim (rest days)...")
    team_games['prev_gameDateTime'] = team_games.groupby('teamId')['gameDateTime'].shift(1)
    team_games['rest_days'] = (team_games['gameDateTime'] - team_games['prev_gameDateTime']).dt.total_seconds() / (24 * 3600)
    team_games['rest_days'] = team_games['rest_days'].clip(upper=10).fillna(4)

    # 4. Current Win/Loss Streak
    print("    -> Menghitung tren menang/kalah beruntun (streak)...")
    team_games['streak'] = team_games.groupby('teamId')['teamWon'].transform(compute_streak)

    # Menggabungkan kembali fitur ke dataframe utama pertandingan
    feature_cols = ['win_pct_5', 'win_pct_10', 'win_pct_20', 'pts_scored_10', 'pts_conceded_10', 'rest_days', 'streak']

    home_features = team_games[team_games['isHome'] == 1][['gameId'] + feature_cols].rename(
        columns={col: 'home_' + col for col in feature_cols}
    )
    away_features = team_games[team_games['isHome'] == 0][['gameId'] + feature_cols].rename(
        columns={col: 'away_' + col for col in feature_cols}
    )

    games_df_fe = games_df.merge(home_features, on='gameId', how='left')
    games_df_fe = games_df_fe.merge(away_features, on='gameId', how='left')

    # Filter untuk era modern (tahun >= 2010) agar model relevan untuk saat ini
    # Serta menghapus baris awal yang bernilai NaN karena tidak punya riwayat game yang cukup
    games_df_fe = games_df_fe[games_df_fe['gameDateTimeEst'].dt.year >= 2010].dropna(
        subset=[f'home_{c}' for c in feature_cols] + [f'away_{c}' for c in feature_cols]
    )

    print(f"[+] Feature Engineering selesai dalam {time.time() - start_fe:.2f} detik.")
    print(f"[+] Jumlah baris game setelah filter era basket modern: {len(games_df_fe)}")
    return games_df_fe, team_games


def train_and_evaluate(df):
    """
    Membagi data secara kronologis, melatih, mengevaluasi, dan membandingkan model.
    """
    features = [
        'home_win_pct_5', 'home_win_pct_10', 'home_win_pct_20', 'home_pts_scored_10', 'home_pts_conceded_10', 'home_rest_days', 'home_streak',
        'away_win_pct_5', 'away_win_pct_10', 'away_win_pct_20', 'away_pts_scored_10', 'away_pts_conceded_10', 'away_rest_days', 'away_streak'
    ]
    target = 'home_team_won'

    # Chronological Split (Training < 2023, Testing >= 2023)
    train_df = df[df['gameDateTimeEst'].dt.year < 2011]
    test_df = df[df['gameDateTimeEst'].dt.year >= 2011]

    X_train, y_train = train_df[features], train_df[target]
    X_test, y_test = test_df[features], test_df[target]

    print(f"\n[*] Ukuran dataset:")
    print(f"    - Training Set : {X_train.shape[0]} pertandingan (< 2023)")
    print(f"    - Testing Set  : {X_test.shape[0]} pertandingan (>= 2023)")

    # Standardisasi Penskalaan Fitur
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Definisikan Model
    models = {
        "Logistic Regression": {
            "model": LogisticRegression(max_iter=1000, random_state=42),
            "use_scaled": True
        },
        "Random Forest": {
            "model": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
            "use_scaled": False
        },
        "XGBoost": {
            "model": XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.05, random_state=42, eval_metric='logloss'),
            "use_scaled": False
        }
    }

    # Hasil Metrik
    results = {}
    print("\n[*] Memulai Training dan Evaluasi Model...")

    for name, info in models.items():
        model = info["model"]
        X_tr = X_train_scaled if info["use_scaled"] else X_train
        X_te = X_test_scaled if info["use_scaled"] else X_test

        model.fit(X_tr, y_train)
        preds = model.predict(X_te)
        probs = model.predict_proba(X_te)[:, 1]

        acc = accuracy_score(y_test, preds)
        auc = roc_auc_score(y_test, probs)

        results[name] = {"Accuracy": acc, "ROC-AUC": auc, "ModelObj": model, "ScalerObj": scaler, "Features": features}
        print(f"    -> {name} | Test Accuracy: {acc:.4f} | ROC-AUC: {auc:.4f}")

    print("\n[+] Evaluasi Selesai.")
    return results


# Jalankan pipeline
games_df = load_data("Games.csv")
df_engineered, team_games = engineer_features(games_df)
metrics = train_and_evaluate(df_engineered)

# Buat DataFrame perbandingan hasil
metrics_df = pd.DataFrame({
    name: {"Akurasi": info["Accuracy"], "ROC-AUC": info["ROC-AUC"]}
    for name, info in metrics.items()
}).T

display(metrics_df)

# Visualisasi Confusion Matrix untuk Logistic Regression
best_model_info = metrics["Logistic Regression"]
best_model = best_model_info["ModelObj"]
scaler = best_model_info["ScalerObj"]
features = best_model_info["Features"]

# Lakukan kembali prediksi untuk matriks kebingungan
test_df = df_engineered[df_engineered['gameDateTimeEst'].dt.year >= 2023]
X_test = test_df[features]
y_test = test_df['home_team_won']
X_test_scaled = scaler.transform(X_test)

preds = best_model.predict(X_test_scaled)
cm = confusion_matrix(y_test, preds)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Kalah (0)', 'Menang (1)'],
            yticklabels=['Kalah (0)', 'Menang (1)'])
plt.title('Confusion Matrix - Logistic Regression')
plt.ylabel('Kenyataan (Actual)')
plt.xlabel('Prediksi Model')
plt.show()


import pickle

# Identifikasi model terbaik berdasarkan ROC-AUC
best_model_name = max(metrics, key=lambda name: metrics[name]['ROC-AUC'])
best_model_info = metrics[best_model_name]
best_model_object = best_model_info['ModelObj']

# Simpan model terbaik
model_filename = 'best_nba_model.pkl'
with open(model_filename, 'wb') as file:
    pickle.dump(best_model_object, file)

print(f"Model terbaik '{best_model_name}' berhasil disimpan ke: {model_filename}")

def prediksi_pertandingan(home_team, away_team):
    """
    Fungsi interaktif untuk memprediksi probabilitas kemenangan tim NBA.
    """
    # Dapatkan ID Tim berdasarkan nama
    matching_home = games_df[games_df['hometeamName'].str.lower().str.contains(home_team.lower())]['hometeamId'].unique()
    matching_away = games_df[games_df['awayteamName'].str.lower().str.contains(away_team.lower())]['awayteamId'].unique()

    if len(matching_home) == 0:
        return f"Tim tuan rumah '{home_team}' tidak ditemukan."
    if len(matching_away) == 0:
        return f"Tim lawan '{away_team}' tidak ditemukan."

    home_id = matching_home[0]
    away_id = matching_away[0]

    # Ambil baris game terakhir per tim untuk mengekstrak rolling features terbarunya
    last_home_stats = team_games[team_games['teamId'] == home_id].tail(1)
    last_away_stats = team_games[team_games['teamId'] == away_id].tail(1)

    if len(last_home_stats) == 0 or len(last_away_stats) == 0:
        return "Gagal mendapatkan statistik historis terbaru untuk salah satu tim."

    # Buat baris fitur input baru untuk prediksi
    input_data = pd.DataFrame([{
        'home_win_pct_5': last_home_stats['win_pct_5'].values[0],
        'home_win_pct_10': last_home_stats['win_pct_10'].values[0],
        'home_win_pct_20': last_home_stats['win_pct_20'].values[0],
        'home_pts_scored_10': last_home_stats['pts_scored_10'].values[0],
        'home_pts_conceded_10': last_home_stats['pts_conceded_10'].values[0],
        'home_rest_days': 2.0, # Rata-rata hari istirahat reguler
        'home_streak': last_home_stats['streak'].values[0],

        'away_win_pct_5': last_away_stats['win_pct_5'].values[0],
        'away_win_pct_10': last_away_stats['win_pct_10'].values[0],
        'away_win_pct_20': last_away_stats['win_pct_20'].values[0],
        'away_pts_scored_10': last_away_stats['pts_scored_10'].values[0],
        'away_pts_conceded_10': last_away_stats['pts_conceded_10'].values[0],
        'away_rest_days': 2.0,
        'away_streak': last_away_stats['streak'].values[0]
    }])

    # Penskalaan dan Prediksi
    input_scaled = scaler.transform(input_data[features])
    prob_home_win = best_model.predict_proba(input_scaled)[0][1]

    home_name = games_df[games_df['hometeamId'] == home_id]['hometeamName'].values[0]
    away_name = games_df[games_df['awayteamId'] == away_id]['awayteamName'].values[0]

    print("=" * 65)
    print(f"🏀 PREDIKSI PERTANDINGAN NBA: {away_name.upper()} vs {home_name.upper()} 🏀")
    print("=" * 65)
    print(f"Probabilitas {home_name} (Tuan Rumah) Menang : {prob_home_win*100:.2f}%")
    print(f"Probabilitas {away_name} (Tamu) Menang       : {(1-prob_home_win)*100:.2f}%")

    if prob_home_win > 0.50:
        print(f"\nHasil Rekomendasi: Prediksi Kemenangan untuk {home_name}! ✅")
    else:
        print(f"\nHasil Rekomendasi: Prediksi Kemenangan untuk {away_name}! ✅")
    print("=" * 65)

# Coba uji coba utilitas
prediksi_pertandingan("Bulls", "Celtics")
