import streamlit as st
import pandas as pd
import numpy as np
import pickle
import altair as alt
from nba_api.stats.endpoints import commonteamroster, commonplayerinfo, playercareerstats, leaguestandingsv3, leagueleaders

EXCLUDED_TEAMS = [
    "World", "United", "Team Vince", "Team T-Mac", "Team Melo", 
    "Team Austin", "Stripes", "Loong - Lions", "Jerusalem B.C", "Stars", "Team vince"
]

TEAM_HISTORIES = {
    "Hawks": "Hawks didirikan pada tahun 1946 di Tri-Cities sebagai Blackhawks. Mereka memenangkan satu-satunya gelar NBA mereka pada tahun 1958 saat berada di St. Louis sebelum pindah ke Atlanta pada tahun 1968.",
    "Celtics": "Didirikan pada tahun 1946, Celtics adalah salah satu waralaba asli NBA. Mereka dikenal sebagai salah satu tim paling sukses dalam sejarah olahraga dengan 18 gelar juara NBA.",
    "Nets": "Berawal dari New Jersey Americans di liga ABA pada tahun 1967, mereka bergabung ke NBA pada tahun 1976. Setelah masa sukses di New Jersey, tim ini pindah ke Brooklyn pada tahun 2012.",
    "Hornets": "Hornets asli didirikan pada tahun 1988, kemudian pindah ke New Orleans. Waralaba Charlotte saat ini didirikan pada tahun 2004 sebagai Bobcats sebelum mengklaim kembali nama Hornets pada 2014.",
    "Bulls": "Didirikan pada tahun 1966, Bulls menjadi dinasti global pada tahun 1990-an yang dipimpin oleh Michael Jordan, memenangkan enam kejuaraan NBA dalam delapan tahun.",
    "Cavaliers": "Mulai bermain sebagai tim ekspansi pada tahun 1970. Cavaliers meraih puncak kesuksesan bersejarah mereka dengan memenangkan kejuaraan NBA pertama pada tahun 2016 setelah tertinggal 1-3.",
    "Mavericks": "Mulai bergabung di NBA pada tahun 1980. Di bawah kepemimpinan Dirk Nowitzki, Mavericks memenangkan satu-satunya kejuaraan NBA mereka pada tahun 2011 melawan Miami Heat.",
    "Nuggets": "Nuggets awalnya merupakan tim ABA yang didirikan pada tahun 1967 sebelum bergabung ke NBA pada tahun 1976. Mereka memenangkan gelar juara NBA pertama mereka pada tahun 2023 yang dipimpin Nikola Jokić.",
    "Pistons": "Tim ini awalnya bernama Fort Wayne Zollner Pistons (1941) sebelum pindah ke Detroit pada 1957. Terkenal dengan era 'Bad Boys' pada akhir 1980-an yang tangguh dalam bertahan.",
    "Warriors": "Didirikan di Philadelphia pada tahun 1946 sebelum pindah ke San Francisco. Mereka merevolusi permainan basket modern di tahun 2010-an dengan gaya tembakan tiga angka yang ikonik.",
    "Rockets": "Berawal sebagai San Diego Rockets pada tahun 1967 sebelum pindah ke Houston pada tahun 1971. Mereka memenangkan dua gelar NBA berturut-turut pada musim 1993-94 dan 1994-95.",
    "Pacers": "Mulai pada tahun 1967 sebagai anggota liga ABA dan memenangkan 3 gelar sebelum bergabung dengan NBA di tahun 1976. Mereka dikenal dengan basis penggemar fanatik dari negara bagian Indiana.",
    "Clippers": "Didirikan sebagai Buffalo Braves pada tahun 1970, kemudian pindah ke San Diego dan menjadi Clippers, sebelum akhirnya menetap di Los Angeles pada tahun 1984.",
    "Lakers": "Dimulai dari Minneapolis Lakers pada 1947, mereka memenangkan banyak gelar awal sebelum pindah ke Los Angeles pada 1960. Mereka adalah salah satu dari tim dengan gelar terbanyak (17 kali) dengan deretan legenda basket.",
    "Grizzlies": "Didirikan sebagai Vancouver Grizzlies (Kanada) pada tahun 1995 sebagai bagian dari ekspansi NBA, sebelum pindah ke Memphis pada tahun 2001. Mereka dikenal dengan identitas 'Grit and Grind'.",
    "Heat": "Memasuki NBA sebagai tim ekspansi pada tahun 1988. Heat telah menjadi tim yang sangat sukses di era modern, memenangkan 3 gelar juara berkat pemain bintang seperti Dwyane Wade dan LeBron James.",
    "Bucks": "Didirikan pada tahun 1968, Bucks memenangkan gelar pertama mereka hanya dalam musim ketiga (1971) lewat Kareem Abdul-Jabbar, dan memenangkan gelar kedua mereka 50 tahun kemudian di tahun 2021 bersama Giannis.",
    "Timberwolves": "Bergabung ke dalam liga sebagai tim ekspansi pada tahun 1989, membawa kembali NBA ke area Twin Cities setelah kepindahan Lakers di tahun 1960.",
    "Pelicans": "Awalnya merupakan New Orleans Hornets (yang pindah dari Charlotte di tahun 2002), tim ini mengganti nama menjadi Pelicans pada tahun 2013 untuk mencerminkan identitas budaya negara bagian Louisiana.",
    "Knicks": "Didirikan pada tahun 1946, Knicks adalah salah satu waralaba paling awal dalam sejarah NBA dan salah satu dari dua tim yang tidak pernah pindah kota sejak didirikan.",
    "Thunder": "Awalnya adalah Seattle SuperSonics (1967) yang legendaris, sebelum waralaba tersebut pindah ke Kota Oklahoma pada tahun 2008 dan berganti nama menjadi Thunder.",
    "Magic": "Bergabung dengan NBA sebagai tim ekspansi pada tahun 1989. Mereka menjadi populer dengan cepat pada pertengahan 1990-an berkat pemain bintang seperti Shaquille O'Neal dan Penny Hardaway.",
    "76ers": "Didirikan pada tahun 1946 sebagai Syracuse Nationals sebelum pindah ke Philadelphia di tahun 1963. Mereka memiliki sejarah panjang yang diwarnai oleh pemain dominan seperti Wilt Chamberlain dan Julius Erving.",
    "Suns": "Mulai bergabung ke dalam liga sebagai tim ekspansi pada tahun 1968. Mereka telah mencapai babak Final NBA beberapa kali dan merupakan salah satu tim tertua yang bermarkas di kota barat yang panas.",
    "Trail Blazers": "Didirikan pada tahun 1970, Blazers memenangkan gelar NBA pada tahun 1977 di musim ketujuh mereka berkat kepemimpinan Bill Walton yang ikonik.",
    "Kings": "Merupakan salah satu tim profesional tertua (berdiri 1923 sebagai Rochester Seagrams). Mereka berpindah beberapa kali (Cincinnati, Kansas City) sebelum menetap di Sacramento pada tahun 1985.",
    "Spurs": "Berawal di ABA sebagai Dallas Chaparrals, mereka pindah ke San Antonio di 1973. Mereka dikenal sebagai salah satu dinasti paling konsisten dalam olahraga di bawah asuhan pelatih Gregg Popovich.",
    "Raptors": "Tim asal Kanada yang didirikan pada tahun 1995 sebagai hasil dari dorongan ekspansi NBA ke luar Amerika. Raptors memenangkan gelar NBA bersejarah mereka di tahun 2019.",
    "Jazz": "Didirikan di New Orleans pada tahun 1974 yang tercermin dalam nama 'Jazz', sebelum pindah ke Utah pada 1979. Duet legendaris John Stockton dan Karl Malone membawa mereka sukses besar di 90-an.",
    "Wizards": "Didirikan sebagai Chicago Packers pada 1961, berpindah ke Baltimore sebagai Bullets, dan akhirnya ke Washington. Mereka memenangkan gelar pada 1978 sebelum mengganti nama menjadi Wizards di tahun 1997."
}

# Set page config MUST be the first Streamlit command
st.set_page_config(
    page_title="NBA Predictor Pro",
    page_icon=":material/sports_basketball:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for Premium & Responsive UI
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }
    .stSelectbox label {
        font-weight: 600;
        font-size: 1.1rem;
        color: #e2e8f0;
    }
    h1 {
        background: -webkit-linear-gradient(#ff512f, #dd2476);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-family: 'Inter', sans-serif;
        padding-bottom: 10px;
    }
    .metric-card {
        background-color: #1e2130;
        padding: 25px;
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
        margin-bottom: 20px;
        transition: transform 0.2s;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .metric-card:hover {
        transform: translateY(-5px);
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: 800;
        color: #fff;
    }
    .metric-label {
        font-size: 1rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 5px;
    }
    .stProgress > div > div > div > div {
        background-image: linear-gradient(to right, #f43f5e, #3b82f6);
    }
    /* Hide the top padding to make the layout tighter */
    .block-container {
        padding-top: 2rem;
    }
    /* Responsive adjustments */
    @media (max-width: 768px) {
        .metric-value { font-size: 1.8rem; }
        .metric-card { padding: 15px; }
    }
    .doc-section {
        background-color: #1e2130;
        padding: 25px;
        border-radius: 10px;
        margin-bottom: 20px;
        border-left: 4px solid #dd2476;
    }
</style>
""", unsafe_allow_html=True)

# Data Loaders
@st.cache_resource
def load_models():
    with open('best_nba_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler

@st.cache_data
def load_data():
    teams = pd.read_csv('teams.csv')
    latest_stats = pd.read_csv('latest_team_stats.csv')
    
    # Load games for history display
    games = pd.read_csv('Games.csv', low_memory=False)
    games['gameDateTimeEst'] = pd.to_datetime(games['gameDateTimeEst'])
    games = games.sort_values('gameDateTimeEst', ascending=False)
    
    return teams, latest_stats, games

@st.cache_data(ttl=86400)
def get_players(team_id):
    try:
        roster = commonteamroster.CommonTeamRoster(team_id=team_id)
        df = roster.get_data_frames()[0]
        return df[['PLAYER', 'PLAYER_ID']]
    except Exception as e:
        return pd.DataFrame()

@st.cache_data(ttl=86400)
def get_player_details(player_id):
    try:
        info = commonplayerinfo.CommonPlayerInfo(player_id=player_id).get_data_frames()[0]
        stats = playercareerstats.PlayerCareerStats(player_id=player_id).get_data_frames()[0]
        
        if not stats.empty:
            latest_stats = stats.iloc[-1]
            gp = latest_stats['GP'] if latest_stats['GP'] > 0 else 1
            pts_pg = latest_stats['PTS'] / gp
            ast_pg = latest_stats['AST'] / gp
            reb_pg = latest_stats['REB'] / gp
            season = latest_stats['SEASON_ID']
        else:
            pts_pg = ast_pg = reb_pg = 0.0
            season = "N/A"
            
        bio = {
            "name": info['DISPLAY_FIRST_LAST'].values[0] if not info.empty else "Unknown",
            "height": info['HEIGHT'].values[0] if not info.empty else "-",
            "weight": info['WEIGHT'].values[0] if not info.empty else "-",
            "country": info['COUNTRY'].values[0] if not info.empty else "-",
            "draft_year": info['DRAFT_YEAR'].values[0] if not info.empty else "-",
            "jersey": info['JERSEY'].values[0] if not info.empty else "-",
            "position": info['POSITION'].values[0] if not info.empty else "-",
            "pts": f"{pts_pg:.1f}",
            "ast": f"{ast_pg:.1f}",
            "reb": f"{reb_pg:.1f}",
            "season": season
        }
        return bio
    except Exception as e:
        return None

@st.dialog("Player Profile")
def show_player_profile(player_id):
    bio = get_player_details(player_id)
    if not bio:
        st.error("Failed to load player details.")
        return
        
    col1, col2 = st.columns([1, 2])
    with col1:
        st.image(f"https://cdn.nba.com/headshots/nba/latest/1040x760/{player_id}.png", use_container_width=True)
    with col2:
        st.markdown(f"### {bio['name']} #{bio['jersey']}")
        st.markdown(f"**Position:** {bio['position']}")
        st.markdown(f"**Height:** {bio['height']} | **Weight:** {bio['weight']} lbs")
        st.markdown(f"**Country:** {bio['country']}")
        st.markdown(f"**Draft Year:** {bio['draft_year']}")
        
    st.markdown("---")
    st.markdown(f"#### Latest Season Stats ({bio['season']})")
    
    stat_col1, stat_col2, stat_col3 = st.columns(3)
    stat_col1.metric("PTS Per Game", bio['pts'])
    stat_col2.metric("AST Per Game", bio['ast'])
    stat_col3.metric("REB Per Game", bio['reb'])

try:
    model, scaler = load_models()
    teams, latest_stats, games_df = load_data()
except Exception as e:
    st.error("Error loading models or data. Please ensure prepare_data.py has been run.")
    st.stop()

# Sidebar Navigation
st.sidebar.markdown("<h2 style='text-align: center; color: white;'>NBA Predictor Pro</h2>", unsafe_allow_html=True)
st.sidebar.markdown("---")
menu = st.sidebar.radio(
    "Navigation Menu",
    options=["Prediction Engine", "Live Standings", "Player Leaderboards", "Model Analytics", "Methodology & Docs"],
    format_func=lambda x: {
        "Prediction Engine": "🔥 Prediction Engine",
        "Live Standings": "🏆 Live Standings",
        "Player Leaderboards": "⭐ Player Leaderboards",
        "Model Analytics": "📊 Model Analytics",
        "Methodology & Docs": "📖 Methodology & Docs"
    }[x]
)

st.sidebar.markdown("---")
st.sidebar.markdown("""
<div style='color: #94a3b8; font-size: 0.85rem;'>
    <strong>Version:</strong> 2.0<br>
    <strong>Engine:</strong> Logistic Regression<br>
    <strong>Data:</strong> Modern Era (2010+)
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# MAIN CONTENT ROUTING
# ---------------------------------------------------------
if menu == "Prediction Engine":
    st.title(":material/sports_basketball: NBA Match Predictor")
    st.markdown("<p style='color: #94a3b8; margin-bottom: 30px; font-size: 1.1rem;'>Select teams to generate real-time win probabilities based on their last 10-20 games.</p>", unsafe_allow_html=True)

    # Main UI Layout - using columns that naturally stack on mobile
    st.markdown("### :material/emoji_events: Select Matchup")
    
    # Using slightly different column ratios for better responsiveness
    col1, col2 = st.columns([1, 1])
    
    # Filter teams
    available_teams = [t for t in teams['teamName'].tolist() if t.lower() not in [x.lower() for x in EXCLUDED_TEAMS]]

    with col1:
        st.markdown("<div style='background-color:#1e2130; padding:2px; border-radius:10px; border-top: 4px solid #3b82f6;'>", unsafe_allow_html=True)
        home_team = st.selectbox(":material/home: HOME TEAM", available_teams, index=available_teams.index('Celtics') if 'Celtics' in available_teams else 0, key='home')
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown("<div style='background-color:#1e2130; padding:2px; border-radius:10px; border-top: 4px solid #f43f5e;'>", unsafe_allow_html=True)
        away_team = st.selectbox(":material/flight: AWAY TEAM", available_teams, index=available_teams.index('Lakers') if 'Lakers' in available_teams else 1, key='away')
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    if home_team == away_team:
        st.warning(":material/warning: Please select different teams to compare.")
    else:
        # Feature extraction
        home_id = teams[teams['teamName'] == home_team]['teamId'].values[0]
        away_id = teams[teams['teamName'] == away_team]['teamId'].values[0]
        
        home_stats = latest_stats[latest_stats['teamId'] == home_id].iloc[0]
        away_stats = latest_stats[latest_stats['teamId'] == away_id].iloc[0]
        
        features = [
            'home_win_pct_5', 'home_win_pct_10', 'home_win_pct_20', 'home_pts_scored_10', 'home_pts_conceded_10', 'home_rest_days', 'home_streak',
            'away_win_pct_5', 'away_win_pct_10', 'away_win_pct_20', 'away_pts_scored_10', 'away_pts_conceded_10', 'away_rest_days', 'away_streak'
        ]
        
        input_data = pd.DataFrame([{
            'home_win_pct_5': home_stats['win_pct_5'],
            'home_win_pct_10': home_stats['win_pct_10'],
            'home_win_pct_20': home_stats['win_pct_20'],
            'home_pts_scored_10': home_stats['pts_scored_10'],
            'home_pts_conceded_10': home_stats['pts_conceded_10'],
            'home_rest_days': 2.0, 
            'home_streak': home_stats['streak'],

            'away_win_pct_5': away_stats['win_pct_5'],
            'away_win_pct_10': away_stats['win_pct_10'],
            'away_win_pct_20': away_stats['win_pct_20'],
            'away_pts_scored_10': away_stats['pts_scored_10'],
            'away_pts_conceded_10': away_stats['pts_conceded_10'],
            'away_rest_days': 2.0,
            'away_streak': away_stats['streak']
        }])
        
        # Predict
        input_scaled = scaler.transform(input_data[features])
        prob_home = model.predict_proba(input_scaled)[0][1]
        prob_away = 1 - prob_home
        
        # Prediction Results
        st.markdown("### :material/bar_chart: Live Match Prediction")
        
        pred_col1, pred_col2 = st.columns(2)
        
        with pred_col1:
            st.markdown(f"""
            <div class="metric-card" style="border-left: 5px solid {'#3b82f6' if prob_home > prob_away else '#475569'}">
                <div style="display: flex; align-items: center; gap: 15px; margin-bottom: 10px;">
                    <img src="https://cdn.nba.com/logos/nba/{home_id}/global/L/logo.svg" width="60" height="60">
                    <div class="metric-label">{home_team} (Home) Win %</div>
                </div>
                <div class="metric-value">{prob_home*100:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
            st.progress(float(prob_home))
            
        with pred_col2:
            st.markdown(f"""
            <div class="metric-card" style="border-left: 5px solid {'#f43f5e' if prob_away > prob_home else '#475569'}">
                <div style="display: flex; align-items: center; gap: 15px; margin-bottom: 10px;">
                    <img src="https://cdn.nba.com/logos/nba/{away_id}/global/L/logo.svg" width="60" height="60">
                    <div class="metric-label">{away_team} (Away) Win %</div>
                </div>
                <div class="metric-value">{prob_away*100:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
            st.progress(float(prob_away))

        st.markdown("---")
        
        # Team Comparison Stats
        st.markdown("### :material/trending_up: Recent Form Comparison (Last 10 Games)")
        
        stat_col1, stat_col2, stat_col3 = st.columns(3)
        
        with stat_col1:
            st.metric(label=f"Avg Points Scored", value=f"{home_stats['pts_scored_10']:.1f}", delta=f"{home_stats['pts_scored_10'] - away_stats['pts_scored_10']:.1f} vs {away_team}")
        with stat_col2:
            st.metric(label=f"Avg Points Conceded", value=f"{home_stats['pts_conceded_10']:.1f}", delta=f"{away_stats['pts_conceded_10'] - home_stats['pts_conceded_10']:.1f} vs {away_team} (lower is better)", delta_color="inverse")
        with stat_col3:
            st.metric(label=f"Current Win/Loss Streak", value=f"{int(home_stats['streak'])}", delta=f"{int(home_stats['streak'] - away_stats['streak'])} vs {away_team}")

        st.markdown("<br>", unsafe_allow_html=True)
        
        # Visualizations using Altair for beautiful charts
        st.markdown("### :material/search: Head-to-Head Statistics Analysis")
        
        viz_data = pd.DataFrame({
            'Metric': ['Win % (L10)', 'Points Scored (L10)', 'Points Conceded (L10)', 'Win % (L20)'],
            home_team: [home_stats['win_pct_10']*100, home_stats['pts_scored_10'], home_stats['pts_conceded_10'], home_stats['win_pct_20']*100],
            away_team: [away_stats['win_pct_10']*100, away_stats['pts_scored_10'], away_stats['pts_conceded_10'], away_stats['win_pct_20']*100]
        })
        
        melted_data = viz_data.melt(id_vars=['Metric'], var_name='Team', value_name='Value')
        
        chart = alt.Chart(melted_data).mark_bar(opacity=0.9, cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
            x=alt.X('Team:N', axis=alt.Axis(title=None, labels=False, ticks=False)),
            y=alt.Y('Value:Q', title=None, axis=alt.Axis(grid=False, labelColor='#94a3b8')),
            color=alt.Color('Team:N', scale=alt.Scale(domain=[home_team, away_team], range=['#3b82f6', '#f43f5e']), legend=alt.Legend(orient='bottom', title=None, labelColor='#fff', labelFontSize=12)),
            column=alt.Column('Metric:N', header=alt.Header(title=None, labelFontSize=14, labelColor='#e2e8f0', labelFontWeight='bold'))
        ).properties(
            width=180,
            height=300
        ).configure_view(
            stroke='transparent'
        ).configure_axis(
            grid=False
        )
        
        st.altair_chart(chart, use_container_width=True)
        
        st.markdown("---")
        st.markdown("### :material/history: Recent Match History")
        
        tab1, tab2, tab3 = st.tabs([f"{home_team} (Last 20)", f"{away_team} (Last 20)", "Head-to-Head"])
        
        def get_team_history(team_id, df, limit=20):
            team_games = df[(df['hometeamId'] == team_id) | (df['awayteamId'] == team_id)].head(limit)
            res = []
            for _, row in team_games.iterrows():
                is_home = row['hometeamId'] == team_id
                opponent = row['awayteamName'] if is_home else row['hometeamName']
                opp_id = row['awayteamId'] if is_home else row['hometeamId']
                team_score = row['homeScore'] if is_home else row['awayScore']
                opp_score = row['awayScore'] if is_home else row['homeScore']
                result = "W" if team_score > opp_score else "L"
                res.append({
                    "Date": row['gameDateTimeEst'].strftime('%Y-%m-%d'),
                    "OppLogo": f"https://cdn.nba.com/logos/nba/{opp_id}/global/L/logo.svg",
                    "Opponent": ("vs " if is_home else "@ ") + opponent,
                    "Result": result,
                    "Score": f"{team_score} - {opp_score}"
                })
            return pd.DataFrame(res)

        with tab1:
            home_history = get_team_history(home_id, games_df)
            st.dataframe(
                home_history, 
                use_container_width=True, 
                hide_index=True,
                column_config={"OppLogo": st.column_config.ImageColumn("Logo")}
            )
            
        with tab2:
            away_history = get_team_history(away_id, games_df)
            st.dataframe(
                away_history, 
                use_container_width=True, 
                hide_index=True,
                column_config={"OppLogo": st.column_config.ImageColumn("Logo")}
            )
            
        with tab3:
            h2h_games = games_df[((games_df['hometeamId'] == home_id) & (games_df['awayteamId'] == away_id)) | 
                              ((games_df['hometeamId'] == away_id) & (games_df['awayteamId'] == home_id))].head(20)
            res = []
            for _, row in h2h_games.iterrows():
                res.append({
                    "Date": row['gameDateTimeEst'].strftime('%Y-%m-%d'),
                    "Home Logo": f"https://cdn.nba.com/logos/nba/{row['hometeamId']}/global/L/logo.svg",
                    "Home Team": row['hometeamName'],
                    "Home Score": row['homeScore'],
                    "Away Score": row['awayScore'],
                    "Away Team": row['awayteamName'],
                    "Away Logo": f"https://cdn.nba.com/logos/nba/{row['awayteamId']}/global/L/logo.svg"
                })
            if len(res) > 0:
                st.dataframe(
                    pd.DataFrame(res), 
                    use_container_width=True, 
                    hide_index=True,
                    column_config={
                        "Home Logo": st.column_config.ImageColumn(""),
                        "Away Logo": st.column_config.ImageColumn("")
                    }
                )
            else:
                st.info("No recent head-to-head matches found.")
                
        st.markdown("---")
        st.markdown("### :material/history_edu: Sejarah Singkat Klub")
        
        hist_col1, hist_col2 = st.columns(2)
        with hist_col1:
            st.markdown(f"**{home_team}**")
            st.info(TEAM_HISTORIES.get(home_team, "Sejarah tidak tersedia untuk tim ini."))
        with hist_col2:
            st.markdown(f"**{away_team}**")
            st.info(TEAM_HISTORIES.get(away_team, "Sejarah tidak tersedia untuk tim ini."))
                
        st.markdown("---")
        st.markdown("### :material/group: Current Team Rosters")
        
        with st.expander("View Team Rosters & Player Headshots"):
            roster_col1, roster_col2 = st.columns(2)
            
            with roster_col1:
                st.markdown(f"#### {home_team} Players")
                home_players = get_players(home_id)
                if not home_players.empty:
                    cols = st.columns(3)
                    for idx, (_, p) in enumerate(home_players.iterrows()):
                        with cols[idx % 3]:
                            st.image(f"https://cdn.nba.com/headshots/nba/latest/1040x760/{p['PLAYER_ID']}.png", use_container_width=True)
                            if st.button(p['PLAYER'], key=f"h_btn_{p['PLAYER_ID']}", use_container_width=True):
                                show_player_profile(p['PLAYER_ID'])
                else:
                    st.info("Roster data unavailable.")
                    
            with roster_col2:
                st.markdown(f"#### {away_team} Players")
                away_players = get_players(away_id)
                if not away_players.empty:
                    cols = st.columns(3)
                    for idx, (_, p) in enumerate(away_players.iterrows()):
                        with cols[idx % 3]:
                            st.image(f"https://cdn.nba.com/headshots/nba/latest/1040x760/{p['PLAYER_ID']}.png", use_container_width=True)
                            if st.button(p['PLAYER'], key=f"a_btn_{p['PLAYER_ID']}", use_container_width=True):
                                show_player_profile(p['PLAYER_ID'])
                else:
                    st.info("Roster data unavailable.")

# ---------------------------------------------------------
# PAGE: LIVE STANDINGS
# ---------------------------------------------------------
elif menu == "Live Standings":
    st.markdown("## :material/trophy: Live NBA Standings")
    st.markdown("Peringkat klasemen NBA saat ini berdasarkan Wilayah Timur (Eastern) dan Barat (Western).")
    
    @st.cache_data(ttl=3600)
    def get_standings():
        try:
            standings = leaguestandingsv3.LeagueStandingsV3()
            return standings.get_data_frames()[0]
        except Exception as e:
            return pd.DataFrame()
            
    df_standings = get_standings()
    
    if not df_standings.empty:
        east = df_standings[df_standings['Conference'] == 'East'].sort_values('PlayoffRank')
        west = df_standings[df_standings['Conference'] == 'West'].sort_values('PlayoffRank')
        
        def format_standings(df):
            display_df = df[['PlayoffRank', 'TeamID', 'TeamCity', 'TeamName', 'WINS', 'LOSSES', 'WinPCT', 'L10', 'strCurrentStreak']].copy()
            display_df['Logo'] = display_df['TeamID'].apply(lambda x: f"https://cdn.nba.com/logos/nba/{x}/global/L/logo.svg")
            display_df['Team'] = display_df['TeamCity'] + " " + display_df['TeamName']
            display_df = display_df[['PlayoffRank', 'Logo', 'Team', 'WINS', 'LOSSES', 'WinPCT', 'L10', 'strCurrentStreak']]
            display_df.columns = ['Rank', 'Logo', 'Team', 'W', 'L', 'Win %', 'Last 10', 'Streak']
            return display_df
            
        tab_east, tab_west = st.tabs(["Eastern Conference", "Western Conference"])
        
        column_config = {
            "Logo": st.column_config.ImageColumn(""),
            "Rank": st.column_config.NumberColumn("Rank", format="%d"),
            "Win %": st.column_config.NumberColumn("Win %", format="%.3f")
        }
        
        with tab_east:
            st.dataframe(format_standings(east), use_container_width=True, hide_index=True, column_config=column_config)
            
        with tab_west:
            st.dataframe(format_standings(west), use_container_width=True, hide_index=True, column_config=column_config)
    else:
        st.error("Failed to load live standings from NBA API.")

# ---------------------------------------------------------
# PAGE: PLAYER LEADERBOARDS
# ---------------------------------------------------------
elif menu == "Player Leaderboards":
    st.markdown("## :material/star: Player Leaderboards")
    st.markdown("Pemain terbaik di NBA saat ini berdasarkan berbagai kategori statistik (Per Game).")
    
    @st.cache_data(ttl=3600)
    def get_league_leaders():
        try:
            leaders = leagueleaders.LeagueLeaders(per_mode48='PerGame')
            return leaders.get_data_frames()[0]
        except Exception as e:
            return pd.DataFrame()
            
    df_leaders = get_league_leaders()
    
    if not df_leaders.empty:
        categories = {
            "Points": "PTS",
            "Assists": "AST",
            "3-Pointers": "FG3M",
            "Rebounds": "REB",
            "Blocks": "BLK",
            "Steals": "STL"
        }
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        for i in range(0, 6, 3):
            cols = st.columns(3)
            for j in range(3):
                cat_name, cat_col = list(categories.items())[i+j]
                with cols[j]:
                    st.markdown(f"#### 🏆 Top 10 {cat_name}")
                    
                    top_10 = df_leaders.sort_values(by=cat_col, ascending=False).head(10).reset_index(drop=True)
                    top_10.index += 1
                    
                    display_df = top_10[['PLAYER_ID', 'PLAYER', 'TEAM', cat_col]].copy()
                    display_df['Headshot'] = display_df['PLAYER_ID'].apply(lambda x: f"https://cdn.nba.com/headshots/nba/latest/1040x760/{x}.png")
                    display_df = display_df[['Headshot', 'PLAYER', 'TEAM', cat_col]]
                    display_df.columns = ['Image', 'Player', 'Team', 'Avg']
                    
                    st.dataframe(
                        display_df, 
                        use_container_width=True, 
                        hide_index=True, 
                        column_config={
                            "Image": st.column_config.ImageColumn(""),
                            "Avg": st.column_config.NumberColumn("Avg", format="%.1f")
                        }
                    )
            st.markdown("<br>", unsafe_allow_html=True)
    else:
        st.error("Failed to load player leaderboards from NBA API.")

# ---------------------------------------------------------
# PAGE 2: MODEL ANALYTICS
# ---------------------------------------------------------
elif menu == "Model Analytics":
    st.title(":material/analytics: Model Analytics")
    st.markdown("<p style='color: #94a3b8; font-size: 1.1rem;'>Dive deep into the machine learning model that powers these predictions.</p>", unsafe_allow_html=True)
    
    st.markdown("### Model Overview")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Algorithm</div>
            <div class="metric-value" style="font-size: 1.8rem;">Logistic Regression</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Optimization Metric</div>
            <div class="metric-value" style="font-size: 1.8rem;">ROC-AUC</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Training Era</div>
            <div class="metric-value" style="font-size: 1.8rem;">2010 - Present</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Feature Importance")
    st.write("Visualizing the internal weights learned by the model. Positive weights indicate a feature increases the likelihood of a Home Win, while negative weights decrease it.")
    
    if hasattr(model, 'coef_'):
        features = [
            'Home Win % (L5)', 'Home Win % (L10)', 'Home Win % (L20)', 'Home Pts (L10)', 'Home Def (L10)', 'Home Rest', 'Home Streak',
            'Away Win % (L5)', 'Away Win % (L10)', 'Away Win % (L20)', 'Away Pts (L10)', 'Away Def (L10)', 'Away Rest', 'Away Streak'
        ]
        coefs = model.coef_[0]
        
        importance_df = pd.DataFrame({
            'Feature': features,
            'Weight': coefs,
            'Impact': ['Positive (Home Win)' if c > 0 else 'Negative (Away Win)' for c in coefs]
        })
        
        # Sort by absolute magnitude
        importance_df['Magnitude'] = importance_df['Weight'].abs()
        importance_df = importance_df.sort_values('Magnitude', ascending=False).head(10)
        
        chart = alt.Chart(importance_df).mark_bar().encode(
            x=alt.X('Weight:Q', title='Coefficient Weight'),
            y=alt.Y('Feature:N', sort='-x', title=None),
            color=alt.Color('Impact:N', scale=alt.Scale(domain=['Positive (Home Win)', 'Negative (Away Win)'], range=['#3b82f6', '#f43f5e']))
        ).properties(
            height=400
        ).configure_axis(
            labelColor='#e2e8f0',
            titleColor='#e2e8f0',
            grid=False
        ).configure_legend(
            titleColor='#fff',
            labelColor='#fff',
            orient='bottom'
        ).configure_view(
            stroke='transparent'
        )
        
        st.altair_chart(chart, use_container_width=True)
    else:
        st.info("Feature importance is not available for this model type.")

# ---------------------------------------------------------
# PAGE 3: DOCUMENTATION
# ---------------------------------------------------------
elif menu == "Methodology & Docs":
    st.title(":material/menu_book: System Documentation")
    st.markdown("<p style='color: #94a3b8; font-size: 1.1rem;'>Learn how the NBA Predictor Pro is structured and how features are engineered.</p>", unsafe_allow_html=True)
    
    st.markdown("""
    <div class="doc-section">
        <h3 style="color: white; margin-top: 0;">The Methodology</h3>
        <p style="color: #cbd5e1; line-height: 1.6;">
            The NBA Predictor Pro utilizes historical data to forecast future match outcomes. To prevent data leakage, the model relies exclusively on <b>rolling averages</b> and <b>streaks</b> computed prior to the day of the match.
        </p>
    </div>
    
    <div class="doc-section">
        <h3 style="color: white; margin-top: 0;">Feature Engineering</h3>
        <ul style="color: #cbd5e1; line-height: 1.8;">
            <li><b>Rolling Win Percentages (L5, L10, L20):</b> The proportion of games a team has won over their last 5, 10, and 20 matches. This captures short-term momentum and long-term form.</li>
            <li><b>Points Scored/Conceded (L10):</b> The offensive and defensive efficiency of a team, averaged over their last 10 games.</li>
            <li><b>Rest Days:</b> The number of days a team has rested since their last game, capped at 10 days. Fatigue plays a crucial role in the fast-paced NBA environment.</li>
            <li><b>Win/Loss Streak:</b> The current consecutive wins (positive) or consecutive losses (negative) a team is carrying into the game.</li>
        </ul>
    </div>
    
    <div class="doc-section">
        <h3 style="color: white; margin-top: 0;">Data Pipeline & Model</h3>
        <p style="color: #cbd5e1; line-height: 1.6;">
            Data is pulled from the modern era (2010-present) to ensure the model learns current basketball metas (e.g., the 3-point revolution). The features are standardized using a <code>StandardScaler</code> to ensure the <code>Logistic Regression</code> algorithm weighs them properly. The model outputs a probability between 0 and 100%, representing the likelihood of a Home Team victory.
        </p>
    </div>
    """, unsafe_allow_html=True)
