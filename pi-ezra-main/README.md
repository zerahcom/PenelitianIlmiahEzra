# 🏀 NBA Predictor Pro

NBA Predictor Pro adalah aplikasi berbasis Machine Learning dan Streamlit yang digunakan untuk memprediksi probabilitas kemenangan pertandingan NBA secara real-time berdasarkan performa historis tim, statistik rolling, dan data modern NBA.

Aplikasi ini menyediakan:
- Prediksi pertandingan NBA
- Live standings NBA
- Player leaderboard
- Analisis model machine learning
- Head-to-head analysis
- Team roster & player profile
- Dokumentasi metodologi sistem

---

# 📂 Struktur Folder

```bash
Ezra/
│
├── app.py
├── prepare_data.py
├── notebook_code.py
├── PI_Ezra_Final.ipynb
│
├── Games.csv
├── latest_team_stats.csv
├── teams.csv
│
├── best_nba_model.pkl
├── scaler.pkl
│
├── requirements.txt
├── README.md
├── runtime.txt
├── packages.txt
└── .gitignore
```

---

# ⚙️ Teknologi yang Digunakan

| Teknologi | Fungsi |
|---|---|
| Python | Bahasa utama |
| Streamlit | Dashboard web |
| Scikit-learn | Machine Learning |
| NBA API | Data NBA real-time |
| Pandas | Data processing |
| NumPy | Numerical computation |
| Altair | Visualisasi data |

---

# 🚀 Instalasi

## Install Dependency

```bash
pip install -r requirements.txt
```

## Jalankan Streamlit

```bash
streamlit run app.py
```

---

# ☁️ Deploy Streamlit Cloud

File penting:
- requirements.txt
- runtime.txt
- packages.txt
