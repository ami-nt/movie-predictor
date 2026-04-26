# Movie Hit Predictor — Streamlit App

Predicts whether a hypothetical film will achieve `vote_average ≥ 7.0` on TMDB,
using an XGBoost classifier trained on the TMDB 5000 Movie Dataset.
Every prediction is explained with a SHAP waterfall plot.

## Folder structure

```
streamlit_app/
├── app.py
├── requirements.txt
└── datasets/
    ├── tmdb_5000_movies.csv     ← download from Kaggle
    └── tmdb_5000_credits.csv    ← download from Kaggle
```

## Step-by-step deployment to Streamlit Community Cloud (free)

### 1 — Download the dataset files
Go to https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata
Download **tmdb_5000_movies.csv** and **tmdb_5000_credits.csv**
Place both files in the `datasets/` folder.

### 2 — Push to GitHub
```bash
git init
git add .
git commit -m "Initial Streamlit app"
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

### 3 — Deploy on Streamlit Community Cloud
1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **New app**.
3. Select your GitHub repo, branch `main`, and set **Main file path** to `app.py`.
4. Click **Deploy** — it will install dependencies and launch automatically.
5. Copy the public URL and submit it via the course platform.

> The app trains the model on first load (~30 seconds). Subsequent visits use
> Streamlit's `@st.cache_resource` so the model is not retrained per user.

## Local testing

```bash
pip install -r requirements.txt
streamlit run app.py
```
