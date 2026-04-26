import ast
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, MultiLabelBinarizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectFromModel
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
RANDOM_STATE = 42

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Movie Hit Predictor",
    page_icon="🎬",
    layout="wide",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f8f9fa; }
    .block-container { padding-top: 2rem; }
    .metric-box {
        background: white;
        border-radius: 12px;
        padding: 1.4rem 1.8rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        text-align: center;
    }
    .prob-number {
        font-size: 3.2rem;
        font-weight: 700;
        line-height: 1.1;
    }
    .prob-label {
        font-size: 0.9rem;
        color: #666;
        margin-top: 0.3rem;
    }
    .verdict {
        font-size: 1.2rem;
        font-weight: 600;
        margin-top: 0.6rem;
    }
    .section-header {
        font-size: 1.1rem;
        font-weight: 700;
        color: #1A3A5C;
        border-left: 4px solid #1A3A5C;
        padding-left: 0.6rem;
        margin-bottom: 0.8rem;
    }
    .info-box {
        background: #E8F0F7;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        font-size: 0.85rem;
        color: #333;
    }
    .stButton>button {
        background-color: #1A3A5C;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 2rem;
        font-size: 1rem;
        font-weight: 600;
        width: 100%;
    }
    .stButton>button:hover {
        background-color: #2a5a8c;
    }
</style>
""", unsafe_allow_html=True)


# ── Data helpers ─────────────────────────────────────────────────────────────
def safe_eval(x):
    try:
        return ast.literal_eval(x)
    except:
        return []

def get_names(x):
    return [d.get("name") for d in safe_eval(x) if d.get("name")]

def get_director(x):
    for d in safe_eval(x):
        if d.get("job") == "Director":
            return d.get("name")
    return "Unknown"


# ── Model training (cached so it only runs once per session) ─────────────────
@st.cache_resource(show_spinner="Training model on TMDB dataset…")
def load_model():
    try:
        movies  = pd.read_csv("datasets/tmdb_5000_movies.csv")
        credits = pd.read_csv("datasets/tmdb_5000_credits.csv")
    except FileNotFoundError:
        st.error(
            "Dataset files not found. Place `tmdb_5000_movies.csv` and "
            "`tmdb_5000_credits.csv` in the `datasets/` folder."
        )
        st.stop()

    credits.rename(columns={"movie_id": "id"}, inplace=True)
    df = movies.merge(credits, on="id")

    df["target"] = (df["vote_average"] >= 7.0).astype(int)

    df["genres_list"]   = df["genres"].apply(get_names)
    df["keywords_list"] = df["keywords"].apply(get_names)
    df["cast_size"]     = df["cast"].apply(lambda x: len(safe_eval(x)))
    df["release_date"]  = pd.to_datetime(df["release_date"], errors="coerce")
    df["release_year"]  = df["release_date"].dt.year.fillna(0).astype(int)
    df["release_month"] = df["release_date"].dt.month.fillna(0).astype(int)
    df["genre_count"]   = df["genres_list"].apply(len)
    df["keyword_count"] = df["keywords_list"].apply(len)

    df["budget"]  = pd.to_numeric(df["budget"],  errors="coerce").fillna(0)
    df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce").fillna(0)
    df["log_budget"]  = np.log1p(df["budget"])
    df["log_revenue"] = np.log1p(df["revenue"])
    ratio = np.where(df["revenue"] > 0, df["budget"] / (df["revenue"] + 1), 0)
    df["budget_revenue_ratio"] = np.log1p(ratio)
    df["runtime"] = pd.to_numeric(df["runtime"], errors="coerce")
    df["runtime"].fillna(df["runtime"].median(), inplace=True)

    # Genre dummies
    mlb_g = MultiLabelBinarizer()
    genre_dummies = pd.DataFrame(
        mlb_g.fit_transform(df["genres_list"]),
        columns=[f"genre_{g.replace(' ', '_')}" for g in mlb_g.classes_]
    )
    all_genres = list(mlb_g.classes_)

    # Keyword dummies (top 20)
    top_kw = (
        pd.Series(kw for kws in df["keywords_list"] for kw in kws)
        .value_counts().head(20).index
    )
    df["keywords_top"] = df["keywords_list"].apply(
        lambda x: [k for k in x if k in top_kw]
    )
    mlb_k = MultiLabelBinarizer(classes=top_kw)
    kw_dummies = pd.DataFrame(
        mlb_k.fit_transform(df["keywords_top"]),
        columns=[f"kw_{k.replace(' ', '_')}" for k in top_kw]
    )

    feat_cols = [
        "log_budget", "log_revenue", "popularity", "vote_count",
        "budget_revenue_ratio", "release_year", "release_month",
        "cast_size", "genre_count", "keyword_count", "runtime"
    ]
    all_num_cols = feat_cols + list(genre_dummies.columns) + list(kw_dummies.columns)

    df_model = pd.concat([
        df[feat_cols + ["target"]].reset_index(drop=True),
        genre_dummies, kw_dummies
    ], axis=1).fillna(0)

    X = df_model.drop(columns=["target"])
    y = df_model["target"].values

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, all_num_cols)
    ])
    l1_selector = SelectFromModel(
        LogisticRegression(
            penalty="l1", C=0.1, solver="liblinear",
            class_weight="balanced", max_iter=1000,
            random_state=RANDOM_STATE
        )
    )

    neg, pos  = np.bincount(y_train)
    scale_pos = neg / pos

    preprocess_pipe = Pipeline([
        ("preprocessor",     preprocessor),
        ("feature_selection", l1_selector),
    ])
    X_tr_proc = preprocess_pipe.fit_transform(X_train, y_train)

    support_mask          = preprocess_pipe.named_steps["feature_selection"].get_support()
    selected_feature_names = np.array(all_num_cols)[support_mask].tolist()

    xgb = XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        subsample=1.0,
        colsample_bytree=0.8,
        min_child_weight=1,
        gamma=0.1,
        scale_pos_weight=scale_pos,
        random_state=RANDOM_STATE,
        eval_metric="logloss",
        verbosity=0,
    )
    xgb.fit(X_tr_proc, y_train)

    explainer   = shap.TreeExplainer(xgb)

    return {
        "preprocess_pipe":        preprocess_pipe,
        "xgb":                    xgb,
        "explainer":              explainer,
        "selected_feature_names": selected_feature_names,
        "all_num_cols":           all_num_cols,
        "all_genres":             all_genres,
        "genre_cols":             list(genre_dummies.columns),
        "kw_cols":                list(kw_dummies.columns),
        "feat_cols":              feat_cols,
        "scale_pos":              scale_pos,
    }


# ── Build feature vector from user inputs ────────────────────────────────────
def build_feature_vector(model_data, budget_usd, genres_selected,
                         runtime_min, release_year, release_month,
                         vote_count_est, popularity_est):
    feat_cols  = model_data["feat_cols"]
    genre_cols = model_data["genre_cols"]
    kw_cols    = model_data["kw_cols"]
    all_cols   = model_data["all_num_cols"]

    row = {c: 0.0 for c in all_cols}

    row["log_budget"]          = np.log1p(budget_usd)
    row["log_revenue"]         = np.log1p(budget_usd * 2.5)   # heuristic estimate
    row["budget_revenue_ratio"] = np.log1p(0.4)                # heuristic
    row["popularity"]          = float(popularity_est)
    row["vote_count"]          = float(vote_count_est)
    row["release_year"]        = float(release_year)
    row["release_month"]       = float(release_month)
    row["cast_size"]           = 20.0                           # typical feature
    row["genre_count"]         = float(len(genres_selected))
    row["keyword_count"]       = 5.0
    row["runtime"]             = float(runtime_min)

    for g in genres_selected:
        col = f"genre_{g.replace(' ', '_')}"
        if col in row:
            row[col] = 1.0

    return pd.DataFrame([row], columns=all_cols)


# ── SHAP waterfall ────────────────────────────────────────────────────────────
def plot_shap_waterfall(explainer, X_processed_df, max_display=12):
    sv = explainer(X_processed_df)
    fig, ax = plt.subplots(figsize=(9, 5))
    plt.sca(ax)
    shap.waterfall_plot(sv[0], max_display=max_display, show=False)
    plt.title("SHAP Waterfall — Feature Contributions to This Prediction",
              fontsize=11, pad=10)
    plt.tight_layout()
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
#  UI
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("# 🎬 Movie Hit Predictor")
st.markdown(
    "Enter hypothetical movie details below to estimate the probability "
    "that it achieves a **vote_average ≥ 7.0** on TMDB. "
    "The model explains every prediction using SHAP."
)
st.divider()

model_data = load_model()

# ── Two-column layout ─────────────────────────────────────────────────────────
col_left, col_right = st.columns([1, 1.4], gap="large")

with col_left:
    st.markdown('<div class="section-header">Movie Details</div>', unsafe_allow_html=True)

    budget_m = st.slider(
        "Production Budget (USD millions)",
        min_value=0, max_value=300, value=30, step=5,
        help="The film's total production budget in millions of USD."
    )
    budget_usd = budget_m * 1_000_000

    genres_selected = st.multiselect(
        "Genres",
        options=model_data["all_genres"],
        default=["Drama"],
        help="Select one or more genres."
    )

    runtime_min = st.slider(
        "Runtime (minutes)",
        min_value=60, max_value=210, value=110, step=5
    )

    col_y, col_m = st.columns(2)
    with col_y:
        release_year = st.selectbox(
            "Release Year",
            options=list(range(2024, 1969, -1)),
            index=0
        )
    with col_m:
        release_month = st.selectbox(
            "Release Month",
            options=list(range(1, 13)),
            format_func=lambda x: [
                "Jan","Feb","Mar","Apr","May","Jun",
                "Jul","Aug","Sep","Oct","Nov","Dec"
            ][x-1],
            index=5
        )

    st.markdown("**Audience Signals** *(estimate)*")
    col_vc, col_pop = st.columns(2)
    with col_vc:
        vote_count_est = st.number_input(
            "Expected Vote Count",
            min_value=0, max_value=20000, value=500, step=100,
            help="Estimated number of TMDB audience votes."
        )
    with col_pop:
        popularity_est = st.number_input(
            "Popularity Score",
            min_value=0.0, max_value=300.0, value=15.0, step=1.0,
            help="TMDB popularity score (higher = wider reach)."
        )

    st.markdown("")
    predict_btn = st.button("Predict")

with col_right:
    st.markdown('<div class="section-header">Prediction & Explanation</div>',
                unsafe_allow_html=True)

    if predict_btn:
        with st.spinner("Running prediction…"):
            X_input = build_feature_vector(
                model_data, budget_usd, genres_selected,
                runtime_min, release_year, release_month,
                vote_count_est, popularity_est
            )

            X_proc = model_data["preprocess_pipe"].transform(X_input)
            feat_names = model_data["selected_feature_names"]
            X_proc_df  = pd.DataFrame(X_proc, columns=feat_names)

            proba = model_data["xgb"].predict_proba(X_proc)[:, 1][0]
            label = model_data["xgb"].predict(X_proc)[0]

        # ── Probability gauge ──────────────────────────────────────────────
        pct   = proba * 100
        color = "#28a745" if pct >= 60 else ("#fd7e14" if pct >= 40 else "#dc3545")
        verdict = "✅ Likely a Hit" if pct >= 60 else ("⚠️ Uncertain" if pct >= 40 else "❌ Unlikely to be a Hit")

        st.markdown(f"""
        <div class="metric-box">
            <div class="prob-number" style="color:{color}">{pct:.1f}%</div>
            <div class="prob-label">Probability of achieving vote_average ≥ 7.0</div>
            <div class="verdict" style="color:{color}">{verdict}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("")

        # ── Key feature values fed in ──────────────────────────────────────
        with st.expander("Feature values used for this prediction", expanded=False):
            display_df = pd.DataFrame({
                "Feature":      ["Budget",         "Genres",                        "Runtime",          "Release",                    "Est. Vote Count",   "Est. Popularity"],
                "Value":        [f"USD {budget_m}M", ", ".join(genres_selected) or "None", f"{runtime_min} min", f"{release_year}/{release_month:02d}", str(vote_count_est), str(popularity_est)],
            })
            st.dataframe(display_df, use_container_width=True, hide_index=True)

        # ── SHAP waterfall ─────────────────────────────────────────────────
        st.markdown("**Why did the model make this prediction?**")
        st.markdown(
            '<div class="info-box">Each bar shows how much a feature pushed the prediction '
            'toward <b>Hit</b> (red, rightward) or <b>Not a Hit</b> (blue, leftward). '
            'Longer bars = bigger influence.</div>',
            unsafe_allow_html=True
        )
        st.markdown("")

        fig = plot_shap_waterfall(model_data["explainer"], X_proc_df)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        # ── Plain-language summary ─────────────────────────────────────────
        sv      = model_data["explainer"](X_proc_df)
        shap_v  = sv[0].values
        top_pos = feat_names[np.argmax(shap_v)]
        top_neg = feat_names[np.argmin(shap_v)]

        st.markdown("**Plain-language summary**")
        st.info(
            f"The model's strongest reason to predict **{'a Hit' if label==1 else 'not a Hit'}** "
            f"is **{top_pos.replace('_', ' ')}** (biggest push {'toward' if shap_v.max()>0 else 'away from'} Hit). "
            f"The feature pulling most in the opposite direction is "
            f"**{top_neg.replace('_', ' ')}**."
        )

    else:
        st.markdown(
            '<div class="info-box" style="padding:2rem; text-align:center;">'
            '👈  Fill in the movie details on the left and click <b>Predict</b>.'
            '</div>',
            unsafe_allow_html=True
        )

st.divider()
st.markdown(
    "<small>Model: XGBoost · Dataset: TMDB 5000 · "
    "Interpretability: SHAP TreeExplainer · "
    "Threshold: vote_average ≥ 7.0 · "
    "Team: Amangeldi Amina · Aitzhanov Sultan · Agadil Nurtileu</small>",
    unsafe_allow_html=True
)
