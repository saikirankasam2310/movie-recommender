# app.py
import pickle
import time
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ── Page setup
st.set_page_config(page_title="Movie Recommender", layout="wide")

# ── TMDB config
TMDB_API_KEY = "8265bd1679663a7ea12ac168da84d2e8"  # ← replace with your own key
TMDB_BASE = "https://api.themoviedb.org/3"
IMG_BASE = "https://image.tmdb.org/t/p"
IMG_SIZE = "w500"
PLACEHOLDER = "https://via.placeholder.com/500x750?text=No+Poster"

# ── Robust requests session (handles 10054 resets & rate limits)
def _session_with_retries(total=3, backoff=0.6):
    s = requests.Session()
    retry = Retry(
        total=total,
        backoff_factor=backoff,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        raise_on_status=False,
    )
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.mount("http://", HTTPAdapter(max_retries=retry))
    return s

SESSION = _session_with_retries()

# ── Cached TMDB helpers
@st.cache_data(show_spinner=False)
def tmdb_movie_by_id(movie_id: int) -> dict | None:
    try:
        r = SESSION.get(
            f"{TMDB_BASE}/movie/{movie_id}",
            params={"api_key": TMDB_API_KEY, "language": "en-US"},
            timeout=6,
        )
        return r.json() if r.status_code == 200 else None
    except requests.RequestException:
        return None

@st.cache_data(show_spinner=False)
def tmdb_search_by_title(title: str) -> dict | None:
    try:
        r = SESSION.get(
            f"{TMDB_BASE}/search/movie",
            params={"api_key": TMDB_API_KEY, "query": title, "include_adult": "false"},
            timeout=6,
        )
        data = r.json() if r.status_code == 200 else {}
        return (data.get("results") or [None])[0]
    except requests.RequestException:
        return None

def poster_url(path: str | None) -> str:
    return f"{IMG_BASE}/{IMG_SIZE}{path}" if path else PLACEHOLDER

@st.cache_data(show_spinner=False)
def get_poster(movie_id: int | None, title: str) -> str:
    # 1) try by id
    if movie_id is not None:
        data = tmdb_movie_by_id(movie_id)
        if data and data.get("poster_path"):
            return poster_url(data["poster_path"])
    # 2) fallback to search by title
    data = tmdb_search_by_title(title)
    if data and data.get("poster_path"):
        return poster_url(data["poster_path"])
    # 3) placeholder
    return PLACEHOLDER

# ── Load your files (exactly as you asked)
movies_dict = pickle.load(open("movies_new_dict.pkl", "rb"))
movies = pd.DataFrame(movies_dict)
similarity = pickle.load(open("similarity.pkl", "rb"))

# Ensure expected columns
if "movie_id" not in movies.columns and "id" in movies.columns:
    movies = movies.rename(columns={"id": "movie_id"})
if "title" not in movies.columns:
    st.error("The movies dataframe must contain a 'title' column.")
    st.stop()

# ── Recommendation logic
def recommend(title: str, k: int = 5):
    idxs = movies.index[movies["title"] == title]
    if len(idxs) == 0:
        return [], []
    idx = idxs[0]

    # sort by similarity, skip self
    distances = list(enumerate(similarity[idx]))
    distances.sort(key=lambda x: x[1], reverse=True)
    picks = distances[1 : k + 1]

    names, posters = [], []
    for j, _sim in picks:
        row = movies.iloc[j]
        name = str(row["title"])
        mid = int(row["movie_id"]) if "movie_id" in row and pd.notna(row["movie_id"]) else None
        # retry lightly around poster fetch to smooth occasional resets
        for attempt in range(2):
            url = get_poster(mid, name)
            if url != PLACEHOLDER or attempt == 1:
                break
            time.sleep(0.3)
        names.append(name)
        posters.append(url)

    # pad to exactly k
    while len(names) < k:
        names.append("Unknown")
        posters.append(PLACEHOLDER)

    return names, posters

# ── UI
st.title("🎬 Movie Recommender System")
selected = st.selectbox("Type or select a movie from the dropdown", movies["title"].values)

if st.button("Show Recommendation"):
    names, posters = recommend(selected, k=5)
    cols = st.columns(5)
    for i in range(5):
        with cols[i]:
            st.image(posters[i], use_container_width=True)
            st.caption(names[i])
