"""
STEM Course Recommender (MSU-style sample)

This app recommends courses for STEM students by college/major.
I generated a synthetic but realistic dataset of ~224 courses across Engineering and Natural Science.
Scoring mixes TF-IDF similarity on Title/Description/Tags + simple rules (difficulty, prereqs, interest overlap).
"""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Set
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import altair as alt

st.set_page_config(page_title="STEM Course Recommender", page_icon="🎓", layout="wide")
st.title("🎓 STEM Course Recommender (MSU-style)")
st.caption("Pick your college & major, list completed courses and interests, then get personalized recommendations.")

DATA_PATH = Path(__file__).parent / "courses.csv"
DIFF_MAP = {"Beginner": 1, "Intermediate": 2, "Advanced": 3}

@st.cache_data
def load_courses(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Clean + helper cols
    df = df.fillna("")
    df["text"] = (df["Title"] + " " + df["Description"] + " " + df["Tags"]).str.lower()
    df["DiffNum"] = df["Difficulty"].map(lambda s: DIFF_MAP.get(str(s).strip(), 2))
    return df

def parse_list_field(s: str) -> List[str]:
    return [x.strip() for x in str(s).split(",") if x.strip()]

def prereqs_met(prereq_str: str, finished: Set[str]) -> bool:
    reqs = set(parse_list_field(prereq_str))
    return reqs.issubset(finished)

df = load_courses(DATA_PATH)

# -------- Sidebar controls --------
college = st.sidebar.selectbox("College", sorted(df["College"].unique().tolist()))
majors = sorted(df[df["College"] == college]["Major"].unique().tolist())
major = st.sidebar.selectbox("Major", majors)

subset = df[(df["College"] == college) & (df["Major"] == major)].copy()

completed = st.sidebar.multiselect("Courses you've finished", options=subset["CourseID"].tolist())
interests = st.sidebar.text_area("What are you interested in next?", placeholder="e.g. machine learning, thermodynamics, statistics")
preferred_level = st.sidebar.select_slider("Preferred difficulty", ["Beginner", "Intermediate", "Advanced"], value="Intermediate")
allow_advanced = st.sidebar.checkbox("Allow suggesting Advanced even if prereqs missing", value=False)
top_n = st.sidebar.slider("How many recommendations?", 5, 20, 10)

# -------- Recommender --------
def recommend(df_major: pd.DataFrame, taken_ids: List[str], interests_text: str,
              preferred_diff: str, allow_adv: bool, k: int) -> pd.DataFrame:
    user_doc = (interests_text or "").lower().strip()
    boosted = " ".join([user_doc] * 3) if user_doc else ""
    corpus = df_major["text"].tolist() + [boosted if boosted else ""]

    vect = TfidfVectorizer(ngram_range=(1,2), stop_words="english", min_df=1)
    X = vect.fit_transform(corpus)
    user_vec = X[-1]
    course_vecs = X[:-1]
    sim = cosine_similarity(course_vecs, user_vec).ravel()

    out = df_major.copy()
    out["base_sim"] = sim

    pref_num = DIFF_MAP.get(preferred_diff, 2)
    out["diff_penalty"] = 1 - 0.2 * np.abs(out["DiffNum"] - pref_num)

    has_prereqs = ~out["Prereqs"].eq("")
    met = out["Prereqs"].apply(lambda s: prereqs_met(s, set(taken_ids)))
    out["prereq_penalty"] = np.where(~has_prereqs | met | allow_adv, 1.0, 0.85)

    interest_tokens = {w.strip().lower() for w in user_doc.split(",") if w.strip()}
    def tag_bonus(tag_str: str) -> float:
        tags = {t.strip().lower() for t in tag_str.split(",") if t.strip()}
        inter = len(tags & interest_tokens)
        return min(0.05 * inter, 0.15)
    out["tag_bonus"] = out["Tags"].apply(tag_bonus)

    out["score"] = (out["base_sim"] * 0.75 + out["tag_bonus"]) * out["diff_penalty"] * out["prereq_penalty"]
    out = out[~out["CourseID"].isin(taken_ids)]

    def explain(row) -> str:
        bits = []
        if row["tag_bonus"] > 0: bits.append("matches your interests")
        if row["diff_penalty"] < 1: bits.append("harder/easier than your preference")
        if row["prereq_penalty"] < 1: bits.append("missing prereqs")
        return ", ".join(bits) or "good overall match"

    out["Why"] = out.apply(explain, axis=1)
    out = out.sort_values("score", ascending=False).head(k)
    return out[["CourseID","Title","Difficulty","Tags","Prereqs","score","Why"]]

# -------- Run --------
if st.sidebar.button("Get Recommendations"):
    if not interests:
        st.warning("Please enter your interests first.")
    else:
        recs = recommend(subset, completed, interests, preferred_level, allow_advanced, top_n)

        st.subheader("Recommended Courses")
        st.dataframe(recs.style.format({"score": "{:.3f}"}), use_container_width=True)

        st.write("**Match score (higher is better)**")
        bar = (
            alt.Chart(recs.assign(score_round=recs["score"].round(3)))
            .mark_bar()
            .encode(
                x=alt.X("score_round:Q", title="Score"),
                y=alt.Y("Title:N", sort="-x", title=""),
                color="Difficulty:N",
                tooltip=["CourseID","Title","Difficulty","score_round","Why"]
            )
            .properties(height=320)
        )
        st.altair_chart(bar, use_container_width=True)

        csv = recs.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download recommendations (CSV)", csv, "stem_recommendations.csv", "text/csv")

st.caption("Scoring = TF-IDF(similarity) × penalties/bonuses (difficulty, prereqs, interest tags). Data is synthetic MSU-style STEM.")
