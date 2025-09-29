# 🎓 STEM Course Recommender (MSU-style)

This project is a Streamlit app that recommends STEM courses by **college** and **major** using a synthetic MSU-style dataset (~224 courses).
It personalizes suggestions from your interests and completed courses, and explains *why* each course is recommended.

## Features
- Filter by **College** → **Major** (Engineering, Natural Science; CS, ECE, ME, MTH, STT, PHY, BIO, BMB, CHM, DS, etc.)
- Enter **interests** (e.g., "machine learning, thermodynamics, probability")
- Avoids suggesting courses you already completed
- Scores mix **TF-IDF similarity** + **rules** (difficulty preference, prerequisites, tag overlap)
- Visual bar chart of match scores
- CSV export

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Notes
- The dataset here is synthetic but **formatted like MSU STEM** (e.g., `CSE 231`, `MTH 132`). 
- If you export the real catalog to CSV, you can drop it in as `courses.csv` with columns:
  `CourseID, Title, Description, Difficulty, Tags, Prereqs, Major, College`.
- Future work: add collaborative filtering and real scheduling constraints (time conflicts, credits).
