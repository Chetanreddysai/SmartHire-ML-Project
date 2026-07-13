# SmartHire — Resume-to-Job Matching & Career Guidance Engine

A complete, end-to-end **classical machine learning** project (no LLMs / no generative AI at
inference time) that takes an uploaded resume and returns:

1. **Predicted job category** — supervised text classification
2. **Ranked list of matching jobs** — unsupervised TF-IDF + cosine-similarity recommender
3. **Shortlisting / fit score** for a chosen job — supervised pair classifier
4. **Skill-gap report** + rule-based "mentor" — tells the candidate exactly what to improve

Built with `scikit-learn`, `XGBoost`, and `Streamlit`, following the supervised + unsupervised
architecture specified in the project brief.

---

## ⚠️ About the data in this repo

Kaggle requires an authenticated, browser-based login that this build environment could not
reach, so `data/raw/` currently contains **synthetically generated placeholder data** — built to
the exact same schema, 25-category taxonomy, and realistic domain vocabulary as the real Kaggle
datasets named in the brief (Resume Dataset, Naukri Job Listings, LinkedIn Job Postings). This
lets the entire pipeline run end-to-end right now, with real trained models and real metrics.

**To use your real Kaggle data:**
1. Download the datasets from Kaggle (see project brief §2).
2. Save them as `data/raw/resume_dataset.csv` (columns: `Category`, `Resume`) and
   `data/raw/naukri_jobs.csv` / `data/raw/linkedin_jobs.csv` (columns: `title`, `company`,
   `location`, `skills`, `description`, `experience`, `salary`) — rename columns if needed.
3. Delete the synthetic CSVs (or just overwrite them).
4. Re-run the pipeline (see below). **No code changes are required.**

Because the placeholder data is template-generated, the classifier currently scores ~100%
accuracy — that's an artifact of clean synthetic separability, not a bug. On the real, noisier
Kaggle data expect roughly 85–95% accuracy, which is still an excellent result for a 25-class
problem — mention this honestly in your presentation/viva.

---

## 📁 Project structure

```
smarthire/
├── README.md
├── requirements.txt
├── run_pipeline.py            # one command to train everything
├── .gitignore
│
├── data/
│   ├── raw/                   # source CSVs (synthetic placeholders, or your real Kaggle data)
│   ├── interim/                # merged job corpus (pre-cleaning)
│   └── processed/              # model-ready cleaned data
│
├── notebooks/                  # 01_eda → 05_fit_predictor, already executed with real outputs
│
├── src/
│   ├── config.py                # paths & constants
│   ├── data/                    # loading, synthetic-data generation, cleaning
│   ├── features/                # TF-IDF wrapper, skill taxonomy, match features
│   ├── models/                  # classifier, recommender, clustering, fit predictor, skill-gap, salary
│   ├── parsing/                 # PDF/DOCX/TXT resume text extraction
│   └── evaluate.py              # shared metric helpers
│
├── models/                      # saved .pkl artifacts (created by training scripts)
├── app/streamlit_app.py         # the web portal
├── reports/
│   ├── figures/                 # confusion matrix, ROC curve, PCA/t-SNE plots, etc.
│   ├── build_final_report.py    # assembles final_report.pdf from real metrics/figures
│   └── final_report.pdf         # ready-to-submit written report
└── tests/test_features.py       # unit tests (pytest)
```

---

## 🛠 Setup

**Requires Python 3.10+.**

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

---

## ▶️ How to run — quick start (recommended)

From the `smarthire/` folder, run the **entire pipeline in one command**:

```bash
python run_pipeline.py
```

This will, in order:
1. Generate placeholder data (skipped automatically if you've already dropped in real CSVs)
2. Clean text + build the merged job corpus
3. Train the resume classifier (Model A)
4. Build the job recommender's TF-IDF vector space
5. Run K-Means job clustering + PCA/t-SNE visualizations
6. Train the shortlisting/fit predictor (Model B)
7. Train the optional salary regressor
8. Rebuild `reports/final_report.pdf` from the fresh metrics

Then launch the web app:

```bash
streamlit run app/streamlit_app.py
```

Open the printed local URL (usually `http://localhost:8501`) in your browser, upload a resume
(PDF/DOCX/TXT — or click "Use a sample resume"), and explore the results.

---

## ▶️ How to run — step by step (if you want to run/inspect each stage individually)

```bash
# 1. Generate placeholder data (only if data/raw/ is empty)
python src/data/generate_synthetic_data.py

# 2. Clean resumes + merge job corpus
python src/data/preprocess.py

# 3. Train the resume category classifier (Model A, supervised)
python src/models/classifier.py

# 4. Build the job recommender (unsupervised, core engine)
python src/models/recommender.py

# 5. Run job clustering (unsupervised, discovery)
python src/models/clustering.py

# 6. Train the shortlisting / fit predictor (Model B, optional but included)
python src/models/fit_predictor.py

# 7. Train the optional salary band predictor
python src/models/salary_predictor.py

# 8. Rebuild the final PDF report
python reports/build_final_report.py

# 9. Run unit tests
pytest tests/ -v

# 10. Launch the web portal
streamlit run app/streamlit_app.py
```

### Where to run this

- **Locally**: any machine with Python 3.10+ (Windows/macOS/Linux). This is the normal way to
  work on and submit the project.
- **Google Colab**: upload the `smarthire/` folder (or clone from GitHub), `%cd smarthire`,
  `!pip install -r requirements.txt`, then run each script with `!python src/...`. For the
  Streamlit app in Colab, use `!streamlit run app/streamlit_app.py & npx localtunnel --port 8501`
  to get a public URL.
- **Streamlit Community Cloud** (stretch goal — public demo link): push this repo to GitHub,
  go to [share.streamlit.io](https://share.streamlit.io), point it at `app/streamlit_app.py`,
  and it will install `requirements.txt` and deploy automatically. You'll need to either commit
  small model .pkl files or have the app call `run_pipeline.py` on first boot.

---

## 📓 Notebooks

The `notebooks/` folder contains 5 notebooks, already executed with real charts/tables baked in
(open them directly to see results without re-running anything):

| Notebook | Covers |
|---|---|
| `01_eda.ipynb` | Category distribution, resume length, salary by category, top skills |
| `02_resume_classifier.ipynb` | Model A training, comparison table, confusion matrix |
| `03_recommender.ipynb` | TF-IDF recommender demo, Precision@K evaluation |
| `04_clustering_topics.ipynb` | K-Means, elbow/silhouette, PCA/t-SNE, optional NMF topic modeling |
| `05_fit_predictor.ipynb` | Model B training, ROC curve, feature importance |

To re-run a notebook after changing code:
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/02_resume_classifier.ipynb
```
or open with `jupyter lab` / `jupyter notebook` and run cells interactively.

---

## 🧠 What each ML component does (mapping back to the brief)

| Portal feature | Module | Type |
|---|---|---|
| Search & shortlist related jobs | `src/models/recommender.py` | Unsupervised (TF-IDF + cosine similarity) |
| Ranked job list | `src/models/recommender.py` (`recommend_jobs`) | Unsupervised |
| CV preparation help | `src/models/classifier.py` + `src/models/skill_gap.py` | Supervised + rule-based |
| "Is my CV good for this role?" | `src/models/fit_predictor.py` | Supervised (Logistic Regression / XGBoost) |
| Discover job families | `src/models/clustering.py` | Unsupervised (K-Means + PCA/t-SNE) |
| Mentor doubt-clearing | `src/models/skill_gap.py` (`mentor_answer`) | Rule-based on ML output (not an LLM) |
| Salary estimate (bonus) | `src/models/salary_predictor.py` | Supervised regression |

---

## ✅ Tests

```bash
pytest tests/ -v
```
Covers text cleaning, skill extraction (including the word-boundary fix so "java" isn't
falsely detected inside "javascript"), and pair-feature engineering.

---

## 📊 Results at a glance (on the current placeholder data — see report for full detail)

- **Resume classifier**: ~100% accuracy/F1 across 25 categories (synthetic-data ceiling; expect
  85–95% on real Kaggle data)
- **Recommender**: Precision@5 (category-match proxy) ≈ 1.0
- **Clustering**: silhouette-selected k with clearly interpretable job families (e.g. web/design,
  data/analytics, DevOps/infra, legal, sales)
- **Fit predictor**: XGBoost ROC-AUC ≈ 0.995, Logistic Regression ROC-AUC ≈ 0.9996
- **Salary regressor (bonus)**: R² ≈ 0.91

Full metrics, figures, and discussion are in `reports/final_report.pdf`.

---

## 🚀 Stretch goals implemented

- ✅ Rule-based "mentor" (`skill_gap.mentor_answer`) — answers "what skills am I missing for X?"
  purely from the skill-gap module's output, no LLM.
- ✅ Optional salary band regressor with MAE/RMSE/R².
- ⬜ Sentence-embedding upgrade, learning-to-rank, and Streamlit Cloud deployment are documented
  as future work in the final report — good next steps if you want to push further for bonus marks.
