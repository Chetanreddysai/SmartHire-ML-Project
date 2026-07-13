"""
Central configuration: paths and constants used across the SmartHire project.
"""
from pathlib import Path

# ---- Paths -----------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

for d in [RAW_DIR, INTERIM_DIR, PROCESSED_DIR, MODELS_DIR, FIGURES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ---- Raw file names ----------------------------------------------------
RESUME_CSV = RAW_DIR / "resume_dataset.csv"
NAUKRI_CSV = RAW_DIR / "naukri_jobs.csv"
LINKEDIN_CSV = RAW_DIR / "linkedin_jobs.csv"

# ---- Processed file names -----------------------------------------------
JOB_CORPUS_CSV = INTERIM_DIR / "job_corpus.csv"
RESUME_CLEAN_CSV = PROCESSED_DIR / "resumes_clean.csv"
JOB_CORPUS_CLEAN_CSV = PROCESSED_DIR / "job_corpus_clean.csv"
FIT_PAIRS_CSV = PROCESSED_DIR / "fit_pairs.csv"

# ---- Model artifact names -------------------------------------------------
CLASSIFIER_PATH = MODELS_DIR / "classifier.pkl"
CLASSIFIER_TFIDF_PATH = MODELS_DIR / "classifier_tfidf.pkl"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.pkl"

JOB_TFIDF_PATH = MODELS_DIR / "job_tfidf_vectorizer.pkl"
JOB_TFIDF_MATRIX_PATH = MODELS_DIR / "job_tfidf_matrix.pkl"

KMEANS_PATH = MODELS_DIR / "kmeans.pkl"
PCA_PATH = MODELS_DIR / "pca.pkl"

FIT_MODEL_PATH = MODELS_DIR / "fit_predictor.pkl"
FIT_MODEL_META_PATH = MODELS_DIR / "fit_predictor_meta.pkl"

# ---- Constants --------------------------------------------------------
RANDOM_STATE = 42
N_CLUSTERS_RANGE = range(2, 13)
TFIDF_MAX_FEATURES = 4000
TOP_N_RECOMMENDATIONS = 10

CATEGORIES = [
    "Advocate", "Arts", "Automation Testing", "Blockchain", "Business Analyst",
    "Civil Engineer", "Data Science", "Database", "DevOps Engineer",
    "DotNet Developer", "ETL Developer", "Electrical Engineering", "HR",
    "Hadoop", "Health and fitness", "Java Developer", "Mechanical Engineer",
    "Network Security Engineer", "Operations Manager", "PMO",
    "Python Developer", "SAP Developer", "Sales", "Testing", "Web Designing",
]
