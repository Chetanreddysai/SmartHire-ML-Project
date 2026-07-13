"""
load_data.py — read the raw datasets from data/raw/.

If you swap in the REAL Kaggle CSVs, make sure the columns line up with what
this module expects (rename columns in the raw CSV, or adjust the mapping
dicts below — no other file needs to change):

  resume_dataset.csv  -> columns: Category, Resume
  naukri_jobs.csv      -> columns: title, company, location, skills, description, experience, salary
  linkedin_jobs.csv    -> same schema as naukri_jobs.csv
"""
from pathlib import Path
import sys

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from src.config import RESUME_CSV, NAUKRI_CSV, LINKEDIN_CSV


def load_resumes() -> pd.DataFrame:
    df = pd.read_csv(RESUME_CSV)
    assert {"Category", "Resume"}.issubset(df.columns), \
        f"resume_dataset.csv must have columns Category, Resume — found {list(df.columns)}"
    df = df.dropna(subset=["Category", "Resume"]).reset_index(drop=True)
    return df


def load_job_datasets() -> list[pd.DataFrame]:
    """Loads every job CSV found in data/raw (naukri + linkedin, and any others
    you drop in), returning a list of DataFrames ready to be merged."""
    frames = []
    for path in [NAUKRI_CSV, LINKEDIN_CSV]:
        if Path(path).exists():
            df = pd.read_csv(path)
            frames.append(df)
    if not frames:
        raise FileNotFoundError("No job CSVs found in data/raw/. Run generate_synthetic_data.py "
                                 "or place naukri_jobs.csv / linkedin_jobs.csv there.")
    return frames


if __name__ == "__main__":
    resumes = load_resumes()
    jobs = load_job_datasets()
    print(f"Loaded {len(resumes)} resumes across {resumes['Category'].nunique()} categories")
    for i, j in enumerate(jobs):
        print(f"Job file {i}: {len(j)} rows, columns={list(j.columns)}")
