"""
run_pipeline.py — runs the ENTIRE SmartHire pipeline end-to-end, in order.
Use this for a one-shot "build everything from scratch" run.

    python run_pipeline.py

Individual steps can still be run on their own (see README.md) if you only
want to retrain one piece.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STEPS = [
    ("Generating placeholder data (skips if data/raw/resume_dataset.csv already exists)",
     [sys.executable, "src/data/generate_synthetic_data.py", "--skip-if-real-data-present"]),
    ("Preprocessing: cleaning resumes + building merged job corpus",
     [sys.executable, "src/data/preprocess.py"]),
    ("Training Model A: Resume Category Classifier",
     [sys.executable, "src/models/classifier.py"]),
    ("Building Recommender: job TF-IDF vector space",
     [sys.executable, "src/models/recommender.py"]),
    ("Running Job Clustering (K-Means + PCA/t-SNE)",
     [sys.executable, "src/models/clustering.py"]),
    ("Training Model B: Shortlisting / Fit Predictor",
     [sys.executable, "src/models/fit_predictor.py"]),
    ("Training optional Salary Predictor",
     [sys.executable, "src/models/salary_predictor.py"]),
    ("Building final PDF report",
     [sys.executable, "reports/build_final_report.py"]),
]


def main():
    for i, (desc, cmd) in enumerate(STEPS, 1):
        print("\n" + "=" * 80)
        print(f"STEP {i}/{len(STEPS)}: {desc}")
        print("=" * 80)
        result = subprocess.run(cmd, cwd=ROOT)
        if result.returncode != 0:
            print(f"\n❌ Step failed: {desc}")
            sys.exit(result.returncode)
    print("\n" + "=" * 80)
    print("✅ Pipeline complete. Launch the app with:")
    print("   streamlit run app/streamlit_app.py")
    print("=" * 80)


if __name__ == "__main__":
    main()
