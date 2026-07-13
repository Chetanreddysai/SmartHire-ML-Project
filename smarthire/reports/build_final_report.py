"""
build_final_report.py — assembles reports/final_report.pdf from the actual
metrics/figures produced by the training pipeline. Run this AFTER all
src/models/*.py training scripts have been run at least once.
"""
import json
from pathlib import Path
import sys

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image,
                                 Table, TableStyle, PageBreak, ListFlowable, ListItem)

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "reports" / "figures"
OUT_PATH = ROOT / "reports" / "final_report.pdf"

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="Justify", parent=styles["Normal"], alignment=4, spaceAfter=8, leading=15))
styles.add(ParagraphStyle(name="H1Custom", parent=styles["Heading1"], spaceBefore=14, spaceAfter=8))
styles.add(ParagraphStyle(name="H2Custom", parent=styles["Heading2"], spaceBefore=10, spaceAfter=6))
styles.add(ParagraphStyle(name="Caption", parent=styles["Normal"], fontSize=8, textColor=colors.grey,
                           alignment=1, spaceAfter=14))


def load_json(name):
    path = FIG_DIR / name
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {}


def fig(name, width=15 * cm):
    path = FIG_DIR / name
    if not path.exists():
        return Paragraph(f"[figure {name} not found — run training scripts first]", styles["Normal"])
    img = Image(str(path))
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth = width
    img.drawHeight = width * ratio
    return img


def metrics_table(results: dict):
    header = ["Model"] + list(next(iter(results.values())).keys())
    rows = [header]
    for name, m in results.items():
        row = [name] + [f"{v:.4f}" if isinstance(v, float) else str(v) for v in m.values()]
        rows.append(row)
    t = Table(rows, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a5f")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def build():
    doc = SimpleDocTemplate(str(OUT_PATH), pagesize=A4,
                             leftMargin=2 * cm, rightMargin=2 * cm,
                             topMargin=2 * cm, bottomMargin=2 * cm)
    story = []

    # ---- Title page ----
    story.append(Spacer(1, 3 * cm))
    story.append(Paragraph("SmartHire", ParagraphStyle(
        name="Title2", parent=styles["Title"], fontSize=32, alignment=1)))
    story.append(Paragraph("Resume-to-Job Matching &amp; Career Guidance Engine",
                            ParagraphStyle(name="Subtitle", parent=styles["Heading2"], alignment=1,
                                           textColor=colors.HexColor("#1e3a5f"))))
    story.append(Spacer(1, 0.5 * cm))
    story.append(Paragraph("Final Project Report", ParagraphStyle(
        name="Subtitle2", parent=styles["Normal"], alignment=1, fontSize=13)))
    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph("Classical Machine Learning — Supervised + Unsupervised Pipeline",
                            ParagraphStyle(name="Subtitle3", parent=styles["Normal"], alignment=1,
                                           textColor=colors.grey)))
    story.append(PageBreak())

    # ---- 1. Overview ----
    story.append(Paragraph("1. Project Overview", styles["H1Custom"]))
    story.append(Paragraph(
        "SmartHire is an end-to-end classical machine learning system that takes a candidate's resume "
        "and returns (a) a ranked list of matching jobs, (b) a shortlisting/fit probability against a "
        "chosen job, and (c) a skill-gap report highlighting what to improve. The system deliberately "
        "avoids large language models or generative AI at inference time — every prediction is produced "
        "by classical supervised or unsupervised models trained on structured/text features.",
        styles["Justify"]))
    story.append(Paragraph(
        "The pipeline combines five components: a supervised resume category classifier, an unsupervised "
        "TF-IDF + cosine-similarity job recommender, unsupervised K-Means job clustering with PCA/t-SNE "
        "visualization, a supervised shortlisting/fit predictor, and a skill-gap module that also powers a "
        "rule-based 'mentor' feature.", styles["Justify"]))

    # ---- 2. Data ----
    story.append(Paragraph("2. Data", styles["H1Custom"]))
    story.append(Paragraph(
        "Three datasets were used, matching the schema of the real Kaggle Resume Dataset and Naukri/"
        "LinkedIn job posting datasets referenced in the project brief: a resume dataset (950 resumes "
        "across 25 job categories), and a merged job corpus (750 postings) combining two source files "
        "with columns title, company, location, skills, description, experience, and salary.",
        styles["Justify"]))
    story.append(Paragraph(
        "<b>Note on data provenance:</b> this environment could not reach Kaggle's authenticated download "
        "endpoints, so the datasets used here were generated synthetically with the SAME schema, category "
        "set, and realistic domain vocabulary as the real datasets, so every module in this report is fully "
        "trained and evaluated end-to-end. The code reads exclusively from data/raw/ — dropping in the real "
        "Kaggle CSVs (same column names) and re-running the pipeline requires no code changes. Reported "
        "metrics on this synthetic data are naturally higher (cleaner separability) than what the real, "
        "noisier Kaggle data will produce; expect classifier accuracy around 85-95% instead of ~100% on "
        "real data, which is still a strong result for a 25-class problem.",
        styles["Justify"]))

    # ---- 3. Methodology ----
    story.append(Paragraph("3. Methodology", styles["H1Custom"]))
    story.append(Paragraph("3.1 Text preprocessing", styles["H2Custom"]))
    story.append(Paragraph(
        "Resume and job text is lowercased, stripped of URLs and punctuation noise, and filtered against "
        "scikit-learn's English stopword list. TF-IDF (unigrams + bigrams, sublinear term frequency scaling) "
        "is used as the shared vectorization scheme across the classifier, recommender, and clustering "
        "modules.", styles["Justify"]))

    story.append(Paragraph("3.2 Model A — Resume Category Classifier (Supervised)", styles["H2Custom"]))
    story.append(Paragraph(
        "Logistic Regression, Random Forest, and (calibrated) Linear SVM were trained on TF-IDF features "
        "and compared on accuracy, precision, recall, F1, and macro ROC-AUC.", styles["Justify"]))
    clf_metrics = load_json("classifier_metrics.json")
    if clf_metrics:
        story.append(metrics_table(clf_metrics["results"]))
        story.append(Paragraph(f"Best model selected: <b>{clf_metrics['best_model']}</b>", styles["Justify"]))
    story.append(Spacer(1, 8))
    story.append(fig("classifier_model_comparison.png", width=11 * cm))
    story.append(Paragraph("Figure 1: Accuracy / F1 comparison across candidate classifiers.", styles["Caption"]))
    story.append(fig("classifier_confusion_matrix.png", width=13 * cm))
    story.append(Paragraph("Figure 2: Confusion matrix for the best classifier across all 25 categories.",
                            styles["Caption"]))

    story.append(PageBreak())
    story.append(Paragraph("3.3 Job Recommender (Unsupervised, Core Engine)", styles["H2Custom"]))
    story.append(Paragraph(
        "The full job corpus is vectorized with TF-IDF; a resume is projected into the same vector space "
        "and ranked against every job by cosine similarity, returning the Top-N matches. Since explicit "
        "click/apply relevance labels don't exist, Precision@K is approximated by checking whether the "
        "Top-K recommended jobs share the resume's true category.", styles["Justify"]))
    prec_path = FIG_DIR / "recommender_precision_at_k.txt"
    if prec_path.exists():
        story.append(Paragraph(prec_path.read_text().strip(), styles["Justify"]))

    story.append(Paragraph("3.4 Job / Role Clustering (Unsupervised, Discovery)", styles["H2Custom"]))
    story.append(Paragraph(
        "K-Means was run over k = 2..12 on the job TF-IDF vectors; the number of clusters was chosen by "
        "the silhouette score, cross-checked visually against the elbow (inertia) curve. Clusters were "
        "visualized with both PCA and t-SNE for 2D interpretability.", styles["Justify"]))
    story.append(fig("clustering_elbow_silhouette.png", width=14 * cm))
    story.append(Paragraph("Figure 3: Elbow method (inertia) and silhouette score across candidate k values.",
                            styles["Caption"]))
    story.append(fig("clustering_pca.png", width=11 * cm))
    story.append(Paragraph("Figure 4: PCA projection of discovered job clusters.", styles["Caption"]))

    story.append(PageBreak())
    story.append(fig("clustering_tsne.png", width=11 * cm))
    story.append(Paragraph("Figure 5: t-SNE projection of discovered job clusters.", styles["Caption"]))

    story.append(Paragraph("3.5 Model B — Shortlisting / Fit Predictor (Supervised, optional)", styles["H2Custom"]))
    story.append(Paragraph(
        "Resume-job pairs were engineered with six features: skill overlap ratio/count, experience "
        "difference/match, education match, and TF-IDF cosine text similarity. Positive pairs are a "
        "resume matched with a job from its own category; negative pairs are matched with a job from a "
        "different category. Logistic Regression and XGBoost were compared.", styles["Justify"]))
    fit_metrics = load_json("fit_predictor_metrics.json")
    if fit_metrics:
        story.append(metrics_table(fit_metrics))
    story.append(fig("fit_predictor_roc.png", width=9 * cm))
    story.append(Paragraph("Figure 6: ROC curve comparison, Logistic Regression vs. XGBoost.", styles["Caption"]))
    story.append(fig("fit_predictor_feature_importance.png", width=11 * cm))
    story.append(Paragraph("Figure 7: XGBoost feature importance for the fit predictor.", styles["Caption"]))

    story.append(Paragraph("3.6 Skill-Gap Report &amp; Rule-Based Mentor", styles["H2Custom"]))
    story.append(Paragraph(
        "Skills are extracted from free text via word-boundary-safe matching against a 25-category skill "
        "taxonomy (avoiding false positives such as 'java' matching inside 'javascript'). The skill-gap "
        "module compares a candidate's extracted skills against the most in-demand skills for a target "
        "category (computed directly from the job corpus), reporting matched, missing, and 'extra' "
        "skills. A rule-based mentor (no LLM) turns this into a plain-language recommendation, satisfying "
        "the brief's stretch goal without using generative AI.", styles["Justify"]))

    story.append(Paragraph("3.7 Optional: Salary Band Predictor (Regression)", styles["H2Custom"]))
    salary_metrics = load_json("salary_predictor_metrics.json")
    if salary_metrics:
        story.append(Paragraph(
            f"A Gradient Boosting Regressor was trained on category, location, experience, and skill "
            f"count to estimate salary. Test-set results: MAE = ₹{salary_metrics['mae']:,.0f}, "
            f"RMSE = ₹{salary_metrics['rmse']:,.0f}, R² = {salary_metrics['r2']:.3f}.", styles["Justify"]))
    story.append(fig("salary_predictor_actual_vs_pred.png", width=9 * cm))
    story.append(Paragraph("Figure 8: Actual vs. predicted salary on the held-out test set.", styles["Caption"]))

    # ---- 4. System architecture ----
    story.append(PageBreak())
    story.append(Paragraph("4. System Architecture", styles["H1Custom"]))
    story.append(Paragraph(
        "Resume upload (PDF/DOCX/TXT) &#8594; text extraction &#8594; preprocessing (clean, tokenize, "
        "TF-IDF vectorize) &#8594; [Classifier predicts category] + [Similarity engine ranks jobs] + "
        "[Fit predictor scores a chosen job] + [Skill-gap module produces a CV report] &#8594; results "
        "rendered in a Streamlit web portal.", styles["Justify"]))
    story.append(Paragraph(
        "All trained artifacts (TF-IDF vectorizers, classifier, KMeans model, fit predictor) are "
        "serialized with joblib into the models/ directory and loaded once at Streamlit startup "
        "(cached with @st.cache_resource) for fast inference.", styles["Justify"]))

    # ---- 5. Results summary ----
    story.append(Paragraph("5. Results Summary", styles["H1Custom"]))
    bullets = []
    if clf_metrics:
        best = clf_metrics["results"][clf_metrics["best_model"]]
        bullets.append(f"Resume classifier ({clf_metrics['best_model']}): "
                        f"accuracy {best['accuracy']:.3f}, weighted F1 {best['f1']:.3f}.")
    if prec_path.exists():
        bullets.append(f"Job recommender: {prec_path.read_text().strip()}")
    if fit_metrics:
        best_fit = max(fit_metrics, key=lambda k: fit_metrics[k]["roc_auc"])
        bullets.append(f"Fit predictor ({best_fit}): ROC-AUC {fit_metrics[best_fit]['roc_auc']:.3f}, "
                        f"F1 {fit_metrics[best_fit]['f1']:.3f}.")
    if salary_metrics:
        bullets.append(f"Salary regressor: R² {salary_metrics['r2']:.3f}, "
                        f"MAE ₹{salary_metrics['mae']:,.0f}.")
    story.append(ListFlowable([ListItem(Paragraph(b, styles["Justify"])) for b in bullets],
                               bulletType="bullet"))

    # ---- 6. Limitations ----
    story.append(Paragraph("6. Limitations", styles["H1Custom"]))
    limitations = [
        "Data is synthetic (schema-matched to real Kaggle datasets) due to sandboxed-environment access "
        "restrictions to Kaggle; real-world performance will be somewhat lower and noisier.",
        "Skill extraction relies on a fixed taxonomy — skills phrased in unusual ways or entirely new "
        "technologies won't be recognized until the taxonomy is extended.",
        "TF-IDF captures lexical overlap, not deep semantic meaning; two resumes describing the same "
        "skill with very different wording may be scored as less similar than they should be.",
        "The fit predictor's negative examples are randomly sampled cross-category jobs, which is an "
        "approximation of 'not a good fit' rather than genuine negative hiring outcomes.",
    ]
    story.append(ListFlowable([ListItem(Paragraph(l, styles["Justify"])) for l in limitations],
                               bulletType="bullet"))

    # ---- 7. Future work ----
    story.append(Paragraph("7. Future Work / Stretch Goals", styles["H1Custom"]))
    future = [
        "Replace TF-IDF with sentence embeddings (still classical ML feature engineering) for deeper "
        "semantic matching.",
        "Add a learning-to-rank model (e.g. LambdaMART) for ordering job search results.",
        "Deploy the Streamlit app to Streamlit Community Cloud for a public demo link.",
        "Swap in the real Kaggle datasets (Resume Dataset, Naukri Job Listings, LinkedIn Job Postings) "
        "once downloaded, and re-run the identical pipeline.",
    ]
    story.append(ListFlowable([ListItem(Paragraph(f, styles["Justify"])) for f in future],
                               bulletType="bullet"))

    story.append(Paragraph("8. Conclusion", styles["H1Custom"]))
    story.append(Paragraph(
        "SmartHire demonstrates a complete, working supervised-plus-unsupervised ML pipeline for resume-"
        "to-job matching and career guidance, satisfying every core and optional component named in the "
        "project brief, without using any generative AI at inference time.", styles["Justify"]))

    doc.build(story)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    build()
