"""
generate_synthetic_data.py
---------------------------------
Generates realistic placeholder datasets that match the SCHEMA of the real
Kaggle datasets referenced in the project brief:

  1. Resume Dataset      -> data/raw/resume_dataset.csv   (columns: Category, Resume)
  2. Naukri Job Listings -> data/raw/naukri_jobs.csv       (columns: title, company, location,
                                                             skills, description, experience, salary)
  3. LinkedIn Job Postings -> data/raw/linkedin_jobs.csv   (same schema as Naukri)

WHY THIS EXISTS
----------------
Kaggle requires authenticated, browser-based downloads that this sandboxed
environment cannot reach. This script fabricates data with the SAME
structure, category set (25 job categories), and realistic vocabulary so
that every downstream module (classifier, recommender, clustering,
fit-predictor, Streamlit app) is fully runnable end-to-end right now.

TO USE YOUR REAL DATA INSTEAD
-------------------------------
Download the three Kaggle datasets named in the brief, place the CSVs at
the exact paths above (rename columns if needed - see src/data/load_data.py
for the expected column names), delete the synthetic CSVs, and re-run:

    python src/data/generate_synthetic_data.py --skip-if-real-data-present

Every notebook/script after this point reads only from data/raw/, so
nothing else needs to change.
"""
import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from src.config import RESUME_CSV, NAUKRI_CSV, LINKEDIN_CSV, CATEGORIES, RANDOM_STATE

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

# ---------------------------------------------------------------------------
# Skill vocabularies per category (used to generate BOTH resumes and jobs so
# there is genuine, learnable signal for the classifier / recommender).
# ---------------------------------------------------------------------------
SKILLS = {
    "Advocate": ["litigation", "legal drafting", "contract law", "corporate law", "case research",
                 "court proceedings", "legal compliance", "arbitration", "IPR law", "client counselling"],
    "Arts": ["illustration", "photoshop", "adobe creative suite", "sketching", "painting",
             "graphic design", "typography", "color theory", "storyboarding", "portfolio curation"],
    "Automation Testing": ["selenium", "test automation", "python scripting", "junit", "testng",
                            "cucumber", "ci cd testing", "api testing", "jmeter", "bug tracking"],
    "Blockchain": ["solidity", "ethereum", "smart contracts", "web3.js", "hyperledger",
                   "cryptography", "distributed ledger", "consensus algorithms", "truffle", "metamask"],
    "Business Analyst": ["requirement gathering", "sql", "power bi", "stakeholder management",
                          "business process modeling", "gap analysis", "jira", "agile", "data analysis", "excel"],
    "Civil Engineer": ["autocad", "structural design", "staad pro", "site supervision",
                        "surveying", "estimation and costing", "construction management", "revit",
                        "concrete technology", "project scheduling"],
    "Data Science": ["python", "machine learning", "pandas", "numpy", "scikit-learn", "deep learning",
                      "statistics", "data visualization", "sql", "tensorflow"],
    "Database": ["sql", "mysql", "postgresql", "database design", "oracle", "indexing",
                 "query optimization", "stored procedures", "database administration", "nosql"],
    "DevOps Engineer": ["docker", "kubernetes", "jenkins", "ci cd", "terraform", "aws",
                         "ansible", "linux administration", "monitoring", "git"],
    "DotNet Developer": ["c#", "asp.net", ".net core", "mvc", "sql server", "entity framework",
                          "visual studio", "web api", "xamarin", "azure"],
    "ETL Developer": ["informatica", "etl pipelines", "sql", "data warehousing", "talend",
                       "ssis", "data modeling", "oracle", "python", "airflow"],
    "Electrical Engineering": ["circuit design", "matlab", "power systems", "plc programming",
                                "autocad electrical", "control systems", "embedded systems",
                                "electrical safety", "transformers", "power electronics"],
    "HR": ["recruitment", "onboarding", "employee engagement", "payroll", "hr policies",
           "performance management", "talent acquisition", "labour law", "hris", "conflict resolution"],
    "Hadoop": ["hadoop", "hive", "spark", "mapreduce", "hdfs", "pig", "sqoop", "yarn",
               "big data", "kafka"],
    "Health and fitness": ["personal training", "nutrition planning", "fitness assessment",
                            "group classes", "anatomy", "wellness coaching", "rehabilitation exercises",
                            "cpr certified", "client counselling", "workout programming"],
    "Java Developer": ["java", "spring boot", "hibernate", "microservices", "rest api",
                        "maven", "junit", "sql", "multithreading", "design patterns"],
    "Mechanical Engineer": ["solidworks", "autocad", "thermodynamics", "cad modeling",
                             "manufacturing processes", "gd&t", "ansys", "product design",
                             "quality control", "six sigma"],
    "Network Security Engineer": ["firewalls", "network security", "ids ips", "vpn", "ccna",
                                   "penetration testing", "siem", "vulnerability assessment",
                                   "cryptography", "incident response"],
    "Operations Manager": ["process improvement", "supply chain", "team leadership", "budgeting",
                            "vendor management", "operations planning", "kpi tracking",
                            "inventory management", "six sigma", "logistics"],
    "PMO": ["project management", "ms project", "risk management", "agile", "scrum",
            "resource planning", "stakeholder communication", "budget tracking", "pmp",
            "portfolio management"],
    "Python Developer": ["python", "django", "flask", "rest api", "sql", "unit testing",
                          "pandas", "git", "docker", "celery"],
    "SAP Developer": ["sap abap", "sap hana", "sap mm", "sap fico", "sap sd", "sap basis",
                       "sap workflow", "sap ui5", "erp implementation", "sap netweaver"],
    "Sales": ["lead generation", "crm", "negotiation", "client relationship management",
              "sales forecasting", "cold calling", "b2b sales", "salesforce", "pipeline management",
              "target achievement"],
    "Testing": ["manual testing", "test cases", "bug reporting", "sql", "regression testing",
                "test plans", "jira", "black box testing", "sdlc", "quality assurance"],
    "Web Designing": ["html", "css", "javascript", "figma", "responsive design", "ui ux design",
                       "bootstrap", "wordpress", "adobe xd", "wireframing"],
}

COMPANIES = ["Infosys", "TCS", "Wipro", "Accenture", "Capgemini", "Tech Mahindra", "HCL Technologies",
             "Cognizant", "IBM India", "Deloitte", "EY", "KPMG", "Zoho", "Freshworks", "Flipkart",
             "Swiggy", "Zomato", "Byju's", "Paytm", "Razorpay", "PhonePe", "Amazon India", "Google India",
             "Microsoft India", "Adobe India", "Oracle India", "SAP Labs", "Mindtree", "L&T Infotech",
             "Mu Sigma"]

LOCATIONS = ["Bengaluru", "Chennai", "Hyderabad", "Pune", "Mumbai", "Delhi NCR", "Gurugram",
             "Noida", "Kolkata", "Ahmedabad", "Coimbatore", "Kochi", "Remote"]

EDUCATION = ["B.Tech", "B.E.", "M.Tech", "MCA", "MBA", "B.Sc", "M.Sc", "BCA", "Diploma", "Ph.D"]

RESUME_TEMPLATES = [
    "Result-oriented {category} professional with {exp} years of experience. Skilled in {skills}. "
    "Completed {edu} with a strong academic record. Worked on multiple projects involving {skill_a} and {skill_b}. "
    "Looking for opportunities to apply expertise in {skill_c} to drive impactful outcomes.",

    "Motivated {category} graduate ({edu}) with hands-on exposure to {skills}. {exp} years of relevant "
    "industry experience delivering projects centered around {skill_a} and {skill_c}. Strong problem solving "
    "and communication skills, with a proven track record in {skill_b}.",

    "{category} specialist offering {exp} years of professional experience. Core competencies include "
    "{skills}. Educational background: {edu}. Consistently recognised for excellence in {skill_a} and "
    "{skill_b}, with growing expertise in {skill_c}.",

    "Dedicated and detail oriented {category} with a {edu} degree and {exp} years in the field. "
    "Proficient in {skills}. Passionate about {skill_a}, with additional experience in {skill_b} and "
    "{skill_c} gained through internships and full time roles.",
]

JOB_TITLE_MAP = {
    "Advocate": ["Legal Associate", "Corporate Lawyer", "Legal Counsel"],
    "Arts": ["Graphic Designer", "Visual Artist", "Illustrator"],
    "Automation Testing": ["Automation Test Engineer", "QA Automation Engineer", "SDET"],
    "Blockchain": ["Blockchain Developer", "Smart Contract Engineer", "Web3 Developer"],
    "Business Analyst": ["Business Analyst", "Senior Business Analyst", "Product Analyst"],
    "Civil Engineer": ["Civil Engineer", "Site Engineer", "Structural Engineer"],
    "Data Science": ["Data Scientist", "Machine Learning Engineer", "Data Analyst"],
    "Database": ["Database Administrator", "Database Developer", "SQL Developer"],
    "DevOps Engineer": ["DevOps Engineer", "Site Reliability Engineer", "Cloud Engineer"],
    "DotNet Developer": [".NET Developer", "C# Developer", "Full Stack .NET Developer"],
    "ETL Developer": ["ETL Developer", "Data Engineer", "ETL Consultant"],
    "Electrical Engineering": ["Electrical Engineer", "Power Systems Engineer", "Controls Engineer"],
    "HR": ["HR Executive", "Talent Acquisition Specialist", "HR Business Partner"],
    "Hadoop": ["Hadoop Developer", "Big Data Engineer", "Spark Developer"],
    "Health and fitness": ["Fitness Trainer", "Wellness Coach", "Gym Instructor"],
    "Java Developer": ["Java Developer", "Senior Java Engineer", "Backend Developer (Java)"],
    "Mechanical Engineer": ["Mechanical Design Engineer", "Manufacturing Engineer", "Product Engineer"],
    "Network Security Engineer": ["Network Security Engineer", "Cybersecurity Analyst", "SOC Analyst"],
    "Operations Manager": ["Operations Manager", "Ops Lead", "Process Manager"],
    "PMO": ["PMO Analyst", "Project Manager", "Program Coordinator"],
    "Python Developer": ["Python Developer", "Backend Developer (Python)", "Software Engineer - Python"],
    "SAP Developer": ["SAP ABAP Consultant", "SAP Functional Consultant", "SAP Developer"],
    "Sales": ["Sales Executive", "Business Development Executive", "Account Manager"],
    "Testing": ["QA Engineer", "Test Analyst", "Software Tester"],
    "Web Designing": ["Web Designer", "UI/UX Designer", "Frontend Designer"],
}

JOB_DESC_TEMPLATE = (
    "We are hiring a {title} to join our team in {location}. The ideal candidate has {exp}+ years "
    "of experience and strong skills in {skills}. Responsibilities include working closely with "
    "cross-functional teams, contributing to {skill_a} initiatives, and applying best practices in "
    "{skill_b} and {skill_c}. {edu} or equivalent preferred."
)


def _sample_skills(category, k_min=4, k_max=7):
    pool = SKILLS[category]
    k = random.randint(k_min, min(k_max, len(pool)))
    return random.sample(pool, k)


def generate_resumes(n_per_category=38):
    rows = []
    for category in CATEGORIES:
        for _ in range(n_per_category):
            skills = _sample_skills(category)
            template = random.choice(RESUME_TEMPLATES)
            exp = random.choice([0, 1, 2, 3, 4, 5, 6, 8, 10])
            edu = random.choice(EDUCATION)
            skill_a, skill_b, skill_c = (skills + skills)[:3]
            text = template.format(
                category=category,
                exp=exp,
                edu=edu,
                skills=", ".join(skills),
                skill_a=skill_a, skill_b=skill_b, skill_c=skill_c,
            )
            rows.append({"Category": category, "Resume": text})
    df = pd.DataFrame(rows).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    return df


def generate_jobs(n_per_category=30):
    rows = []
    job_id = 1000
    for category in CATEGORIES:
        titles = JOB_TITLE_MAP[category]
        for _ in range(n_per_category):
            skills = _sample_skills(category, 5, 8)
            title = random.choice(titles)
            company = random.choice(COMPANIES)
            location = random.choice(LOCATIONS)
            exp = random.choice([0, 1, 2, 3, 5, 7])
            edu = random.choice(EDUCATION)
            skill_a, skill_b, skill_c = (skills + skills)[:3]
            desc = JOB_DESC_TEMPLATE.format(
                title=title, location=location, exp=exp,
                skills=", ".join(skills), skill_a=skill_a, skill_b=skill_b,
                skill_c=skill_c, edu=edu,
            )
            base_salary = {
                0: (300000, 500000), 1: (400000, 650000), 2: (550000, 850000),
                3: (700000, 1100000), 5: (1000000, 1600000), 7: (1400000, 2200000),
            }[exp]
            salary = random.randint(*base_salary)
            rows.append({
                "job_id": job_id,
                "title": title,
                "category": category,
                "company": company,
                "location": location,
                "skills": ", ".join(skills),
                "description": desc,
                "experience": exp,
                "salary": salary,
            })
            job_id += 1
    df = pd.DataFrame(rows).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-if-real-data-present", action="store_true",
                         help="Do nothing if resume_dataset.csv already exists (i.e. real data was dropped in).")
    parser.add_argument("--resumes-per-category", type=int, default=38)
    parser.add_argument("--jobs-per-category", type=int, default=30)
    args = parser.parse_args()

    if args.skip_if_real_data_present and RESUME_CSV.exists():
        print(f"{RESUME_CSV} already exists - skipping synthetic data generation.")
        return

    resumes = generate_resumes(args.resumes_per_category)
    resumes.to_csv(RESUME_CSV, index=False)
    print(f"Wrote {len(resumes)} synthetic resumes -> {RESUME_CSV}")

    jobs = generate_jobs(args.jobs_per_category)
    # Split the same pool ~55/45 into "naukri" and "linkedin" style files, mirroring
    # having two separate source datasets that later get merged into one corpus.
    split = int(len(jobs) * 0.55)
    naukri, linkedin = jobs.iloc[:split].copy(), jobs.iloc[split:].copy()
    naukri.to_csv(NAUKRI_CSV, index=False)
    linkedin.to_csv(LINKEDIN_CSV, index=False)
    print(f"Wrote {len(naukri)} jobs -> {NAUKRI_CSV}")
    print(f"Wrote {len(linkedin)} jobs -> {LINKEDIN_CSV}")


if __name__ == "__main__":
    main()
