"""
skill_taxonomy.py — canonical skill vocabulary per job category.

This acts as SmartHire's lightweight "skills ontology" (comparable in spirit
to ESCO / LinkedIn Skills Graph, just far smaller). It is used to:
  1. extract structured skills out of free-text resumes/job descriptions
     (via substring matching against this vocabulary),
  2. power the skill-gap report (resume skills vs. target job/cluster skills).

NOTE: This is the same vocabulary used by src/data/generate_synthetic_data.py
to fabricate placeholder data. If you swap in real Kaggle datasets, this
taxonomy still works fine as a general-purpose IT/business skills list for
extraction — extend SKILLS_BY_CATEGORY with any extra skills you see in the
real job descriptions for better coverage.
"""

SKILLS_BY_CATEGORY = {
    "Advocate": ["litigation", "legal drafting", "contract law", "corporate law", "case research",
                 "court proceedings", "legal compliance", "arbitration", "ipr law", "client counselling"],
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
    # A few extra generic/high-demand skills so extraction also works on resumes
    # that mix in web-development style stacks (e.g. React, Next.js) not tied
    # to one single category above.
    "_extra": ["react", "reactjs", "react.js", "next.js", "nextjs", "node.js", "nodejs",
               "typescript", "vue.js", "angular", "graphql", "redux", "tailwind css"],
}

import re

ALL_SKILLS = sorted({s.lower() for skills in SKILLS_BY_CATEGORY.values() for s in skills})

# Longer/more specific skills first, so multi-word phrases are considered
# before shorter overlapping tokens might interfere.
_SKILL_PATTERNS = [
    (skill, re.compile(r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])"))
    for skill in sorted(ALL_SKILLS, key=len, reverse=True)
]


def extract_skills(text: str) -> set:
    """Word-boundary-safe skill extraction against the canonical vocabulary.
    Uses lookaround boundaries (rather than \\b) so multi-word and symbol-
    containing skills like 'c#', '.net core', 'gd&t' still match correctly,
    while avoiding false positives such as 'java' matching inside
    'javascript'."""
    if not isinstance(text, str):
        return set()
    text_l = text.lower()
    found = set()
    for skill, pattern in _SKILL_PATTERNS:
        if pattern.search(text_l):
            found.add(skill)
    return found
