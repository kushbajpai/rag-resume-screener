"""Generate SYNTHETIC resumes, JDs and graded relevance labels (no real people/PII).
Half the resumes are 'literal' (explicit Skills section) and half 'narrative' (paraphrased prose
with few exact keywords) - this is what makes semantic retrieval beat keyword matching in the eval.
Run: python scripts/make_samples.py"""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
random.seed(7)

ROLES = {
    "ml_engineer": dict(
        title="Machine Learning Engineer",
        skills=["python", "pytorch", "machine learning", "nlp", "llm", "rag", "embeddings", "docker", "aws", "git", "mlops", "vector database"],
        literal=[
            "Built a RAG pipeline with embeddings and a vector database serving 2M documents",
            "Fine-tuned LLM models with PyTorch, cutting inference cost by 35%",
            "Deployed machine learning models with Docker on AWS using MLOps best practices",
            "Developed NLP classifiers in Python reaching 0.91 F1",
        ],
        narrative=[
            "Designed a system that lets users ask questions over a huge pile of company documents, finding relevant passages before a language model writes the answer",
            "Adapted pretrained neural language models to our domain and trimmed serving cost by a third",
            "Packaged trained models into containers and shipped them to the cloud with automated retraining",
            "Created text understanding models that sort support tickets with 91% accuracy",
        ]),
    "data_analyst": dict(
        title="Data Analyst",
        skills=["sql", "excel", "tableau", "python", "pandas", "statistics", "data visualization", "a/b testing", "power bi"],
        literal=[
            "Built Tableau and Power BI dashboards for the sales leadership team",
            "Wrote complex SQL queries and Python pandas scripts to analyze churn",
            "Ran A/B testing and statistics to measure checkout experiments",
            "Automated weekly Excel reporting saving 10 hours per week",
        ],
        narrative=[
            "Turned raw sales numbers into interactive charts that executives check every morning",
            "Dug into customer churn by querying relational tables and scripting the analysis",
            "Designed controlled experiments on the checkout flow and judged significance of the lift",
            "Replaced a manual spreadsheet routine with a scheduled job, freeing a day each week",
        ]),
    "data_engineer": dict(
        title="Data Engineer",
        skills=["python", "sql", "spark", "airflow", "kafka", "etl", "snowflake", "data warehouse", "aws", "dbt", "docker"],
        literal=[
            "Built ETL pipelines in Spark and Airflow processing 5TB daily",
            "Modeled a Snowflake data warehouse with dbt",
            "Streamed events through Kafka into the data warehouse",
            "Containerized jobs with Docker and deployed to AWS",
        ],
        narrative=[
            "Moved terabytes of daily logs through scheduled transformation jobs into analytics storage",
            "Designed the central analytical store and the modelling layer that analysts query",
            "Wired up real-time event streams so dashboards update within seconds",
            "Packaged batch jobs so they run identically on a laptop and in the cloud",
        ]),
    "backend_engineer": dict(
        title="Backend Engineer",
        skills=["python", "fastapi", "rest api", "postgresql", "redis", "docker", "microservices", "ci/cd", "git", "aws"],
        literal=[
            "Designed REST API services with FastAPI and PostgreSQL handling 3k requests per second",
            "Split a monolith into microservices with Docker and CI/CD",
            "Introduced Redis caching, cutting p95 latency by 40%",
            "Deployed services on AWS with GitHub Actions",
        ],
        narrative=[
            "Built HTTP services that mobile and web clients call, backed by a relational database, handling thousands of requests a second",
            "Broke a large legacy application into small independently deployable services",
            "Added an in-memory cache layer which brought response times down by 40%",
            "Automated build, test and release so every merge reaches production safely",
        ]),
    "frontend_engineer": dict(
        title="Frontend Engineer",
        skills=["javascript", "typescript", "react", "html", "css", "tailwind", "jest", "accessibility", "git", "next.js"],
        literal=[
            "Built a React and TypeScript design system with Tailwind used by 12 teams",
            "Improved accessibility to WCAG AA and tested with Jest",
            "Migrated the marketing site to Next.js, doubling Lighthouse scores",
            "Wrote responsive HTML and CSS for the checkout flow",
        ],
        narrative=[
            "Created a shared library of interface components that a dozen product teams reuse",
            "Made the web app usable with screen readers and keyboard-only navigation, backed by automated tests",
            "Rebuilt the public website with server-side rendering and made pages load twice as fast",
            "Crafted the layouts and styling for the purchase flow across phones and desktops",
        ]),
    "devops_engineer": dict(
        title="DevOps Engineer",
        skills=["kubernetes", "docker", "terraform", "aws", "ci/cd", "linux", "prometheus", "grafana", "python", "ansible", "monitoring"],
        literal=[
            "Ran Kubernetes clusters on AWS provisioned with Terraform",
            "Built CI/CD pipelines with GitHub Actions and Docker",
            "Set up Prometheus and Grafana monitoring and alerting",
            "Automated Linux server configuration with Ansible",
        ],
        narrative=[
            "Operated container orchestration clusters in the cloud, all defined as code",
            "Created automated build and release pipelines that ship dozens of times per day",
            "Put dashboards and paging alerts in place so on-call engineers see problems early",
            "Scripted server setup so machines are reproducible without manual steps",
        ]),
}

# graded relevance: same role = 2, adjacent = 1
ADJACENT = {
    "ml_engineer": ["data_engineer", "backend_engineer"],
    "data_analyst": ["data_engineer", "ml_engineer"],
    "data_engineer": ["data_analyst", "backend_engineer", "ml_engineer"],
    "backend_engineer": ["devops_engineer", "data_engineer"],
    "frontend_engineer": ["backend_engineer"],
    "devops_engineer": ["backend_engineer"],
}
FIRST = ["Aarav", "Maya", "Liam", "Sofia", "Noah", "Priya", "Ethan", "Zara", "Lucas", "Ananya", "Omar", "Elena",
         "Kenji", "Amara", "Diego", "Hana", "Arjun", "Chloe", "Mateo", "Nia", "Ravi", "Isla", "Tariq", "Mei",
         "Jonas", "Leila", "Felix", "Sana", "Hugo", "Ines"]
LAST = ["Sharma", "Chen", "Okafor", "Garcia", "Novak", "Patel", "Kim", "Silva", "Haddad", "Larsen", "Rossi", "Tanaka"]

JDS = {
    "ml_engineer": """Machine Learning Engineer - GenAI Platform

Requirements:
- Strong Python and PyTorch experience
- Hands-on with LLM applications, RAG and embeddings
- Experience with NLP and machine learning in production
- Docker and AWS deployment

Nice to have:
- Vector database experience
- MLOps practices
""",
    "data_analyst": """Data Analyst - Growth

Requirements:
- Advanced SQL and Excel
- Tableau or Power BI dashboards
- Statistics and A/B testing
- Python and pandas for analysis

Preferred:
- Data visualization storytelling
""",
    "backend_engineer": """Backend Engineer - Platform

Requirements:
- Python with FastAPI, designing REST API services
- PostgreSQL and Redis
- Docker and microservices architecture
- CI/CD pipelines

Nice to have:
- AWS experience
- Git workflows
""",
    "frontend_engineer": """Frontend Engineer - Web App

Requirements:
- React and TypeScript
- HTML and CSS, Tailwind
- Accessibility best practices
- Jest testing

Bonus:
- Next.js
""",
    "devops_engineer": """DevOps / SRE Engineer

Requirements:
- Kubernetes and Docker in production
- Terraform and AWS
- CI/CD pipelines
- Linux and monitoring with Prometheus or Grafana

A plus:
- Ansible
- Python scripting
""",
}


def make_resume(i, role, style):
    p = ROLES[role]
    name = f"{FIRST[i % len(FIRST)]} {random.choice(LAST)}"
    bullets = random.sample(p[style], 3)
    skills = random.sample(p["skills"], k=min(len(p["skills"]), 7))
    # some candidates are weaker: drop skills/bullets
    lines = [name, f"{name.split()[0].lower()}@example.com | Remote", "",
             "SUMMARY", f"{p['title']} with {random.randint(2, 9)} years of experience.", ""]
    if style == "literal":
        lines += ["SKILLS", ", ".join(skills), ""]
    lines += ["EXPERIENCE", f"{p['title']}, Acme Corp (synthetic)"] + [f"- {b}" for b in bullets]
    lines += ["", "EDUCATION", "B.Tech, Computer Science"]
    return name, "\n".join(lines)


def main():
    (ROOT / "data/samples/resumes").mkdir(parents=True, exist_ok=True)
    (ROOT / "data/samples/jds").mkdir(parents=True, exist_ok=True)
    for old in (ROOT / "data/samples/resumes").glob("*.txt"):
        old.unlink()
    meta = {}
    i = 0
    for role in ROLES:
        for n in range(5):
            style = "literal" if n % 2 == 0 else "narrative"
            name, text = make_resume(i, role, style)
            fn = f"{i:02d}_{name.replace(' ', '_')}.txt"
            (ROOT / "data/samples/resumes" / fn).write_text(text, encoding="utf-8")
            meta[fn] = {"role": role, "style": style}
            i += 1
    for role, jd in JDS.items():
        (ROOT / "data/samples/jds" / f"{role}.txt").write_text(jd, encoding="utf-8")
    labels = {role: {fn: (2 if m["role"] == role else 1 if m["role"] in ADJACENT[role] else 0)
                     for fn, m in meta.items()} for role in JDS}
    (ROOT / "eval/labels.json").write_text(json.dumps({"meta": meta, "labels": labels}, indent=1), encoding="utf-8")
    print(f"wrote {i} resumes, {len(JDS)} JDs, eval/labels.json")


if __name__ == "__main__":
    main()
