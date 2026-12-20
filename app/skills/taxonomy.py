"""Skill taxonomy: canonical skill -> surface forms. Deliberately lexical (Stage 1).
Semantic matching comes later via embeddings."""

TAXONOMY: dict[str, list[str]] = {
    # languages
    "python": [], "java": [], "javascript": ["js"], "typescript": [], "sql": [],
    "golang": [], "rust": [], "c++": [], "bash": ["shell scripting"],
    # ML / AI
    "machine learning": ["ml"], "deep learning": [], "nlp": ["natural language processing"],
    "computer vision": [], "pytorch": [], "tensorflow": [], "scikit-learn": ["sklearn"],
    "pandas": [], "numpy": [], "llm": ["llms", "large language models", "large language model"],
    "rag": ["retrieval augmented generation", "retrieval-augmented generation"],
    "embeddings": ["vector embeddings", "embedding models"],
    "vector database": ["vector databases", "chroma", "pinecone", "faiss", "pgvector"],
    "langchain": [], "prompt engineering": [], "fine-tuning": ["finetuning", "fine tuning"],
    "mlops": [], "feature engineering": [], "a/b testing": ["ab testing", "experimentation"],
    # data
    "tableau": [], "power bi": ["powerbi"], "excel": [], "statistics": ["statistical analysis"],
    "data visualization": ["data visualisation", "dashboards"], "etl": ["data pipelines"],
    "spark": ["pyspark"], "airflow": [], "kafka": [], "dbt": [], "snowflake": [],
    "data warehouse": ["data warehousing", "bigquery", "redshift"],
    # backend
    "rest api": ["rest apis", "restful", "restful apis", "api development"],
    "fastapi": [], "django": [], "flask": [], "node.js": ["nodejs"], "spring boot": [],
    "microservices": [], "graphql": [], "postgresql": ["postgres"], "mysql": [],
    "mongodb": [], "redis": [], "grpc": [],
    # frontend
    "react": ["reactjs", "react.js"], "vue": ["vue.js"], "angular": [], "html": [], "css": [],
    "tailwind": ["tailwindcss"], "next.js": ["nextjs"], "jest": [], "accessibility": ["a11y", "wcag"],
    "webpack": ["vite"],
    # devops / cloud
    "docker": [], "kubernetes": ["k8s"], "terraform": [], "aws": ["amazon web services"],
    "gcp": ["google cloud"], "azure": [], "ci/cd": ["github actions", "jenkins", "gitlab ci"],
    "linux": [], "prometheus": [], "grafana": [], "ansible": [],
    "monitoring": ["observability"], "git": [], "agile": ["scrum"],
}
