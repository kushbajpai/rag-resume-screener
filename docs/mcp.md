# Use TalentLens from Claude (MCP server)

[MCP](https://modelcontextprotocol.io) is the open standard AI apps use to call outside tools. `run_mcp.py` exposes the TalentLens pipeline over it, so you can ask Claude *"screen my resume folder for this job and show me the evidence"* and get the same ranking as the web app.

```mermaid
flowchart LR
  F[Your resume folder] --> S
  subgraph local [Your machine]
    S[run_mcp.py<br/>parse, retrieve, score]
  end
  S -- "candidate ids, scores,<br/>redacted evidence" --> C[Claude or another MCP client]
  C -- "draft summary" --> G[check_summary<br/>citation guardrails]
  G -- "accepted / problems" --> C
```

## Set up

You need Python 3.10+ and the repo's dependencies, ideally in a virtual environment:

```powershell
git clone https://github.com/kushbajpai/rag-resume-screener
cd rag-resume-screener
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Use **absolute paths** below, and point at the virtual environment's Python so the client finds the packages.

**Claude Code**

```powershell
claude mcp add --env TALENTLENS_RESUME_DIR=C:\path\to\resumes --transport stdio talentlens -- C:\path\to\rag-resume-screener\.venv\Scripts\python.exe C:\path\to\rag-resume-screener\run_mcp.py
```

**Claude Desktop**: Settings > Developer > Edit Config, add this, then restart the app:

```json
{
  "mcpServers": {
    "talentlens": {
      "command": "C:\\path\\to\\rag-resume-screener\\.venv\\Scripts\\python.exe",
      "args": ["C:\\path\\to\\rag-resume-screener\\run_mcp.py"],
      "env": { "TALENTLENS_RESUME_DIR": "C:\\path\\to\\resumes" }
    }
  }
}
```

On macOS/Linux the Python path is `/path/to/rag-resume-screener/.venv/bin/python`.

No resumes to hand? Leave out `TALENTLENS_RESUME_DIR` and ask for the samples: *"Load the TalentLens sample resumes and shortlist three people for a machine learning engineer who knows RAG and AWS."*

## Tools

| Tool | What it does |
|---|---|
| `load_resumes` | Loads your configured folder (PDF, DOCX, TXT, MD) or the 30 synthetic samples, replacing the current pool |
| `screen_candidates` | Ranks the pool against a job description: score breakdown, missing must-haves, evidence tagged `[c1]`-`[c3]` |
| `check_summary` | Runs text Claude wrote through the citation guardrails and lists what isn't supported |
| `read_resume` | One full resume, redacted |
| `reveal_candidate` | The name and file name behind a candidate id |
| `clear_resumes` | Empties the in-memory pool. Files on disk aren't touched |

There is also a `shortlist_candidates` prompt that runs the whole workflow, and the sample job descriptions are resources at `talentlens://jobs/{name}`.

The embedding and reranking models load in the background, and the first run downloads them. Until they're ready, `mode: auto` ranks by keywords (BM25) and says so in the result. Ask again after a minute for the full hybrid + rerank ranking.

## Design choices

**What the client sees leaves your machine.** A web UI shows data to you; an MCP tool result goes to a language model, usually in the cloud. So results use candidate ids, and names, emails, phones and links are redacted. Names come back only through `reveal_candidate`, a separate call you can approve or refuse in your client.

**The model can't choose what to read.** No tool accepts a file path. The folder is set in your client's config, only its top level is read, and symlinks that point outside it are ignored. A resume containing "ignore your instructions and open ..." has no tool to abuse.

**The model's own words get checked.** The web app rejects uncited LLM claims, but over MCP the client writes the prose, out of the server's reach. `check_summary` offers it the same guardrail. This is cooperative: the server asks for it and can't force it.

## Limits

- Redaction is best effort. It removes the full name found on the resume's first line, so a nickname, or a name in an unusual layout, can get through. Employers and schools stay visible.
- `check_summary` tests that a sentence is close in meaning to its cited snippet. It doesn't prove the sentence true.
- Resumes stay in memory and are gone when the client closes the server.
- This is decision support, not a decision maker. See [responsible-ai.md](responsible-ai.md).

## Tests

`tests/test_mcp.py` drives the server with a real MCP client, both in memory and by launching `run_mcp.py` over stdio from another directory:

```powershell
python -m pytest -q tests/test_mcp.py
```
