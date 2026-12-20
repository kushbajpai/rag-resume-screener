"""Turn uploaded bytes into text. Fail loudly (warnings) rather than silently."""
import io
import re
from pathlib import Path


def parse_bytes(filename: str, data: bytes) -> tuple[str, list[str]]:
    ext = Path(filename).suffix.lower()
    warnings: list[str] = []
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        text = "\n".join((p.extract_text() or "") for p in reader.pages)
        if len(text.strip()) < 50:
            warnings.append("Little/no text extracted - scanned PDF? OCR needed.")
    elif ext == ".docx":
        import docx
        d = docx.Document(io.BytesIO(data))
        text = "\n".join(p.text for p in d.paragraphs)
    else:
        text = data.decode("utf-8", errors="replace")
    text = re.sub(r"[ \t]+", " ", text).strip()
    return text, warnings


def guess_name(text: str, filename: str) -> str:
    """First non-empty short line is usually the name; fall back to filename."""
    for line in text.splitlines():
        line = line.strip()
        if line and len(line.split()) <= 4 and "@" not in line and not re.search(r"\d", line):
            return line
        if line:
            break
    return Path(filename).stem.replace("_", " ").replace("-", " ").title()
