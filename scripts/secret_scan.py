"""Look for keys, tokens and passwords in tracked files and the git history (TC-33)."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = [re.compile(p) for p in (
    r"sk-[A-Za-z0-9]{20,}", r"AKIA[0-9A-Z]{16}", r"ghp_[A-Za-z0-9]{30,}",
    r"-----BEGIN (RSA |EC )?PRIVATE KEY-----", r"(?i)password\s*=\s*['\"][^'\"]{6,}['\"]",
    r"(?i)api[_-]?key\s*=\s*['\"][A-Za-z0-9]{16,}['\"]")]


def main() -> int:
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout
    findings = []
    for name in files.split():
        path = ROOT / name
        if path.suffix in {".joblib", ".csv", ".png", ".docx"} or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        findings += [f"{name}: {p.pattern}" for p in PATTERNS if p.search(text)]
    history = subprocess.run(["git", "log", "-p", "--all", "--", ".", ":(exclude)*.csv"],
                             cwd=ROOT, capture_output=True, text=True, errors="ignore").stdout
    findings += [f"history: {p.pattern}" for p in PATTERNS if p.search(history)]
    print("\n".join(findings) if findings else "0 findings")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
