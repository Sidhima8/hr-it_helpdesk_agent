"""CLI script to chunk and embed docs/*.md into Postgres pgvector."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.rag import ingest_policies


def main() -> None:
    result = ingest_policies()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
