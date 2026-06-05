"""
End-to-end CLI test script.

Run from project root:
    python scripts/test_pipeline.py <youtube_url>

What it does:
  1. Ingests the video (fetch -> split -> embed -> store).
  2. Prints step-by-step timings.
  3. Summarizes the video (map_reduce).
  4. Asks a few example questions and prints the answers + metrics.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# Add project root to path so `app.*` imports work when running directly
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from rich import print as rprint  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.pipeline.ingestion import IngestionPipeline  # noqa: E402
from app.pipeline.retrieval import RetrievalPipeline  # noqa: E402
from app.pipeline.summarization import SummarizationPipeline  # noqa: E402


def main(url: str) -> None:
    settings = get_settings()
    rprint(f"[cyan]Embedding model:[/cyan] {settings.embedding_model}")
    rprint(f"[cyan]LLM model:[/cyan] {settings.llm_model}")
    rprint()

    # Step 1: ingestion
    rprint("[bold yellow]=== STEP 1: INGESTION ===[/bold yellow]")
    ingest = IngestionPipeline().run(url)
    for s in ingest.steps:
        rprint(f"  - {s.name}: {s.status} ({s.duration_ms} ms)")
    if not ingest.success:
        rprint(f"[red]Ingestion failed:[/red] {ingest.error}")
        return
    rprint(f"[green]Indexed {ingest.metadata.get('num_chunks', '?')} chunks[/green]")
    rprint()

    # Step 2: summarization
    rprint("[bold yellow]=== STEP 2: SUMMARIZATION (map_reduce) ===[/bold yellow]")
    summ = SummarizationPipeline().run(url, strategy="map_reduce", evaluate=True)
    for s in summ.steps:
        rprint(f"  - {s.name}: {s.status} ({s.duration_ms} ms)")
    rprint(f"\n[green]Title:[/green] {summ.title}")
    rprint(f"[green]Channel:[/green] {summ.channel}")
    rprint(f"\n[bold]Summary:[/bold]\n{summ.summary}\n")
    rprint(f"[green]Metrics:[/green] {json.dumps(summ.metrics, indent=2)}")
    rprint()

    # Step 3: questions
    rprint("[bold yellow]=== STEP 3: QUESTION ANSWERING ===[/bold yellow]")
    questions = [
        "What is the main topic of the video?",
        "Who is the speaker / presenter?",
        "List 3 key takeaways.",
    ]
    retr = RetrievalPipeline()
    for q in questions:
        rprint(f"\n[bold]Q:[/bold] {q}")
        res = retr.run(url, q, evaluate=True)
        for s in res.steps:
            rprint(f"  - {s.name}: {s.status} ({s.duration_ms} ms)")
        rprint(f"[bold]A:[/bold] {res.answer}")
        rprint(f"[dim]Metrics: {json.dumps(res.metrics, indent=2)}[/dim]")
        if res.sources:
            rprint("[dim]Top source:[/dim]")
            rprint(f"  [{res.sources[0].start_ts}-{res.sources[0].end_ts}] "
                   f"{res.sources[0].content[:200]}...")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        rprint("[red]Usage:[/red] python scripts/test_pipeline.py <youtube_url>")
        sys.exit(1)
    main(sys.argv[1])
