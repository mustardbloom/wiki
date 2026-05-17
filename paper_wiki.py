"""
PaperGraph — a self-improving paper wiki.

Three operations, split by where they write:

    ingest_paper / read_session  -> Redis (hot, per-reading-session)
    promote_session              -> Cognee permanent graph (cold, durable)
    query / record_feedback      -> Reads graph, falls through Redis session
    lint_wiki                    -> On-demand graph hygiene

Run with `python -m paper_wiki <command>` (see __main__ block at bottom).
"""

from __future__ import annotations

import asyncio
import os
import sys
from dataclasses import dataclass
from typing import Optional

# IMPORTANT: load .env before importing cognee
from dotenv import load_dotenv
load_dotenv()

import cognee


# ----------------------------------------------------------------------------
# Data shapes
# ----------------------------------------------------------------------------

@dataclass
class Paper:
    paper_id: str         # canonical id, e.g. "arxiv:2402.03300"
    title: str
    authors: list[str]
    year: int
    url: Optional[str] = None


@dataclass
class Takeaway:
    paper_id: str
    note: str             # the user's 2-10 sentence summary
    highlights: list[str] = None    # raw quotes from the paper
    questions: list[str] = None     # open questions the reader had
    linked_papers: list[str] = None # paper_ids the reader explicitly connected


# ----------------------------------------------------------------------------
# Ingest — Redis session, then promote to graph
# ----------------------------------------------------------------------------

def _reading_session(paper_id: str) -> str:
    """Session id convention: one Redis session per paper-reading."""
    return f"reading:{paper_id}"


async def read_session(paper: Paper, raw_note: str) -> None:
    """
    Write a draft note + paper metadata into Redis session memory.

    Cheap, no LLM cost. Used while the reader is still actively reading and
    the takeaway is half-baked. Promote later via promote_session().
    """
    sid = _reading_session(paper.paper_id)
    header = (
        f"PAPER: {paper.title} ({paper.year}) by {', '.join(paper.authors)}\n"
        f"ID: {paper.paper_id} | URL: {paper.url or 'n/a'}\n"
    )
    await cognee.remember(header + "\nDRAFT NOTE:\n" + raw_note, session_id=sid)


async def add_highlight(paper_id: str, highlight: str) -> None:
    await cognee.remember(f"HIGHLIGHT: {highlight}", session_id=_reading_session(paper_id))


async def add_question(paper_id: str, question: str) -> None:
    await cognee.remember(f"OPEN QUESTION: {question}", session_id=_reading_session(paper_id))


async def promote_session(paper: Paper, final_takeaway: Takeaway) -> None:
    """
    Distill a reading session into the permanent graph.

    Writes the structured takeaway directly to cognee (no session_id), which
    triggers the cognify pipeline: entity extraction, embedding, graph merge.

    Open questions stay in Redis — they're not yet knowledge.
    """
    body = [
        f"PAPER: {paper.title} ({paper.year})",
        f"ID: {paper.paper_id}",
        f"AUTHORS: {', '.join(paper.authors)}",
        "",
        "TAKEAWAY:",
        final_takeaway.note,
    ]
    if final_takeaway.linked_papers:
        body.append("")
        body.append("RELATED PAPERS (reader-confirmed):")
        for pid in final_takeaway.linked_papers:
            body.append(f"  - {pid}")

    # No session_id → goes to permanent graph through cognify pipeline
    await cognee.remember("\n".join(body))


async def ingest_paper(paper: Paper, takeaway: Takeaway) -> None:
    """Convenience: one-shot ingest for papers you've already finished reading."""
    await read_session(paper, takeaway.note)
    await promote_session(paper, takeaway)


# ----------------------------------------------------------------------------
# Query + Self-improve
# ----------------------------------------------------------------------------

async def query(question: str, session_id: str = "default") -> list:
    """
    Ask the wiki a research question.

    Recall checks the session cache first (recent Q&A history) then falls
    through to graph traversal.
    """
    results = await cognee.recall(question, session_id=session_id)
    return results


async def record_feedback(
    session_id: str,
    score: float,
    critique: str,
    error_type: str = "incomplete_coverage",
) -> None:
    """
    Record reader feedback on the last answer.

    Low-score critiques (< 3/5) are themselves ingested as a takeaway so the
    next cognify pass can pick up the missing edges the reader pointed out.
    """
    # 1. Attach feedback to the last Q&A in this session
    qas = await cognee.session.get_session(session_id=session_id, last_n=1)
    if qas:
        await cognee.session.add_feedback(
            session_id=session_id,
            qa_id=qas[-1].qa_id,
            feedback_score=int(score),
            feedback_text=critique,
        )

    # 2. If the answer was bad, ingest the critique itself as a structured note
    if score < 3:
        feedback_note = (
            f"FEEDBACK NOTE (error_type={error_type}, score={score}):\n"
            f"{critique}\n\n"
            f"This was raised in response to a low-scoring answer in "
            f"session {session_id}. Treat as a directive for graph improvement."
        )
        await cognee.remember(feedback_note)


# ----------------------------------------------------------------------------
# Lint — on-demand graph hygiene
# ----------------------------------------------------------------------------

async def lint_wiki() -> dict:
    """
    Run dedupe / conflict / stale checks on the graph.

    Returns a report — does NOT auto-delete anything. The reader decides.

    For the hackathon demo, this is intentionally simple. A v2 would use
    cognee's improve() pipeline + custom Cypher queries against the graph.
    """
    report = {
        "duplicates": [],         # [(canonical_id, [duplicate_ids])]
        "conflicts": [],          # [(concept, [conflicting_takeaway_ids])]
        "stale": [],              # [paper_ids untouched 6+ months]
        "orphan_concepts": [],    # concepts referenced by exactly one paper
    }

    # Stub: in the real impl, query the graph store directly.
    # cognee exposes the graph store via its data layer; for the demo
    # we wrap that here.
    print("Lint pass — placeholder. Implement with graph store queries.")
    return report


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

async def _cli_main(argv: list[str]) -> int:
    if not argv:
        print("usage: python -m paper_wiki {lint|query <question>}")
        return 1
    cmd = argv[0]
    if cmd == "lint":
        report = await lint_wiki()
        print(report)
        return 0
    if cmd == "query":
        if len(argv) < 2:
            print("usage: python -m paper_wiki query <question>")
            return 1
        results = await query(" ".join(argv[1:]))
        for r in results:
            print(r)
        return 0
    print(f"unknown command: {cmd}")
    return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(_cli_main(sys.argv[1:])))
