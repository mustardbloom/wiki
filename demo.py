"""
PaperGraph demo — baseline → feedback → improved.

Run:
    python demo.py

Prereqs:
    - Redis running on localhost:6379
    - .env with LLM_API_KEY and Redis vars (see SUBMISSION.md)
"""

import asyncio
import cognee


from paper_wiki import (
    Paper,
    Takeaway,
    ingest_paper,
    query,
    record_feedback,
)


# ----------------------------------------------------------------------------
# Baseline corpus — 3 papers
# ----------------------------------------------------------------------------

BASELINE_PAPERS = [
    (
        Paper(
            paper_id="arxiv:1707.06347",
            title="Proximal Policy Optimization Algorithms",
            authors=["John Schulman", "Filip Wolski", "Prafulla Dhariwal",
                     "Alec Radford", "Oleg Klimov"],
            year=2017,
            url="https://arxiv.org/abs/1707.06347",
        ),
        Takeaway(
            paper_id="arxiv:1707.06347",
            note=(
                "PPO replaces TRPO's hard KL constraint with a clipped surrogate "
                "objective. The clip ratio (typically 0.2) bounds how far the "
                "new policy can move from the old one in a single update. "
                "Simpler than TRPO, comparable performance, easier to implement."
            ),
        ),
    ),
    (
        Paper(
            paper_id="arxiv:2402.03300",
            title="DeepSeekMath: Pushing the Limits of Mathematical Reasoning",
            authors=["Zhihong Shao", "Peiyi Wang", "Qihao Zhu", "et al."],
            year=2024,
            url="https://arxiv.org/abs/2402.03300",
        ),
        Takeaway(
            paper_id="arxiv:2402.03300",
            note=(
                "Introduces GRPO (Group Relative Policy Optimization). Instead "
                "of learning a value function, GRPO samples G outputs per prompt "
                "and uses the group-relative reward as the advantage. Removes the "
                "critic, saves memory, works well for reasoning tasks where "
                "rewards are sparse and binary."
            ),
            linked_papers=["arxiv:1707.06347"],  # builds on PPO
        ),
    ),
    (
        Paper(
            paper_id="arxiv:2501.12948",
            title="DeepSeek-R1: Incentivizing Reasoning via RL",
            authors=["DeepSeek-AI"],
            year=2025,
            url="https://arxiv.org/abs/2501.12948",
        ),
        Takeaway(
            paper_id="arxiv:2501.12948",
            note=(
                "Applies GRPO at scale for reasoning. R1-Zero shows pure-RL "
                "training from a base model produces emergent reasoning. R1 adds "
                "a cold-start SFT stage for readability. Reward is rule-based "
                "(answer correctness + format), no learned reward model."
            ),
            linked_papers=["arxiv:2402.03300"],  # uses GRPO
        ),
    ),
]


# ----------------------------------------------------------------------------
# Papers added for the improved run — 6 papers
# ----------------------------------------------------------------------------

IMPROVED_PAPERS = [
    (
        Paper(
            paper_id="arxiv:2305.18290",
            title="Direct Preference Optimization",
            authors=["Rafael Rafailov", "Archit Sharma", "Eric Mitchell", "et al."],
            year=2023,
            url="https://arxiv.org/abs/2305.18290",
        ),
        Takeaway(
            paper_id="arxiv:2305.18290",
            note=(
                "DPO skips the reward model entirely. Derives a closed-form "
                "loss directly on preference pairs that's equivalent to RLHF "
                "under a specific reward parameterization. Outcome-supervised: "
                "uses final preference, not per-step rewards."
            ),
        ),
    ),
    (
        Paper(
            paper_id="arxiv:2305.20050",
            title="Let's Verify Step by Step",
            authors=["Hunter Lightman", "Vineet Kosaraju", "Yura Burda", "et al."],
            year=2023,
            url="https://arxiv.org/abs/2305.20050",
        ),
        Takeaway(
            paper_id="arxiv:2305.20050",
            note=(
                "Process Reward Models (PRMs) supervise each reasoning step "
                "rather than only the final answer. For math reasoning, PRMs "
                "beat outcome reward models substantially. Key insight: for "
                "sparse-reward tasks, per-step credit assignment fixes the "
                "exploration problem ORMs can't solve."
            ),
        ),
    ),
    (
        Paper(
            paper_id="arxiv:2211.14275",
            title="Solving math word problems with process- and outcome-based feedback",
            authors=["Jonathan Uesato", "Nate Kushman", "Ramana Kumar", "et al."],
            year=2022,
            url="https://arxiv.org/abs/2211.14275",
        ),
        Takeaway(
            paper_id="arxiv:2211.14275",
            note=(
                "First systematic comparison of process- vs outcome-based "
                "feedback for math reasoning. Process supervision yields higher "
                "trace-level correctness even when final-answer accuracy is "
                "similar. Foundational work for the PRM line."
            ),
            linked_papers=["arxiv:2305.20050"],
        ),
    ),
    (
        Paper(
            paper_id="arxiv:2210.10760",
            title="Scaling Laws for Reward Model Overoptimization",
            authors=["Leo Gao", "John Schulman", "Jacob Hilton"],
            year=2023,
            url="https://arxiv.org/abs/2210.10760",
        ),
        Takeaway(
            paper_id="arxiv:2210.10760",
            note=(
                "Quantifies reward hacking. Gold reward (true objective) and "
                "proxy reward (learned RM) diverge as you optimize harder. "
                "Optimal KL distance from initial policy depends on RM size. "
                "Critical trade-off for anyone tuning RL reward shaping: harder "
                "optimization ≠ better outcomes."
            ),
        ),
    ),
    (
        Paper(
            paper_id="arxiv:2203.02155",
            title="Training Language Models to Follow Instructions with Human Feedback",
            authors=["Long Ouyang", "Jeffrey Wu", "Xu Jiang", "et al."],
            year=2022,
            url="https://arxiv.org/abs/2203.02155",
        ),
        Takeaway(
            paper_id="arxiv:2203.02155",
            note=(
                "InstructGPT. Three-stage pipeline: SFT, reward model from "
                "human preferences, PPO against the RM with KL penalty to SFT "
                "baseline. Established the canonical RLHF recipe everything "
                "since references."
            ),
        ),
    ),
    (
        Paper(
            paper_id="arxiv:2212.08073",
            title="Constitutional AI: Harmlessness from AI Feedback",
            authors=["Yuntao Bai", "Saurav Kadavath", "Sandipan Kundu", "et al."],
            year=2022,
            url="https://arxiv.org/abs/2212.08073",
        ),
        Takeaway(
            paper_id="arxiv:2212.08073",
            note=(
                "RLAIF — replace human feedback with AI feedback against a "
                "written constitution. Two phases: SL from self-critiques + "
                "revisions, then RL from preferences generated by another LLM "
                "judging against the constitution."
            ),
        ),
    ),
]


# ----------------------------------------------------------------------------
# The query — same in both runs
# ----------------------------------------------------------------------------

DEMO_QUERY = (
    "I'm designing reward shaping for an agentic RL task with sparse rewards. "
    "What approaches should I consider and what are the trade-offs?"
)

DEMO_SESSION = "demo:reward_shaping"
DEMO_SESSION_AFTER = "demo:reward_shaping_v2"


# ----------------------------------------------------------------------------
# Demo flow
# ----------------------------------------------------------------------------

async def ingest_corpus(corpus):
    for paper, takeaway in corpus:
        print(f"  ingesting: {paper.title}")
        await ingest_paper(paper, takeaway)


async def run_demo():
    print("=" * 70)
    print("PHASE 1 — BASELINE: ingest 3 papers")
    print("=" * 70)
    await ingest_corpus(BASELINE_PAPERS)

    print("\n" + "=" * 70)
    print("BASELINE QUERY")
    print("=" * 70)
    print(f"Q: {DEMO_QUERY}\n")
    baseline_answer = await query(DEMO_QUERY, session_id=DEMO_SESSION)
    for r in baseline_answer:
        print(r)

    print("\n" + "=" * 70)
    print("PHASE 2 — FEEDBACK")
    print("=" * 70)
    critique = (
        "Missed process reward models — for sparse-reward tasks PRM is the "
        "central approach (see Lightman 2023, Uesato 2022). No discussion of "
        "reward hacking trade-off (Gao 2023). GRPO mentioned but not connected "
        "to variance reduction theory."
    )
    print(f"Recording feedback: score=2/5, critique=...\n{critique[:80]}...")
    await record_feedback(
        session_id=DEMO_SESSION,
        score=2,
        critique=critique,
        error_type="incomplete_coverage",
    )

    print("\n" + "=" * 70)
    print("PHASE 3 — IMPROVE: ingest 6 more papers")
    print("=" * 70)
    await ingest_corpus(IMPROVED_PAPERS)

    print("\n" + "=" * 70)
    print("IMPROVED QUERY (same question as baseline)")
    print("=" * 70)
    print(f"Q: {DEMO_QUERY}\n")
    improved_answer = await query(DEMO_QUERY, session_id=DEMO_SESSION_AFTER)
    for r in improved_answer:
        print(r)

    print("\n" + "=" * 70)
    print("DONE — compare baseline vs improved answers above.")
    print("Paste both into SUBMISSION.md under 'Self-Improvement Evidence'.")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(run_demo())
