# smoke_test.py
import asyncio
from paper_wiki import Paper, Takeaway, ingest_paper, query
import cognee

async def main():
    print("Pruning...")
    await cognee.prune.prune_data()
    await cognee.prune.prune_system(metadata=True)
    
    print("Ingesting 1 paper...")
    await ingest_paper(
        Paper(paper_id="arxiv:1707.06347", title="PPO",
              authors=["Schulman"], year=2017),
        Takeaway(paper_id="arxiv:1707.06347",
                 note="PPO uses a clipped surrogate objective to bound policy updates "
                      "without TRPO's hard KL constraint. Clip ratio typically 0.2."),
    )
    
    print("Querying...")
    results = await query("What is PPO?", session_id="test")
    for r in results:
        print(r)

asyncio.run(main())