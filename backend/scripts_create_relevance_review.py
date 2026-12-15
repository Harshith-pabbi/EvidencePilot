import json
import csv
from pathlib import Path

configs = {
    "baseline_1200_200": Path("data/processed/reranked_top5.json"),
    "chunk_800_120": Path("data/processed/chunk_experiments/800_120/reranked_top5.json"),
    "chunk_500_75": Path("data/processed/chunk_experiments/500_75/reranked_top5.json"),
}

output = Path("data/processed/chunk_experiments/relevance_review.csv")
rows = []

for config, filepath in configs.items():
    with open(filepath, encoding="utf-8") as f:
        queries = json.load(f)

    for query in queries:
        for rank, item in enumerate(query["top5"][:5], start=1):
            rows.append({
                "configuration": config,
                "query": query["question"],
                "rank": rank,
                "chunk_id": item["chunk_id"],
                "reranker_score": item["reranker_score"],
                "text": item["text"],
                "relevance_grade": "",
                "review_notes": ""
            })

output.parent.mkdir(parents=True, exist_ok=True)

with open(output, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("Review rows:", len(rows))
print("Saved:", output.resolve())
