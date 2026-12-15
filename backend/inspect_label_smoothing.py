import json
from pathlib import Path

for filename in ["data/chunks.json", "data/processed/chunks.json"]:
    path = Path(filename)
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        print("FOUND:", path)
        chunks = data if isinstance(data, list) else data.get("chunks", [])
        for chunk in chunks:
            cid = chunk.get("chunk_id") or chunk.get("id")
            if cid in ["chunk_23", "chunk_24", "chunk_25"]:
                print("\n---", cid, "---")
                print(chunk.get("text", chunk.get("content", "")))
        break
else:
    print("chunks.json not found in expected locations")
