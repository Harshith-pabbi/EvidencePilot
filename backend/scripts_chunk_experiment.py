import json
from pathlib import Path

from app.ingestion.parser import extract_pdf
from app.ingestion.chunker import chunk_text

PDF_PATH = Path("data/uploads/1706.03762v7.pdf")
OUTPUT_ROOT = Path("data/processed/chunk_experiments")

documents = extract_pdf(str(PDF_PATH))

configs = [
    ("800_120", 800, 120),
    ("500_75", 500, 75),
]

for name, chunk_size, overlap in configs:
    chunks = chunk_text(
        documents,
        chunk_size=chunk_size,
        overlap=overlap,
    )

    output_dir = OUTPUT_ROOT / name
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "chunks.json"

    with output_file.open("w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)

    print(f"\nConfiguration: {name}")
    print(f"Chunk count: {len(chunks)}")
    print(f"Saved: {output_file}")

print("\nChunk generation complete.")
