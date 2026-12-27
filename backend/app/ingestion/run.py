
import json
from pathlib import Path

from app.ingestion.parser import extract_pdf
from app.ingestion.chunker import chunk_text


BACKEND_DIR = Path(__file__).resolve().parents[2]
UPLOAD_DIR = BACKEND_DIR / "data" / "uploads"
OUTPUT_DIR = BACKEND_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def ingest_pdf(pdf_path: str):

    documents = extract_pdf(pdf_path)

    chunks = chunk_text(documents)

    output_file = OUTPUT_DIR / "chunks.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(chunks, file, indent=2, ensure_ascii=False)

    print(f"Pages extracted: {len(documents)}")
    print(f"Chunks generated: {len(chunks)}")
    print(f"Output saved: {output_file}")

    return chunks


if __name__ == "__main__":

    pdf_files = list(UPLOAD_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found in data/uploads")
    else:
        ingest_pdf(str(pdf_files[0]))
