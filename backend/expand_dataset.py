import json
from pathlib import Path

path = Path("tests/evaluation_dataset.json")

with path.open("r", encoding="utf-8") as f:
    dataset = json.load(f)

new_questions = [
    {
        "id": "Q15",
        "question": "What is the purpose of multi-head attention?",
        "answerable": True,
        "expected_answer": "Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions.",
        "relevant_chunk_ids": [],
        "category": "attention",
        "difficulty": "medium"
    },
    {
        "id": "Q16",
        "question": "How does positional encoding provide sequence-order information to the Transformer?",
        "answerable": True,
        "expected_answer": "Positional encodings are added to embeddings to provide information about token positions because the architecture has no recurrence or convolution.",
        "relevant_chunk_ids": [],
        "category": "positional_encoding",
        "difficulty": "medium"
    },
    {
        "id": "Q17",
        "question": "What is the role of residual connections and layer normalization in Transformer sublayers?",
        "answerable": True,
        "expected_answer": "Each sublayer uses a residual connection followed by layer normalization.",
        "relevant_chunk_ids": [],
        "category": "architecture",
        "difficulty": "medium"
    },
    {
        "id": "Q18",
        "question": "Which optimizer and learning-rate schedule did the original Transformer paper use?",
        "answerable": True,
        "expected_answer": "The paper used Adam with a learning-rate schedule that increases during warmup and then decreases proportionally to the inverse square root of the step number.",
        "relevant_chunk_ids": [],
        "category": "training",
        "difficulty": "hard"
    },
    {
        "id": "Q19",
        "question": "What is label smoothing and why was it used in Transformer training?",
        "answerable": True,
        "expected_answer": "Label smoothing assigns some probability mass to incorrect labels during training and can improve model regularization and perplexity while sometimes reducing accuracy.",
        "relevant_chunk_ids": [],
        "category": "training",
        "difficulty": "hard"
    },
    {
        "id": "Q20",
        "question": "What BLEU scores did the Transformer achieve on the WMT 2014 English-to-German and English-to-French translation tasks?",
        "answerable": True,
        "expected_answer": "The paper reports 28.4 BLEU for English-to-German and 41.8 BLEU for English-to-French.",
        "relevant_chunk_ids": [],
        "category": "results",
        "difficulty": "hard"
    }
]

existing_ids = {item["id"] for item in dataset}
for question in new_questions:
    if question["id"] not in existing_ids:
        dataset.append(question)

backup = path.with_suffix(".backup.json")
backup.write_text(json.dumps(json.load(path.open(encoding="utf-8")), indent=2), encoding="utf-8")

path.write_text(json.dumps(dataset, indent=2, ensure_ascii=False), encoding="utf-8")

print("Backup created:", backup)
print("Updated dataset size:", len(dataset))
print("IDs:", [item["id"] for item in dataset])
