
import re


def split_paragraphs(text: str) -> list[str]:
    return [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip()
    ]


def split_sentences(paragraph: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", paragraph.strip())
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def chunk_text(
    documents: list[dict],
    chunk_size: int = 1200,
    overlap: int = 200
) -> list[dict]:

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    chunks = []

    def emit(document, text):
        if text.strip():
            chunks.append({
                **document,
                "text": text.strip()
            })

    for document in documents:
        paragraphs = split_paragraphs(document["text"])

        current_sentences = []
        current_length = 0

        for paragraph in paragraphs:
            sentences = split_sentences(paragraph)

            for sentence in sentences:

                # Handle unusually long sentences without losing content.
                if len(sentence) > chunk_size:
                    if current_sentences:
                        emit(document, "\n\n".join(current_sentences))
                        current_sentences = []
                        current_length = 0

                    start = 0

                    while start < len(sentence):
                        end = min(start + chunk_size, len(sentence))
                        emit(document, sentence[start:end])

                        if end == len(sentence):
                            break

                        start = end - overlap

                    continue

                separator_length = 2 if current_sentences else 0
                candidate_length = current_length + separator_length + len(sentence)

                if candidate_length <= chunk_size:
                    current_sentences.append(sentence)
                    current_length = candidate_length

                else:
                    emit(document, "\n\n".join(current_sentences))

                    # Keep whole trailing sentences as overlap.
                    overlap_sentences = []
                    overlap_length = 0

                    for previous in reversed(current_sentences):
                        added_length = len(previous) + (
                            2 if overlap_sentences else 0
                        )

                        if overlap_length + added_length > overlap:
                            break

                        overlap_sentences.insert(0, previous)
                        overlap_length += added_length

                    current_sentences = overlap_sentences.copy()
                    current_length = overlap_length

                    separator_length = 2 if current_sentences else 0

                    if current_length + separator_length + len(sentence) > chunk_size:
                        current_sentences = []
                        current_length = 0

                    current_sentences.append(sentence)
                    current_length += len(sentence) + (
                        2 if len(current_sentences) > 1 else 0
                    )

        if current_sentences:
            emit(document, "\n\n".join(current_sentences))

    for index, chunk in enumerate(chunks):
        chunk["chunk_id"] = f"chunk_{index}"

    return chunks
