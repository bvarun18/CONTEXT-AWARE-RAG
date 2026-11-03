
"""Expand the RAG evaluation dataset with additional candidate questions.

The new labels are provisional and must be manually checked against
the source documents before using the dataset for final reporting.
"""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "data" / "evaluation" / "questions.json"

ADDITIONAL_QUESTIONS = [
    {
        "id": "Q06",
        "question": "What role does a language model play in RAG?",
        "expected_answer": "The language model uses retrieved evidence to generate an answer.",
        "relevant_files": ["rag_with_headings.pdf", "rag_basics.txt"],
        "answerable": True,
    },
    {
        "id": "Q07",
        "question": "What is the difference between retrieving documents and generating an answer?",
        "expected_answer": "Retrieval finds relevant evidence, while generation uses that evidence to produce a response.",
        "relevant_files": ["rag_with_headings.pdf", "rag_basics.txt"],
        "answerable": True,
    },
    {
        "id": "Q08",
        "question": "Why should a RAG answer be grounded in retrieved evidence?",
        "expected_answer": "Grounding helps keep answers supported by the available documents rather than invented claims.",
        "relevant_files": ["rag_with_headings.pdf", "rag_basics.txt"],
        "answerable": True,
    },
    {
        "id": "Q09",
        "question": "What is the purpose of evaluating retrieval quality?",
        "expected_answer": "Retrieval evaluation measures whether relevant evidence is found and ranked effectively.",
        "relevant_files": ["rag_with_headings.pdf", "rag_project_notes.docx"],
        "answerable": True,
    },
    {
        "id": "Q10",
        "question": "What does Recall@K measure in information retrieval?",
        "expected_answer": "Recall@K measures the fraction of relevant items retrieved within the top K results.",
        "relevant_files": ["rag_with_headings.pdf"],
        "answerable": True,
    },
    {
        "id": "Q11",
        "question": "What does Mean Reciprocal Rank measure?",
        "expected_answer": "MRR averages the reciprocal rank of the first relevant result across queries.",
        "relevant_files": ["rag_with_headings.pdf"],
        "answerable": True,
    },
    {
        "id": "Q12",
        "question": "How can OCR help process scanned PDF documents?",
        "expected_answer": "OCR extracts machine-readable text from scanned document images.",
        "relevant_files": ["scanned_ocr_test.pdf", "rag_project_notes.docx"],
        "answerable": True,
    },
    {
        "id": "Q13",
        "question": "What is the purpose of document metadata in retrieval?",
        "expected_answer": "Metadata records document attributes that can help identify, organize, and trace retrieved evidence.",
        "relevant_files": ["rag_project_notes.docx", "rag_retrieval_notes.html"],
        "answerable": True,
    },
    {
        "id": "Q14",
        "question": "Why might fixed-size chunks split related information apart?",
        "expected_answer": "Fixed-size boundaries may divide related content that would be more useful together.",
        "relevant_files": ["rag_project_notes.docx", "rag_retrieval_notes.html"],
        "answerable": True,
    },
    {
        "id": "Q15",
        "question": "Why can preserving document headings help retrieval?",
        "expected_answer": "Headings provide structural context that can help interpret and locate relevant passages.",
        "relevant_files": ["rag_with_headings.pdf", "rag_project_notes.docx"],
        "answerable": True,
    },
    {
        "id": "Q16",
        "question": "Which retrieval model achieved the highest accuracy on the official Mars City 2099 census?",
        "expected_answer": "",
        "relevant_files": [],
        "answerable": False,
    },
    {
        "id": "Q17",
        "question": "What is the exact population of Mars City in 2099?",
        "expected_answer": "",
        "relevant_files": [],
        "answerable": False,
    },
    {
        "id": "Q18",
        "question": "What is the name of the author of the RAG paper mentioned in the project documents?",
        "expected_answer": "",
        "relevant_files": [],
        "answerable": False,
    },
    {
        "id": "Q19",
        "question": "What was the measured production throughput of the deployed RAG system?",
        "expected_answer": "",
        "relevant_files": [],
        "answerable": False,
    },
    {
        "id": "Q20",
        "question": "What is the exact GPU memory consumption of the system during production inference?",
        "expected_answer": "",
        "relevant_files": [],
        "answerable": False,
    },
]


def main():
    with DATASET_PATH.open("r", encoding="utf-8") as file:
        existing = json.load(file)

    existing_ids = {item["id"] for item in existing}
    additions = [
        item for item in ADDITIONAL_QUESTIONS
        if item["id"] not in existing_ids
    ]

    combined = existing + additions

    with DATASET_PATH.open("w", encoding="utf-8") as file:
        json.dump(combined, file, indent=2, ensure_ascii=False)
        file.write("\n")

    print(f"Existing questions: {len(existing)}")
    print(f"New questions added: {len(additions)}")
    print(f"Total questions: {len(combined)}")
    print("Review all provisional labels before final evaluation.")


if __name__ == "__main__":
    main()
