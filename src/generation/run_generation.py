"""Command-line interface for the RAG answer generator."""

import argparse

from src.generation import generate_answer
from src.generation.answer_generator import (
    DEFAULT_INDEX_PATH,
    DEFAULT_METADATA_PATH,
)


def main():
    parser = argparse.ArgumentParser(
        description="Ask a question using the local document RAG system."
    )
    parser.add_argument(
        "question",
        nargs="*",
        help="Question to ask",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of retrieved chunks to use (default: 3)",
    )
    parser.add_argument(
        "--model",
        default="llama3.2:3b",
        help="Ollama model name",
    )
    parser.add_argument(
        "--index",
        default=DEFAULT_INDEX_PATH,
        help="Path to the FAISS index file.",
    )
    parser.add_argument(
        "--metadata",
        default=DEFAULT_METADATA_PATH,
        help="Path to the FAISS metadata JSON file.",
    )
    args = parser.parse_args()

    question = " ".join(args.question).strip()
    if not question:
        question = input("Enter your question: ").strip()

    try:
        result = generate_answer(
            question,
            top_k=args.top_k,
            model=args.model,
            index_path=args.index,
            metadata_path=args.metadata,
        )
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    print("\n" + "=" * 60)
    print("QUESTION")
    print("=" * 60)
    print(result["question"])

    print("\nANSWER")
    print("=" * 60)
    print(result["answer"])

    print("\nSOURCES")
    print("=" * 60)

    if not result["sources"]:
        print("No supporting sources were retrieved.")
    else:
        for source in result["sources"]:
            print(f"[{source['citation_id']}] {source['file_name']}")

            if source["page_numbers"]:
                pages = ", ".join(map(str, source["page_numbers"]))
                print(f"    Pages: {pages}")

            if source["sections"]:
                print(f"    Sections: {', '.join(source['sections'])}")

    print(f"\nModel: {result['model']}")


if __name__ == "__main__":
    main()
