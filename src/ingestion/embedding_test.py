
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main():
    print(f"Loading embedding model: {MODEL_NAME}")

    model = SentenceTransformer(MODEL_NAME, device="cpu")

    sample_texts = [
        "Context-aware RAG retrieves relevant document passages.",
        "OCR extracts text from scanned PDF documents.",
        "FAISS searches vectors to find similar text.",
    ]

    embeddings = model.encode(
        sample_texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    print("\nEmbedding model loaded successfully.")
    print(f"Number of texts: {len(sample_texts)}")
    print(f"Embedding matrix shape: {embeddings.shape}")
    print(f"Vector dimension: {embeddings.shape[1]}")
    print(f"First vector norm: {float((embeddings[0] ** 2).sum() ** 0.5):.4f}")


if __name__ == "__main__":
    main()
