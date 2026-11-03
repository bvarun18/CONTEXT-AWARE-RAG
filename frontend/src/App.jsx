
import { useEffect, useState } from "react";
import "./App.css";


const API_URL = "http://127.0.0.1:8000";

function AnswerWithCitations({ answer, sources }) {
  const parts = (answer || "").split(/(\[\d+\])/g);

  return parts.map((part, index) => {
    const match = part.match(/^\[(\d+)\]$/);

    if (!match) return part;

    const citationId = Number(match[1]);
    const exists = sources.some(
      (source) => source.citation_id === citationId
    );

    if (!exists) return part;

    return (
      <a
        key={`${citationId}-${index}`}
        className="inline-citation"
        href={`#source-${citationId}`}
        title={`View source ${citationId}`}
      >
        {part}
      </a>
    );
  });
}

export default function App() {
  const [question, setQuestion] = useState("");
  const [topK, setTopK] = useState(3);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const [selectedFile, setSelectedFile] = useState(null);
  const [uploadId, setUploadId] = useState("");
  const [uploading, setUploading] = useState(false);
  const [uploadMessage, setUploadMessage] = useState("");

  const [documents, setDocuments] = useState([]);
  const [documentsLoading, setDocumentsLoading] = useState(true);
  const [documentsError, setDocumentsError] = useState("");

  async function loadDocuments() {
  try {
    setDocumentsError("");

    const response = await fetch(`${API_URL}/documents`);
    const data = await response.json();

    if (!response.ok) {
      throw new Error("Could not load uploaded papers.");
    }

    setDocuments(data.documents || []);
  } catch (err) {
    setDocumentsError(err.message);
  } finally {
    setDocumentsLoading(false);
  }
}

  async function uploadPaper(event) {
    event.preventDefault();

    if (!selectedFile) {
      setError("Please choose a research paper first.");
      return;
    }

    setUploading(true);
    setError("");
    setResult(null);
    setUploadMessage("");

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
      const response = await fetch(`${API_URL}/upload`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : "The paper could not be uploaded."
        );
      }

      setUploadId(data.upload_id);
      await loadDocuments();
      setUploadMessage(
        `Paper ready: ${data.file_name} — ${data.chunks_indexed} searchable chunks created.`
      );
    } catch (err) {
      setError(
        err.message.includes("Failed to fetch")
          ? "Could not connect to the backend. Make sure FastAPI is running."
          : err.message
      );
    } finally {
      setUploading(false);
    }
  }

  async function askQuestion(event) {
    event.preventDefault();

    const trimmedQuestion = question.trim();

    if (!trimmedQuestion) {
      setError("Please enter a question.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const endpoint = uploadId
        ? `${API_URL}/ask-upload/${uploadId}`
        : `${API_URL}/ask`;

      const response = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: trimmedQuestion,
          top_k: Number(topK),
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : data.detail?.[0]?.msg ||
              "The request could not be completed."
        );
      }

      setResult(data);
    } catch (err) {
      setError(
        err.message.includes("Failed to fetch")
          ? "Could not connect to the backend. Make sure FastAPI is running."
          : err.message
      );
    } finally {
      setLoading(false);
    }
  }

  function handleFileChange(event) {
    const file = event.target.files?.[0] || null;

    setSelectedFile(file);
    setUploadId("");
    setUploadMessage("");
    setResult(null);
    setError("");
  }
  useEffect(() => {
  loadDocuments();
}, []);
  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="/">
          <span className="brand-mark">R</span>
          <span>
            Context<span className="brand-accent">RAG</span>
          </span>
        </a>
        <span className="status">
          <span className="status-dot" /> Local AI
        </span>
      </header>

      <section className="hero">
        <div className="eyebrow">DOCUMENT INTELLIGENCE</div>
        <h1>
          Ask your documents<span>.</span>
        </h1>
        <p>
          Upload a research paper and get evidence-based answers with
          sources you can trace and verify.
        </p>
      </section>

      <section className="workspace">
        <form className="question-card" onSubmit={uploadPaper}>
          <label htmlFor="paper">UPLOAD A RESEARCH PAPER</label>
          <input
            id="paper"
            type="file"
            accept=".pdf,.docx,.html,.htm,.txt"
            onChange={handleFileChange}
            disabled={uploading || loading}
          />
          <p className="upload-hint">
            Supported formats: PDF, DOCX, HTML, TXT. Maximum size: 20 MB.
          </p>

          <div className="form-footer">
            <span className="upload-status" aria-live="polite">
              {selectedFile ? selectedFile.name : "No paper selected"}
            </span>
            <button
              className="ask-button"
              type="submit"
              disabled={!selectedFile || uploading || loading}
            >
              {uploading ? "Processing paper..." : "Upload paper"}
            </button>
          </div>
        </form>

        {uploadMessage && (
          <div className="message-card success-card" role="status">
            {uploadMessage}
          </div>
        )}
             <section className="document-library">
  <h2>UPLOADED PAPERS</h2>

  {documentsLoading && <p>Loading uploaded papers...</p>}

  {documentsError && (
    <p className="error">{documentsError}</p>
  )}

  {!documentsLoading && !documentsError && documents.length === 0 && (
    <p>No papers uploaded yet.</p>
  )}

  {!documentsLoading && documents.length > 0 && (
    <div>
      <p>{documents.length} upload records</p>

      {documents.map((doc) => (
        <div key={doc.upload_id} className="document-item">
  <strong>{doc.file_name}</strong>
  <p>File type: {doc.file_type}</p>
  <p>Chunks indexed: {doc.chunks_indexed}</p>
  <small>
    Upload ID: {doc.upload_id.slice(0, 8)}
  </small>

  <button
    type="button"
    onClick={() => {
      setUploadId(doc.upload_id);
      setResult(null);
      setError("");
      setUploadMessage(`Selected paper: ${doc.file_name}`);
    }}
  >
    {uploadId === doc.upload_id ? "Selected" : "Select paper"}
  </button>
</div>
      ))}
    </div>
  )}
</section>
        <form className="question-card" onSubmit={askQuestion}>
          <label htmlFor="question">YOUR QUESTION</label>
          <textarea
            id="question"
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            placeholder={
              uploadId
                ? "Ask a question about your uploaded paper..."
                : "Ask about your indexed documents, or upload a paper first..."
            }
            rows={3}
            maxLength={2000}
            disabled={loading || uploading}
          />

          <div className="form-footer">
            <label className="topk-control">
              Sources
              <select
                value={topK}
                onChange={(event) => setTopK(event.target.value)}
                disabled={loading || uploading}
              >
                <option value={1}>1 source</option>
                <option value={2}>2 sources</option>
                <option value={3}>3 sources</option>
                <option value={5}>5 sources</option>
                <option value={10}>10 sources</option>
              </select>
            </label>

            <button
              className="ask-button"
              type="submit"
              disabled={loading || uploading || !question.trim()}
            >
              {loading ? "Searching..." : "Ask question"}
              {!loading && <span aria-hidden="true"> ↗</span>}
            </button>
          </div>

          <p className="upload-hint">
            {uploadId
              ? "Questions will use your uploaded paper only."
              : "Without an uploaded paper, questions use your existing document index."}
          </p>
        </form>

        {loading && (
          <div className="message-card loading-card" role="status">
            <span className="spinner" />
            Searching documents and generating your answer...
          </div>
        )}

        {error && (
          <div className="message-card error-card" role="alert">
            <strong>Something went wrong</strong>
            <p>{error}</p>
          </div>
        )}

        {result && (
          <section className="results" aria-live="polite">
            <div className="section-heading">
              <span className="eyebrow">RESPONSE</span>
              <span className="model-label">{result.model}</span>
            </div>

            <article className="answer-card">
              <div className="answer-heading">
                <span className="answer-icon">✦</span>
                <h2>Answer</h2>
              </div>
              <p className="answer-text">
                <AnswerWithCitations
                  answer={result.answer}
                  sources={result.sources ?? []}
                />
              </p>
              <div className="answer-meta">
                <span>{result.sources?.length ?? 0} sources retrieved</span>
                {result.grounded && <span>Evidence retrieved</span>}
              </div>
            </article>

            <div className="sources-heading">
              <div>
                <h2>Sources</h2>
                <p>Inspect the passages referenced by your answer.</p>
              </div>
              <span className="source-count">
                {result.sources?.length ?? 0}
              </span>
            </div>

            {result.sources?.length > 0 ? (
              <div className="source-list">
                {result.sources.map((source) => (
                  <details
                    className="source-card"
                    id={`source-${source.citation_id}`}
                    key={source.citation_id}
                  >
                    <summary>
                      <span className="citation-badge">
                        [{source.citation_id}]
                      </span>
                      <span className="source-name">{source.file_name}</span>
                      <span className="expand-icon">＋</span>
                    </summary>

                    <div className="source-details">
                      {source.page_numbers?.length > 0 && (
                        <p>
                          <strong>Pages:</strong>{" "}
                          {source.page_numbers.join(", ")}
                        </p>
                      )}
                      {source.sections?.length > 0 && (
                        <p>
                          <strong>Sections:</strong>{" "}
                          {source.sections.join(", ")}
                        </p>
                      )}
                      {source.document_id && (
                        <p>
                          <strong>Document ID:</strong> {source.document_id}
                        </p>
                      )}
                      {source.chunk_id && (
                        <p>
                          <strong>Chunk ID:</strong> {source.chunk_id}
                        </p>
                      )}
                      {source.text && (
                        <div className="evidence-text">
                          <strong>Retrieved evidence</strong>
                          <p>{source.text}</p>
                        </div>
                      )}
                    </div>
                  </details>
                ))}
              </div>
            ) : (
              <div className="message-card">
                No supporting sources were returned. The system may not have
                enough evidence to answer this question.
              </div>
            )}
          </section>
        )}
      </section>

      <footer className="page-footer">
        <span>Context-Aware RAG</span>
        <span>Retrieval · Evidence · Answers</span>
      </footer>
    </main>
  );
}
