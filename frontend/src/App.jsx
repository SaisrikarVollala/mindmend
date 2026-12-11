import { useState } from "react";

export default function App() {
  const [query, setQuery] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function handleSubmit(event) {
    event.preventDefault();
    const trimmed = query.trim();
    if (!trimmed) {
      setError("Please enter a question before submitting.");
      return;
    }

    setLoading(true);
    setError("");

    try {
      const response = await fetch("/api/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: trimmed }),
      });

      if (!response.ok) {
        const detail = await response.json().catch(() => ({}));
        throw new Error(detail.detail || `Request failed (${response.status})`);
      }

      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError(err.message || "Unable to reach the MindMend backend.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="page">
      <section className="card">
        <header className="header">
          <h1>MindMend</h1>
          <p className="subtitle">
            Ask a mental health or symptom question to receive a grounded response.
          </p>
        </header>

        <form onSubmit={handleSubmit} className="query-form">
          <label htmlFor="user-query" className="label">
            Your Question
          </label>
          <textarea
            id="user-query"
            className="textarea"
            rows={4}
            placeholder="Describe what you are experiencing or ask a question..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            disabled={loading}
          />
          <div className="actions">
            <button type="submit" className="submit-btn" disabled={loading || !query.trim()}>
              {loading ? "Generating answer..." : "Ask MindMend"}
            </button>
          </div>
        </form>

        {error && (
          <div className="error-box" role="alert">
            {error}
          </div>
        )}

        {result && (
          <section className="output-section" aria-live="polite">
            <h2>Answer</h2>
            <div className="answer-text">{result.answer}</div>

            {result.citations && result.citations.length > 0 && (
              <div className="citations">
                <h3>Medical Citations ({result.citations.length})</h3>
                <ul>
                  {result.citations.map((item) => (
                    <li key={item.chunk_id}>
                      <strong>{item.book}</strong> &rsaquo; {item.section_path}{" "}
                      <span className="chunk-id">({item.chunk_id})</span>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </section>
        )}
      </section>
    </main>
  );
}
