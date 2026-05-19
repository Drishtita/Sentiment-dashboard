import { useState, useRef, useEffect } from "react";
import axios from "axios";
import "./App.css";

const API_URL = "http://127.0.0.1:8000/analyze";

const ICONS = {
  POSITIVE: (
    <svg viewBox="0 0 24 24" fill="none" className="sentiment-icon">
      <circle cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="1.5" />
      <path d="M8 13.5c.667 1 1.8 2.5 4 2.5s3.333-1.5 4-2.5" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
      <circle cx="9" cy="9.5" r="1" fill="currentColor" />
      <circle cx="15" cy="9.5" r="1" fill="currentColor" />
    </svg>
  ),
  NEGATIVE: (
    <svg viewBox="0 0 24 24" fill="none" className="sentiment-icon">
      <circle cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="1.5" />
      <path d="M8 15.5c.667-1 1.8-2.5 4-2.5s3.333 1.5 4 2.5" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
      <circle cx="9" cy="9.5" r="1" fill="currentColor" />
      <circle cx="15" cy="9.5" r="1" fill="currentColor" />
    </svg>
  ),
};

function ConfidenceBar({ value, sentiment }) {
  const [animated, setAnimated] = useState(0);

  useEffect(() => {
    const raf = requestAnimationFrame(() => {
      setTimeout(() => setAnimated(value * 100), 50);
    });
    return () => cancelAnimationFrame(raf);
  }, [value]);

  return (
    <div className="confidence-wrap">
      <div className="confidence-labels">
        <span>Confidence</span>
        <span className={`confidence-pct ${sentiment?.toLowerCase()}`}>
          {(value * 100).toFixed(1)}%
        </span>
      </div>
      <div className="bar-track">
        <div
          className={`bar-fill ${sentiment?.toLowerCase()}`}
          style={{ width: `${animated}%` }}
        />
        <div
          className="bar-glow"
          style={{
            width: `${animated}%`,
            opacity: animated > 0 ? 1 : 0,
          }}
        />
      </div>
    </div>
  );
}

function ResultCard({ result, visible }) {
  const isPositive = result?.sentiment === "POSITIVE";

  return (
    <div className={`result-card ${visible ? "visible" : ""} ${result?.sentiment?.toLowerCase() ?? ""}`}>
      {result && (
        <>
          <div className="result-header">
            <div className={`icon-ring ${result.sentiment.toLowerCase()}`}>
              {ICONS[result.sentiment]}
            </div>
            <div className="result-label-group">
              <p className="result-eyebrow">Detected Sentiment</p>
              <h2 className={`result-label ${result.sentiment.toLowerCase()}`}>
                {result.sentiment}
              </h2>
            </div>
          </div>
          <ConfidenceBar value={result.confidence} sentiment={result.sentiment} />
          <p className="result-verdict">
            {isPositive
              ? "The text carries a positive tone with high certainty."
              : "The text carries a negative tone with high certainty."}
          </p>
        </>
      )}
    </div>
  );
}

export default function App() {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [showResult, setShowResult] = useState(false);
  const [charCount, setCharCount] = useState(0);
  const textareaRef = useRef(null);

  const MAX_CHARS = 512;

  function handleChange(e) {
    const val = e.target.value;
    if (val.length <= MAX_CHARS) {
      setText(val);
      setCharCount(val.length);
    }
  }

  async function handleAnalyze() {
    if (!text.trim()) return;

    setLoading(true);
    setError(null);
    setShowResult(false);

    try {
      const { data } = await axios.post(API_URL, { text: text.trim() });
      setResult({
        sentiment: data.sentiment,
        confidence: data.confidence,
      });
      setTimeout(() => setShowResult(true), 80);
    } catch (err) {
      if (err.code === "ERR_NETWORK" || !err.response) {
        setError("Cannot reach the backend. Make sure the FastAPI server is running on port 8000.");
      } else if (err.response?.status === 422) {
        setError("Invalid input — please enter between 1 and 512 characters.");
      } else {
        setError(`Server error: ${err.response?.data?.detail ?? err.message}`);
      }
      setResult(null);
    } finally {
      setLoading(false);
    }
  }

  function handleKeyDown(e) {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
      handleAnalyze();
    }
  }

  const isDisabled = loading || !text.trim();

  return (
    <div className="app">
      {/* Background grid */}
      <div className="bg-grid" aria-hidden />

      <main className="shell">
        {/* Header */}
        <header className="header">
          <div className="header-badge">
            <span className="badge-dot" />
            NLP · DistilBERT
          </div>
          <h1 className="title">
            Real-Time Sentiment<br />
            <span className="title-accent">Analysis Dashboard</span>
          </h1>
          <p className="subtitle">
            Enter any text below and receive an instant sentiment prediction<br />powered by a fine-tuned DistilBERT transformer model.
          </p>
        </header>

        {/* Input panel */}
        <section className="input-panel">
          <div className="textarea-wrap">
            <textarea
              ref={textareaRef}
              className="textarea"
              placeholder="Type or paste your text here…"
              value={text}
              onChange={handleChange}
              onKeyDown={handleKeyDown}
              rows={5}
              disabled={loading}
              aria-label="Text to analyze"
            />
            <div className="textarea-footer">
              <span className="shortcut-hint">⌘ + Enter to analyze</span>
              <span className={`char-count ${charCount > MAX_CHARS * 0.9 ? "warn" : ""}`}>
                {charCount} / {MAX_CHARS}
              </span>
            </div>
          </div>

          <button
            className={`analyze-btn ${loading ? "loading" : ""}`}
            onClick={handleAnalyze}
            disabled={isDisabled}
            aria-busy={loading}
          >
            {loading ? (
              <>
                <span className="spinner" aria-hidden />
                Analyzing…
              </>
            ) : (
              <>
                <svg viewBox="0 0 20 20" fill="none" className="btn-icon" aria-hidden>
                  <path d="M4 10h12M10 4l6 6-6 6" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
                Analyze Sentiment
              </>
            )}
          </button>
        </section>

        {/* Error */}
        {error && (
          <div className="error-box" role="alert">
            <svg viewBox="0 0 20 20" fill="none" className="error-icon">
              <circle cx="10" cy="10" r="8.5" stroke="currentColor" strokeWidth="1.5" />
              <path d="M10 6v4.5M10 13.5v.5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
            </svg>
            {error}
          </div>
        )}

        {/* Result */}
        {result && <ResultCard result={result} visible={showResult} />}

        {/* Footer */}
        <footer className="footer">
          FastAPI · HuggingFace Transformers · Prometheus
        </footer>
      </main>
    </div>
  );
}