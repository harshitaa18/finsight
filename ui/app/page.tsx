"use client";
import { useState } from "react";

const API = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const EXAMPLES = [
  "What is the FY2018 capital expenditure amount (in USD millions) for 3M?",
  "What was Amazon's operating margin in FY2017?",
  "Does AMEX have an improving operating margin profile as of 2022?",
];

type Citation = { doc_name: string; page: number };
type Step = { step: string; [k: string]: unknown };
type Answer = {
  answer: string; citations: Citation[]; steps: Step[]; latency_s: number;
  input_tokens: number; output_tokens: number; calc?: { expression: string; result?: number } | null;
};

function describe(s: Step): string {
  switch (s.step) {
    case "analyze": return `Plan: ${s.needs_calculation ? "needs calculation" : "lookup"}; filters company=${s.company ?? "any"}, year=${s.year ?? "any"}`;
    case "retrieve": return `Retrieved ${(s.pages as string[]).length} passages`;
    case "calculate": return s.error ? `Calculator error: ${s.error}` : `Calculator: ${s.expression} = ${Number(s.result).toPrecision(6)}`;
    case "draft": return "Drafted answer";
    case "verify": return s.supported ? "Self-check: supported by sources" : `Self-check failed: ${s.issue}`;
    case "retry": return "Retrying with a broader search";
    case "not_found": return "Gave up: not found in filings";
    default: return s.step;
  }
}

export default function Home() {
  const [q, setQ] = useState("");
  const [mode, setMode] = useState("agent");
  const [loading, setLoading] = useState(false);
  const [res, setRes] = useState<Answer | null>(null);
  const [err, setErr] = useState("");
  const [page, setPage] = useState<Citation | null>(null);

  async function ask(question: string) {
    setLoading(true); setErr(""); setRes(null); setPage(null);
    try {
      const r = await fetch(`${API}/ask`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, mode }),
      });
      if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
      const data: Answer = await r.json();
      setRes(data);
      setPage(data.citations[0] ?? null);
    } catch (e) {
      setErr(String(e));
    } finally {
      setLoading(false);
    }
  }

  return (
    <main>
      <h1>FinSight</h1>
      <p className="sub">Ask about a company&apos;s SEC filings. Answers cite the exact page.</p>
      <form onSubmit={(e) => { e.preventDefault(); if (q.trim()) ask(q); }}>
        <input type="text" value={q} onChange={(e) => setQ(e.target.value)} placeholder="e.g. What was 3M's FY2018 capex?" />
        <select value={mode} onChange={(e) => setMode(e.target.value)} aria-label="mode">
          <option value="agent">Agent</option>
          <option value="rag">Plain RAG</option>
        </select>
        <button disabled={loading}>{loading ? "Thinking…" : "Ask"}</button>
      </form>
      <div className="examples">
        {EXAMPLES.map((e) => <button key={e} onClick={() => { setQ(e); ask(e); }}>{e}</button>)}
      </div>
      {err && <p className="err">{err}</p>}
      {res && (
        <div className="grid">
          <div>
            <div className="card">
              <div className="answer">{res.answer}</div>
              <div>
                {res.citations.map((c) => (
                  <span key={`${c.doc_name}-${c.page}`} className={`cite ${page?.doc_name === c.doc_name && page?.page === c.page ? "active" : ""}`}
                        onClick={() => setPage(c)}>{c.doc_name.replaceAll("_", " ")} · p.{c.page}</span>
                ))}
              </div>
              <div className="meta">{res.latency_s}s · {res.input_tokens + res.output_tokens} tokens</div>
            </div>
            {res.steps.length > 0 && (
              <div className="card" style={{ marginTop: 16 }}>
                <strong>Agent trace</strong>
                <ol className="steps">{res.steps.map((s, i) => <li key={i}>{describe(s)}</li>)}</ol>
              </div>
            )}
          </div>
          <div className="card page">
            {page ? <img src={`${API}/page/${page.doc_name}/${page.page}`} alt={`${page.doc_name} page ${page.page}`} />
                  : <span className="meta">No citation to preview.</span>}
          </div>
        </div>
      )}
    </main>
  );
}
