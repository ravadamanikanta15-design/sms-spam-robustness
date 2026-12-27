"use client";
import { useEffect, useRef, useState } from "react";
import { ArrowUp, Copy, Maximize2, Minimize2, SquarePen, X } from "lucide-react";
import { Typed } from "./Typed";

type Source = { id: string; label: string; value: string };
type Turn = {
  question: string;
  answer: string;
  sources: Source[];
  suggestions: string[];
  kind: string;
  context: string;
};

function Robot() {
  return (
    <svg viewBox="0 0 48 48" aria-hidden className="robot">
      <path d="M24 12V6" stroke="currentColor" strokeWidth="3" />
      <circle cx="24" cy="5" r="3" fill="currentColor" />
      <rect x="8" y="12" width="32" height="28" rx="10" fill="currentColor" />
      <rect x="13" y="19" width="22" height="13" rx="6.5" fill="#191d2a" />
      <g className="eyes" fill="#8ff0d0">
        <circle cx="19.5" cy="25.5" r="2.6" />
        <circle cx="28.5" cy="25.5" r="2.6" />
      </g>
      <path d="M4 22v9M44 22v9" stroke="currentColor" strokeWidth="4" />
    </svg>
  );
}

export function Chat({
  resultId,
  sampleId,
}: {
  resultId: string;
  sampleId: number | null;
}) {
  const [open, setOpen] = useState(false);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [text, setText] = useState("");
  const [pending, setPending] = useState("");
  const [error, setError] = useState("");
  const [wide, setWide] = useState(false);
  const context = resultId || "sample-" + sampleId;
  const current = useRef(context);
  const log = useRef<HTMLDivElement>(null);
  const hasResult = !!resultId || sampleId !== null;

  current.current = context;
  useEffect(() => {
    if (!log.current) return;
    const box = log.current;
    box.scrollTo({ top: box.scrollHeight, behavior: "smooth" });
  }, [turns, pending, open]);

  const starters = hasResult
    ? [
        "Explain this result to me",
        "Why did the answers change?",
        "How does this project work?",
      ]
    : [
        "How does this project work?",
        "Which model is best and why?",
        "What is a quantum classifier?",
      ];
  const last = turns[turns.length - 1];
  const suggestions = last?.suggestions.length ? last.suggestions : starters;

  async function ask(question: string) {
    question = question.trim();
    if (question.length < 2 || pending) return;
    setPending(question);
    setError("");
    setText("");
    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          result_id: resultId || null,
          sample_id: sampleId,
          // Answers about an earlier SMS are left out, so they are not mixed up.
          history: turns
            .filter((t) => t.context === context || !t.sources.length)
            .slice(-8)
            .map((t) => ({
              question: t.question,
              answer: t.answer.slice(0, 1200),
            })),
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok)
        throw new Error(
          typeof data.detail === "string" ? data.detail : "Chat is not working.",
        );
      if (current.current === context)
        setTurns((t) => [...t, { ...data, question, context }]);
    } catch (e) {
      setText(question);
      setError(e instanceof Error ? e.message : "Chat is not working.");
    } finally {
      setPending("");
    }
  }

  return (
    <>
      {open && (
        <section
          className={wide ? "bot-panel wide" : "bot-panel"}
          role="dialog"
          aria-label="Helper chat"
          onKeyDown={(e) => e.key === "Escape" && setOpen(false)}
        >
          <div className="bot-head">
            <Robot />
            <div>
              <b>SignalBot</b>
              <small>Your guide to this project</small>
            </div>
            <button
              aria-label="New chat"
              title="New chat"
              disabled={!!pending}
              onClick={() => {
                setTurns([]);
                setError("");
              }}
            >
              <SquarePen size={17} />
            </button>
            <button
              className="expand"
              aria-label={wide ? "Make chat smaller" : "Make chat bigger"}
              onClick={() => setWide(!wide)}
            >
              {wide ? <Minimize2 size={17} /> : <Maximize2 size={17} />}
            </button>
            <button aria-label="Close chat" onClick={() => setOpen(false)}>
              <X size={18} />
            </button>
          </div>
          <div className="chat-log" ref={log} aria-live="polite">
            <div className="chat-a">
              Hi! I’m SignalBot. Ask me anything about this project, the message on
              screen, or how spam filters work.
            </div>
            {turns.map((t, i) => (
              <div key={i} className="turn">
                <div className="chat-q">{t.question}</div>
                <div className="chat-a">
                  <Typed text={t.answer} speed={6} />
                  <div className="meta">
                    {t.kind === "general" && <span>General knowledge</span>}
                    <button
                      aria-label="Copy answer"
                      title="Copy answer"
                      onClick={() =>
                        navigator.clipboard
                          .writeText(t.answer)
                          .catch(() => setError("Copy is blocked here."))
                      }
                    >
                      <Copy size={13} />
                    </button>
                  </div>
                  {t.sources.length > 0 && (
                    <details>
                      <summary>Facts used</summary>
                      {t.sources.map((s) => (
                        <div key={s.id}>
                          {s.label}: <b>{s.value}</b>
                        </div>
                      ))}
                    </details>
                  )}
                </div>
              </div>
            ))}
            {pending && (
              <div className="turn">
                <div className="chat-q">{pending}</div>
                <div className="chat-a dots" aria-label="Thinking">
                  <i />
                  <i />
                  <i />
                </div>
              </div>
            )}
          </div>
          <div className="chat-chips">
            {suggestions.map((s) => (
              <button key={s} disabled={!!pending} onClick={() => ask(s)}>
                {s}
              </button>
            ))}
          </div>
          {error && (
            <div role="status" className="error chat-error">
              {error}
            </div>
          )}
          <form
            className="chat-form"
            onSubmit={(e) => {
              e.preventDefault();
              ask(text);
            }}
          >
            <textarea
              autoFocus
              rows={1}
              aria-label="Your message"
              maxLength={300}
              value={text}
              onChange={(e) => setText(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  ask(text);
                }
              }}
              placeholder="Message SignalBot"
            />
            <button
              className="primary"
              aria-label="Send"
              disabled={!!pending || text.trim().length < 2}
            >
              <ArrowUp />
            </button>
          </form>
          <small className="chat-note">
            Your question and the masked SMS are sent to Groq.
          </small>
        </section>
      )}
      <button
        className="bot-button"
        aria-label={open ? "Close helper chat" : "Open helper chat"}
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        <Robot />
      </button>
    </>
  );
}
