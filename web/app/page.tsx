"use client";
import { useState, useEffect } from "react";
import {
  ArrowRight,
  ArrowDownToLine,
  ArrowUpRight,
  Atom,
  BookOpen,
  ChartNoAxesColumn,
  ChartSpline,
  Check,
  ChevronDown,
  CircleHelp,
  CircleCheck,
  Clipboard,
  Cpu,
  FileText,
  FlaskConical,
  Info,
  LoaderCircle,
  MessageSquareText,
  Network,
  RefreshCw,
  ScanLine,
  ShieldAlert,
  ShieldCheck,
  Shuffle,
  Sparkles,
  TriangleAlert,
} from "lucide-react";
import { Method, Performance, type Study } from "./Study";
import { Wave } from "./Wave";
import { Chat } from "./Chat";
import { Typed } from "./Typed";
import examples from "./examples.json";

const pages = ["Try a message", "Results", "How it works"];
const pageIcons = [FlaskConical, ChartNoAxesColumn, BookOpen];
const modelIcons = [ChartSpline, Network, Atom, Cpu];
type Review = {
  forward: number;
  reverse: number;
  threshold: number;
  model: string;
};
type Result = {
  model: string;
  original: number;
  rewrite: number | null;
  balanced: number;
};
type Status = {
  state: string;
  generator: string;
  configured: boolean;
  local?: boolean;
};

async function api(path: string, data?: object) {
  const res = await fetch(
    "/api/" + path,
    data
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(data),
        }
      : { cache: "no-store" },
  );
  if (!res.ok) {
    const msg = await res.json().catch(() => ({}));
    throw new Error(
      typeof msg.detail === "string"
        ? msg.detail
        : "Unable to connect. Check your inputs and try again.",
    );
  }
  return res.json();
}

function Verdict({
  value,
  delay,
}: {
  value: number | null;
  delay: number;
}) {
  if (value === null) return <span aria-label="No prediction">·</span>;
  return value === 1 ? (
    <span className="pill spam" style={{ animationDelay: delay + "ms" }}>
      <ShieldAlert />
      <Typed text="Spam" delay={delay} speed={30} />
    </span>
  ) : (
    <span className="pill legit" style={{ animationDelay: delay + "ms" }}>
      <ShieldCheck />
      <Typed text="Normal" delay={delay} speed={30} />
    </span>
  );
}

function Verdicts({
  rows,
  loading,
  saved,
  openGuide,
}: {
  rows: Result[];
  loading: boolean;
  saved: boolean;
  openGuide: () => void;
}) {
  const lost = rows.filter((r) => r.original === 1 && r.rewrite === 0);
  const recovered = lost.filter((r) => r.balanced === 1);
  const changes = rows.filter(
    (r) => r.rewrite !== null && r.original !== r.rewrite,
  );
  const reverted = rows.filter((r) => r.rewrite === 1 && r.balanced === 0);
  const first = rows[0];
  const changed = changes.map((r) => r.model).join(", ");
  return (
    <section className="panel verdicts" aria-live="polite">
      <div className="panel-top">
        <h2>
          <ScanLine />
          What each model says
        </h2>
        <button className="text-link" onClick={openGuide}>
          <CircleHelp size={15} />
          How to read
        </button>
      </div>
      <div className="matrix">
        <div className="mrow mhead">
          <span>Model</span>
          <span>First message</span>
          <span>Reworded</span>
          <span>After retraining</span>
        </div>
        {rows.length > 0 ? (
          rows.map((r, i) => {
            const Icon = modelIcons[i];
            return (
              <div key={r.model} className="mrow result">
                <div className="model">
                  <span className={"symbol s" + i}>
                    <Icon />
                  </span>
                  <div>
                    <Typed text={r.model} delay={i * 130} />
                    <small>{i < 2 ? "Classical" : "Quantum"}</small>
                  </div>
                </div>
                <Verdict value={r.original} delay={i * 130 + 120} />
                <Verdict value={r.rewrite} delay={i * 130 + 200} />
                <Verdict value={r.balanced} delay={i * 130 + 280} />
              </div>
            );
          })
        ) : (
          <div className="empty">
            {loading ? <LoaderCircle className="animate-spin" /> : <ScanLine />}
            {loading
              ? "Comparing all four classifiers…"
              : "Run a comparison to see updated predictions."}
          </div>
        )}
      </div>
      {first && <Votes rows={rows} />}
      {first && (
        <div className="insight">
          <div>
            <ActivityIcon />
          </div>
          <div>
            <strong>
              {first.rewrite === null
                ? "Only one message checked"
                : changes.length === 0
                  ? "All four answers stayed the same"
                  : changes.length === 1
                    ? "1 model changed its answer"
                    : changes.length + " models changed their answers"}
            </strong>
            <p>
              {first.rewrite === null
                ? "The retrained models also checked this message."
                : lost.length
                  ? lost.map((r) => r.model).join(", ") +
                    " changed from spam to normal. " +
                    (recovered.length === lost.length
                      ? "After retraining, the spam was caught again."
                      : recovered.length +
                        " of these models caught it after retraining.")
                  : changes.length
                    ? changed +
                      " called the reworded message spam, but not the first one."
                    : "Rewording did not change any answer."}
              {reverted.length > 0 &&
                " After retraining, " +
                  reverted.map((r) => r.model).join(", ") +
                  " switched to normal."}
            </p>
          </div>
        </div>
      )}
      <div className="matrix-note">
        {saved ? "Saved example" : "Checked just now"} · Retrained with equal spam
        and normal messages
      </div>
    </section>
  );
}
function Votes({ rows }: { rows: Result[] }) {
  const items: [string, (number | null)[]][] = [
    ["First message", rows.map((r) => r.original)],
    ["Reworded", rows.map((r) => r.rewrite)],
    ["After retraining", rows.map((r) => r.balanced)],
  ];
  return (
    <div className="votes">
      <b>How many models say spam?</b>
      {items
        .filter(([, v]) => v[0] !== null)
        .map(([label, v], i) => {
          const count = v.filter((x) => x === 1).length;
          return (
            <div key={label}>
              <span>{label}</span>
              <div className="vtrack">
                <i
                  style={{
                    width: (count / v.length) * 100 + "%",
                    animationDelay: 500 + i * 120 + "ms",
                  }}
                />
              </div>
              <em>
                {count} of {v.length}
              </em>
            </div>
          );
        })}
    </div>
  );
}
function ActivityIcon() {
  return (
    <svg
      width="22"
      height="22"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.9"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d="M2 12h5l3-8 4 16 3-8h5" />
    </svg>
  );
}

type Context = { resultId: string; sampleId: number | null };

function Lab({
  status,
  guide,
  onContext,
}: {
  status: Status;
  guide: () => void;
  onContext: (c: Context) => void;
}) {
  const [index, setIndex] = useState(0);
  const sample = examples[index];
  const [original, setOriginal] = useState(sample.original);
  const [versions, setVersions] = useState<Record<string, string>>(
    sample.styles,
  );
  const [style, setStyle] = useState(sample.style);
  const [rewrite, setRewrite] = useState(versions[style]);
  const [rows, setRows] = useState<Result[]>(sample.rows);
  const [source, setSource] = useState("saved");
  const [busy, setBusy] = useState("");
  const [notice, setNotice] = useState("");
  const [failed, setFailed] = useState(false);
  const [saved, setSaved] = useState(true);
  const [review, setReview] = useState<Review | null>(sample.review);
  const [copied, setCopied] = useState(false);
  const [resultId, setResultId] = useState("");
  const chatSample = rows.length && saved && !resultId ? sample.id : null;
  const chatResult = rows.length ? resultId : "";
  useEffect(() => {
    onContext({ resultId: chatResult, sampleId: chatSample });
  }, [chatResult, chatSample, onContext]);
  function invalidate() {
    setResultId("");
    setNotice("");
    setSaved(false);
    setReview(null);
    setRows([]);
    setFailed(false);
    setCopied(false);
  }
  function choose(i: number) {
    const s = examples[i];
    invalidate();
    setIndex(i);
    setOriginal(s.original);
    setStyle(s.style);
    setRewrite((s.styles as Record<string, string>)[s.style]);
    setVersions(s.styles);
    setRows(s.rows);
    setSource("saved");
    setSaved(true);
    setReview(s.review);
  }
  async function submit(action: string) {
    if (busy) return;
    if (!original.trim()) {
      setNotice("Enter an original SMS first.");
      setFailed(true);
      return;
    }
    if (action === "generate") {
      setFailed(false);
      setNotice(
        "Generating with " +
          status.generator +
          ". This can take a few seconds.",
      );
    } else {
      invalidate();
    }
    setBusy(action);

    try {
      if (action === "generate") {
        const data = await api("rewrite", { original, style });
        const key = data.versions[style]
          ? style
          : Object.keys(data.versions)[0];
        invalidate();
        setStyle(key);
        setVersions(data.versions);
        setRewrite(data.versions[key]);
        setSource(data.model + (data.local ? " · Local" : " · Groq"));
        setNotice("Review the generated text before comparing.");
      } else {
        const predictions = await api("compare", { original, rewrite });
        setRows(predictions.rows);
        setReview(predictions.review);
        setResultId(predictions.id);
      }
    } catch (e) {
      setFailed(true);
      const reason = e instanceof Error ? e.message : "Please try again.";
      setNotice(
        reason +
          (action === "generate" && source === "saved"
            ? " The saved Groq version is still shown."
            : ""),
      );
    } finally {
      setBusy("");
    }
  }
  async function copy() {
    try {
      await navigator.clipboard.writeText(
        JSON.stringify(
          {
            original,
            rewrite,
            results: rows,
            review,
            seed: 42,
            hardening: "balanced",
          },
          null,
          2,
        ),
      );
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      setNotice("Clipboard access is blocked in this browser.");
      setFailed(true);
    }
  }
  return (
    <>
      <div className="workspace grid grid-cols-1 lg:grid-cols-[.91fr_1.19fr]">
        <section className="panel composer">
          <div className="panel-top">
            <h2>
              <MessageSquareText />
              Message input
            </h2>
            <button
              className="text-link"
              disabled={!!busy}
              onClick={() => choose((index + 1) % examples.length)}
            >
              <Shuffle size={15} />
              Load sample
            </button>
          </div>
          <div className="formbody">
            <label htmlFor="original">
              First SMS <small>{original.length}/600</small>
            </label>
            <textarea
              id="original"
              maxLength={600}
              value={original}
              disabled={!!busy}
              onChange={(e) => {
                invalidate();
                setOriginal(e.target.value);
                setSource("manual");
                setVersions({});
                setRewrite("");
              }}
              placeholder="Enter an SMS to test"
            />
            <div className="rewrite-label">
              <label htmlFor="rewrite">Same SMS, reworded</label>
              <div className="flex items-center gap-2">
                <select
                  aria-label="Rewrite style"
                  value={style}
                  disabled={!!busy}
                  onChange={(e) => {
                    invalidate();
                    setStyle(e.target.value);
                    setRewrite(versions[e.target.value] || "");
                    if (
                      versions[e.target.value] &&
                      original === sample.original &&
                      versions === sample.styles
                    )
                      setSource("saved");
                    else if (!versions[e.target.value]) setSource("manual");
                    if (!versions[e.target.value])
                      setNotice(
                        "Generate a new version or enter your own for this style.",
                      );
                  }}
                >
                  {["plain", "formal", "casual"].map((s) => (
                    <option value={s} key={s}>
                      {s[0].toUpperCase() + s.slice(1)}
                    </option>
                  ))}
                </select>
                <button
                  className="generate"
                  disabled={!!busy || !original.trim() || !status.configured}
                  title={
                    status.local
                      ? "Generate locally with " + status.generator
                      : "Send masked text to Groq for rewriting"
                  }
                  onClick={() => submit("generate")}
                >
                  {busy === "generate" ? (
                    <LoaderCircle className="animate-spin" />
                  ) : (
                    <Sparkles />
                  )}
                  Generate
                </button>
              </div>
            </div>
            <textarea
              id="rewrite"
              maxLength={600}
              value={rewrite}
              disabled={!!busy}
              onChange={(e) => {
                invalidate();
                setRewrite(e.target.value);
                setSource("manual");
              }}
              placeholder="Type a rewrite or select Generate"
            />
            <div className="origin">
              <Sparkles size={14} />
              {source === "saved"
                ? "Groq · GPT-OSS-120B"
                : source === "manual"
                  ? "Manual input"
                  : source}
              <span>•</span>
              {source === "saved"
                ? "Saved #" + sample.id
                : "NUM and URL used for masking"}
            </div>
            <div className="flex gap-3 items-center mt-auto">
              <button
                className="primary flex-1"
                disabled={
                  !!busy || !original.trim() || status.state !== "ready"
                }
                onClick={() => submit("compare")}
              >
                {busy === "compare" ? (
                  <>
                    <LoaderCircle className="animate-spin" />
                    Comparing…
                  </>
                ) : status.state === "training" ? (
                  "Training models…"
                ) : status.state === "offline" ? (
                  "API offline"
                ) : status.state === "failed" ? (
                  "Training failed"
                ) : rewrite.trim() ? (
                  <>
                    Run comparison
                    <ArrowRight />
                  </>
                ) : (
                  "Classify SMS"
                )}
              </button>
              <button
                className="secondary reset"
                aria-label="Reset sample"
                title="Reset sample"
                onClick={() => choose(index)}
                disabled={!!busy}
              >
                <RefreshCw size={17} />
              </button>
            </div>
            {notice && (
              <div role="status" className={failed ? "error" : "hint"}>
                {notice}
              </div>
            )}
          </div>
        </section>
        <div className="relative flex min-w-0">
          <Verdicts
            rows={rows}
            loading={busy === "compare"}
            saved={saved}
            openGuide={guide}
          />
          {!!rows.length && (
            <button
              className="copy"
              aria-label="Copy results"
              title="Copy messages and predictions"
              onClick={copy}
            >
              {copied ? (
                <>
                  <Check size={14} /> Copied
                </>
              ) : (
                <>
                  <Clipboard size={14} /> Copy
                </>
              )}
            </button>
          )}
        </div>
      </div>
      {rows.length > 0 && rewrite.trim() && (
        <details className="audit">
          <summary>
            <Sparkles size={16} />
            Meaning check{" "}
            <span>
              {review
                ? Math.min(review.forward, review.reverse) >= review.threshold
                  ? "Passed automated check"
                  : "Review this pair"
                : "Local model unavailable"}
            </span>
            <ChevronDown size={16} />
          </summary>
          {review ? (
            <>
              <p>
                <b>{review.model}</b> estimates how well the original supports
                the rewrite ({(review.forward * 100).toFixed(1)}%) and how well
                the rewrite supports the original (
                {(review.reverse * 100).toFixed(1)}%). Both must score at least{" "}
                {review.threshold * 100}%.
              </p>
              <p>
                These scores measure textual entailment, not spam probability.
                Check the action, offer, deadline and charges before calling a
                change in verdict a successful evasion.
              </p>
            </>
          ) : (
            <p>
              The local reviewer is unavailable. Check that the meaning is the
              same before interpreting these predictions.
            </p>
          )}
        </details>
      )}
      <div className="footnote flex gap-2 items-start">
        <Info size={15} />
        NUM and URL hide numbers and links in the research samples.{" "}
        {status.local
          ? "Generate uses " + status.generator + " on the server."
          : "Groq generation sends masked text to Groq."}{" "}
        Use a sample SMS without personal details.
      </div>
    </>
  );
}

export default function Home() {
  const [tab, setTab] = useState(0);
  const [status, setStatus] = useState<Status>({
    state: "connecting",
    configured: false,
    generator: "",
  });
  const [study, setStudy] = useState<Study>();
  const [failed, setFailed] = useState(false);
  const [help, setHelp] = useState(false);
  const [chat, setChat] = useState<Context>({ resultId: "", sampleId: null });
  function refresh() {
    setFailed(false);
    api("study")
      .then(setStudy)
      .catch(() => setFailed(true));
  }
  useEffect(() => {
    refresh();
    let active = true;
    let timeout: ReturnType<typeof setTimeout>;
    async function health() {
      try {
        const data = await api("status");
        if (active) setStatus(data);
      } catch {
        if (active) setStatus((s) => ({ ...s, state: "offline" }));
      }
      if (active) timeout = setTimeout(health, 5000);
    }
    health();
    const update = () =>
      setTab(
        Math.max(
          0,
          ["lab", "experiments", "methodology"].indexOf(location.hash.slice(1)),
        ),
      );
    update();
    window.addEventListener("hashchange", update);
    return () => {
      active = false;
      clearTimeout(timeout);
      window.removeEventListener("hashchange", update);
    };
  }, []);
  const titles = [
    "Can AI rewording fool a spam filter?",
    "Test results",
    "How we tested",
  ];
  const descriptions = [
    "Type a message, reword it, and see which of four models still catch it.",
    "How much spam each model catches, and how often it wrongly flags normal messages.",
    "From the SMS data to AI rewording, checking and retraining.",
  ];
  return (
    <>
      <header>
        <div className="shell nav">
          <a className="brand" href="#lab" aria-label="SignalLab home">
            <svg
              viewBox="0 0 36 36"
              width="36"
              height="36"
              fill="none"
              stroke="currentColor"
              strokeWidth="4.3"
              strokeLinecap="round"
            >
              <path d="M4 16v5M11 10v17M18 4v28M25 10v17M32 15v6" />
            </svg>
            SignalLab
          </a>
          <nav>
            {pages.map((name, i) => {
              const Icon = pageIcons[i];
              return (
                <a
                  key={name}
                  aria-current={tab === i ? "page" : undefined}
                  href={"#" + ["lab", "experiments", "methodology"][i]}
                >
                  <Icon />
                  {name}
                </a>
              );
            })}
          </nav>
          <div className="actions flex items-center">
            <span className={"health " + status.state} title={status.state}>
              {
                (
                  {
                    ready: "Models ready",
                    training: "Training models",
                    failed: "Training failed",
                    offline: "API offline",
                    connecting: "Connecting",
                  } as Record<string, string>
                )[status.state]
              }
            </span>
            <a className="secondary" href="/api/report" download>
              <ArrowDownToLine size={16} />
              <span>Export CSV</span>
            </a>
          </div>
        </div>
      </header>
      <main className="shell">
        <div className="hero">
          <div className="hero-copy">
            <h1>{titles[tab]}</h1>
            <p>{descriptions[tab]}</p>
          </div>
          <div className="art">
            <Wave />
          </div>
        </div>
        <div hidden={tab !== 0}>
          <Lab
            status={status}
            guide={() => setHelp(true)}
            onContext={setChat}
          />
        </div>
        {study ? (
          tab === 2 ? (
            <Method study={study} />
          ) : (
            <Performance study={study} full={tab === 1} />
          )
        ) : failed ? (
          <button className="secondary" onClick={refresh}>
            Retry loading results
          </button>
        ) : (
          <p>Loading experiment results…</p>
        )}
        <footer>
          SignalLab <span>UCI SMS Spam Collection · Four simulated qubits</span>
        </footer>
      </main>
      <Chat resultId={chat.resultId} sampleId={chat.sampleId} />
      {help && (
        <dialog
          ref={(node) => {
            if (node && !node.open) node.showModal();
          }}
          onCancel={() => setHelp(false)}
          onClick={(e) => {
            if (e.target === e.currentTarget) setHelp(false);
          }}
        >
          <div>
            <h2>
              <Info />
              What the words mean
            </h2>
            <p>
              <b>Spam</b>: an unwanted or cheating message.
            </p>
            <p>
              <b>Normal</b>: a genuine message.
            </p>
            <p>
              <b>First message and Reworded</b>: checked by models trained on 200 messages. A change from spam to normal means the rewording fooled the model.
            </p>
            <p>
              <b>After retraining</b>: the same models after learning from reworded spam and extra normal messages.
            </p>
            <p>
              <b>Note</b>: these are model guesses. For your own messages the true answer is not known.
            </p>
            <button className="primary" onClick={() => setHelp(false)}>
              Got it
            </button>
          </div>
        </dialog>
      )}
    </>
  );
}
