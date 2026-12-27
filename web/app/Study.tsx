import { useState } from "react";
import {
  BarChart3,
  BookOpen,
  Download,
  ArrowUpRight,
  Database,
  Layers3,
  Sparkles,
  ShieldCheck,
  Activity,
} from "lucide-react";
import { Compare } from "./Charts";
import { Typed } from "./Typed";

type Entry = Record<string, string>;
export type Study = {
  control: Entry[];
  summary: Entry[];
  runs: Entry[];
  coverage: Entry[];
  original: Entry[];
  styles: Entry[];
};
const variants = ["Baseline", "Spam-only hardening", "Balanced hardening"];
const percent = (value: string) => (Number(value) * 100).toFixed(2) + "%";
const measures = ["Attacked recall", "False-positive rate", "Clean F1"];
const trainingName: Record<string, string> = {
  Baseline: "Before retraining",
  "Spam-only hardening": "Spam only",
  "Balanced hardening": "Balanced",
};
export function Performance({
  study,
  full = false,
}: {
  study: Study;
  full?: boolean;
}) {
  const [metric, setMetric] = useState(0);
  const [training, setTraining] = useState(2);
  const [seed, setSeed] = useState("Mean");
  const [historical, setHistorical] = useState(false);
  const rows = (
    seed === "Mean" ? study.summary : study.runs.filter((r) => r.Seed === seed)
  ).filter((r) => r.Training === variants[training]);
  const get = (r: Entry, k: string) => r[k + (seed === "Mean" ? " mean" : "")];
  const best = [...rows].sort(
    (a, b) =>
      (metric === 1 ? 1 : -1) *
      (Number(get(a, measures[metric])) - Number(get(b, measures[metric]))),
  )[0];
  const reference = study.control.filter(
    (r) =>
      r.Training === variants[training] && (seed === "Mean" || r.Seed === seed),
  );
  const controlMean = (m: string) =>
    reference.reduce((acc, r) => acc + Number(r[m]), 0) / reference.length;
  const svm = rows.find((r) => r.Model === "SVM");
  return (
    <section className="panel performance">
      <div className="panel-top">
        <h2>
          <BarChart3 />
          Model performance
        </h2>
        <div className="segments">
          {["Before", "Spam only", "Balanced"].map((t, i) => (
            <button
              key={t}
              aria-pressed={training === i}
              onClick={() => setTraining(i)}
            >
              {t}
            </button>
          ))}
        </div>
      </div>
      <div className="chart-body">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <select
            aria-label="Performance metric"
            value={metric}
            onChange={(e) => setMetric(+e.target.value)}
          >
            {[
              "Reworded spam caught",
              "Normal messages wrongly flagged",
              "Overall score on first messages",
            ].map((s, i) => (
              <option value={i} key={i}>
                {s}
              </option>
            ))}
          </select>
          <select
            aria-label="Training run"
            value={seed}
            onChange={(e) => setSeed(e.target.value)}
          >
            <option value="Mean">Average of 3 runs</option>
            {[42, 43, 44].map((s) => (
              <option key={s} value={s}>
                Run {s - 41}
              </option>
            ))}
          </select>
        </div>
        <p className="explain">
          {
            [
              "Out of 326 reworded spam messages, how many were caught. Higher is better.",
              "Out of 904 normal messages, how many were wrongly called spam. Lower is better.",
              "One score for catching spam without false alarms (F1). Higher is better.",
            ][metric]
          }
        </p>
        {rows.map((r) => (
          <div key={r.Model} className="barrow">
            <span>{r.Model}</span>
            <div className="bartrack">
              <div
                className={best === r ? "best" : ""}
                style={{ width: percent(get(r, measures[metric])) }}
              />
            </div>
            <strong>{percent(get(r, measures[metric]))}</strong>
          </div>
        ))}
        {full && (
          <>
            <h3>All trainings side by side</h3>
            <p>Average of 3 runs. Hover a bar to see the exact value.</p>
            <div className="charts">
              <Compare
                title="Reworded spam caught"
                note="Higher is better"
                rows={study.summary}
                column="Attacked recall mean"
              />
              <Compare
                title="Normal messages wrongly flagged"
                note="Lower is better"
                rows={study.summary}
                column="False-positive rate mean"
              />
            </div>
            {svm && reference.length > 0 && (
              <section className="control">
                <h3>What if the model can read every word?</h3>
                <p>
                  The four models only see 4 numbers made from each message. We
                  ran the same SVM again, letting it see all{" "}
                  {Number(reference[0].Features).toLocaleString("en-IN")} word
                  features.
                </p>
                <div className="tablewrap">
                  <table>
                    <thead>
                      <tr>
                        <th>SVM reads</th>
                        <th>Reworded spam caught</th>
                        <th>Wrongly flagged</th>
                        <th>Overall score</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr>
                        <td>4 numbers</td>
                        {measures.map((m) => (
                          <td key={m}>{percent(get(svm, m))}</td>
                        ))}
                      </tr>
                      <tr>
                        <td>All words</td>
                        {measures.map((m) => (
                          <td key={m}>{percent(String(controlMean(m)))}</td>
                        ))}
                      </tr>
                    </tbody>
                  </table>
                </div>
                <p>
          Both use the same SVM settings, so this shows how much is lost by using only 4 numbers and their scaling.
        </p>
              </section>
            )}
            <h3>All the numbers</h3>
            <p>
              Retraining with only spam catches more spam but blocks more normal
              messages. Balanced training adds one normal message for each new
              spam message.
            </p>
            <div className="tablewrap">
              <table>
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Training</th>
                    <th>Reworded spam caught</th>
                    <th>Wrongly flagged</th>
                    <th>Overall score</th>
                  </tr>
                </thead>
                <tbody>
                  {(seed === "Mean"
                    ? study.summary
                    : study.runs.filter((r) => r.Seed === seed)
                  ).map((r, i) => (
                    <tr key={r.Model + r.Training + seed}>
                      <td>
                        <Typed text={r.Model} delay={i * 80} />
                      </td>
                      <td>
                        <Typed text={trainingName[r.Training]} delay={i * 80 + 60} />
                      </td>
                      {measures.map((m, c) => (
                        <td key={m}>
                          <Typed
                            text={percent(get(r, m))}
                            delay={i * 80 + 120 + c * 60}
                          />
                          {seed === "Mean" && (
                            <small>
                              {" "}
                              ± {(Number(r[m + " std"]) * 100).toFixed(2)} pp
                            </small>
                          )}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="explain">
              ± indicates the sample standard deviation in percentage points
              across three runs. “pp” means percentage points.
            </p>
            <button
              className="secondary"
              onClick={() => setHistorical(!historical)}
            >
              {historical ? "Hide" : "View"} first experiment by writing style
            </button>
            {historical && (
              <div>
                <h3>First experiment</h3>
                <p>
                  This earlier run used 334 accepted test rewrites and 254
                  training rewrites. Its sample differs from the reviewed
                  follow-up.
                </p>
                <div className="tablewrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Model</th>
                        <th>Style</th>
                        <th>Pairs</th>
                        <th>Paired recall</th>
                        <th>Rewrite recall</th>
                      </tr>
                    </thead>
                    <tbody>
                      {study.styles.map((r) => (
                        <tr key={r.Model + r.Style}>
                          <td>{r.Model}</td>
                          <td>{r.Style}</td>
                          <td>{r.n}</td>
                          <td>{percent(r["Clean recall"])}</td>
                          <td>{percent(r["Attacked recall"])}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <div className="tablewrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Model</th>
                        <th>Clean F1</th>
                        <th>Rewrite recall</th>
                        <th>After hardening</th>
                        <th>False alarms after</th>
                      </tr>
                    </thead>
                    <tbody>
                      {study.original.map((r) => (
                        <tr key={r.Model}>
                          <td>{r.Model}</td>
                          {[
                            "Clean F1",
                            "Attacked recall",
                            "After hardening",
                            "Hardened false-positive rate",
                          ].map((m) => (
                            <td key={m}>{percent(r[m])}</td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </>
        )}
      </div>
    </section>
  );
}

export function Method({ study }: { study: Study }) {
  return (
    <article className="panel method">
      <div className="panel-top">
        <h2>
          <BookOpen />
          How the study works
        </h2>
        <a href="/api/slides" className="secondary">
          <Download size={15} />
          Slides
        </a>
      </div>
      <section>
        <h3>
          <Database /> What data did we use?
        </h3>
        <p>
          We used a public set of SMS messages (UCI) and removed 403 repeated ones. Each message is turned into 4 numbers based on its words. We learned how to do this from 4,136 training messages. We tested on 904 normal and 131 spam messages that the models had not seen.
        </p>
        <p>
          All four models first learn from the same 100 normal and 100 spam messages. Logistic Regression and SVM are ordinary models. QSVC and VQC are quantum models, run on a simulator with 4 qubits.
        </p>
      </section>
      <section>
        <h3>
          <Sparkles /> Where is AI used?
        </h3>
        <p>
          An AI model (GPT-OSS-120B, through Groq) reworded each spam message in plain, formal and casual English, and checked the first batches. A second small model (DeBERTa) later checked that both messages mean the same.
        </p>
        {study.coverage.map((r) => (
          <p key={r.split}>
            <b className="capitalize">{r.split} set</b> · {r.accepted} of{" "}
            {r.requested} requested rewrites accepted across{" "}
            {r.covered_messages} original messages.
          </p>
        ))}
        <p>
          The automatic checker missed seven of eight known mistakes, so we kept those messages rejected. Some rewordings may still change a price, a date or what the reader is asked to do.
        </p>
      </section>
      <section>
        <h3>
          <Layers3 /> What is balanced retraining?
        </h3>
        <p>
          The first training uses 200 messages. Adding 255 reworded spam messages alone made spam much more common than normal. So we also added 255 normal messages, giving 355 of each. The live comparison uses this balanced model.
        </p>
        <p>
          We trained four models in three ways and repeated it three times with slightly different training messages. The test messages stayed the same every time.
        </p>
      </section>
      <section>
        <h3>
          <ShieldCheck /> What can you conclude?
        </h3>
        <p>
          On average, the balanced SVM caught 94.27% of reworded spam and wrongly flagged 4.31% of normal messages. With spam only, it caught 96.93% but wrongly flagged 12.35%. Catching more spam had a clear cost.
        </p>
        <p>
          These results are for an older English data set, 4 numbers per message and our saved rewordings. More checks by people and newer messages are needed.
        </p>
      </section>
      <a
        href="https://doi.org/10.24432/C5CC84"
        target="_blank"
        rel="noreferrer"
      >
        UCI SMS Spam Collection <ArrowUpRight size={16} />
      </a>
    </article>
  );
}
