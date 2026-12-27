type Entry = Record<string, string>;

const models = ["Logistic Regression", "SVM", "QSVC", "VQC"];
const series = [
  ["Baseline", "Before retraining"],
  ["Spam-only hardening", "Retrained with spam only"],
  ["Balanced hardening", "Retrained balanced"],
];

export function Compare({
  title,
  note,
  rows,
  column,
}: {
  title: string;
  note: string;
  rows: Entry[];
  column: string;
}) {
  return (
    <figure className="chart">
      <figcaption>
        <b>{title}</b>
        <small>{note}</small>
      </figcaption>
      <div className="legend">
        {series.map(([, label], i) => (
          <span key={label}>
            <i className={"c" + i} />
            {label}
          </span>
        ))}
      </div>
      {models.map((model, m) => (
        <div className="group" key={model}>
          <span>{model}</span>
          <div>
            {series.map(([id, label], i) => {
              const row = rows.find(
                (r) => r.Model === model && r.Training === id,
              );
              if (!row) return null;
              const value = Number(row[column]) * 100;
              return (
                <div
                  className="gbar"
                  key={id}
                  title={`${model}, ${label}: ${value.toFixed(2)}%`}
                >
                  <div>
                    <i
                      className={"c" + i}
                      style={{
                        width: value + "%",
                        animationDelay: m * 90 + i * 40 + "ms",
                      }}
                    />
                  </div>
                  <em>{value.toFixed(1)}%</em>
                </div>
              );
            })}
          </div>
        </div>
      ))}
    </figure>
  );
}
