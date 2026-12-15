import type { SentimentLabel } from "../../types/api";

export function ConfusionMatrixGrid({
  matrix,
  labels = ["negative", "neutral", "positive"],
  title,
}: {
  matrix: number[][] | null | undefined;
  labels?: SentimentLabel[];
  title?: string;
}) {
  if (!matrix || matrix.length === 0) {
    return (
      <div className="card-subtle p-6 text-center text-xs text-slate-500 dark:text-slate-400">
        Confusion matrix unavailable for this model.
      </div>
    );
  }

  const maxVal = Math.max(1, ...matrix.flat());

  return (
    <div className="space-y-2">
      {title && <h4 className="text-xs font-semibold text-slate-700 dark:text-slate-300">{title}</h4>}
      <div className="overflow-x-auto">
        <table className="w-full min-w-[320px] border-collapse text-xs">
          <thead>
            <tr>
              <th className="p-2 text-left text-slate-500 dark:text-slate-400">
                True \ Pred
              </th>
              {labels.map((lbl) => (
                <th
                  key={lbl}
                  className="p-2 text-center font-semibold capitalize text-slate-700 dark:text-slate-200"
                >
                  {lbl}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, rIdx) => (
              <tr key={labels[rIdx] || rIdx}>
                <td className="p-2 font-semibold capitalize text-slate-700 dark:text-slate-200">
                  {labels[rIdx] || rIdx}
                </td>
                {row.map((val, cIdx) => {
                  const intensity = val / maxVal;
                  const isDiag = rIdx === cIdx;
                  const bgStyle = isDiag
                    ? `rgba(99, 102, 241, ${0.15 + intensity * 0.55})`
                    : `rgba(148, 163, 184, ${0.08 + intensity * 0.25})`;
                  return (
                    <td
                      key={cIdx}
                      style={{ backgroundColor: bgStyle }}
                      className="border border-slate-200 p-3 text-center font-mono font-semibold text-slate-900 dark:border-slate-800 dark:text-white"
                    >
                      {val.toLocaleString()}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
