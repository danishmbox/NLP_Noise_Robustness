import type { ModelId } from "../../types/api";
import { ALL_MODEL_IDS, MODEL_LABELS } from "../../utils/formatters";

export function ModelMultiSelect({
  selected,
  onChange,
  disabled = false,
}: {
  selected: ModelId[];
  onChange: (next: ModelId[]) => void;
  disabled?: boolean;
}) {
  const allSelected = selected.length === ALL_MODEL_IDS.length;

  const toggleOne = (id: ModelId) => {
    if (selected.includes(id)) {
      if (selected.length === 1) return; // Require at least 1 selected model
      onChange(selected.filter((m) => m !== id));
    } else {
      onChange([...selected, id]);
    }
  };

  const toggleAll = () => {
    onChange(allSelected ? ["muril"] : [...ALL_MODEL_IDS]);
  };

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between">
        <span className="text-xs font-medium text-slate-700 dark:text-slate-300">
          Select Models ({selected.length}/{ALL_MODEL_IDS.length})
        </span>
        <button
          type="button"
          disabled={disabled}
          onClick={toggleAll}
          className="text-xs font-medium text-indigo-600 hover:text-indigo-500 disabled:opacity-50 dark:text-indigo-400"
        >
          {allSelected ? "Keep Single (MuRIL)" : "Select All Models"}
        </button>
      </div>

      <div className="flex flex-wrap gap-2">
        {ALL_MODEL_IDS.map((id) => {
          const active = selected.includes(id);
          const isTransformer = id === "muril" || id === "xlm_roberta" || id === "mbert";
          return (
            <button
              key={id}
              type="button"
              disabled={disabled}
              onClick={() => toggleOne(id)}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors disabled:opacity-50 ${
                active
                  ? "border-indigo-500 bg-indigo-600/15 text-indigo-700 dark:text-indigo-300"
                  : "border-slate-300 bg-white text-slate-600 hover:bg-slate-50 dark:border-slate-700 dark:bg-navy-850 dark:text-slate-400 dark:hover:bg-navy-800"
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  active ? (isTransformer ? "bg-violet-500" : "bg-cyan-500") : "bg-slate-400"
                }`}
              />
              {MODEL_LABELS[id]}
            </button>
          );
        })}
      </div>
    </div>
  );
}
