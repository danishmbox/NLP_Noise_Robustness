import { useState } from "react";
import { KeyRound, Lock, ShieldCheck } from "lucide-react";
import { DEMO_ACCESS_STORAGE_KEY } from "../../services/apiClient";

export function DemoAccessModal({
  open,
  onUnlocked,
}: {
  open: boolean;
  onUnlocked: () => void;
}) {
  const [passcode, setPasscode] = useState("");
  const [error, setError] = useState<string | null>(null);

  if (!open) return null;

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = passcode.trim();
    if (!cleaned) {
      setError("Please enter the demonstration access passcode.");
      return;
    }
    sessionStorage.setItem(DEMO_ACCESS_STORAGE_KEY, cleaned);
    setPasscode("");
    setError(null);
    onUnlocked();
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/75 p-4 backdrop-blur-sm">
      <form
        onSubmit={handleSubmit}
        className="card-surface w-full max-w-md space-y-4 p-6 shadow-2xl"
      >
        <div className="flex items-center gap-3">
          <div className="rounded-xl bg-indigo-500/15 p-2.5 text-indigo-500">
            <Lock className="h-5 w-5" />
          </div>
          <div>
            <h2 className="text-base font-semibold text-slate-900 dark:text-white">
              Demonstration Access Protected
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Enter the demonstration passcode to access live ML inference endpoints.
            </p>
          </div>
        </div>

        <div>
          <label htmlFor="demo-passcode" className="mb-1.5 block text-xs font-medium text-slate-700 dark:text-slate-300">
            Access Passcode
          </label>
          <div className="relative">
            <KeyRound className="absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
            <input
              id="demo-passcode"
              type="password"
              autoFocus
              value={passcode}
              onChange={(e) => setPasscode(e.target.value)}
              placeholder="Enter demo passcode..."
              className="input-control pl-9"
            />
          </div>
          {error && <p className="mt-1.5 text-xs text-rose-500">{error}</p>}
        </div>

        <button type="submit" className="btn-primary w-full">
          <ShieldCheck className="h-4 w-4" />
          Unlock Research Dashboard
        </button>

        <p className="text-[11px] text-slate-500 dark:text-slate-400">
          Stored only in your browser&apos;s session storage and sent via <code>X-API-Key</code> to the Express gateway.
        </p>
      </form>
    </div>
  );
}
