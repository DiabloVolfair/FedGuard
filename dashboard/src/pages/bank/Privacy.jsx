import { useEffect, useState } from "react";
import { api } from "../../api.js";
import { LineChart } from "../../components/charts.jsx";
import { Card, ErrorBox } from "../../components/ui.jsx";
import { PageHeader, useLoad, when } from "./common.jsx";

const MODES = [
  ["default", "Follow the federation", "Use whatever privacy setting the server admin picks for each run."],
  ["on", "Always use differential privacy", "Your bank always adds DP noise to its training, with your own privacy budget."],
  ["off", "No differential privacy", "Best accuracy; your updates are still protected by secure aggregation if the run uses it."],
];

export default function BankPrivacy({ bankId }) {
  const { data: p, error, setData } = useLoad(() => api.bank.privacy(bankId), [bankId]);
  const [mode, setMode] = useState("default");
  const [eps, setEps] = useState(5);
  const [msg, setMsg] = useState(null);
  const [err, setErr] = useState(null);
  useEffect(() => {
    if (p) {
      setMode(p.dp_mode);
      setEps(p.target_epsilon);
    }
  }, [p]);
  if (error) return <ErrorBox error={error} />;
  if (!p) return null;

  const save = async () => {
    setErr(null);
    try {
      setData(await api.bank.setPrivacy(bankId, { dp_mode: mode, target_epsilon: Number(eps) }));
      setMsg("Saved. Your bank uses this from the next training run.");
    } catch (e) {
      setErr(e);
    }
  };
  return (
    <div className="space-y-6">
      <PageHeader title="My privacy" bankId={bankId}>
        Differential privacy (DP) adds calibrated noise while your bank trains, so the shared update cannot reveal any
        single customer's transaction. ε (epsilon) is the privacy budget: smaller ε = stronger privacy, a little less accuracy.
      </PageHeader>
      <Card title="My differential privacy setting"
        subtitle={p.updated_at ? `Last changed ${when(p.updated_at)} by ${p.updated_by}` : "Not changed yet"}>
        <div className="space-y-3">
          {MODES.map(([id, label, help]) => (
            <label key={id} className={`flex gap-3 rounded-lg border p-3 cursor-pointer ${mode === id ? "border-sky-500 bg-sky-50" : "border-slate-200"}`}>
              <input type="radio" name="mode" checked={mode === id} onChange={() => setMode(id)} className="mt-1" />
              <span><span className="text-sm font-medium text-slate-800">{label}</span><span className="block text-sm text-slate-600">{help}</span></span>
            </label>
          ))}
          {mode === "on" && (
            <div className="pl-1">
              <label className="text-sm font-medium text-slate-700">Target ε: <b>{eps}</b></label>
              <input type="range" min="1" max="20" step="0.5" value={eps} onChange={(e) => setEps(e.target.value)} className="w-full max-w-md block" />
              <div className="text-xs text-slate-500 max-w-md flex justify-between"><span>1 = strongest privacy</span><span>20 = weakest</span></div>
              <div className="text-xs text-slate-500 mt-1">From the project's experiments: ε 10 → F1 ≈ 0.93, ε 5 → 0.91, ε 1 → 0.66.</div>
            </div>
          )}
          <div className="flex items-center gap-3">
            <button onClick={save} className="rounded-lg bg-sky-700 text-white px-4 py-2 text-sm hover:bg-sky-800">Save</button>
            {msg && <span className="text-sm text-emerald-700">{msg}</span>}
          </div>
          <ErrorBox error={err} />
        </div>
      </Card>
      <Card title="Privacy budget spent" subtitle={p.last_dp_run ? `Run #${p.last_dp_run}: ε grows a little each round` : "No DP run with your bank yet"}>
        {p.epsilon_spent.length > 0 && (
          <LineChart yLabel="ε spent" series={[{ label: "ε spent by my bank", data: p.epsilon_spent.map((e) => ({ x: e.round, y: e.epsilon })) }]} />
        )}
      </Card>
    </div>
  );
}
