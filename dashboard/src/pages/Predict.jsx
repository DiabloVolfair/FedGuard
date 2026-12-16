import { useState } from "react";
import { api } from "../api.js";
import { Card, ErrorBox } from "../components/ui.jsx";

const PRESETS = {
  "Suspicious transfer": { type: "TRANSFER", amount: 181000, oldbalanceOrg: 181000, newbalanceOrig: 0, oldbalanceDest: 0, newbalanceDest: 0, step: 1 },
  "Normal payment": { type: "PAYMENT", amount: 9839.64, oldbalanceOrg: 170136, newbalanceOrig: 160296.36, oldbalanceDest: 0, newbalanceDest: 0, step: 1 },
  "Cash-out emptying account": { type: "CASH_OUT", amount: 229133.94, oldbalanceOrg: 229133.94, newbalanceOrig: 0, oldbalanceDest: 21182, newbalanceDest: 21182, step: 2 },
};
const FIELDS = [
  ["amount", "Amount"], ["oldbalanceOrg", "Sender balance before"], ["newbalanceOrig", "Sender balance after"],
  ["oldbalanceDest", "Receiver balance before"], ["newbalanceDest", "Receiver balance after"], ["step", "Hour of simulation (1-744)"],
];
const input = "w-full rounded-lg border border-slate-300 px-3 py-1.5 text-sm bg-white";

export default function Predict({ runs }) {
  const [t, setT] = useState(PRESETS["Suspicious transfer"]);
  const [runName, setRunName] = useState("");
  const [res, setRes] = useState(null);
  const [error, setError] = useState(null);
  const models = runs.filter((r) => r.status === "finished" && r.dataset === "paysim");

  const submit = async (e) => {
    e.preventDefault();
    setError(null);
    try {
      const body = { ...Object.fromEntries(Object.entries(t).map(([k, v]) => [k, k === "type" ? v : Number(v)])),
                     run_name: runName || null };
      setRes(await api.predict(body));
    } catch (err) {
      setRes(null);
      setError(err);
    }
  };

  const p = res?.probability ?? 0;
  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-semibold text-slate-900">Predict</h1>
        <p className="text-slate-500 text-sm mt-1">Score a single transaction with a trained federated global model.</p>
      </header>
      <div className="grid lg:grid-cols-2 gap-6">
        <Card title="Transaction">
          <div className="flex flex-wrap gap-2 mb-4">
            {Object.keys(PRESETS).map((k) => (
              <button key={k} type="button" onClick={() => { setT(PRESETS[k]); setRes(null); }}
                      className="rounded-full border border-slate-300 px-3 py-1 text-xs hover:bg-slate-100">{k}</button>
            ))}
          </div>
          <form onSubmit={submit} className="grid sm:grid-cols-2 gap-4">
            <label className="text-sm"><span className="text-slate-600">Type</span>
              <select className={`${input} mt-1`} value={t.type} onChange={(e) => setT({ ...t, type: e.target.value })}>
                {["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"].map((x) => <option key={x}>{x}</option>)}
              </select>
            </label>
            {FIELDS.map(([k, label]) => (
              <label key={k} className="text-sm"><span className="text-slate-600">{label}</span>
                <input className={`${input} mt-1`} type="number" step="any" min="0" value={t[k]}
                       onChange={(e) => setT({ ...t, [k]: e.target.value })} />
              </label>
            ))}
            <label className="text-sm sm:col-span-2"><span className="text-slate-600">Model</span>
              <select className={`${input} mt-1`} value={runName} onChange={(e) => setRunName(e.target.value)}>
                <option value="">Latest trained model</option>
                {models.map((r) => <option key={r.id} value={r.name}>{r.name}</option>)}
              </select>
            </label>
            <div className="sm:col-span-2">
              <button className="rounded-lg bg-slate-900 text-white px-4 py-2 text-sm font-medium">Check transaction</button>
            </div>
          </form>
        </Card>
        <Card title="Result">
          <ErrorBox error={error} />
          {!res && !error && <p className="text-sm text-slate-500">Fill in a transaction and press Check.</p>}
          {res && (
            <div className="space-y-4">
              <div className={`rounded-xl p-5 ${res.is_fraud ? "bg-rose-50 border border-rose-200" : "bg-emerald-50 border border-emerald-200"}`}>
                <div className={`text-2xl font-semibold ${res.is_fraud ? "text-rose-700" : "text-emerald-700"}`}>
                  {res.is_fraud ? "Likely fraud" : "Looks genuine"}
                </div>
                <div className="text-sm text-slate-600 mt-1">Fraud probability {(p * 100).toFixed(2)}% (alert above {res.threshold * 100}%)</div>
                <div className="h-2 bg-white rounded-full mt-3 overflow-hidden">
                  <div className={`h-full ${res.is_fraud ? "bg-rose-500" : "bg-emerald-500"}`} style={{ width: `${Math.max(p * 100, 1)}%` }} />
                </div>
              </div>
              <div>
                <div className="text-sm font-medium text-slate-700">Signals in this transaction</div>
                <ul className="list-disc list-inside text-sm text-slate-600 mt-1">
                  {res.explanation.map((x) => <li key={x}>{x}</li>)}
                </ul>
              </div>
              <div className="text-xs text-slate-500">Model: {res.run_name}</div>
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}
