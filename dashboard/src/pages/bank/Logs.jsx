import { useState } from "react";
import { api } from "../../api.js";
import { Badge, Card, Empty, ErrorBox } from "../../components/ui.jsx";
import { PageHeader, useLoad, when } from "./common.jsx";
import LiveConsole from "./LiveConsole.jsx";

const TONES = { info: "slate", warning: "amber", alert: "red" };

export default function BankLogs({ bankId }) {
  const { data, error, reload } = useLoad(() => api.bank.logs(bankId), [bankId]);
  const [level, setLevel] = useState("all");
  if (error) return <ErrorBox error={error} />;
  const rows = (data || []).filter((e) => level === "all" || e.level === level);
  return (
    <div className="space-y-6">
      <PageHeader title="My logs" bankId={bankId}>Everything that happened to your bank: training rounds, alerts and uploads.</PageHeader>
      <LiveConsole bankId={bankId} />
      <Card right={
        <div className="flex gap-2 items-center">
          <select className="rounded-lg border border-slate-300 px-2 py-1 text-sm" value={level} onChange={(e) => setLevel(e.target.value)}>
            <option value="all">All</option><option value="info">Info</option><option value="warning">Warnings</option><option value="alert">Alerts</option>
          </select>
          <button className="text-sm text-sky-700" onClick={reload}>Refresh</button>
        </div>} title={`${rows.length} event(s)`}>
        {rows.length === 0 ? <Empty>No events yet.</Empty> : (
          <ul className="divide-y divide-slate-100 font-mono text-xs">
            {rows.map((e, i) => (
              <li key={i} className="py-1.5 flex flex-col sm:flex-row gap-1 sm:gap-3">
                <span className="text-slate-400 sm:w-44 shrink-0">{when(e.time)}</span>
                <span className="sm:w-20 shrink-0"><Badge tone={TONES[e.level] || "slate"}>{e.level}</Badge></span>
                <span className="text-slate-500 sm:w-20 shrink-0">{e.source}</span>
                <span className="text-slate-800 break-words">{e.message}</span>
              </li>
            ))}
          </ul>
        )}
      </Card>
    </div>
  );
}
