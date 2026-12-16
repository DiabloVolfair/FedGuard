import { useEffect, useState } from "react";
import { api } from "../api.js";
import { LineChart } from "../components/charts.jsx";
import { Badge, Card, Empty, fmt, RunTags, Stat, StatusBadge } from "../components/ui.jsx";
import { useRun } from "../components/useRun.js";

export default function Overview({ runs, goTo, setRunId }) {
  const [ov, setOv] = useState(null);
  const [alerts, setAlerts] = useState([]);
  const [banks, setBanks] = useState(null);

  useEffect(() => {
    const load = () => {
      api.overview().then(setOv).catch(() => {});
      api.alerts(6).then(setAlerts).catch(() => {});
    };
    load();
    api.banks().then(setBanks).catch(() => {});
    const t = setInterval(load, 5000);
    return () => clearInterval(t);
  }, []);

  const focus = runs.find((r) => r.status === "running") || runs.find((r) => r.status === "finished");
  const { rounds } = useRun(focus?.id);
  const totalTx = banks?.banks.reduce((a, b) => a + b.transactions, 0);

  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-semibold text-slate-900">Overview</h1>
        <p className="text-slate-500 text-sm mt-1">
          Banks train one shared fraud model without sharing transactions. Only model updates reach the server.
        </p>
      </header>

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <Stat label="Banks in federation" value={banks ? banks.banks.length : "–"}
              hint={totalTx ? `${totalTx.toLocaleString()} training transactions` : ""} />
        <Stat label="Training runs" value={ov?.runs_total ?? "–"}
              hint={ov?.runs_running ? `${ov.runs_running} running now` : "none running"} tone="blue" />
        <Stat label="Best global F1" value={fmt(ov?.best_f1)} hint="on the server's held-out test set" tone="green" />
        <Stat label="Security alerts" value={ov?.alerts_total ?? "–"} hint="suspicious bank updates" tone="red" />
      </div>

      <div className="grid lg:grid-cols-3 gap-6">
        <Card className="lg:col-span-2"
              title={focus ? (focus.status === "running" ? "Training now" : "Latest run") : "No runs yet"}
              subtitle={focus ? focus.name : "Start one from the Training page"}
              right={focus && <StatusBadge status={focus.status} />}>
          {focus ? (
            <>
              <div className="mb-3"><RunTags run={focus} /></div>
              <LineChart
                yMin={0} yMax={1} yLabel="Test score"
                series={[
                  { label: "F1", data: rounds.filter((r) => r.round > 0).map((r) => ({ x: r.round, y: r.f1 })) },
                  { label: "PR-AUC", data: rounds.filter((r) => r.round > 0).map((r) => ({ x: r.round, y: r.pr_auc })) },
                  { label: "Recall", data: rounds.filter((r) => r.round > 0).map((r) => ({ x: r.round, y: r.recall })) },
                ]}
              />
              <button className="mt-3 text-sm text-sky-700 hover:underline"
                      onClick={() => { setRunId(focus.id); goTo("training"); }}>
                Open in Training →
              </button>
            </>
          ) : (
            <Empty>No training runs in the database yet.</Empty>
          )}
        </Card>

        <Card title="Recent alerts" right={<button className="text-sm text-sky-700 hover:underline" onClick={() => goTo("security")}>All →</button>}>
          {alerts.length === 0 ? (
            <Empty>No suspicious updates detected.</Empty>
          ) : (
            <ul className="space-y-3">
              {alerts.map((a) => (
                <li key={a.id} className="text-sm">
                  <div className="flex gap-2 items-center">
                    <Badge tone={a.kind === "flagged" ? "red" : "amber"}>bank_{a.bank_id}</Badge>
                    <span className="text-slate-500 text-xs">run {a.run_id} · round {a.round}</span>
                  </div>
                  <div className="text-slate-700 mt-1">{a.message}</div>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>

      <Card title="How FedGuard works">
        <ol className="grid md:grid-cols-5 gap-4 text-sm">
          {[
            ["1. Local training", "Each bank trains the shared model on its own transactions."],
            ["2. Differential privacy", "Noise and clipping so no single transaction can be recovered."],
            ["3. Secure aggregation", "Updates are masked; the server only learns their sum."],
            ["4. Attack detection", "Suspicious updates are flagged; trust scores exclude bad banks."],
            ["5. Global model", "The server averages the updates and tests the new model."],
          ].map(([t, d]) => (
            <li key={t} className="rounded-lg bg-slate-50 border border-slate-200 p-3">
              <div className="font-medium text-slate-800">{t}</div>
              <div className="text-slate-500 mt-1">{d}</div>
            </li>
          ))}
        </ol>
      </Card>
    </div>
  );
}
