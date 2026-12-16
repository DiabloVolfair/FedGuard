// Phase 8b: operations & reporting widgets (model versions + rollback, communication cost,
// bank heartbeat board, CSV/PDF downloads).
import { useEffect, useState } from "react";
import { api } from "../api.js";
import { BarChart, LineChart } from "./charts.jsx";
import { Badge, Card, Empty, ErrorBox, fmt, Stat } from "./ui.jsx";

export const mb = (bytes, d = 2) => (bytes == null ? "–" : `${(bytes / 2 ** 20).toFixed(d)} MB`);
export const kb = (bytes) => (bytes == null ? "–" : `${(bytes / 1024).toFixed(1)} KB`);
const shortSha = (s) => (s ? `${s.slice(0, 12)}…` : "–");
const btn = "rounded-lg border border-slate-300 px-3 py-1.5 text-sm hover:bg-slate-50 disabled:opacity-40";

export function ReportButtons({ run }) {
  const [error, setError] = useState(null);
  const go = (fn) => () => fn().then(() => setError(null)).catch(setError);
  return (
    <div className="flex flex-wrap items-center gap-2">
      <span className="text-sm text-slate-500 mr-1">Download</span>
      <button className={btn} onClick={go(() => api.exportPdf(run))}>PDF report</button>
      {["rounds", "clients", "alerts"].map((t) => (
        <button key={t} className={btn} onClick={go(() => api.exportCsv(run, t))}>
          {t === "clients" ? "banks" : t}.csv
        </button>
      ))}
      <ErrorBox error={error} />
    </div>
  );
}

export function ActiveModelBanner({ active, onClear }) {
  if (!active) return null;
  return active.mode === "pinned" ? (
    <div className="rounded-lg bg-amber-50 border border-amber-200 px-3 py-2 text-sm flex flex-wrap gap-2 items-center">
      <span>
        <b>Active model:</b> {active.run}, round {active.round} (rolled back by {active.set_by || "admin"} at {active.set_at}).
        Predict and the bank scans use it.
      </span>
      <code className="text-xs text-slate-500">{shortSha(active.sha256)}</code>
      <button className="text-sm text-amber-800 underline ml-auto" onClick={onClear}>Use the latest run again</button>
    </div>
  ) : (
    <div className="text-sm text-slate-500">
      Active model: the final model of the latest run{active.run ? ` (${active.run})` : ""}.
    </div>
  );
}

export function ModelVersions({ run }) {
  const [rows, setRows] = useState(null);
  const [active, setActive] = useState(null);
  const [error, setError] = useState(null);
  const load = () => {
    api.versions(run.id).then(setRows).catch(setError);
    api.activeModel().then(setActive).catch(() => {});
  };
  useEffect(load, [run.id, run.status]);

  const use = async (round) => {
    try {
      await api.setActiveModel(run.id, round);
      setError(null);
      load();
    } catch (e) {
      setError(e);
    }
  };
  const clear = () => api.clearActiveModel().then(load).catch(setError);
  const best = rows?.length ? rows.reduce((a, b) => ((b.f1 ?? -1) > (a.f1 ?? -1) ? b : a)) : null;

  return (
    <Card title="Model versions" subtitle="Every round's global model is saved with a SHA-256 checksum. Roll back if a round went wrong (e.g. a poisoned update got through).">
      <ActiveModelBanner active={active} onClear={clear} />
      <ErrorBox error={error} />
      {!rows ? null : rows.length === 0 ? (
        <Empty>No saved versions for this run (it was trained before Phase 8b).</Empty>
      ) : (
        <div className="overflow-x-auto max-h-80 mt-3">
          <table className="w-full text-sm">
            <thead className="text-left text-slate-500 border-b">
              <tr><th className="py-1.5 pr-3">Round</th><th className="pr-3">F1</th><th className="pr-3">PR-AUC</th>
                <th className="pr-3">SHA-256</th><th /></tr>
            </thead>
            <tbody>
              {rows.map((v) => (
                <tr key={v.round} className="border-b border-slate-50">
                  <td className="py-1.5 pr-3">{v.round === 0 ? "0 (start)" : v.round}
                    {best && v.round === best.round && v.round > 0 && <Badge tone="green">best</Badge>}</td>
                  <td className="pr-3">{fmt(v.f1, 4)}</td>
                  <td className="pr-3">{fmt(v.pr_auc, 4)}</td>
                  <td className="pr-3"><code className="text-xs" title={v.sha256}>{shortSha(v.sha256)}</code></td>
                  <td className="text-right">
                    {v.active ? <Badge tone="amber">active</Badge> : run.dataset !== "paysim" ? (
                      <span className="text-xs text-slate-400" title="Predict and bank scans use PaySim models">PaySim only</span>
                    ) : !v.file_exists ? (
                      <span className="text-xs text-slate-400">file missing</span>
                    ) : (
                      <button className="text-sm text-blue-700 hover:underline" onClick={() => use(v.round)}
                              disabled={run.status === "running"}>Make active</button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  );
}

export function CommunicationCost({ run }) {
  const [c, setC] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => {
    api.cost(run.id).then(setC).catch(setError);
    if (run.status !== "running") return undefined;
    const t = setInterval(() => api.cost(run.id).then(setC).catch(() => {}), 4000);
    return () => clearInterval(t);
  }, [run.id, run.status]);
  if (error) return <ErrorBox error={error} />;
  if (!c || !c.banks.length || !c.total_bytes_up) {
    return (
      <Card title="Communication cost">
        <Empty>No size data for this run (it was trained before Phase 8b, or nothing has finished yet).</Empty>
      </Card>
    );
  }
  return (
    <Card title="Communication cost" subtitle="What actually travelled over the network. Only model weights move, never transactions.">
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <Stat label="Sent by banks" value={mb(c.total_bytes_up)} />
        <Stat label="Sent to banks" value={mb(c.total_bytes_down)} />
        <Stat label="Transactions sent" value="0" tone="green" />
        <Stat label="Model checks passed"
              value={`${c.banks.reduce((s, b) => s + b.verified, 0)} / ${c.banks.reduce((s, b) => s + b.rounds, 0)}`} />
      </div>
      <div className="grid lg:grid-cols-2 gap-6 mt-4">
        <BarChart labels={c.banks.map((b) => `bank_${b.bank_id}`)} yLabel="MB sent (all rounds)"
          datasets={[{ label: "MB sent", data: c.banks.map((b) => b.bytes_up / 2 ** 20) }]} />
        <LineChart yLabel="Seconds" series={[
          { label: "Round time", data: c.rounds.map((r) => ({ x: r.round, y: r.round_seconds })) },
        ]} />
      </div>
    </Card>
  );
}

export function BankStatusBoard() {
  const [rows, setRows] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => {
    const load = () => api.bankStatus().then((r) => { setRows(r); setError(null); }).catch(setError);
    load();
    const t = setInterval(load, 3000);
    return () => clearInterval(t);
  }, []);
  const online = rows?.filter((r) => r.online).length ?? 0;
  return (
    <Card title="Bank status (live)" subtitle="Each bank's training node reports every 5 seconds. No transaction data is in a heartbeat."
          right={rows && <Badge tone={online ? "green" : "slate"}>{online} / {rows.length} online</Badge>}>
      <ErrorBox error={error} />
      {rows && (
        <div className="grid sm:grid-cols-2 lg:grid-cols-5 gap-3">
          {rows.map((b) => (
            <div key={b.bank_id} className={`rounded-xl border p-3 text-sm ${b.online ? "border-emerald-200 bg-emerald-50/50" : "border-slate-200"}`}>
              <div className="flex items-center justify-between">
                <span className="font-medium">bank_{b.bank_id}</span>
                <span className="flex items-center gap-1.5 text-xs">
                  <span className={`h-2 w-2 rounded-full ${b.online ? "bg-emerald-500" : "bg-slate-300"}`} />
                  {b.online ? b.status : "offline"}
                </span>
              </div>
              <dl className="mt-2 grid grid-cols-2 gap-x-2 gap-y-0.5 text-xs text-slate-600">
                <dt>Round</dt><dd className="text-right">{b.round ?? "–"}</dd>
                <dt>CPU</dt><dd className="text-right">{b.cpu_percent == null ? "–" : `${b.cpu_percent.toFixed(0)}%`}</dd>
                <dt>RAM</dt><dd className="text-right">{b.ram_mb == null ? "–" : `${b.ram_mb.toFixed(0)} MB`}</dd>
                <dt>GPU</dt><dd className="text-right truncate" title={b.gpu_name || ""}>
                  {b.gpu_name ? `${(b.gpu_mem_mb ?? 0).toFixed(0)} MB` : "none"}</dd>
                <dt>Last seen</dt><dd className="text-right">
                  {b.seconds_ago == null ? "never" : b.seconds_ago < 60 ? `${b.seconds_ago.toFixed(0)} s ago`
                    : b.seconds_ago < 3600 ? `${(b.seconds_ago / 60).toFixed(0)} min ago` : `${(b.seconds_ago / 3600).toFixed(0)} h ago`}</dd>
              </dl>
            </div>
          ))}
        </div>
      )}
    </Card>
  );
}

// Phase 8c: fairness view. Does every bank gain from joining?
export function FairnessCard({ run }) {
  const [f, setF] = useState(null);
  const [error, setError] = useState(null);
  const [epochs, setEpochs] = useState(5);
  useEffect(() => {
    if (!run) return undefined;
    const load = () => api.fairness(run.id).then((d) => { setF(d); setError(null); }).catch(setError);
    load();
    const t = setInterval(load, 5000);
    return () => clearInterval(t);
  }, [run?.id]);
  if (!run) return null;
  const compute = () => api.computeFairness(run.id, Number(epochs)).then(() => api.fairness(run.id).then(setF)).catch(setError);
  const banks = f?.banks || [];
  return (
    <Card title="Who gains from joining?"
      subtitle={`Each bank alone (trained only on its own data) vs the federated model of this run, on the same test set. ${run.dataset} / ${run.partition}.`}
      right={f?.computing ? <Badge tone="blue">computing…</Badge> : (
        <span className="flex items-center gap-2 text-sm">
          <input type="number" min="1" max="30" value={epochs} onChange={(e) => setEpochs(e.target.value)}
            className="w-14 rounded border border-slate-300 px-1.5 py-0.5" title="training epochs for the bank-alone models" />
          <button className={btn} onClick={compute}>{f?.available ? "Recompute" : "Compute"} bank-alone models</button>
        </span>)}>
      <ErrorBox error={error} />
      {!f ? null : !f.available ? (
        <Empty>{f.computing ? "Training one model per bank on its own data… (a few minutes)"
          : "Not computed yet for this dataset and split. Click Compute (trains one model per bank, plus the pooled one)."}</Empty>
      ) : (
        <div className="grid lg:grid-cols-5 gap-6">
          <div className="lg:col-span-3">
            <BarChart labels={banks.map((b) => `bank_${b.bank_id}`)} yLabel="PR-AUC" yMax={1}
              datasets={[{ label: "Alone", data: banks.map((b) => b.alone.pr_auc), color: "#94a3b8" },
                         { label: "Federated", data: banks.map(() => f.federated.pr_auc), color: "#2563eb" },
                         ...(f.pooled ? [{ label: "All data pooled (not private)", data: banks.map(() => f.pooled.pr_auc), color: "#d97706" }] : [])]} />
          </div>
          <div className="lg:col-span-2 text-sm">
            <table className="w-full">
              <thead className="text-left text-slate-500"><tr><th className="py-1">Bank</th><th>Alone</th><th>Federated</th><th>Gain</th></tr></thead>
              <tbody>
                {banks.map((b) => (
                  <tr key={b.bank_id} className="border-t border-slate-100">
                    <td className="py-1.5">bank_{b.bank_id}</td><td>{fmt(b.alone.pr_auc)}</td><td>{fmt(f.federated.pr_auc)}</td>
                    <td><Badge tone={b.gain_pr_auc >= 0 ? "green" : "red"}>{b.gain_pr_auc >= 0 ? "+" : ""}{fmt(b.gain_pr_auc)}</Badge></td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="text-slate-600 mt-3">
              {f.all_gain ? "Every bank does better in the federation than alone." : "Not every bank gains in this run: a bank whose own data is already very good may lose a little."}
              {f.biggest_winner && ` bank_${f.biggest_winner} gains the most.`} Scores are PR-AUC (1 = perfect).
            </p>
          </div>
        </div>
      )}
    </Card>
  );
}
