import { LineChart } from "../components/charts.jsx";
import RunPicker from "../components/RunPicker.jsx";
import { Badge, Card, Empty, fmt, RunTags } from "../components/ui.jsx";
import { perBank, useRun } from "../components/useRun.js";

export default function Security({ runs, runId, setRunId }) {
  const secRuns = runs.filter((r) => r.attack !== "none" || r.defense !== "none");
  const selected = runs.find((r) => r.id === runId);
  const showId = selected && (selected.attack !== "none" || selected.defense !== "none") ? runId : secRuns[0]?.id;
  const { run, clients, alerts } = useRun(showId);
  const malicious = new Set((run?.malicious_banks || "").split(",").filter(Boolean).map(Number));
  const series = (key) =>
    Object.entries(perBank(clients, key)).map(([b, d]) => ({
      label: `bank_${b}${malicious.has(Number(b)) ? " (attacker)" : ""}`,
      data: d,
      color: malicious.has(Number(b)) ? "#e11d48" : undefined,
      width: malicious.has(Number(b)) ? 3 : 1.5,
    }));

  // attack x defence comparison from finished runs
  const finished = runs.filter((r) => r.status === "finished" && (r.attack !== "none" || r.defense !== "none"));
  const attacks = [...new Set(finished.map((r) => r.attack))];
  const defenses = [...new Set(finished.map((r) => r.defense))];
  const cell = (a, d) => finished.filter((r) => r.attack === a && r.defense === d)
    .sort((x, y) => (x.started_at < y.started_at ? 1 : -1))[0];

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold text-slate-900">Security</h1>
          <p className="text-slate-500 text-sm mt-1">Detecting banks that send poisoned model updates.</p>
        </div>
        <RunPicker runs={runs} value={showId} onChange={setRunId}
                   filter={(r) => r.attack !== "none" || r.defense !== "none"} />
      </header>

      {!run ? (
        <Card><Empty>No attack or defence runs yet. Run <code className="font-mono">python -m experiments.attack_defense</code> and
          <code className="font-mono"> python -m api.import_runs</code>, or start one on the Training page.</Empty></Card>
      ) : (
        <>
          <Card title={run.name} subtitle={`Final F1 ${fmt(run.final_f1)}`}><RunTags run={run} /></Card>
          <div className="grid lg:grid-cols-3 gap-6">
            <Card title="Trust score" subtitle="Halves when flagged; below 0.5 = excluded">
              {clients.some((c) => c.trust != null) ? (
                <LineChart yMin={0} yMax={1.05} yLabel="Trust" series={series("trust")} height={240} />
              ) : <Empty>Trust scores are used by the fedguard defence only.</Empty>}
            </Card>
            <Card title="Update size vs median" subtitle="Flagged above 3x">
              <LineChart yMin={0} yLabel="× median" series={series("norm_ratio")} height={240} />
            </Card>
            <Card title="Direction (cosine)" subtitle="Flagged below 0 (pointing away)">
              <LineChart yMin={-1} yMax={1} yLabel="Cosine" series={series("cosine")} height={240} />
            </Card>
          </div>
          <Card title={`Alerts (${alerts.length})`}>
            {alerts.length === 0 ? <Empty>No alerts in this run.</Empty> : (
              <table className="text-sm w-full">
                <thead className="text-left text-slate-500"><tr><th className="py-1">Round</th><th>Bank</th><th>Type</th><th>Detail</th></tr></thead>
                <tbody>
                  {alerts.map((a) => (
                    <tr key={a.id} className="border-t border-slate-100 align-top">
                      <td className="py-1.5">{a.round}</td>
                      <td><Badge tone={malicious.has(a.bank_id) ? "red" : "amber"}>bank_{a.bank_id}</Badge></td>
                      <td>{a.kind === "flagged" ? "flagged" : "low trust"}</td>
                      <td className="text-slate-600">{a.message}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </Card>
        </>
      )}

      {finished.length > 0 && (
        <Card title="Attack × defence comparison" subtitle="Final global F1 of the latest finished run for each combination">
          <div className="overflow-x-auto">
            <table className="text-sm">
              <thead><tr><th className="text-left py-1 pr-4 text-slate-500">Attack \ defence</th>
                {defenses.map((d) => <th key={d} className="px-3 text-slate-600 font-medium">{d}</th>)}</tr></thead>
              <tbody>
                {attacks.map((a) => (
                  <tr key={a} className="border-t border-slate-100">
                    <td className="py-1.5 pr-4 font-medium">{a}</td>
                    {defenses.map((d) => {
                      const r = cell(a, d);
                      const v = r?.final_f1;
                      const tone = v == null ? "" : v > 0.95 ? "bg-emerald-50 text-emerald-700" : v > 0.8 ? "bg-amber-50 text-amber-700" : "bg-rose-50 text-rose-700";
                      return <td key={d} className={`px-3 text-center ${tone}`}>{fmt(v)}</td>;
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </div>
  );
}
