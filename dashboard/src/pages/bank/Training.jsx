import { useState } from "react";
import { api } from "../../api.js";
import { LineChart } from "../../components/charts.jsx";
import { Badge, Card, Empty, ErrorBox, fmt } from "../../components/ui.jsx";
import { PageHeader, useLoad } from "./common.jsx";
import { kb } from "../../components/ops.jsx";

export default function BankTraining({ bankId }) {
  const [runId, setRunId] = useState(null);
  const runs = useLoad(() => api.bank.runs(bankId), [bankId]);
  const { data: t, error } = useLoad(() => api.bank.training(bankId, runId), [bankId, runId]);
  if (error) return <ErrorBox error={error} />;
  if (!t) return null;
  const rows = t.rounds.filter((r) => r.round > 0);
  const s = (key) => rows.filter((r) => r[key] != null).map((r) => ({ x: r.round, y: r[key] }));
  return (
    <div className="space-y-6">
      <PageHeader title="My training" bankId={bankId}>
        What your bank did in each round of a federated run, next to the average of the other banks and the global
        model it helped build.
      </PageHeader>
      <Card title="Run" right={
        <select className="rounded-lg border border-slate-300 px-2 py-1 text-sm max-w-xs" value={runId ?? t.run?.id ?? ""}
          onChange={(e) => setRunId(Number(e.target.value))}>
          {(runs.data || []).map((r) => <option key={r.id} value={r.id}>#{r.id} {r.name}</option>)}
        </select>}>
        {!t.run ? <Empty>Your bank has not taken part in a run yet.</Empty> : (
          <div className="flex flex-wrap gap-2 text-sm items-center">
            <Badge>{t.run.strategy}</Badge>
            <Badge tone={t.run.status === "finished" ? "green" : "blue"}>{t.run.status}</Badge>
            {t.run.dp_enabled && <Badge tone="violet">DP</Badge>}
            {t.run.secure_agg && <Badge tone="violet">secure aggregation</Badge>}
            {t.run.defense !== "none" && <Badge tone="green">defence: {t.run.defense}</Badge>}
            <span className="text-slate-600">final global F1 <b>{fmt(t.run.final_f1)}</b></span>
          </div>
        )}
      </Card>
      {rows.length > 0 && (
        <>
          <div className="grid lg:grid-cols-2 gap-4">
            <Card title="Local training loss" subtitle="Lower is better. Yours vs the other banks' average.">
              <LineChart yLabel="Loss" series={[{ label: "My bank", data: s("train_loss") },
                { label: "Other banks (avg)", data: s("others_loss"), dashed: true, color: "#9ca3af" }]} />
            </Card>
            <Card title="Size of my update" subtitle="How much your bank changed the model. Much larger than the others gets flagged.">
              <LineChart yLabel="Update size (L2 norm)" series={[{ label: "My bank", data: s("update_norm") },
                { label: "Other banks (avg)", data: s("others_norm"), dashed: true, color: "#9ca3af" }]} />
            </Card>
          </div>
          <Card title="Global model after each round" subtitle="The shared model your bank receives back.">
            <LineChart yLabel="Test score" yMin={0} yMax={1}
              series={[{ label: "Global F1", data: s("global_f1") }, { label: "Global PR-AUC", data: s("global_pr_auc") }]} />
          </Card>
          <Card title="Round by round">
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead><tr className="text-left text-slate-500 border-b">
                  <th className="py-2 pr-3">Round</th><th className="pr-3">Rows</th><th className="pr-3">Loss</th>
                  <th className="pr-3">Update size</th><th className="pr-3">ε spent</th><th className="pr-3">Trust</th><th className="pr-3">Sent</th><th className="pr-3">Time</th>
                  <th className="pr-3">Model received</th><th>Defence</th></tr></thead>
                <tbody>
                  {rows.map((r) => (
                    <tr key={r.round} className="border-b border-slate-50">
                      <td className="py-1.5 pr-3">{r.round}</td><td className="pr-3">{r.num_examples?.toLocaleString() ?? "–"}</td>
                      <td className="pr-3">{fmt(r.train_loss, 4)}</td><td className="pr-3">{fmt(r.update_norm)}</td>
                      <td className="pr-3">{fmt(r.epsilon, 2)}</td><td className="pr-3">{fmt(r.trust, 2)}</td>
                      <td className="pr-3">{kb(r.update_bytes)}</td>
                      <td className="pr-3">{r.train_seconds == null ? "–" : `${r.train_seconds.toFixed(1)} s`}</td>
                      <td className="pr-3" title={r.model_sha256 || ""}>{r.model_verified == null ? "–" : r.model_verified
                        ? <Badge tone="green">checksum ok</Badge> : <Badge tone="red">checksum mismatch</Badge>}</td>
                      <td>{r.flagged == null ? <span className="text-slate-400">off</span> : r.flagged
                        ? <Badge tone="red">flagged{r.included === false ? ", excluded" : ""}</Badge> : <Badge tone="green">accepted</Badge>}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </>
      )}
    </div>
  );
}
