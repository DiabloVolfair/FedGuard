import { api } from "../../api.js";
import { Badge, Card, ErrorBox, Stat, fmt, pct } from "../../components/ui.jsx";
import { PageHeader, useLoad } from "./common.jsx";

export default function BankHome({ bankId, goTo }) {
  const { data: s, error } = useLoad(() => api.bank.summary(bankId), [bankId]);
  const { data: hb } = useLoad(() => api.bank.status(bankId), [bankId]);
  const { data: fair } = useLoad(() => api.bank.fairness(bankId), [bankId]);
  if (error) return <ErrorBox error={error} />;
  if (!s) return null;
  const statusTone = s.status === "trusted" ? "green" : s.status === "under review" ? "red" : "slate";
  return (
    <div className="space-y-6">
      <PageHeader title={`Bank ${s.bank_id}`}>
        Your bank's side of the federation. Your transactions never leave your bank: only model updates are
        shared, and you only see your own data here.
      </PageHeader>
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <Stat label="My transactions" value={s.rows?.toLocaleString() ?? "–"}
          hint={s.share_of_federation != null ? `${pct(s.share_of_federation)} of the federation's data` : ""} />
        <Stat label="Fraud rate" value={pct(s.fraud_rate, 3)} hint={`${s.fraud ?? 0} known fraud cases`} tone="amber" />
        <Stat label="Trust score" value={s.current_trust != null ? fmt(s.current_trust, 2) : "–"}
          hint={s.status} tone={statusTone === "red" ? "red" : "green"} />
        <Stat label="Uploads scanned" value={s.uploads} hint={`${s.uploads_flagged} suspicious transactions found`} tone="blue" />
      </div>
      <div className="grid md:grid-cols-2 gap-4">
        <Card title="Latest federated run" right={s.latest_run && <Badge tone="green">{s.latest_run.status}</Badge>}>
          {s.latest_run ? (
            <div className="text-sm space-y-1">
              <div className="font-mono text-slate-600 break-all">{s.latest_run.name}</div>
              <div>Global model F1: <b>{fmt(s.latest_run.final_f1)}</b></div>
              <div>You took part in {s.runs_joined} run(s).</div>
              {fair?.available && (
                <div>
                  Joining the federation: PR-AUC <b>{fmt(fair.federated.pr_auc)}</b> vs <b>{fmt(fair.mine.alone.pr_auc)}</b> if
                  you trained alone{" "}
                  <Badge tone={fair.mine.gain_pr_auc >= 0 ? "green" : "red"}>
                    {fair.mine.gain_pr_auc >= 0 ? "+" : ""}{fmt(fair.mine.gain_pr_auc)}</Badge>
                </div>
              )}
              {hb && (
                <div className="flex items-center gap-1.5">
                  <span className={`h-2 w-2 rounded-full ${hb.online ? "bg-emerald-500" : "bg-slate-300"}`} />
                  Training node: {hb.online ? `${hb.status}, CPU ${hb.cpu_percent?.toFixed(0) ?? "–"}%, RAM ${hb.ram_mb?.toFixed(0) ?? "–"} MB`
                    : hb.seconds_ago == null ? "never connected" : "offline"}
                </div>
              )}
              <button className="text-sky-700 text-sm mt-2" onClick={() => goTo("my-training")}>My training →</button>
            </div>
          ) : <div className="text-sm text-slate-500">Your bank has not taken part in a run yet.</div>}
        </Card>
        <Card title="Things to look at">
          <ul className="text-sm space-y-2">
            <li className="flex justify-between gap-2"><span>Data quality issues</span>
              <button className="text-sky-700" onClick={() => goTo("my-data")}>
                {s.issues ? <Badge tone="amber">{s.issues} to check</Badge> : <Badge tone="green">none</Badge>}</button></li>
            <li className="flex justify-between gap-2"><span>Times your updates were flagged</span>
              <button className="text-sky-700" onClick={() => goTo("my-security")}>
                {s.times_flagged ? <Badge tone="red">{s.times_flagged}</Badge> : <Badge tone="green">0</Badge>}</button></li>
            <li className="flex justify-between gap-2"><span>Differential privacy</span>
              <button className="text-sky-700" onClick={() => goTo("my-privacy")}>
                <Badge tone="violet">{s.privacy.dp_mode === "default" ? "follows the federation" :
                  s.privacy.dp_mode === "on" ? `on, ε ${s.privacy.target_epsilon}` : "off"}</Badge></button></li>
            <li className="flex justify-between gap-2"><span>Scan your own transactions</span>
              <button className="text-sky-700" onClick={() => goTo("upload")}>Upload a CSV →</button></li>
          </ul>
        </Card>
      </div>
    </div>
  );
}
