import { api } from "../../api.js";
import { LineChart } from "../../components/charts.jsx";
import { Badge, Card, Empty, ErrorBox, Stat, fmt } from "../../components/ui.jsx";
import { PageHeader, useLoad, when } from "./common.jsx";

export default function BankSecurity({ bankId, goTo }) {
  const { data: s, error } = useLoad(() => api.bank.security(bankId), [bankId]);
  if (error) return <ErrorBox error={error} />;
  if (!s) return null;
  return (
    <div className="space-y-6">
      <PageHeader title="My security" bankId={bankId}>
        How the server's attack detection sees your bank. If an honest bank gets flagged, it is usually a bug on its
        side, so this page helps you find it.
      </PageHeader>
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <Stat label="Status" value={s.status} tone={s.status === "trusted" ? "green" : s.status === "under review" ? "red" : "slate"} />
        <Stat label="Trust score" value={s.current_trust != null ? fmt(s.current_trust, 2) : "–"} hint={`excluded below ${s.trust_threshold}`} />
        <Stat label="Times flagged" value={s.times_flagged} hint={`of ${s.rounds_checked} checked rounds`} tone={s.times_flagged ? "red" : "green"} />
        <Stat label="Times excluded" value={s.times_excluded} tone={s.times_excluded ? "red" : "green"} />
      </div>
      {s.trust_series.length > 0 && (
        <Card title="Trust over the last defended run" subtitle={s.last_run ? `${s.last_run.name} (defence: ${s.last_run.defense})` : ""}>
          <LineChart yLabel="Trust" yMin={0} yMax={1}
            series={[{ label: "Trust score", data: s.trust_series.map((p) => ({ x: p.round, y: p.trust })) },
                     { label: "Exclusion threshold", data: s.trust_series.map((p) => ({ x: p.round, y: s.trust_threshold })), dashed: true, color: "#9ca3af" }]} />
        </Card>
      )}
      <div className="grid lg:grid-cols-2 gap-4">
        <Card title="How detection works"><p className="text-sm text-slate-600">{s.how_detection_works}</p></Card>
        <Card title="If your bank was flagged, check">
          <ul className="text-sm space-y-2">
            {s.possible_causes.map((c) => (
              <li key={c.cause}><div className="font-medium text-slate-800">{c.cause}</div><div className="text-slate-600">{c.check}</div></li>
            ))}
          </ul>
          <button className="text-sky-700 text-sm mt-3" onClick={() => goTo("my-data")}>Open my data checks →</button>
        </Card>
      </div>
      <Card title="My alerts">
        {s.alerts.length === 0 ? <Empty>No alerts for your bank.</Empty> : (
          <ul className="divide-y divide-slate-100">
            {s.alerts.map((a) => (
              <li key={a.id} className="py-2 text-sm">
                <div className="flex gap-2 items-center text-xs text-slate-500"><Badge tone="red">{a.kind}</Badge>run {a.run_id} · round {a.round} · {when(a.created_at)}</div>
                <div className="mt-0.5">{a.message}</div>
              </li>
            ))}
          </ul>
        )}
      </Card>
    </div>
  );
}
