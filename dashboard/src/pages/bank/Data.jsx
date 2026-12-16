import { api } from "../../api.js";
import { BarChart } from "../../components/charts.jsx";
import { Badge, Card, ErrorBox, Stat, fmt, pct } from "../../components/ui.jsx";
import { PageHeader, useLoad } from "./common.jsx";

export default function BankData({ bankId }) {
  const { data: d, error } = useLoad(() => api.bank.data(bankId), [bankId]);
  if (error) return <ErrorBox error={error} />;
  if (!d) return null;
  if (!d.available) return <Card><div className="text-sm text-slate-500">{d.message}</div></Card>;
  const large = d.drift.filter((x) => x.large);
  return (
    <div className="space-y-6">
      <PageHeader title="My data" bankId={bankId}>
        Checks on the transactions your bank trains on, and how they differ from the federation. The comparison uses
        only averages that every bank shares for the federated scaler, never other banks' rows.
      </PageHeader>
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <Stat label="Transactions" value={d.rows.toLocaleString()} hint={`${pct(d.share_of_federation)} of all ${d.federation.banks} banks`} />
        <Stat label="Fraud cases" value={d.fraud.toLocaleString()} tone="amber" />
        <Stat label="My fraud rate" value={pct(d.fraud_rate, 3)} tone="amber" />
        <Stat label="Federation fraud rate" value={pct(d.federation.fraud_rate, 3)} />
      </div>
      <Card title="Data quality checks" subtitle="Problems here can make your model updates look unusual to the server's attack detection.">
        <div className="divide-y divide-slate-100">
          {d.checks.map((c) => (
            <div key={c.check} className="py-2.5 flex flex-col sm:flex-row sm:items-center gap-1 sm:gap-4">
              <div className="sm:w-80 text-sm font-medium text-slate-700">{c.check}</div>
              <div className="sm:w-28">{c.ok ? <Badge tone="green">OK ({c.value})</Badge> : <Badge tone="amber">check ({c.value})</Badge>}</div>
              {!c.ok && <div className="text-sm text-slate-600 flex-1">{c.tip}</div>}
            </div>
          ))}
        </div>
      </Card>
      <Card title="Transaction types" subtitle="Share of each type at your bank vs the whole federation">
        <BarChart labels={d.types.map((t) => t.type)} yLabel="Share of transactions" xLabel="Type"
          datasets={[{ label: "My bank", data: d.types.map((t) => t.bank) },
                     { label: "Federation", data: d.types.map((t) => t.federation) }]} />
      </Card>
      <Card title="How different is my data?"
        subtitle={large.length ? `${large.length} feature(s) differ a lot from the federation average. Honest banks can differ (non-IID data); a big unexpected difference can also be an export or scaling bug.` : "Your data is close to the federation average on every feature."}>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead><tr className="text-left text-slate-500 border-b"><th className="py-2 pr-4">Feature</th><th className="pr-4">Difference</th><th>Note</th></tr></thead>
            <tbody>
              {d.drift.map((x) => (
                <tr key={x.feature} className="border-b border-slate-50">
                  <td className="py-1.5 pr-4">{x.feature}</td>
                  <td className="pr-4 font-mono">{x.kind === "share" ? `${x.difference >= 0 ? "+" : ""}${pct(x.difference)}` : `${x.difference >= 0 ? "+" : ""}${fmt(x.difference, 2)} std`}</td>
                  <td>{x.large ? <Badge tone="amber">large</Badge> : <span className="text-slate-400">normal</span>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
