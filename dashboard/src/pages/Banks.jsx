import { useEffect, useState } from "react";
import { api } from "../api.js";
import { BarChart, LineChart } from "../components/charts.jsx";
import RunPicker from "../components/RunPicker.jsx";
import { Card, Empty, ErrorBox, fmt } from "../components/ui.jsx";
import { perBank, useRun } from "../components/useRun.js";
import { BankStatusBoard, FairnessCard, kb } from "../components/ops.jsx";

export default function Banks({ runs, runId, setRunId }) {
  const [partition, setPartition] = useState("non_iid");
  const [dataset, setDataset] = useState("paysim");
  const [datasets, setDatasets] = useState([]);
  useEffect(() => { api.datasets().then(setDatasets).catch(() => {}); }, []);
  const ds = datasets.find((d) => d.name === dataset);
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const { clients } = useRun(runId);

  useEffect(() => {
    api.banks(dataset, partition).then((d) => { setData(d); setError(null); }).catch((e) => { setData(null); setError(e); });
  }, [dataset, partition]);

  const loss = perBank(clients, "train_loss");
  const norm = perBank(clients, "update_norm");
  const lastRound = Math.max(0, ...clients.map((c) => c.round));
  const latest = clients.filter((c) => c.round === lastRound);

  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-semibold text-slate-900">Banks</h1>
        <p className="text-slate-500 text-sm mt-1">What each bank holds (never shared) and what it contributes each round.</p>
      </header>

      <BankStatusBoard />

      <Card title="Data held by each bank" subtitle="Transactions stay inside the bank; only counts are shown here."
            right={
              <div className="flex gap-2">
                <select className="rounded-lg border border-slate-300 px-3 py-1.5 text-sm" value={dataset}
                        onChange={(e) => {
                          const d = datasets.find((x) => x.name === e.target.value);
                          setDataset(e.target.value);
                          if (d?.partitions?.length && !d.partitions.includes(partition)) setPartition(d.partitions[0]);
                        }}>
                  {(datasets.length ? datasets.filter((d) => d.ready) : [{ name: "paysim" }]).map((d) => (
                    <option key={d.name} value={d.name}>{d.name}</option>
                  ))}
                </select>
                <select className="rounded-lg border border-slate-300 px-3 py-1.5 text-sm" value={partition}
                        onChange={(e) => setPartition(e.target.value)}>
                  {(ds?.partitions?.length ? ds.partitions : ["non_iid", "iid"]).map((p) => (
                    <option key={p} value={p}>{{ non_iid: "Non-IID split", iid: "IID split", natural: "Natural split" }[p] || p}</option>
                  ))}
                </select>
              </div>
            }>
        {ds && <p className="text-sm text-slate-500 -mt-2 mb-3">{ds.description}</p>}
        <ErrorBox error={error} />
        {data && (
          <div className="grid lg:grid-cols-3 gap-6">
            <div className="lg:col-span-2">
              <BarChart
                labels={data.banks.map((b) => b.bank)}
                xLabel="Bank"
                yLabel="Transactions"
                datasets={[
                  { label: "Transactions", data: data.banks.map((b) => b.transactions) },
                  { label: "Fraud rate (%)", data: data.banks.map((b) => b.fraud_rate_pct), yAxisID: "y2", color: "#e11d48" },
                ]}
              />
            </div>
            <table className="text-sm w-full">
              <thead className="text-left text-slate-500">
                <tr><th className="py-1">Bank</th><th>Transactions</th><th>Fraud</th><th>Rate</th></tr>
              </thead>
              <tbody>
                {data.banks.map((b) => (
                  <tr key={b.bank} className="border-t border-slate-100">
                    <td className="py-1.5 font-medium" title={(data.bank_groups?.[b.bank] || []).join(", ")}>
                      {b.bank}
                      {data.bank_groups?.[b.bank] && (
                        <div className="text-xs font-normal text-slate-500 max-w-[10rem] truncate">
                          {data.bank_groups[b.bank].join(", ")}
                        </div>
                      )}
                    </td>
                    <td>{b.transactions.toLocaleString()}</td>
                    <td>{b.fraud}</td>
                    <td>{b.fraud_rate_pct.toFixed(3)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      <div className="flex justify-end"><RunPicker runs={runs} value={runId} onChange={setRunId} /></div>
      {(() => {
        const run = runs.find((r) => r.id === runId);
        return run && !["running", "paused"].includes(run.status) ? <FairnessCard run={run} /> : null;
      })()}
      {clients.length === 0 ? (
        <Card><Empty>No bank metrics for this run.</Empty></Card>
      ) : (
        <>
          <div className="grid lg:grid-cols-2 gap-6">
            <Card title="Local training loss" subtitle="Each bank's loss on its own data">
              <LineChart yLabel="Loss" series={Object.entries(loss).map(([b, d]) => ({ label: `bank_${b}`, data: d }))} />
            </Card>
            <Card title="Update size" subtitle="How far each bank moved the model (hidden under secure aggregation)">
              {Object.keys(norm).length ? (
                <LineChart yLabel="L2 norm" series={Object.entries(norm).map(([b, d]) => ({ label: `bank_${b}`, data: d }))} />
              ) : (
                <Empty>Not visible: secure aggregation was on, so the server never saw individual updates.</Empty>
              )}
            </Card>
          </div>
          <Card title={`Round ${lastRound} contributions`}>
            <table className="text-sm w-full">
              <thead className="text-left text-slate-500">
                <tr><th className="py-1">Bank</th><th>Examples</th><th>Train loss</th><th>Update size</th><th>Epsilon</th><th>Trust</th><th>Included</th><th>Sent</th><th>Time</th><th>Model check</th></tr>
              </thead>
              <tbody>
                {latest.map((c) => (
                  <tr key={c.bank_id} className="border-t border-slate-100">
                    <td className="py-1.5 font-medium">bank_{c.bank_id}</td>
                    <td>{c.num_examples.toLocaleString()}</td>
                    <td>{fmt(c.train_loss, 4)}</td>
                    <td>{fmt(c.update_norm, 3)}</td>
                    <td>{fmt(c.epsilon, 2)}</td>
                    <td>{fmt(c.trust, 2)}</td>
                    <td>{c.included === false ? "no" : "yes"}</td>
                    <td>{kb(c.update_bytes)}</td>
                    <td>{c.train_seconds == null ? "–" : `${c.train_seconds.toFixed(1)} s`}</td>
                    <td>{c.model_verified == null ? "–" : c.model_verified ? "✓ checksum ok" : "✗ mismatch"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Card>
        </>
      )}
    </div>
  );
}
