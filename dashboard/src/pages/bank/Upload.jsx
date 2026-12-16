import { Fragment, useEffect, useRef, useState } from "react";
import { api } from "../../api.js";
import { BarChart } from "../../components/charts.jsx";
import { Badge, Card, Empty, ErrorBox, Stat, fmt, pct } from "../../components/ui.jsx";
import { PageHeader, money, useLoad, when } from "./common.jsx";

const STATUS_TONE = { scanned: "blue", trained: "green", invalid: "red", uploaded: "slate" };

export default function BankUpload({ bankId }) {
  const list = useLoad(() => api.bank.uploads(bankId), [bankId]);
  const [current, setCurrent] = useState(null);
  const [busy, setBusy] = useState(null);
  const [error, setError] = useState(null);
  const fileRef = useRef(null);

  const upload = async (file) => {
    if (!file) return;
    setBusy(`Uploading and scanning ${file.name}…`);
    setError(null);
    try {
      const u = await api.bank.upload(bankId, file);
      setCurrent(u);
      list.reload();
    } catch (e) {
      setError(e);
    } finally {
      setBusy(null);
      if (fileRef.current) fileRef.current.value = "";
    }
  };
  const open = async (id) => {
    setError(null);
    try {
      setCurrent(await api.bank.getUpload(bankId, id));
    } catch (e) {
      setError(e);
    }
  };
  const train = async () => {
    setBusy("Training a copy of the global model on this data, locally…");
    setError(null);
    try {
      setCurrent(await api.bank.train(bankId, current.id));
      list.reload();
    } catch (e) {
      setError(e);
    } finally {
      setBusy(null);
    }
  };
  const remove = async (id) => {
    await api.bank.deleteUpload(bankId, id).catch(setError);
    if (current?.id === id) setCurrent(null);
    list.reload();
  };

  return (
    <div className="space-y-6">
      <PageHeader title="Upload & scan" bankId={bankId}>
        Upload a CSV of your own transactions (PaySim format). The global FedGuard model, trained by all banks
        together, scores every transaction and explains the suspicious ones. The file stays in your bank's own storage.
      </PageHeader>
      <Card title="Upload a file">
        <div className="flex flex-col sm:flex-row sm:items-center gap-3">
          <input ref={fileRef} type="file" accept=".csv,text/csv" disabled={!!busy}
            onChange={(e) => upload(e.target.files?.[0])}
            className="text-sm file:mr-3 file:rounded-lg file:border-0 file:bg-sky-700 file:text-white file:px-4 file:py-2 file:text-sm hover:file:bg-sky-800" />
          {busy && <span className="text-sm text-sky-700">{busy}</span>}
        </div>
        <p className="text-xs text-slate-500 mt-3">
          Columns: <code>step, type, amount, oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest</code>,
          plus optional <code>isFraud</code> (needed to train). Up to 500,000 rows. Demo files:
          <code> python -m scripts.make_sample_upload</code> → <code>data/samples/</code>.
        </p>
        <div className="mt-3"><ErrorBox error={error} /></div>
      </Card>

      {current && <ScanResult u={current} bankId={bankId} onTrain={train} busy={busy} />}

      <Card title="My uploads">
        {!list.data?.length ? <Empty>No uploads yet.</Empty> : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead><tr className="text-left text-slate-500 border-b">
                <th className="py-2 pr-3">File</th><th className="pr-3">When</th><th className="pr-3">Rows</th>
                <th className="pr-3">Suspicious</th><th className="pr-3">Status</th><th /></tr></thead>
              <tbody>
                {list.data.map((u) => (
                  <tr key={u.id} className={`border-b border-slate-50 ${current?.id === u.id ? "bg-sky-50" : ""}`}>
                    <td className="py-1.5 pr-3 break-all">{u.filename}</td><td className="pr-3 whitespace-nowrap">{when(u.created_at)}</td>
                    <td className="pr-3">{u.rows.toLocaleString()}</td>
                    <td className="pr-3">{u.status === "invalid" ? "–" : `${u.flagged.toLocaleString()} (${pct(u.flagged_rate)})`}</td>
                    <td className="pr-3"><Badge tone={STATUS_TONE[u.status]}>{u.status}</Badge></td>
                    <td className="whitespace-nowrap text-right">
                      <button className="text-sky-700 mr-3" onClick={() => open(u.id)}>Open</button>
                      <button className="text-rose-600" onClick={() => remove(u.id)}>Delete</button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  );
}

// Phase 8c: SHAP explanation of one transaction
function ShapExplain({ bankId, uploadId, row }) {
  const [e, setE] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => { api.bank.explain(bankId, uploadId, row).then(setE).catch(setError); }, [bankId, uploadId, row]);
  if (error) return <ErrorBox error={error} />;
  if (!e) return <div className="text-xs text-slate-500 p-2">Working out why…</div>;
  const max = Math.max(...e.features.map((f) => Math.abs(f.shap)), 1e-6);
  return (
    <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs">
      <div className="text-sm text-slate-800 mb-2"><b>Why row {row} was flagged:</b> {e.summary}</div>
      <div className="text-slate-500 mb-2">
        A usual transaction scores {pct(e.base_probability, 1)}; this one scores {pct(e.probability, 1)}.
        Each bar is how much that feature moved the score (SHAP value, in log-odds; red raises, green lowers).
      </div>
      <div className="space-y-1">
        {e.features.map((f) => (
          <div key={f.feature} className="grid grid-cols-[11rem_7rem_1fr_3.5rem] gap-2 items-center">
            <span className="text-slate-700 truncate" title={f.label}>{f.label}</span>
            <span className="text-slate-500 truncate" title={f.value}>{f.value}</span>
            <div className="relative h-3 bg-white rounded">
              <div className="absolute top-0 h-3 left-1/2 border-l border-slate-300" />
              <div className={`absolute top-0 h-3 rounded ${f.shap > 0 ? "bg-rose-500" : "bg-emerald-500"}`}
                style={{ left: f.shap > 0 ? "50%" : `${50 - (50 * Math.abs(f.shap)) / max}%`,
                         width: `${(50 * Math.abs(f.shap)) / max}%` }} />
            </div>
            <span className={`text-right ${f.shap > 0 ? "text-rose-700" : "text-emerald-700"}`}>{f.shap > 0 ? "+" : ""}{f.shap.toFixed(2)}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

// Phase 8c: drift warning
function DriftCard({ d }) {
  if (!d || d.level === "unknown") return null;
  const tone = { high: "red", moderate: "amber", none: "green" }[d.level];
  const label = { high: "large change", moderate: "some change", none: "looks normal" }[d.level];
  return (
    <Card title="Does this file look like your usual data?" right={<Badge tone={tone}>{label}</Badge>}
      subtitle="Each feature of the file compared with your bank's own training data (Population Stability Index).">
      <p className={`text-sm mb-3 ${d.level === "high" ? "text-rose-700" : "text-slate-600"}`}>{d.message}</p>
      {d.level !== "none" && (
        <table className="text-sm">
          <thead><tr className="text-left text-slate-500"><th className="pr-6 py-1">Feature</th><th className="pr-6">Change (PSI)</th><th>In this file</th></tr></thead>
          <tbody>
            {d.features.filter((f) => f.level !== "none").slice(0, 6).map((f) => (
              <tr key={f.feature} className="border-t border-slate-100">
                <td className="pr-6 py-1">{f.label}</td>
                <td className="pr-6"><Badge tone={f.level === "large" ? "red" : "amber"}>{f.psi.toFixed(2)}</Badge></td>
                <td className="text-slate-600">{f.direction}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <p className="text-xs text-slate-400 mt-2">PSI under 0.10: no change · 0.10 to 0.25: moderate · over 0.25: large.</p>
    </Card>
  );
}

function ScanResult({ u, bankId, onTrain, busy }) {
  const [open, setOpen] = useState(null);
  const v = u.validation || u.summary?.validation || {};
  if (u.status === "invalid") {
    return (
      <Card title={`${u.filename}: could not be scanned`}>
        <ul className="text-sm text-rose-700 list-disc pl-5">{(v.errors || []).map((e) => <li key={e}>{e}</li>)}</ul>
      </Card>
    );
  }
  const s = u.summary || {};
  const lab = s.labels;
  return (
    <div className="space-y-4">
      <Card title={`Scan of ${u.filename}`} subtitle={`Scored by global model ${u.model_run}`}
        right={<Badge tone={STATUS_TONE[u.status]}>{u.status}</Badge>}>
        {v.warnings?.length > 0 && (
          <ul className="text-sm text-amber-800 bg-amber-50 border border-amber-200 rounded-lg p-3 mb-4 list-disc pl-6">
            {v.warnings.map((w) => <li key={w}>{w}</li>)}
          </ul>
        )}
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <Stat label="Transactions scanned" value={s.rows?.toLocaleString()} hint={`${v.rows_in?.toLocaleString()} in the file`} />
          <Stat label="Suspicious" value={s.flagged?.toLocaleString()} hint={pct(s.flagged_rate, 2)} tone="red" />
          <Stat label="Money in suspicious transactions" value={money(s.flagged_amount)} tone="amber" />
          {lab ? <Stat label="Known fraud caught" value={`${lab.caught} / ${lab.actual_fraud}`}
                   hint={`precision ${fmt(lab.precision, 2)} · recall ${fmt(lab.recall, 2)} · ${lab.false_alarms} false alarms`} tone="green" />
               : <Stat label="Known fraud" value="–" hint="no isFraud column" />}
        </div>
      </Card>

      <DriftCard d={s.drift} />

      <Card title="How to reduce this fraud" subtitle="Based on where the suspicious transactions concentrate in your file">
        <ul className="space-y-3">
          {(s.tips || []).map((t) => (
            <li key={t.title} className="border-l-4 border-sky-600 pl-3">
              <div className="text-sm font-semibold text-slate-800">{t.title}</div>
              <div className="text-sm text-slate-600">{t.detail}</div>
            </li>
          ))}
        </ul>
      </Card>

      <div className="grid lg:grid-cols-2 gap-4">
        <Card title="By transaction type">
          <BarChart labels={(s.by_type || []).map((r) => r.type)} xLabel="Type" yLabel="Transactions"
            datasets={[{ label: "All", data: s.by_type.map((r) => r.transactions), color: "#cbd5e1" },
                       { label: "Suspicious", data: s.by_type.map((r) => r.flagged), color: "#2563eb" }]} />
        </Card>
        <Card title="By amount">
          <BarChart labels={(s.by_amount || []).map((r) => r.bucket)} xLabel="Amount" yLabel="Suspicious transactions"
            datasets={[{ label: "Suspicious", data: s.by_amount.map((r) => r.flagged), color: "#d97706" }]} />
        </Card>
      </div>
      <Card title="Suspicious transactions by hour of day">
        <BarChart labels={[...Array(24).keys()].map((h) => `${h}:00`)} xLabel="Hour" yLabel="Suspicious"
          height={220} datasets={[{ label: "Suspicious", data: s.by_hour || [], color: "#7c3aed" }]} />
      </Card>

      <Card title="Most suspicious transactions" subtitle="Why: the features that pushed the score up most, and plain red flags"
        right={s.flagged > 0 && <button className="text-sm text-sky-700"
          onClick={() => api.bank.downloadFlagged(bankId, u.id, u.filename)}>Download all {s.flagged} as CSV</button>}>
        {!s.top_flagged?.length ? <Empty>Nothing flagged.</Empty> : (
          <div className="overflow-x-auto max-h-[28rem]">
            <table className="w-full text-sm">
              <thead className="sticky top-0 bg-white"><tr className="text-left text-slate-500 border-b">
                <th className="py-2 pr-3">Row</th><th className="pr-3">Type</th><th className="pr-3">Amount</th>
                <th className="pr-3">Fraud prob.</th>{lab && <th className="pr-3">Actual</th>}<th>Why</th></tr></thead>
              <tbody>
                {s.top_flagged.map((r) => (
                  <Fragment key={r.row}>
                  <tr className="border-b border-slate-50 align-top">
                    <td className="py-1.5 pr-3">{r.row}</td><td className="pr-3">{r.type}</td>
                    <td className="pr-3 whitespace-nowrap">{money(r.amount)}</td>
                    <td className="pr-3"><Badge tone={r.probability > 0.9 ? "red" : "amber"}>{pct(r.probability, 1)}</Badge></td>
                    {lab && <td className="pr-3">{r.isFraud ? <Badge tone="red">fraud</Badge> : <Badge>normal</Badge>}</td>}
                    <td className="text-slate-600">
                      {r.features.join(", ")}
                      {r.flags.length > 0 && <div className="text-xs text-slate-500">{r.flags.join(" · ")}</div>}
                      <button className="text-xs text-sky-700 hover:underline mt-0.5"
                        onClick={() => setOpen(open === r.row ? null : r.row)}>
                        {open === r.row ? "hide" : "Why? (SHAP)"}</button>
                    </td>
                  </tr>
                  {open === r.row && (
                    <tr><td colSpan={lab ? 6 : 5} className="pb-3"><ShapExplain bankId={bankId} uploadId={u.id} row={r.row} /></td></tr>
                  )}
                  </Fragment>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      <Card title="Train with this data"
        subtitle="Teach the model your bank's fraud: a copy of the global model is trained here at your bank, and the data joins your training set for the next federated round. The rows are never sent to the server.">
        {u.training?.after ? (
          <div className="text-sm space-y-2">
            <div>Trained {u.training.epochs} epochs on {u.training.train_rows.toLocaleString()} rows, tested on {u.training.test_rows.toLocaleString()} held-out rows of this file:</div>
            <table className="text-sm"><thead><tr className="text-slate-500"><th className="pr-6 text-left" /><th className="pr-6">Before</th><th>After</th></tr></thead>
              <tbody>{["f1", "precision", "recall", "pr_auc"].map((k) => (
                <tr key={k}><td className="pr-6 uppercase text-slate-500">{k.replace("_", "-")}</td>
                  <td className="pr-6 text-center">{fmt(u.training.before[k])}</td><td className="text-center font-semibold">{fmt(u.training.after[k])}</td></tr>))}
              </tbody></table>
            <Badge tone="green">will be used in your bank's next federated round</Badge>
          </div>
        ) : !u.has_labels ? (
          <div className="text-sm text-slate-500">This file has no isFraud column, so it can be scanned but not used for training.</div>
        ) : (
          <>
          {s.drift?.level === "high" && (
            <div className="text-sm text-amber-800 bg-amber-50 border border-amber-200 rounded-lg p-3 mb-3">
              ⚠ This file looks very different from your usual data (see <i>Does this file look like your usual data?</i> above).
              Training on it moves your model towards it. Make sure the file is correct first.
            </div>
          )}
          <button onClick={onTrain} disabled={!!busy}
            className="rounded-lg bg-emerald-700 text-white px-4 py-2 text-sm hover:bg-emerald-800 disabled:opacity-50">Train with this data</button>
          </>
        )}
      </Card>
    </div>
  );
}
