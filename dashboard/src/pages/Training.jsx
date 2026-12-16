import { useEffect, useState } from "react";
import { api } from "../api.js";
import { LineChart } from "../components/charts.jsx";
import RunPicker from "../components/RunPicker.jsx";
import { Card, Empty, ErrorBox, fmt, RunTags, Stat, StatusBadge } from "../components/ui.jsx";
import { useRun } from "../components/useRun.js";
import { CommunicationCost, ModelVersions, ReportButtons } from "../components/ops.jsx";

const DEFAULTS = {
  strategy: "fedavg", dataset: "paysim", partition: "non_iid", rounds: 10, dp_enabled: false, target_epsilon: 5,
  secure_agg: false, attack: "none", malicious_banks: "2", defense: "none", start_from_active: false,
};

function Field({ label, children }) {
  return (
    <label className="block text-sm">
      <span className="text-slate-600">{label}</span>
      <div className="mt-1">{children}</div>
    </label>
  );
}

const input = "w-full rounded-lg border border-slate-300 px-3 py-1.5 text-sm bg-white";

function StartRunForm({ onStarted }) {
  const [f, setF] = useState(DEFAULTS);
  const [error, setError] = useState(null);
  const [active, setActive] = useState(null);
  const [datasets, setDatasets] = useState([]);
  useEffect(() => { api.datasets().then(setDatasets).catch(() => {}); }, []);
  const ds = datasets.find((d) => d.name === f.dataset);
  const splits = ds?.partitions?.length ? ds.partitions : ["non_iid", "iid"];
  const SPLIT_LABEL = { non_iid: "Non-IID (realistic)", iid: "IID (equal)", natural: "Natural (regions / months / profiles)" };
  const set = (k) => (e) => setF({ ...f, [k]: e.target.type === "checkbox" ? e.target.checked : e.target.value });

  useEffect(() => {
    const load = () => api.active().then(setActive).catch(() => {});
    load();
    const t = setInterval(load, 3000);
    return () => clearInterval(t);
  }, []);

  const submit = async (e) => {
    e.preventDefault();
    setError(null);
    try {
      const body = { ...f, rounds: Number(f.rounds), target_epsilon: Number(f.target_epsilon) };
      const res = await api.startRun(body);
      onStarted(res.name);
    } catch (err) {
      setError(err);
    }
  };

  return (
    <Card title="Start a training run" subtitle="Runs in the background; charts update live as rounds finish.">
      <form onSubmit={submit} className="grid sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <Field label="Strategy">
          <select className={input} value={f.strategy} onChange={set("strategy")}>
            <option value="fedavg">FedAvg</option><option value="fedprox">FedProx</option>
          </select>
        </Field>
        <Field label="Dataset">
          <select className={input} value={f.dataset} onChange={(e) => {
            const d = datasets.find((x) => x.name === e.target.value);
            const p = d?.partitions?.includes(f.partition) ? f.partition : d?.partitions?.[0] || "non_iid";
            setF({ ...f, dataset: e.target.value, partition: p });
          }}>
            {(datasets.length ? datasets.filter((d) => d.ready) : [{ name: "paysim", description: "PaySim" }]).map((d) => (
              <option key={d.name} value={d.name} title={d.description}>{d.name}</option>
            ))}
          </select>
        </Field>
        <Field label="Bank data split">
          <select className={input} value={f.partition} onChange={set("partition")}>
            {splits.map((p) => <option key={p} value={p}>{SPLIT_LABEL[p] || p}</option>)}
          </select>
        </Field>
        <Field label="Rounds">
          <input className={input} type="number" min="1" max="100" value={f.rounds} onChange={set("rounds")} />
        </Field>
        <Field label="Secure aggregation">
          <label className="flex items-center gap-2 py-1.5">
            <input type="checkbox" checked={f.secure_agg} onChange={set("secure_agg")} /> mask bank updates
          </label>
        </Field>
        <Field label="Differential privacy">
          <label className="flex items-center gap-2 py-1.5">
            <input type="checkbox" checked={f.dp_enabled} onChange={set("dp_enabled")} /> enable DP-SGD
          </label>
        </Field>
        <Field label="Target epsilon (privacy budget)">
          <input className={input} type="number" step="0.5" min="0.1" value={f.target_epsilon}
                 disabled={!f.dp_enabled} onChange={set("target_epsilon")} />
        </Field>
        <Field label="Simulated attack">
          <select className={input} value={f.attack} onChange={set("attack")}>
            <option value="none">None</option><option value="label_flip">Label flip</option>
            <option value="noise">Noise</option><option value="scaling">Scaling (model replacement)</option>
          </select>
        </Field>
        <Field label="Malicious bank(s)">
          <input className={input} value={f.malicious_banks} disabled={f.attack === "none"}
                 onChange={set("malicious_banks")} placeholder="e.g. 2 or 2,4" />
        </Field>
        <Field label="Defence">
          <select className={input} value={f.defense} onChange={set("defense")}>
            {["none", "fedguard", "norm", "cosine", "krum", "trimmed_mean", "median"].map((d) => (
              <option key={d} value={d}>{d}</option>
            ))}
          </select>
        </Field>
        <Field label="Starting model">
          <label className="flex items-center gap-2 py-1.5">
            <input type="checkbox" checked={f.start_from_active} onChange={set("start_from_active")} /> continue from the active model
          </label>
        </Field>
        <div className="sm:col-span-2 lg:col-span-2 flex items-end gap-3">
          <button type="submit" disabled={active?.running}
                  className="rounded-lg bg-slate-900 text-white px-4 py-2 text-sm font-medium disabled:opacity-40">
            {active?.running ? `Training "${active.name}"…` : "Start training"}
          </button>
          <div className="flex-1"><ErrorBox error={error} /></div>
        </div>
      </form>
      {active?.log_tail && (
        <details className="mt-4" open={active.running}>
          <summary className="text-sm text-slate-600 cursor-pointer">Server log {active.running ? "(live)" : ""}</summary>
          <pre className="keep-dark mt-2 text-xs bg-slate-900 text-slate-100 rounded-lg p-3 max-h-56 overflow-auto whitespace-pre-wrap">
            {active.log_tail.split("\n").filter((l) => !l.includes("INFO")).slice(-25).join("\n")}
          </pre>
        </details>
      )}
    </Card>
  );
}

// Phase 8c: pause / resume / stop (applied before the next round starts)
function RunControls({ run, onChange }) {
  const [busy, setBusy] = useState(null);
  const [error, setError] = useState(null);
  if (run.status !== "running" && run.status !== "paused") return null;
  const act = async (action) => {
    setBusy(action);
    try {
      await api.controlRun(run.id, action);
      setError(null);
      onChange?.();
    } catch (e) {
      setError(e);
    } finally {
      setBusy(null);
    }
  };
  const b = "rounded-lg border border-slate-300 px-2.5 py-1 text-xs hover:bg-slate-50 disabled:opacity-40";
  return (
    <span className="flex items-center gap-1.5" title={error ? String(error.message) : "Takes effect before the next round"}>
      {run.status === "paused"
        ? <button className={b} disabled={!!busy} onClick={() => act("resume")}>▶ Resume</button>
        : <button className={b} disabled={!!busy} onClick={() => act("pause")}>⏸ Pause</button>}
      <button className={`${b} text-rose-700`} disabled={!!busy} onClick={() => act("stop")}>■ Stop</button>
      {busy && <span className="text-xs text-slate-500">{busy === "stop" ? "stopping after this round…" : "…"}</span>}
    </span>
  );
}

export default function Training({ runs, runId, setRunId, refresh }) {
  const { run, rounds, loading, error } = useRun(runId);
  const r = rounds.filter((x) => x.round > 0);
  const last = r[r.length - 1];

  const onStarted = (name) => {
    let tries = 0;
    const find = setInterval(() => {
      api.runs().then((list) => {
        const hit = list.find((x) => x.name === name);
        if (hit || ++tries > 20) {
          clearInterval(find);
          refresh();
          if (hit) setRunId(hit.id);
        }
      });
    }, 1500);
  };

  const remove = async () => {
    if (!run) return;
    await api.deleteRun(run.id);
    setRunId(null);
    refresh();
  };

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold text-slate-900">Training</h1>
          <p className="text-slate-500 text-sm mt-1">Global model performance on the server's test set after every round.</p>
        </div>
        <RunPicker runs={runs} value={runId} onChange={setRunId} />
      </header>

      <StartRunForm onStarted={onStarted} />

      <ErrorBox error={error} />
      {!run ? (
        <Card><Empty>{loading ? "Loading…" : "Pick a run above or start a new one."}</Empty></Card>
      ) : (
        <>
          <Card title={run.name} right={
            <div className="flex items-center gap-2">
              <RunControls run={run} onChange={refresh} />
              <StatusBadge status={run.status} />
            </div>}>
            <RunTags run={run} />
            {!["running", "paused"].includes(run.status) && <div className="mt-3"><ReportButtons run={run} /></div>}
            <div className="grid grid-cols-2 lg:grid-cols-5 gap-3 mt-4">
              <Stat label="Round" value={`${last?.round ?? 0} / ${run.rounds}`} />
              <Stat label="F1" value={fmt(last?.f1)} tone="green" />
              <Stat label="Precision" value={fmt(last?.precision)} />
              <Stat label="Recall" value={fmt(last?.recall)} />
              <Stat label="PR-AUC" value={fmt(last?.pr_auc)} tone="blue" />
            </div>
          </Card>
          <div className="grid lg:grid-cols-2 gap-6">
            <Card title="Detection quality per round">
              <LineChart yMin={0} yMax={1} yLabel="Score" series={[
                { label: "F1", data: r.map((x) => ({ x: x.round, y: x.f1 })) },
                { label: "Precision", data: r.map((x) => ({ x: x.round, y: x.precision })) },
                { label: "Recall", data: r.map((x) => ({ x: x.round, y: x.recall })) },
                { label: "PR-AUC", data: r.map((x) => ({ x: x.round, y: x.pr_auc })), dashed: true },
              ]} />
            </Card>
            <Card title="Test loss per round">
              <LineChart yLabel="Binary cross-entropy" series={[
                { label: "Loss", data: rounds.map((x) => ({ x: x.round, y: x.loss })), color: "#e11d48" },
              ]} />
            </Card>
          </div>
          <div className="grid lg:grid-cols-2 gap-6">
            <ModelVersions run={run} />
            <CommunicationCost run={run} />
          </div>
          {!["running", "paused"].includes(run.status) && (
            <div className="text-right">
              <button onClick={remove} className="text-sm text-rose-600 hover:underline">Delete this run from the dashboard</button>
            </div>
          )}
        </>
      )}
    </div>
  );
}
