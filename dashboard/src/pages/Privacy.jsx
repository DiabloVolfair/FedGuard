import { BarChart, LineChart } from "../components/charts.jsx";
import RunPicker from "../components/RunPicker.jsx";
import { Badge, Card, Empty, fmt } from "../components/ui.jsx";
import { perBank, useRun } from "../components/useRun.js";

export default function Privacy({ runs, runId, setRunId }) {
  const dpRuns = runs.filter((r) => r.dp_enabled);
  const selected = runs.find((r) => r.id === runId);
  const showId = selected?.dp_enabled ? runId : dpRuns[0]?.id;
  const { run, clients, rounds } = useRun(showId);
  const eps = perBank(clients, "epsilon");

  // best finished DP run per epsilon + the best non-DP reference
  const finished = runs.filter((r) => r.status === "finished" && r.final_f1 != null && r.attack === "none");
  const byEps = {};
  for (const r of finished.filter((r) => r.dp_enabled)) {
    const k = r.target_epsilon;
    if (!byEps[k] || r.started_at > byEps[k].started_at) byEps[k] = r;
  }
  const epsKeys = Object.keys(byEps).map(Number).sort((a, b) => b - a);
  const noDp = finished.filter((r) => !r.dp_enabled && r.partition === "non_iid")[0];

  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-semibold text-slate-900">Privacy</h1>
        <p className="text-slate-500 text-sm mt-1">
          Differential privacy limits what the model can reveal about any one transaction; secure aggregation hides
          each bank's update from the server.
        </p>
      </header>

      <div className="grid md:grid-cols-2 gap-6">
        <Card title="Differential privacy (DP-SGD)">
          <p className="text-sm text-slate-600">
            Each transaction's gradient is clipped and Gaussian noise is added during local training. Epsilon (ε) is the
            privacy budget: <b>smaller ε = stronger privacy</b>, usually at some cost in accuracy. FedGuard calibrates
            the noise so each bank ends training at its target ε.
          </p>
        </Card>
        <Card title="Secure aggregation">
          <p className="text-sm text-slate-600">
            Banks agree on pairwise secrets (Diffie-Hellman) and add random masks to their updates. The masks cancel when
            the server adds the updates up, so it learns only the total, never a single bank's contribution. It costs
            no accuracy.
          </p>
        </Card>
      </div>

      <Card title="Privacy vs accuracy" subtitle="Final test scores of finished runs at each privacy budget">
        {epsKeys.length === 0 ? (
          <Empty>No finished DP runs yet. Run <code className="font-mono">python -m experiments.privacy_tradeoff</code> and
            <code className="font-mono"> python -m api.import_runs</code>, or start a DP run on the Training page.</Empty>
        ) : (
          <BarChart
            labels={[...(noDp ? ["no DP"] : []), ...epsKeys.map((e) => `ε = ${e}`)]}
            yLabel="Score" yMax={1}
            datasets={[
              { label: "F1", data: [...(noDp ? [noDp.final_f1] : []), ...epsKeys.map((e) => byEps[e].final_f1)] },
              { label: "PR-AUC", data: [...(noDp ? [noDp.final_pr_auc] : []), ...epsKeys.map((e) => byEps[e].final_pr_auc)] },
            ]}
          />
        )}
      </Card>

      <div className="flex justify-end">
        <RunPicker runs={runs} value={showId} onChange={setRunId} filter={(r) => r.dp_enabled} />
      </div>
      {!run ? (
        <Card><Empty>No DP run selected.</Empty></Card>
      ) : (
        <div className="grid lg:grid-cols-2 gap-6">
          <Card title="Privacy budget spent per bank" subtitle={run.name}
                right={<Badge tone="violet">target ε = {run.target_epsilon}</Badge>}>
            <LineChart yLabel="Epsilon spent" yMin={0}
                       series={[
                         ...Object.entries(eps).map(([b, d]) => ({ label: `bank_${b}`, data: d })),
                         { label: "target", data: rounds.filter((r) => r.round > 0).map((r) => ({ x: r.round, y: run.target_epsilon })),
                           color: "#9ca3af", dashed: true, width: 1 },
                       ]} />
          </Card>
          <Card title="Accuracy under privacy" subtitle={`Final F1 ${fmt(run.final_f1)} · PR-AUC ${fmt(run.final_pr_auc)}`}>
            <LineChart yMin={0} yMax={1} yLabel="Score" series={[
              { label: "F1", data: rounds.filter((r) => r.round > 0).map((r) => ({ x: r.round, y: r.f1 })) },
              { label: "Recall", data: rounds.filter((r) => r.round > 0).map((r) => ({ x: r.round, y: r.recall })) },
              { label: "PR-AUC", data: rounds.filter((r) => r.round > 0).map((r) => ({ x: r.round, y: r.pr_auc })), dashed: true },
            ]} />
          </Card>
        </div>
      )}
    </div>
  );
}
