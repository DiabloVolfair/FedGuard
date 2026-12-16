export const fmt = (v, d = 3) => (v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toFixed(d));
export const pct = (v, d = 1) => (v === null || v === undefined ? "–" : `${(v * 100).toFixed(d)}%`);

export function Card({ title, subtitle, children, right, className = "" }) {
  return (
    <section className={`bg-white rounded-xl border border-slate-200 shadow-sm p-5 ${className}`}>
      {(title || right) && (
        <div className="flex items-start justify-between gap-4 mb-4">
          <div>
            {title && <h2 className="text-base font-semibold text-slate-800">{title}</h2>}
            {subtitle && <p className="text-sm text-slate-500 mt-0.5">{subtitle}</p>}
          </div>
          {right}
        </div>
      )}
      {children}
    </section>
  );
}

export function Stat({ label, value, hint, tone = "slate" }) {
  const tones = {
    slate: "text-slate-900",
    green: "text-emerald-600",
    red: "text-rose-600",
    blue: "text-sky-700",
    amber: "text-amber-600",
  };
  return (
    <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-4">
      <div className="text-xs font-medium uppercase tracking-wide text-slate-500">{label}</div>
      <div className={`text-2xl font-semibold mt-1 ${tones[tone]}`}>{value}</div>
      {hint && <div className="text-xs text-slate-500 mt-1">{hint}</div>}
    </div>
  );
}

export function Badge({ children, tone = "slate" }) {
  const tones = {
    slate: "bg-slate-100 text-slate-700",
    green: "bg-emerald-100 text-emerald-700",
    red: "bg-rose-100 text-rose-700",
    blue: "bg-sky-100 text-sky-700",
    amber: "bg-amber-100 text-amber-800",
    violet: "bg-violet-100 text-violet-700",
  };
  return <span className={`inline-block rounded-full px-2 py-0.5 text-xs font-medium ${tones[tone]}`}>{children}</span>;
}

export function StatusBadge({ status }) {
  const tone = { running: "blue", finished: "green", failed: "red", paused: "amber", stopped: "slate" }[status] || "slate";
  return <Badge tone={tone}>{status}</Badge>;
}

export function RunTags({ run }) {
  return (
    <span className="inline-flex flex-wrap gap-1">
      <Badge tone="blue">{run.dataset}</Badge>
      <Badge>{run.strategy}</Badge>
      <Badge>{run.partition.replace("_", "-")}</Badge>
      {run.dp_enabled && <Badge tone="violet">DP ε={run.target_epsilon}</Badge>}
      {run.secure_agg && <Badge tone="violet">secure agg</Badge>}
      {run.attack !== "none" && <Badge tone="red">attack: {run.attack}</Badge>}
      {run.defense !== "none" && <Badge tone="green">defence: {run.defense}</Badge>}
    </span>
  );
}

export function Empty({ children }) {
  return <div className="text-sm text-slate-500 py-8 text-center">{children}</div>;
}

export function ErrorBox({ error }) {
  if (!error) return null;
  return (
    <div className="rounded-lg border border-rose-200 bg-rose-50 text-rose-700 text-sm p-3">
      {String(error.message || error)}
    </div>
  );
}
