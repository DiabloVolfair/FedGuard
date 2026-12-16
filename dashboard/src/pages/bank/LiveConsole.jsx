// Phase 8c: live console of this bank's training node (refreshes every 2 seconds).
import { useEffect, useRef, useState } from "react";
import { api } from "../../api.js";
import { Card } from "../../components/ui.jsx";

const COLOR = { info: "text-slate-200", warn: "text-amber-300", error: "text-rose-300" };

export default function LiveConsole({ bankId }) {
  const [lines, setLines] = useState([]);
  const [status, setStatus] = useState(null);
  const [follow, setFollow] = useState(true);
  const last = useRef(0);
  const box = useRef(null);

  useEffect(() => {
    let alive = true;
    last.current = 0;
    setLines([]);
    const load = () =>
      api.bank.console(bankId, last.current).then((r) => {
        if (!alive) return;
        setStatus(r.status);
        if (r.lines.length) {
          last.current = r.lines[r.lines.length - 1].id;
          setLines((old) => [...old, ...r.lines].slice(-400));
        }
      }).catch(() => {});
    load();
    const t = setInterval(load, 2000);
    return () => { alive = false; clearInterval(t); };
  }, [bankId]);

  useEffect(() => {
    if (follow && box.current) box.current.scrollTop = box.current.scrollHeight;
  }, [lines, follow]);

  const online = status?.online;
  return (
    <Card title="Live console" subtitle="What your training node is doing right now. Only your bank sees this."
      right={
        <div className="flex items-center gap-3 text-xs">
          <span className="flex items-center gap-1.5">
            <span className={`h-2 w-2 rounded-full ${online ? "bg-emerald-500 animate-pulse" : "bg-slate-300"}`} />
            {online ? `${status.status}${status.round ? `, round ${status.round}` : ""}` : "node offline"}
          </span>
          <label className="flex items-center gap-1"><input type="checkbox" checked={follow} onChange={(e) => setFollow(e.target.checked)} /> follow</label>
        </div>}>
      <div ref={box} className="keep-dark bg-slate-950 rounded-lg p-3 h-64 overflow-auto font-mono text-xs leading-relaxed">
        {lines.length === 0 ? (
          <div className="text-slate-500">No output yet. Lines appear here while your bank trains in a federated run.</div>
        ) : lines.map((l) => (
          <div key={l.id} className={COLOR[l.level] || COLOR.info}>
            <span className="text-slate-500">{l.time ? new Date(l.time).toLocaleTimeString() : ""}</span> {l.message}
          </div>
        ))}
      </div>
    </Card>
  );
}
