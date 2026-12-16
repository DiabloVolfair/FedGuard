// Phase 8c: alerts bell. Attacker detected, model checksum failed, run failed.
// Polls every 5 s; a new alert also pops up for a few seconds. "Seen" is remembered per browser.
import { useEffect, useRef, useState } from "react";
import { api } from "../api.js";

const ICON = { flagged: "⚠", excluded_low_trust: "⛔", model_check_failed: "✗", run_failed: "✗" };
const SEEN_KEY = (u) => `fedguard_seen_alert_${u}`;

function readSeen(user) {
  try {
    return Number(localStorage.getItem(SEEN_KEY(user))) || 0;
  } catch {
    return 0;
  }
}

export default function Bell({ user }) {
  const [items, setItems] = useState([]);
  const [emailOn, setEmailOn] = useState(false);
  const [open, setOpen] = useState(false);
  const [seen, setSeen] = useState(() => readSeen(user));
  const [toast, setToast] = useState(null);
  const newest = useRef(null);

  useEffect(() => {
    let alive = true;
    const load = () => api.notifications().then((r) => {
      if (!alive) return;
      setItems(r.items);
      setEmailOn(r.email_on);
      const top = r.items[0]?.id ?? 0;
      if (newest.current !== null && top > newest.current) {
        setToast(r.items[0]);
        setTimeout(() => setToast(null), 6000);
      }
      newest.current = top;
    }).catch(() => {});
    load();
    const t = setInterval(load, 5000);
    return () => { alive = false; clearInterval(t); };
  }, []);

  const unread = items.filter((i) => i.id > seen).length;
  const markSeen = () => {
    const top = items[0]?.id ?? seen;
    setSeen(top);
    try { localStorage.setItem(SEEN_KEY(user), String(top)); } catch { /* storage blocked */ }
  };

  return (
    <div className="relative">
      <button onClick={() => { setOpen(!open); if (!open) markSeen(); }}
        className="relative text-slate-300 hover:text-white text-sm flex items-center gap-1.5" title="Alerts">
        <span>🔔</span> Alerts
        {unread > 0 && <span className="rounded-full bg-rose-600 text-white text-[10px] px-1.5">{unread}</span>}
      </button>
      {open && (
        <div className="absolute left-0 md:left-auto md:bottom-8 top-8 md:top-auto z-30 w-80 max-h-96 overflow-auto rounded-xl border border-slate-700 bg-slate-800 shadow-xl p-2 text-xs">
          <div className="flex justify-between px-1 pb-1 text-slate-400">
            <span>Latest alerts</span><span>{emailOn ? "email: on" : "email: off"}</span>
          </div>
          {items.length === 0 ? <div className="p-3 text-slate-400">No alerts. All quiet.</div> : items.map((a) => (
            <div key={a.id} className="px-2 py-1.5 rounded hover:bg-slate-700 text-slate-200">
              <span className={a.kind === "flagged" || a.kind === "excluded_low_trust" ? "text-amber-400" : "text-rose-400"}>{ICON[a.kind] || "•"}</span>{" "}
              {a.message}
              <div className="text-slate-500">{a.run}{a.round ? `, round ${a.round}` : ""} · {a.time ? new Date(a.time).toLocaleString() : ""}</div>
            </div>
          ))}
        </div>
      )}
      {toast && (
        <div className="fixed bottom-4 right-4 z-40 max-w-sm rounded-xl bg-rose-700 text-white shadow-xl p-3 text-sm">
          <b>{ICON[toast.kind] || "•"} New alert</b>
          <div>{toast.message}</div>
        </div>
      )}
    </div>
  );
}
