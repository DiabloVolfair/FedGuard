import { useEffect, useState } from "react";
import { api, watchRun } from "../api.js";

/** Loads a run's rounds, bank metrics and alerts; streams new ones while it is training. */
export function useRun(runId) {
  const [state, setState] = useState({ run: null, rounds: [], clients: [], alerts: [], loading: false, error: null });

  useEffect(() => {
    if (!runId) return undefined;
    let stop = () => {};
    let cancelled = false;
    setState((s) => ({ ...s, loading: true, error: null }));
    Promise.all([api.run(runId), api.rounds(runId), api.clients(runId), api.runAlerts(runId)])
      .then(([run, rounds, clients, alerts]) => {
        if (cancelled) return;
        setState({ run, rounds, clients, alerts, loading: false, error: null });
        if (run.status === "running" || run.status === "paused") {
          stop = watchRun(runId, (msg) => {
            setState((s) => {
              const seen = new Set(s.rounds.map((r) => r.round));
              const seenC = new Set(s.clients.map((c) => `${c.round}-${c.bank_id}`));
              return {
                ...s,
                run: { ...s.run, status: msg.status || s.run.status },
                rounds: [...s.rounds, ...(msg.rounds || []).filter((r) => !seen.has(r.round))],
                clients: [...s.clients, ...(msg.clients || []).filter((c) => !seenC.has(`${c.round}-${c.bank_id}`))],
              };
            });
            if (msg.status && !["running", "paused"].includes(msg.status)) {
              api.run(runId).then((run) => setState((s) => ({ ...s, run })));
              api.runAlerts(runId).then((alerts) => setState((s) => ({ ...s, alerts })));
            }
          });
        }
      })
      .catch((error) => !cancelled && setState((s) => ({ ...s, loading: false, error })));
    return () => {
      cancelled = true;
      stop();
    };
  }, [runId]);

  return state;
}

/** Groups bank metrics as {bank_id: [{x: round, y: value}]} for charts. */
export function perBank(clients, key) {
  const out = {};
  for (const c of clients) {
    if (c[key] === null || c[key] === undefined) continue;
    (out[c.bank_id] ||= []).push({ x: c.round, y: c[key] });
  }
  return out;
}
