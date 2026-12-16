// Thin wrapper around the FastAPI backend. Every request carries the login token (Phase 8).
const TOKEN_KEY = "fedguard_token";
const REFRESH_KEY = "fedguard_refresh";

const store = {
  get(k) {
    try {
      return localStorage.getItem(k);
    } catch {
      return null;
    }
  },
  set(k, v) {
    try {
      if (v) localStorage.setItem(k, v);
      else localStorage.removeItem(k);
    } catch {
      /* storage blocked: the login lasts until the page is closed */
    }
  },
};

// Phase 8c: a short-lived access token + a refresh token (see api/auth.py).
export const session = {
  _mem: null,
  _memRefresh: null,
  get token() {
    return store.get(TOKEN_KEY) || session._mem;
  },
  get refreshToken() {
    return store.get(REFRESH_KEY) || session._memRefresh;
  },
  set(token, refreshToken = null) {
    store.set(TOKEN_KEY, token);
    store.set(REFRESH_KEY, token ? refreshToken : null);
    session._mem = token;
    session._memRefresh = token ? refreshToken : null;
  },
};

const token = () => session.token;

// one refresh at a time, shared by all requests that got a 401 together
let refreshing = null;
export function refreshSession() {
  if (!session.refreshToken) return Promise.resolve(false);
  if (!refreshing) {
    refreshing = fetch("/api/auth/refresh", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ refresh_token: session.refreshToken }),
    })
      .then(async (res) => {
        if (!res.ok) return false;
        const r = await res.json();
        session.set(r.token, r.refresh_token);
        return true;
      })
      .catch(() => false)
      .finally(() => {
        setTimeout(() => { refreshing = null; }, 0);
      });
  }
  return refreshing;
}

function logoutEverywhere(reason) {
  session.set(null);
  window.dispatchEvent(new CustomEvent("fedguard-logout", { detail: reason }));
}

async function request(path, options = {}, retried = false) {
  const headers = { "Content-Type": "application/json", ...(options.headers || {}) };
  if (token()) headers.Authorization = `Bearer ${token()}`;
  const res = await fetch(`/api${path}`, { ...options, headers });
  if (res.status === 401 && !path.startsWith("/auth/login")) {
    if (!retried && (await refreshSession())) return request(path, options, true);
    logoutEverywhere("Your session expired. Please log in again.");
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* not JSON */
    }
    throw new Error(detail);
  }
  return res.json();
}

// Files that need the login token (CSV, PDF): fetch as a blob, then save it.
export async function download(path, filename) {
  let res = await fetch(`/api${path}`, { headers: { Authorization: `Bearer ${token()}` } });
  if (res.status === 401 && (await refreshSession())) {
    res = await fetch(`/api${path}`, { headers: { Authorization: `Bearer ${token()}` } });
  }
  if (!res.ok) throw new Error(`Download failed (${res.status})`);
  const url = URL.createObjectURL(await res.blob());
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// bank pages: a bank admin is always their own bank; the server admin passes the bank to view
const q = (bankId, extra = "") => {
  const params = new URLSearchParams(extra);
  if (bankId) params.set("bank_id", bankId);
  const s = params.toString();
  return s ? `?${s}` : "";
};

export const api = {
  login: (username, password) =>
    request("/auth/login", { method: "POST", body: JSON.stringify({ username, password }) }),
  me: () => request("/auth/me"),
  changePassword: (old_password, new_password) =>
    request("/auth/password", { method: "POST", body: JSON.stringify({ old_password, new_password }) }),
  users: () => request("/auth/users"),

  health: () => request("/health"),
  overview: () => request("/overview"),
  runs: () => request("/runs"),
  run: (id) => request(`/runs/${id}`),
  rounds: (id) => request(`/runs/${id}/rounds`),
  clients: (id) => request(`/runs/${id}/clients`),
  runAlerts: (id) => request(`/runs/${id}/alerts`),
  alerts: (limit = 100) => request(`/alerts?limit=${limit}`),
  datasets: () => request("/datasets"),
  notifications: (afterId = 0) => request(`/notifications${afterId ? `?after_id=${afterId}` : ""}`),
  banks: (dataset = "paysim", partition = "non_iid") => request(`/banks?dataset=${dataset}&partition=${partition}`),
  active: () => request("/runs/active"),
  startRun: (body) => request("/runs", { method: "POST", body: JSON.stringify(body) }),
  controlRun: (id, action) => request(`/runs/${id}/control`, { method: "POST", body: JSON.stringify({ action }) }),
  deleteRun: (id) => request(`/runs/${id}`, { method: "DELETE" }),
  predict: (body) => request("/predict", { method: "POST", body: JSON.stringify(body) }),

  // Phase 8b: operations & reporting
  versions: (id) => request(`/runs/${id}/versions`),
  activeModel: () => request("/models/active"),
  setActiveModel: (run_id, round) =>
    request("/models/active", { method: "POST", body: JSON.stringify({ run_id, round }) }),
  clearActiveModel: () => request("/models/active", { method: "DELETE" }),
  bankStatus: () => request("/banks/status"),
  cost: (id) => request(`/runs/${id}/cost`),
  fairness: (id) => request(`/runs/${id}/fairness`),
  computeFairness: (id, epochs = 5) => request(`/runs/${id}/fairness`, { method: "POST", body: JSON.stringify({ epochs }) }),
  exportCsv: (run, table) => download(`/runs/${run.id}/export/${table}.csv`, `${run.name}_${table}.csv`),
  exportPdf: (run) => download(`/runs/${run.id}/report.pdf`, `${run.name}_report.pdf`),

  bank: {
    summary: (b) => request(`/bank/summary${q(b)}`),
    status: (b) => request(`/bank/status${q(b)}`),
    fairness: (b) => request(`/bank/fairness${q(b)}`),
    data: (b) => request(`/bank/data${q(b)}`),
    runs: (b) => request(`/bank/runs${q(b)}`),
    training: (b, runId) => request(`/bank/training${q(b, runId ? `run_id=${runId}` : "")}`),
    security: (b) => request(`/bank/security${q(b)}`),
    logs: (b) => request(`/bank/logs${q(b)}`),
    console: (b, afterId = 0) => request(`/bank/console${q(b, afterId ? `after_id=${afterId}` : "")}`),
    privacy: (b) => request(`/bank/privacy${q(b)}`),
    setPrivacy: (b, body) => request(`/bank/privacy${q(b)}`, { method: "PUT", body: JSON.stringify(body) }),
    uploads: (b) => request(`/bank/uploads${q(b)}`),
    upload: (b, file) =>
      request(`/bank/uploads${q(b, `filename=${encodeURIComponent(file.name)}`)}`, {
        method: "POST",
        body: file,
        headers: { "Content-Type": "text/csv" },
      }),
    explain: (b, id, row) => request(`/bank/uploads/${id}/explain${q(b, `row=${row}`)}`),
    getUpload: (b, id) => request(`/bank/uploads/${id}${q(b)}`),
    train: (b, id) => request(`/bank/uploads/${id}/train${q(b)}`, { method: "POST" }),
    deleteUpload: (b, id) => request(`/bank/uploads/${id}${q(b)}`, { method: "DELETE" }),
    downloadFlagged: (b, id, name) => download(`/bank/uploads/${id}/flagged.csv${q(b)}`, `flagged_${name}`),
  },
};

// Live updates for a running training run (rounds + bank metrics as they arrive).
export function watchRun(id, onData) {
  const proto = window.location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${window.location.host}/api/ws/runs/${id}?token=${encodeURIComponent(token() || "")}`);
  ws.onmessage = (e) => onData(JSON.parse(e.data));
  return () => ws.close();
}
