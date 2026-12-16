import { useCallback, useEffect, useState } from "react";
import { api, session } from "./api.js";
import { applyTheme, initialTheme } from "./theme.js";
import Bell from "./components/Bell.jsx";
import Overview from "./pages/Overview.jsx";
import Training from "./pages/Training.jsx";
import Banks from "./pages/Banks.jsx";
import Privacy from "./pages/Privacy.jsx";
import Security from "./pages/Security.jsx";
import Predict from "./pages/Predict.jsx";
import Login from "./pages/Login.jsx";
import { BANK_PAGES, BankPortal } from "./pages/bank/index.jsx";

// federation (server admin) view
const ADMIN_PAGES = [
  { id: "overview", label: "Overview", icon: "◎", Page: Overview },
  { id: "training", label: "Training", icon: "↗", Page: Training },
  { id: "banks", label: "Banks", icon: "▦", Page: Banks },
  { id: "privacy", label: "Privacy", icon: "◐", Page: Privacy },
  { id: "security", label: "Security", icon: "⚑", Page: Security },
  { id: "predict", label: "Predict", icon: "✓", Page: Predict },
  { id: "portal", label: "Bank portals", icon: "⌂", Page: BankPortal },
];

export default function App() {
  const [user, setUser] = useState(null);
  const [checked, setChecked] = useState(false);
  const [notice, setNotice] = useState(null);
  const [theme, setTheme] = useState(initialTheme);
  applyTheme(theme);
  const toggleTheme = () => setTheme((t) => (t === "dark" ? "light" : "dark"));

  useEffect(() => {
    const logout = (e) => { setUser(null); setNotice(e?.detail || null); };
    window.addEventListener("fedguard-logout", logout);
    if (session.token) {
      api.me().then(setUser).catch(() => session.set(null)).finally(() => setChecked(true));
    } else {
      setChecked(true);
    }
    return () => window.removeEventListener("fedguard-logout", logout);
  }, []);

  if (!checked) return null;
  if (!user) return <Login notice={notice} onLogin={(u) => { setNotice(null); setUser(u); }} />;
  return <Shell key={user.id} user={user} theme={theme} toggleTheme={toggleTheme}
                onLogout={() => { session.set(null); setUser(null); }} />;
}

function Shell({ user, onLogout, theme, toggleTheme }) {
  const isAdmin = user.role === "server_admin";
  const pages = isAdmin ? ADMIN_PAGES : BANK_PAGES;
  const [page, setPage] = useState(() => {
    const h = window.location.hash.slice(1);
    return pages.some((p) => p.id === h) ? h : pages[0].id;
  });
  const [runs, setRuns] = useState([]);
  const [runId, setRunId] = useState(null);
  const [health, setHealth] = useState(null);

  const refresh = useCallback(() => {
    if (isAdmin) {
      api.runs().then((r) => {
        setRuns(r);
        setRunId((cur) => cur ?? r.find((x) => x.status !== "failed")?.id ?? r[0]?.id ?? null);
      }).catch(() => {});
    }
    api.health().then(setHealth).catch(() => setHealth({ status: "down" }));
  }, [isAdmin]);

  useEffect(() => {
    refresh();
    const t = setInterval(refresh, 5000);
    return () => clearInterval(t);
  }, [refresh]);

  useEffect(() => {
    window.location.hash = page;
  }, [page]);

  const { Page } = pages.find((p) => p.id === page) || pages[0];
  const dbOk = health?.database === "ok";

  return (
    <div className="min-h-screen flex flex-col md:flex-row">
      <aside className="keep-dark md:w-56 bg-slate-900 text-slate-100 flex md:flex-col shrink-0">
        <div className="px-5 py-5 hidden md:block">
          <div className="text-lg font-bold tracking-tight">FedGuard</div>
          <div className="text-xs text-slate-400 mt-0.5">
            {isAdmin ? "Federation server" : `Bank ${user.bank_id} portal`}
          </div>
        </div>
        <nav className="flex md:flex-col overflow-x-auto md:overflow-visible px-2 md:px-3 py-2 gap-1 flex-1">
          {pages.map((p) => (
            <button
              key={p.id}
              onClick={() => setPage(p.id)}
              className={`flex items-center gap-2 rounded-lg px-3 py-2 text-sm whitespace-nowrap text-left ${
                page === p.id ? "bg-slate-700 text-white" : "text-slate-300 hover:bg-slate-800"
              }`}
            >
              <span className="w-4 text-center">{p.icon}</span>
              {p.label}
            </button>
          ))}
        </nav>
        <div className="hidden md:block px-5 py-4 text-xs text-slate-400 border-t border-slate-800 space-y-2">
          <div>
            Signed in as <span className="text-slate-200 font-medium">{user.username}</span>
            <button onClick={onLogout} className="block mt-1 text-sky-400 hover:text-sky-300">Sign out</button>
          </div>
          <Bell user={user.username} />
          <button onClick={toggleTheme} className="text-slate-300 hover:text-white">
            {theme === "dark" ? "☀ Light theme" : "☾ Dark theme"}
          </button>
          <div>
            API {health ? (health.status === "ok" ? "online" : "offline") : "…"} · database{" "}
            <span className={dbOk ? "text-emerald-400" : "text-rose-400"}>{dbOk ? "connected" : "not connected"}</span>
          </div>
        </div>
        <button onClick={toggleTheme} className="md:hidden px-2 text-xs text-slate-300">{theme === "dark" ? "☀" : "☾"}</button>
        <button onClick={onLogout} className="md:hidden px-3 text-xs text-sky-300 whitespace-nowrap">Sign out</button>
      </aside>
      <main className="flex-1 p-4 md:p-8 max-w-7xl w-full min-w-0">
        {health && !dbOk && (
          <div className="mb-4 rounded-lg border border-amber-200 bg-amber-50 text-amber-800 text-sm p-3">
            The database is not connected. Start it with <code className="font-mono">docker compose up -d db</code>,
            then restart the API.
          </div>
        )}
        <Page key={theme} runs={runs} runId={runId} setRunId={setRunId} refresh={refresh} goTo={setPage} user={user}
          bankId={isAdmin ? null : user.bank_id} />
      </main>
    </div>
  );
}
