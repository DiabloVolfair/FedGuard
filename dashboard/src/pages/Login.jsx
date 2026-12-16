import { useState } from "react";
import { api, session } from "../api.js";

export default function Login({ onLogin, notice }) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);

  const submit = async (e) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const r = await api.login(username, password);
      session.set(r.token, r.refresh_token);
      onLogin(r.user);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="keep-dark min-h-screen flex items-center justify-center bg-slate-900 px-4">
      <div className="w-full max-w-sm">
        <div className="text-center mb-6">
          <div className="text-2xl font-bold text-white tracking-tight">FedGuard</div>
          <div className="text-sm text-slate-400 mt-1">Federated fraud detection across banks</div>
        </div>
        <form onSubmit={submit} className="bg-white rounded-xl shadow-lg p-6 space-y-4">
          {notice && !error && (
            <div className="rounded-lg bg-amber-50 border border-amber-200 text-amber-800 text-sm p-2">{notice}</div>
          )}
          <div>
            <label className="block text-sm font-medium text-slate-700 mb-1" htmlFor="u">Username</label>
            <input id="u" autoFocus autoComplete="username" value={username} onChange={(e) => setUsername(e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-sky-500" />
          </div>
          <div>
            <label className="block text-sm font-medium text-slate-700 mb-1" htmlFor="p">Password</label>
            <input id="p" type="password" autoComplete="current-password" value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-sky-500" />
          </div>
          {error && <div className="text-sm text-rose-600">{error}</div>}
          <button disabled={busy || !username || !password}
            className="w-full rounded-lg bg-sky-700 text-white py-2 text-sm font-medium hover:bg-sky-800 disabled:opacity-50">
            {busy ? "Signing in…" : "Sign in"}
          </button>
          <div className="text-xs text-slate-500 border-t border-slate-100 pt-3 space-y-0.5">
            <div><b>admin</b>: the federation (server) view</div>
            <div><b>bank1</b> … <b>bank5</b>: one bank's own portal</div>
          </div>
        </form>
      </div>
    </div>
  );
}
