import { useCallback, useEffect, useState } from "react";

/** Load data for a bank page; reloads when the bank (or deps) change. */
export function useLoad(fn, deps) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(true);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const reload = useCallback(() => {
    setLoading(true);
    return fn()
      .then((d) => {
        setData(d);
        setError(null);
      })
      .catch(setError)
      .finally(() => setLoading(false));
  }, deps);
  useEffect(() => {
    reload();
  }, [reload]);
  return { data, error, loading, reload, setData };
}

export function PageHeader({ title, children, bankId }) {
  return (
    <header>
      <h1 className="text-2xl font-semibold text-slate-900">
        {title}
        {bankId && <span className="text-slate-400 font-normal"> · bank {bankId}</span>}
      </h1>
      {children && <p className="text-sm text-slate-500 mt-1 max-w-3xl">{children}</p>}
    </header>
  );
}

export const when = (iso) => (iso ? new Date(iso).toLocaleString() : "–");
export const money = (v) => (v === null || v === undefined ? "–" : Number(v).toLocaleString(undefined, { maximumFractionDigits: 0 }));
