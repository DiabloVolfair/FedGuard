export default function RunPicker({ runs, value, onChange, filter }) {
  const list = filter ? runs.filter(filter) : runs;
  return (
    <select
      className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-sm max-w-md"
      value={value || ""}
      onChange={(e) => onChange(Number(e.target.value))}
    >
      {list.length === 0 && <option value="">No runs yet</option>}
      {list.map((r) => (
        <option key={r.id} value={r.id}>
          {r.name} · {r.status}
          {r.final_f1 != null ? ` · F1 ${r.final_f1.toFixed(3)}` : ""}
        </option>
      ))}
    </select>
  );
}
