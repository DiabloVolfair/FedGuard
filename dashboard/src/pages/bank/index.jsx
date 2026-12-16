import { useState } from "react";
import Predict from "../Predict.jsx";
import BankData from "./Data.jsx";
import BankHome from "./Home.jsx";
import BankLogs from "./Logs.jsx";
import BankPrivacy from "./Privacy.jsx";
import BankSecurity from "./Security.jsx";
import BankTraining from "./Training.jsx";
import BankUpload from "./Upload.jsx";

// sidebar for a bank admin (Phase 8)
export const BANK_PAGES = [
  { id: "home", label: "Home", icon: "⌂", Page: BankHome },
  { id: "upload", label: "Upload & scan", icon: "⇪", Page: BankUpload },
  { id: "my-data", label: "My data", icon: "▦", Page: BankData },
  { id: "my-training", label: "My training", icon: "↗", Page: BankTraining },
  { id: "my-security", label: "My security", icon: "⚑", Page: BankSecurity },
  { id: "my-privacy", label: "My privacy", icon: "◐", Page: BankPrivacy },
  { id: "my-logs", label: "My logs", icon: "≡", Page: BankLogs },
  { id: "predict", label: "Check one transaction", icon: "✓", Page: Predict },
];

/** Server admin: open any bank's portal (support / audit view). */
export function BankPortal(props) {
  const [bank, setBank] = useState(1);
  const [tab, setTab] = useState("home");
  const tabs = BANK_PAGES.filter((p) => p.id !== "predict");
  const { Page } = tabs.find((p) => p.id === tab);
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-sm text-slate-600">Viewing the portal of</span>
        {[1, 2, 3, 4, 5].map((b) => (
          <button key={b} onClick={() => setBank(b)}
            className={`rounded-lg px-3 py-1 text-sm border ${bank === b ? "bg-slate-800 text-white border-slate-800" : "border-slate-300 text-slate-700 hover:bg-slate-100"}`}>
            Bank {b}
          </button>
        ))}
      </div>
      <div className="flex flex-wrap gap-1 border-b border-slate-200">
        {tabs.map((p) => (
          <button key={p.id} onClick={() => setTab(p.id)}
            className={`px-3 py-2 text-sm -mb-px border-b-2 ${tab === p.id ? "border-sky-600 text-sky-700" : "border-transparent text-slate-500 hover:text-slate-700"}`}>
            {p.label}
          </button>
        ))}
      </div>
      <Page key={`${bank}-${tab}`} {...props} bankId={bank} goTo={setTab} />
    </div>
  );
}
