// Phase 8c: light / dark theme. The choice is remembered in this browser; the first time it
// follows the computer's setting.
import { Chart as ChartJS } from "chart.js";

const KEY = "fedguard_theme";

export function initialTheme() {
  try {
    const saved = localStorage.getItem(KEY);
    if (saved === "light" || saved === "dark") return saved;
  } catch {
    /* storage blocked */
  }
  return window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

export function applyTheme(theme) {
  document.documentElement.classList.toggle("dark", theme === "dark");
  ChartJS.defaults.color = theme === "dark" ? "#cbd5e1" : "#475569";
  ChartJS.defaults.borderColor = theme === "dark" ? "rgba(148,163,184,0.18)" : "rgba(0,0,0,0.08)";
  try {
    localStorage.setItem(KEY, theme);
  } catch {
    /* storage blocked */
  }
}
