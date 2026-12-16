import {
  BarElement,
  CategoryScale,
  Chart as ChartJS,
  Filler,
  Legend,
  LinearScale,
  LineElement,
  PointElement,
  Tooltip,
} from "chart.js";
import { Bar, Line } from "react-chartjs-2";

ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, BarElement, Tooltip, Legend, Filler);

export const COLORS = ["#2563eb", "#059669", "#d97706", "#7c3aed", "#0891b2", "#db2777", "#4b5563", "#65a30d"];

const base = (yLabel, yMin, yMax) => ({
  responsive: true,
  maintainAspectRatio: false,
  animation: { duration: 300 },
  interaction: { mode: "index", intersect: false },
  plugins: { legend: { position: "bottom", labels: { boxWidth: 12 } } },
  scales: {
    x: { title: { display: true, text: "Round" }, grid: { display: false } },
    y: { title: { display: !!yLabel, text: yLabel }, min: yMin, max: yMax },
  },
});

/** series: [{label, data: [{x, y}], color?, dashed?}] */
export function LineChart({ series, yLabel, yMin, yMax, height = 280, xLabel = "Round" }) {
  const labels = [...new Set(series.flatMap((s) => s.data.map((p) => p.x)))].sort((a, b) => a - b);
  const data = {
    labels,
    datasets: series.map((s, i) => {
      const map = new Map(s.data.map((p) => [p.x, p.y]));
      const c = s.color || COLORS[i % COLORS.length];
      return {
        label: s.label,
        data: labels.map((x) => (map.has(x) ? map.get(x) : null)),
        borderColor: c,
        backgroundColor: c,
        borderDash: s.dashed ? [6, 4] : [],
        borderWidth: s.width || 2,
        pointRadius: 2,
        spanGaps: true,
        tension: 0.2,
      };
    }),
  };
  const opts = base(yLabel, yMin, yMax);
  opts.scales.x.title.text = xLabel;
  return (
    <div style={{ height }}>
      <Line data={data} options={opts} />
    </div>
  );
}

export function BarChart({ labels, datasets, yLabel, height = 280, xLabel, yMax }) {
  const data = {
    labels,
    datasets: datasets.map((d, i) => ({
      ...d,
      backgroundColor: d.color || COLORS[i % COLORS.length],
      borderRadius: 4,
      yAxisID: d.yAxisID || "y",
    })),
  };
  const opts = base(yLabel, 0, yMax);
  opts.scales.x.title = { display: !!xLabel, text: xLabel };
  if (datasets.some((d) => d.yAxisID === "y2")) {
    opts.scales.y2 = { position: "right", grid: { drawOnChartArea: false }, min: 0,
      title: { display: true, text: datasets.find((d) => d.yAxisID === "y2").label } };
  }
  return (
    <div style={{ height }}>
      <Bar data={data} options={opts} />
    </div>
  );
}
