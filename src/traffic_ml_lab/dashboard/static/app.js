const MAX_POINTS = 60;
const chartDefaults = {
  responsive: true,
  maintainAspectRatio: true,
  animation: false,
  scales: {
    x: { display: false },
    y: { grid: { color: "#2d3a4f" }, ticks: { color: "#8b9cb3" } },
  },
  plugins: { legend: { display: false } },
};

function makeChart(id, label, color) {
  const ctx = document.getElementById(id).getContext("2d");
  return new Chart(ctx, {
    type: "line",
    data: {
      labels: [],
      datasets: [{
        label,
        data: [],
        borderColor: color,
        backgroundColor: color + "33",
        fill: true,
        tension: 0.3,
        pointRadius: 0,
      }],
    },
    options: chartDefaults,
  });
}

const rpsChart = makeChart("rps-chart", "RPS", "#3b82f6");
const latencyChart = makeChart("latency-chart", "P95", "#a78bfa");
const errorChart = makeChart("error-chart", "Errors", "#f59e0b");
const anomalyChart = makeChart("anomaly-chart", "Score", "#ef4444");

function pushChart(chart, value) {
  const d = chart.data;
  d.labels.push("");
  d.datasets[0].data.push(value);
  if (d.labels.length > MAX_POINTS) {
    d.labels.shift();
    d.datasets[0].data.shift();
  }
  chart.update();
}

// Rolling window for live metrics from raw events
const windowEvents = [];
const WINDOW_MS = 30000;

function pruneWindow() {
  const cutoff = Date.now() - WINDOW_MS;
  while (windowEvents.length && new Date(windowEvents[0].timestamp).getTime() < cutoff) {
    windowEvents.shift();
  }
}

function computeLiveMetrics() {
  pruneWindow();
  if (windowEvents.length < 2) return null;
  const latencies = windowEvents.map((e) => e.latency_ms).sort((a, b) => a - b);
  const errors = windowEvents.filter((e) => e.status_code >= 400).length;
  const duration = WINDOW_MS / 1000;
  const p95idx = Math.floor(latencies.length * 0.95);
  return {
    rps: windowEvents.length / duration,
    p95: latencies[p95idx] || 0,
    errorRate: errors / windowEvents.length,
  };
}

function addEventRow(event) {
  const feed = document.getElementById("event-feed");
  const row = document.createElement("div");
  row.className = "row" + (event.status_code >= 500 ? " error" : "");
  const ts = new Date(event.timestamp).toLocaleTimeString();
  row.textContent = `${ts} ${event.method} ${event.endpoint} ${event.status_code} ${event.latency_ms}ms`;
  feed.prepend(row);
  while (feed.children.length > 80) feed.lastChild.remove();
}

function addPredictionRow(pred) {
  const feed = document.getElementById("prediction-feed");
  const row = document.createElement("div");
  row.className = "row" + (pred.is_anomaly ? " anomaly" : "");
  const ts = new Date(pred.window_end).toLocaleTimeString();
  row.textContent = `${ts} [${pred.model_name}] score=${pred.anomaly_score.toFixed(2)} anomaly=${pred.is_anomaly}`;
  feed.prepend(row);
  while (feed.children.length > 40) feed.lastChild.remove();

  const card = document.getElementById("anomaly-card");
  const banner = document.getElementById("anomaly-banner");
  if (pred.is_anomaly) {
    card.classList.add("anomaly-active");
    banner.classList.remove("hidden");
  } else {
    card.classList.remove("anomaly-active");
    banner.classList.add("hidden");
  }

  pushChart(anomalyChart, pred.anomaly_score);
}

// WebSocket connections
function connectEvents() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/events`);
  ws.onmessage = (msg) => {
    const { type, data } = JSON.parse(msg.data);
    if (type === "event") {
      windowEvents.push(data);
      addEventRow(data);
      const m = computeLiveMetrics();
      if (m) {
        pushChart(rpsChart, +m.rps.toFixed(1));
        pushChart(latencyChart, +m.p95.toFixed(1));
        pushChart(errorChart, +(m.errorRate * 100).toFixed(2));
      }
    }
  };
  ws.onclose = () => setTimeout(connectEvents, 2000);
}

function connectPredictions() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/predictions`);
  ws.onmessage = (msg) => {
    const { type, data } = JSON.parse(msg.data);
    if (type === "prediction") addPredictionRow(data);
  };
  ws.onclose = () => setTimeout(connectPredictions, 2000);
}

async function refreshStatus() {
  const res = await fetch("/api/metrics");
  const m = await res.json();
  const pills = document.getElementById("status-pills");
  pills.innerHTML = `
    <span class="pill ok">${m.total_events.toLocaleString()} events</span>
    <span class="pill">${m.current_scenario}</span>
    <span class="pill ${m.model_loaded ? "ok" : "warn"}">${m.model_name || "no model"}</span>
    <span class="pill">${m.events_last_minute}/min</span>
  `;
}

document.getElementById("scenario").addEventListener("change", async (e) => {
  await fetch("/api/simulator/scenario", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ scenario: e.target.value }),
  });
});

const rateInput = document.getElementById("rate");
const rateValue = document.getElementById("rate-value");
rateInput.addEventListener("input", () => { rateValue.textContent = rateInput.value; });
rateInput.addEventListener("change", async () => {
  await fetch("/api/simulator/rate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ events_per_second: +rateInput.value }),
  });
});

document.getElementById("reload-model").addEventListener("click", async () => {
  const res = await fetch("/api/model/reload", { method: "POST" });
  const data = await res.json();
  alert(`Loaded: ${data.model_name} v${data.model_version}`);
  refreshStatus();
});

connectEvents();
connectPredictions();
refreshStatus();
setInterval(refreshStatus, 5000);
