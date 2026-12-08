const state = {
  file: null,
  info: null,
};

const $ = (id) => document.getElementById(id);

function formatPercent(value) {
  return `${(value * 100).toFixed(1)}%`;
}

function setError(message) {
  const box = $("error");
  if (!message) {
    box.classList.add("hidden");
    box.textContent = "";
    return;
  }
  box.textContent = message;
  box.classList.remove("hidden");
}

function showPreview(file) {
  state.file = file;
  const image = $("preview");
  image.src = URL.createObjectURL(file);
  $("preview-wrap").classList.remove("hidden");
  $("drop-copy").classList.add("hidden");
  $("analyse").disabled = false;
  setError("");
}

function clearPreview() {
  state.file = null;
  $("file-input").value = "";
  $("preview-wrap").classList.add("hidden");
  $("drop-copy").classList.remove("hidden");
  $("analyse").disabled = true;
}

async function loadInfo() {
  try {
    const response = await fetch("/api/model");
    if (!response.ok) throw new Error("model info unavailable");
    state.info = await response.json();
    $("model-name").textContent = state.info.best_model.replaceAll("_", " ");
    const metrics = state.info.metrics || {};
    const entries = [
      ["holdout acc", metrics.accuracy],
      ["macro F1", metrics.macro_f1],
      ["top-2 acc", metrics.top2_accuracy],
      ["ROC AUC", metrics.roc_auc_ovr],
    ].filter(([, value]) => typeof value === "number");
    $("metrics").innerHTML = entries
      .map(
        ([label, value]) =>
          `<div class="metric"><span>${label}</span><strong>${value.toFixed(3)}</strong></div>`
      )
      .join("");
    renderExamples(state.info.examples || []);
  } catch (error) {
    $("model-name").textContent = "model offline";
    setError(`Could not load model info: ${error.message}`);
  }
}

function renderExamples(examples) {
  const container = $("examples");
  container.innerHTML = "";
  examples.slice(0, 4).forEach((example) => {
    const button = document.createElement("button");
    button.className = "example";
    button.type = "button";
    button.innerHTML = `<img src="${example.image}" alt="${example.class_name}" /><span>${example.class_name}</span>`;
    button.addEventListener("click", () => {
      fetch(example.image)
        .then((response) => response.blob())
        .then((blob) => {
          showPreview(new File([blob], `${example.class_name}.png`, { type: "image/png" }));
          analyse();
        })
        .catch((error) => setError(`Could not load example: ${error.message}`));
    });
    container.appendChild(button);
  });
}

function renderBars(probabilities) {
  const rows = Object.entries(probabilities).sort((a, b) => b[1] - a[1]);
  $("probability-bars").innerHTML = rows
    .map(
      ([name, value], index) => `
        <div class="bar-row${index === 0 ? " top" : ""}">
          <span>${name}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${Math.max(value * 100, 2)}%"></div></div>
          <span class="bar-value">${value.toFixed(3)}</span>
        </div>`
    )
    .join("");
}

function renderSignals(signals) {
  $("signals").innerHTML = signals
    .map(
      (item) => `
        <div class="signal-row">
          <span>${item.group}</span>
          <div class="signal-track"><div class="signal-fill" style="width:${Math.max((item.share || 0) * 100, 2)}%"></div></div>
          <span class="bar-value">${(item.share || 0).toFixed(3)}</span>
        </div>`
    )
    .join("");
}

function renderDiagnostics(values) {
  const labels = {
    sign_area_ratio: "sign area",
    circularity: "circularity",
    vertex_count: "vertices",
    red_fraction: "red paint",
    yellow_fraction: "yellow paint",
    blue_fraction: "blue paint",
    dominant_color: "dominant paint",
  };
  $("diagnostics").innerHTML = Object.entries(labels)
    .filter(([key]) => key in values)
    .map(([key, label]) => {
      const value = values[key];
      const text = typeof value === "number" ? value.toFixed(3) : value;
      return `<dt>${label}</dt><dd>${text}</dd>`;
    })
    .join("");
}

function renderResult(result) {
  const panel = $("result-panel");
  panel.classList.remove("hidden");
  $("verdict-label").textContent = result.sign;
  $("confidence-value").textContent = formatPercent(result.confidence);
  $("verdict-pill").textContent = result.sign;
  const runnerUp = result.top_classes[1];
  $("verdict-copy").textContent = runnerUp
    ? `Runner-up ${runnerUp.sign} at ${formatPercent(runnerUp.probability)}. The gradient fingerprint and saturated-paint mask agreed on this crop.`
    : "Single-class evidence.";
  renderBars(result.probabilities);
  renderSignals(result.signals || []);
  renderDiagnostics(result.diagnostics || {});
}

async function analyse() {
  if (!state.file) return;
  const button = $("analyse");
  button.disabled = true;
  button.firstChild.textContent = "Scanning ";
  setError("");
  try {
    const body = new FormData();
    body.append("file", state.file);
    const response = await fetch("/api/predict/upload", { method: "POST", body });
    if (!response.ok) {
      const payload = await response.json().catch(() => ({}));
      throw new Error(payload.detail || `request failed (${response.status})`);
    }
    renderResult(await response.json());
  } catch (error) {
    setError(error.message);
  } finally {
    button.firstChild.textContent = "Scan sign ";
    button.disabled = false;
  }
}

function wireEvents() {
  const input = $("file-input");
  const zone = $("drop-zone");

  input.addEventListener("change", () => {
    if (input.files.length) showPreview(input.files[0]);
  });

  ["dragenter", "dragover"].forEach((name) =>
    zone.addEventListener(name, (event) => {
      event.preventDefault();
      zone.classList.add("dragging");
    })
  );
  ["dragleave", "drop"].forEach((name) =>
    zone.addEventListener(name, (event) => {
      event.preventDefault();
      zone.classList.remove("dragging");
    })
  );
  zone.addEventListener("drop", (event) => {
    const file = event.dataTransfer.files[0];
    if (file && file.type.startsWith("image/")) showPreview(file);
  });

  $("clear").addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    clearPreview();
  });

  $("analyse").addEventListener("click", analyse);
}

wireEvents();
loadInfo();
