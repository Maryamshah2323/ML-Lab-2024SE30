(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const form = $("estimateForm");
  const modelSelect = $("model");
  const yearSelect = $("year");
  const fuelSelect = $("fuel");
  const kmInput = $("km");
  const predictButton = $("predictButton");
  const formError = $("formError");
  const resultCard = $("resultCard");
  const status = $("serviceStatus");
  const statusText = $("statusText");
  let optionsData = null;

  function showError(message) {
    formError.textContent = message;
    formError.hidden = false;
  }
  function clearError() {
    formError.textContent = "";
    formError.hidden = true;
  }
  function setStatus(ok, message) {
    status.classList.toggle("ready", Boolean(ok));
    status.classList.toggle("failed", !ok);
    statusText.textContent = message;
  }
  async function requestJson(url, options = {}) {
    const response = await fetch(url, { headers: { "Content-Type": "application/json" }, ...options });
    let data;
    try { data = await response.json(); }
    catch { throw new Error(`The server returned an unreadable response (HTTP ${response.status}).`); }
    if (!response.ok) {
      const detail = Array.isArray(data.detail) ? data.detail.map(x => x.msg || "Invalid input").join("; ") : (data.detail || data.message || "Request failed");
      throw new Error(`${detail} (HTTP ${response.status})`);
    }
    return data;
  }
  function fillSelect(select, items, label, valueKey) {
    select.replaceChildren();
    const placeholder = document.createElement("option");
    placeholder.value = "";
    placeholder.textContent = label;
    select.appendChild(placeholder);
    items.forEach(item => {
      const option = document.createElement("option");
      option.value = typeof item === "object" ? item[valueKey] : String(item);
      option.textContent = typeof item === "object" ? `${item.model} · ${item.brand}` : String(item);
      if (typeof item === "object") option.dataset.brand = item.brand;
      select.appendChild(option);
    });
    select.disabled = false;
  }
  async function loadOptions() {
    predictButton.disabled = true;
    setStatus(false, "Connecting to API…");
    try {
      const [options, health] = await Promise.all([requestJson("/options"), requestJson("/health")]);
      optionsData = options;
      if (!health.model_loaded || !options.model_ready) throw new Error("The API is online, but the saved ML model did not load. Check the Vercel build logs and saved-model folder.");
      fillSelect(modelSelect, options.models, "Choose a supported car model", "model");
      fillSelect(yearSelect, options.years, "Choose model year");
      fillSelect(fuelSelect, options.fuel_types, "Choose fuel type");
      kmInput.min = String(options.km_min);
      kmInput.max = String(options.km_max);
      const unavailable = (options.unavailable_models || []).map(x => x.model).join(", ");
      $("modelHint").textContent = `Five model labels have training examples. ${unavailable} is not offered because the filtered dataset has no exact training rows.`;
      predictButton.disabled = false;
      setStatus(true, "API and model connected");
    } catch (error) {
      setStatus(false, "API connection issue");
      showError(`Could not load car options: ${error.message}. Use Retry after checking the deployment.`);
      modelSelect.innerHTML = '<option value="">API options unavailable</option>';
      yearSelect.innerHTML = '<option value="">API options unavailable</option>';
      fuelSelect.innerHTML = '<option value="">API options unavailable</option>';
      modelSelect.disabled = yearSelect.disabled = fuelSelect.disabled = true;
    }
  }
  function formatPKR(value) {
    return new Intl.NumberFormat("en-PK", { style: "currency", currency: "PKR", maximumFractionDigits: 0 }).format(value);
  }
  function showResult(data) {
    $("resultPrice").textContent = `${Number(data.estimate_lakh).toFixed(2)} lakh`;
    $("resultSub").textContent = `${formatPKR(data.estimate_pkr)} · estimated value`;
    $("resultDetails").innerHTML = "";
    const details = [
      ["Car", `${data.brand} ${data.model}`],
      ["Year", String(data.year)],
      ["Mileage", `${Number(data.km).toLocaleString("en-PK")} km`],
      ["Fuel", data.fuel],
      ["Typical test MAE", `${Number(data.typical_test_mae_lakh).toFixed(2)} lakh`],
    ];
    details.forEach(([label, value]) => {
      const item = document.createElement("div");
      item.className = "detail-item";
      const small = document.createElement("small"); small.textContent = label;
      const bold = document.createElement("b"); bold.textContent = value;
      item.append(small, bold); $("resultDetails").appendChild(item);
    });
    $("resultWarning").textContent = data.warning;
    resultCard.hidden = false;
    resultCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    clearError(); resultCard.hidden = true;
    if (!optionsData || predictButton.disabled) {
      showError("The API is not ready yet. Please retry loading the car options."); return;
    }
    const selected = modelSelect.selectedOptions[0];
    const payload = {
      model: modelSelect.value,
      brand: selected?.dataset.brand || null,
      year: Number(yearSelect.value),
      km: Number(kmInput.value),
      fuel: fuelSelect.value,
    };
    if (!payload.model || !payload.year || !payload.fuel || !Number.isInteger(payload.km)) {
      showError("Please choose a car model, year, fuel type and enter mileage in kilometres."); return;
    }
    if (payload.km < optionsData.km_min || payload.km > optionsData.km_max) {
      showError(`Mileage must be between ${Number(optionsData.km_min).toLocaleString()} and ${Number(optionsData.km_max).toLocaleString()} km.`); return;
    }
    predictButton.disabled = true;
    predictButton.querySelector("span").textContent = "Calculating…";
    try {
      const result = await requestJson("/predict", { method: "POST", body: JSON.stringify(payload) });
      showResult(result);
    } catch (error) {
      showError(`Prediction could not be completed: ${error.message}`);
    } finally {
      predictButton.disabled = false;
      predictButton.querySelector("span").textContent = "Predict car price";
    }
  });
  loadOptions();
})();
