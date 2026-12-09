const API_BASE = "/api"; // Same-origin Vercel FastAPI routes.
const form = document.getElementById("carForm");
const modelSelect = document.getElementById("model");
const statusText = document.getElementById("status");
const submitBtn = document.getElementById("submitBtn");
const resultBox = document.getElementById("result");

async function loadOptions() {
  try {
    const response = await fetch(`${API_BASE}/options`);
    if (!response.ok) throw new Error(`Could not load car options (HTTP ${response.status}).`);
    const options = await response.json();
    modelSelect.innerHTML = '<option value="">Select a model</option>';
    options.models.forEach(name => {
      const option = document.createElement("option");
      option.value = name;
      option.textContent = name;
      modelSelect.appendChild(option);
    });
  } catch (error) {
    statusText.textContent = "API connection problem: " + error.message + " Check that the Vercel deployment completed successfully.";
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  statusText.textContent = "";
  resultBox.classList.add("hidden");
  submitBtn.disabled = true;
  submitBtn.textContent = "Predicting...";

  const payload = {
    model: modelSelect.value,
    year: Number(document.getElementById("year").value),
    km_driven: Number(document.getElementById("km").value),
    fuel: document.getElementById("fuel").value
  };

  try {
    const response = await fetch(`${API_BASE}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      const message = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
      throw new Error(message || "Prediction request failed.");
    }

    document.getElementById("price").textContent =
      `PKR ${data.estimated_price_pkr.toLocaleString("en-PK")} (${data.estimated_price_lakh.toFixed(2)} lakh)`;
    document.getElementById("detail").textContent =
      `${data.car.year} · ${data.car.model} · ${data.car.km_driven.toLocaleString("en-PK")} km · ${data.car.fuel}`;
    document.getElementById("warning").textContent = data.warning;
    resultBox.classList.remove("hidden");
  } catch (error) {
    statusText.textContent = "Unable to get prediction: " + error.message;
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Predict car price";
  }
});

loadOptions();
