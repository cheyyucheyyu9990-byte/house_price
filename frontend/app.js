"use strict";

const PINCODE_REGEX = /^\d{6}$/;
const MIN_SPLASH_MS = 550;

let validStates = [];
let stateTiers = {};
let defaultPincodesByState = {};

const elements = {
  loadingScreen: document.getElementById("loading-screen"),
  loadingStatus: document.getElementById("loading-status"),
  modelStatusPill: document.getElementById("model-status-pill"),
  modelStatusText: document.getElementById("model-status-text"),
  reloadBtn: document.getElementById("reload-dashboard-btn"),

  form: document.getElementById("prediction-form"),
  pinSearchInput: document.getElementById("pin-search-input"),
  pinSearchResults: document.getElementById("pin-search-results"),
  directoryCountBadge: document.getElementById("directory-count-badge"),
  pincodeInput: document.getElementById("pincode-input"),
  lookupPinBtn: document.getElementById("lookup-pin-btn"),
  pinLocationBadge: document.getElementById("pin-location-badge"),
  pinTierBadge: document.getElementById("pin-tier-badge"),
  pincodeRegionText: document.getElementById("pincode-region-text"),
  pincodeMetaText: document.getElementById("pincode-meta-text"),
  stateInput: document.getElementById("state-input"),
  stateTierBadge: document.getElementById("state-tier-badge"),
  areaInput: document.getElementById("area-input"),
  areaSlider: document.getElementById("area-slider"),
  bedroomsInput: document.getElementById("bedrooms-input"),
  bedroomsSlider: document.getElementById("bedrooms-slider"),
  bathroomsInput: document.getElementById("bathrooms-input"),
  bathroomsSlider: document.getElementById("bathrooms-slider"),
  presetChips: Array.from(document.querySelectorAll(".preset-chip")),
  inputError: document.getElementById("input-error"),
  predictBtn: document.getElementById("predict-btn"),

  predictionLoading: document.getElementById("prediction-loading"),
  estimatedPrice: document.getElementById("estimated-price"),
  estimatedPriceCompact: document.getElementById("estimated-price-compact"),
  pricePerSqft: document.getElementById("price-per-sqft"),
  selectedSummary: document.getElementById("selected-summary"),
  costBreakdownSubtitle: document.getElementById("cost-breakdown-subtitle"),
  costBreakdownBadge: document.getElementById("cost-breakdown-badge"),
  costBreakdownList: document.getElementById("cost-breakdown-list"),
  costBreakdownTotal: document.getElementById("cost-breakdown-total"),
};

let debounceTimer = null;
let searchDebounceTimer = null;
let activePredictController = null;

function formatCurrency(value, decimals = 0) {
  return new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency: "INR",
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  }).format(value);
}

function formatCompactINR(value) {
  const absVal = Math.abs(value);
  const prefix = value < 0 ? "-" : "";
  if (absVal >= 1e7) {
    return `${prefix}₹${(absVal / 1e7).toFixed(2)} Cr`;
  }
  if (absVal >= 1e5) {
    return `${prefix}₹${(absVal / 1e5).toFixed(2)} L`;
  }
  return formatCurrency(value, 0);
}

function formatNumber(value) {
  return new Intl.NumberFormat("en-IN").format(value);
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function setLoadingScreenVisible(visible, statusText) {
  if (statusText) {
    elements.loadingStatus.textContent = statusText;
  }
  if (visible) {
    elements.loadingScreen.classList.remove("is-hidden");
  } else {
    elements.loadingScreen.classList.add("is-hidden");
  }
}

function setStatusPill(state, text) {
  elements.modelStatusPill.classList.remove("is-ready", "is-error");
  if (state === "ready") {
    elements.modelStatusPill.classList.add("is-ready");
  } else if (state === "error") {
    elements.modelStatusPill.classList.add("is-error");
  }
  elements.modelStatusText.textContent = text;
}

function showInputError(message) {
  elements.inputError.textContent = message;
  elements.inputError.hidden = false;
}

function clearInputError() {
  elements.inputError.textContent = "";
  elements.inputError.hidden = true;
}

function updateStateTierBadge(stateName) {
  const tier = stateTiers[stateName];
  if (tier) {
    elements.stateTierBadge.textContent = `${tier} Market`;
    elements.stateTierBadge.hidden = false;
  } else {
    elements.stateTierBadge.hidden = true;
  }
}

function updatePincodeBanner(info) {
  const detectedCategory = info.suggested_location || info.location_category || "";
  if (detectedCategory && elements.pinLocationBadge) {
    elements.pinLocationBadge.textContent = detectedCategory;
  }
  elements.pinTierBadge.textContent = info.pin_tier;
  elements.pincodeRegionText.textContent = info.city_region;
  const sourceNote = info.is_exact_locality
    ? "All-India Directory Match"
    : "India Post prefix & regional tier";
  const categoryPart = detectedCategory ? `${detectedCategory} • ` : "";
  elements.pincodeMetaText.textContent =
    `${info.postal_zone} • ${info.state} • ${categoryPart}${sourceNote}`;
}

function setSelectedState(stateName, syncPincode = true) {
  const normalized = stateName.trim();
  if (validStates.length > 0 && !validStates.includes(normalized)) {
    return;
  }
  elements.stateInput.value = normalized;
  updateStateTierBadge(normalized);
  if (syncPincode && defaultPincodesByState[normalized]) {
    elements.pincodeInput.value = defaultPincodesByState[normalized];
  }
}

function populateStateDropdown(states, tiers, defaultPins) {
  validStates = Array.isArray(states) ? states : [];
  stateTiers = tiers || {};
  defaultPincodesByState = defaultPins || {};
  const previousValue = elements.stateInput.value || "Maharashtra";

  elements.stateInput.innerHTML = "";
  validStates.forEach((stateName) => {
    const option = document.createElement("option");
    option.value = stateName;
    option.textContent = stateTiers[stateName]
      ? `${stateName} (${stateTiers[stateName]})`
      : stateName;
    elements.stateInput.appendChild(option);
  });

  if (validStates.includes(previousValue)) {
    elements.stateInput.value = previousValue;
  } else if (validStates.includes("Maharashtra")) {
    elements.stateInput.value = "Maharashtra";
  }
  updateStateTierBadge(elements.stateInput.value);
}

function readAndValidateInputs() {
  const pincode = elements.pincodeInput.value.trim().replace(/\s+/g, "");
  const area = Number(elements.areaInput.value);
  const bedroomsRaw = Number(elements.bedroomsInput.value);
  const bathroomsRaw = Number(elements.bathroomsInput.value);
  const state = elements.stateInput.value;

  if (!PINCODE_REGEX.test(pincode)) {
    throw new Error("Please enter a valid 6-digit Indian PIN code (e.g. 400001, 560038).");
  }
  if (!Number.isFinite(area) || area <= 0) {
    throw new Error("Living area must be a positive number greater than 0 sq ft.");
  }
  if (!Number.isInteger(bedroomsRaw) || bedroomsRaw < 1) {
    throw new Error("Bedrooms must be a whole number of at least 1.");
  }
  if (!Number.isInteger(bathroomsRaw) || bathroomsRaw < 1) {
    throw new Error("Bathrooms must be a whole number of at least 1.");
  }

  return {
    pincode,
    area,
    bedrooms: bedroomsRaw,
    bathrooms: bathroomsRaw,
    state,
  };
}

function renderDashboardMetadata(data) {
  const { model_info: modelInfo, dataset_summary: summary } = data;

  if (Array.isArray(modelInfo.valid_states)) {
    populateStateDropdown(
      modelInfo.valid_states,
      modelInfo.state_tiers,
      modelInfo.default_pincodes
    );
  }

  const dirCount = summary.directory_pincodes || summary.total_pincodes || 0;
  if (elements.directoryCountBadge && dirCount > 0) {
    elements.directoryCountBadge.textContent = `${formatNumber(dirCount)} PINs`;
  }
}

function renderCostBreakdown(items, input, totalPrice) {
  elements.costBreakdownList.innerHTML = "";
  elements.costBreakdownSubtitle.textContent =
    `Component weights for PIN ${input.pincode} (${input.state} • ${input.location_category}).`;
  if (elements.costBreakdownBadge) {
    elements.costBreakdownBadge.textContent = `${items.length} Factors`;
  }
  elements.costBreakdownTotal.textContent =
    `${formatCurrency(totalPrice, 0)} (${formatCompactINR(totalPrice)})`;

  items.forEach((item) => {
    const row = document.createElement("div");
    row.className = "cost-row";

    const info = document.createElement("div");
    info.className = "cost-row-info";
    const title = document.createElement("strong");
    title.textContent = item.label;
    const detail = document.createElement("span");
    detail.textContent = item.detail;
    info.append(title, detail);

    const amountEl = document.createElement("span");
    let signPrefix = "";
    let colorClass = "is-base";
    if (item.key !== "intercept") {
      if (item.amount >= 0) {
        signPrefix = "+";
        colorClass = "is-positive";
      } else {
        signPrefix = "-";
        colorClass = "is-negative";
      }
    }
    amountEl.className = `cost-amount ${colorClass}`;
    amountEl.textContent = `${signPrefix}${formatCurrency(Math.abs(item.amount), 0)}`;

    row.append(info, amountEl);
    elements.costBreakdownList.appendChild(row);
  });
}

function renderPredictionResult(result) {
  const {
    input,
    estimated_price: price,
    price_per_sqft: ppsf,
    cost_breakdown: costBreakdown,
  } = result;

  updatePincodeBanner(input);
  setSelectedState(input.state, false);

  elements.estimatedPrice.textContent = formatCurrency(price, 0);
  elements.estimatedPriceCompact.textContent = formatCompactINR(price);
  elements.pricePerSqft.textContent = `${formatCurrency(ppsf, 0)} / sq ft`;
  elements.selectedSummary.textContent =
    `${formatNumber(input.area)} sq ft • ${input.bedrooms} Bed • ${input.bathrooms} Bath • ${input.location_category} • PIN ${input.pincode} (${input.state})`;

  if (Array.isArray(costBreakdown) && costBreakdown.length > 0) {
    renderCostBreakdown(costBreakdown, input, price);
  }
}

async function applyPincodeLookupAndPredict(rawPin) {
  const cleanPin = String(rawPin).trim().replace(/\s+/g, "");
  if (!PINCODE_REGEX.test(cleanPin)) {
    showInputError("Please enter a valid 6-digit Indian PIN code (e.g. 400001).");
    return;
  }

  try {
    const res = await fetch(`/api/pincode/${encodeURIComponent(cleanPin)}`);
    const pinData = await res.json();
    if (!res.ok) {
      throw new Error(pinData.detail || "Invalid Indian PIN code.");
    }

    clearInputError();
    updatePincodeBanner(pinData);
    setSelectedState(pinData.state, false);
    triggerPrediction(true);
  } catch (err) {
    showInputError(err.message || "Unable to resolve PIN code.");
  }
}

async function runPrediction(payload) {
  if (activePredictController) {
    activePredictController.abort();
  }
  activePredictController = new AbortController();

  elements.predictionLoading.hidden = false;
  elements.predictBtn.disabled = true;

  try {
    const requestBody = {
      area: payload.area,
      bedrooms: payload.bedrooms,
      bathrooms: payload.bathrooms,
      pincode: payload.pincode,
    };

    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(requestBody),
      signal: activePredictController.signal,
    });

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "Unable to compute prediction.");
    }

    clearInputError();
    renderPredictionResult(data);
  } catch (err) {
    if (err.name === "AbortError") {
      return;
    }
    showInputError(err.message || "Prediction request failed.");
  } finally {
    elements.predictionLoading.hidden = true;
    elements.predictBtn.disabled = false;
  }
}

function triggerPrediction(immediate = false) {
  let payload;
  try {
    payload = readAndValidateInputs();
    clearInputError();
  } catch (err) {
    showInputError(err.message);
    return;
  }

  clearTimeout(debounceTimer);
  if (immediate) {
    runPrediction(payload);
  } else {
    debounceTimer = setTimeout(() => runPrediction(payload), 140);
  }
}

function syncSliderAndInput(slider, input) {
  slider.addEventListener("input", () => {
    input.value = slider.value;
    triggerPrediction(false);
  });

  input.addEventListener("input", () => {
    const numericVal = Number(input.value);
    const min = Number(slider.min);
    const max = Number(slider.max);
    if (Number.isFinite(numericVal)) {
      slider.value = String(Math.min(max, Math.max(min, numericVal)));
    }
    triggerPrediction(false);
  });
}

function applyValuesToForm(area, bedrooms, bathrooms, pincode) {
  elements.areaInput.value = String(area);
  elements.areaSlider.value = String(
    Math.min(Number(elements.areaSlider.max), Math.max(Number(elements.areaSlider.min), Number(area)))
  );

  elements.bedroomsInput.value = String(bedrooms);
  elements.bedroomsSlider.value = String(
    Math.min(Number(elements.bedroomsSlider.max), Math.max(Number(elements.bedroomsSlider.min), Number(bedrooms)))
  );

  elements.bathroomsInput.value = String(bathrooms);
  elements.bathroomsSlider.value = String(
    Math.min(Number(elements.bathroomsSlider.max), Math.max(Number(elements.bathroomsSlider.min), Number(bathrooms)))
  );

  if (pincode) {
    elements.pincodeInput.value = String(pincode);
    applyPincodeLookupAndPredict(pincode);
  } else {
    triggerPrediction(true);
  }
}

async function initializeDashboard() {
  const startTime = performance.now();
  setLoadingScreenVisible(true, "Connecting to Indian PIN-code & housing prediction service...");
  setStatusPill("loading", "Initializing...");

  try {
    const healthRes = await fetch("/api/health");
    if (!healthRes.ok) {
      throw new Error("Model health check failed.");
    }

    setLoadingScreenVisible(true, "Loading all-India PIN & state metadata...");
    const dashRes = await fetch("/api/dashboard-data");
    if (!dashRes.ok) {
      throw new Error("Failed to load dashboard metadata.");
    }
    const dashboardData = await dashRes.json();
    renderDashboardMetadata(dashboardData);

    setLoadingScreenVisible(true, "Running initial PIN-code valuation in INR...");
    const initialPayload = readAndValidateInputs();
    await runPrediction(initialPayload);

    const elapsed = performance.now() - startTime;
    if (elapsed < MIN_SPLASH_MS) {
      await sleep(MIN_SPLASH_MS - elapsed);
    }

    setStatusPill("ready", "Model Ready (PIN + INR)");
    setLoadingScreenVisible(false);
  } catch (err) {
    setStatusPill("error", "Backend Unavailable");
    setLoadingScreenVisible(
      true,
      `${err.message || "Unable to initialize dashboard."} Check that the API server is running.`
    );
  }
}

async function searchIndianPincodes(query) {
  const trimmed = query.trim();
  if (trimmed.length < 2) {
    elements.pinSearchResults.innerHTML = "";
    elements.pinSearchResults.hidden = true;
    return;
  }

  try {
    const res = await fetch(`/api/pincodes/search?q=${encodeURIComponent(trimmed)}&limit=12`);
    if (!res.ok) {
      return;
    }
    const data = await res.json();
    const results = Array.isArray(data.results) ? data.results : [];
    elements.pinSearchResults.innerHTML = "";

    if (results.length === 0) {
      const emptyDiv = document.createElement("div");
      emptyDiv.className = "search-result-item";
      emptyDiv.innerHTML = "<span>No matching Indian PIN codes found.</span>";
      elements.pinSearchResults.appendChild(emptyDiv);
      elements.pinSearchResults.hidden = false;
      return;
    }

    results.forEach((item) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "search-result-item";
      btn.setAttribute("role", "option");

      const left = document.createElement("div");
      const title = document.createElement("strong");
      title.textContent = `${item.pincode} • ${item.city_region}`;
      const meta = document.createElement("span");
      meta.textContent = `${item.state} (${item.state_tier}) • ${item.suggested_location}`;
      left.append(title, meta);

      const badge = document.createElement("span");
      badge.className = "tier-badge";
      badge.textContent = item.pin_tier;

      btn.append(left, badge);
      btn.addEventListener("click", () => {
        elements.pincodeInput.value = item.pincode;
        elements.pinSearchInput.value = `${item.pincode} — ${item.city_region}`;
        elements.pinSearchResults.hidden = true;
        applyPincodeLookupAndPredict(item.pincode);
      });

      elements.pinSearchResults.appendChild(btn);
    });

    elements.pinSearchResults.hidden = false;
  } catch {
    // Ignore transient search errors
  }
}

function bindEvents() {
  syncSliderAndInput(elements.areaSlider, elements.areaInput);
  syncSliderAndInput(elements.bedroomsSlider, elements.bedroomsInput);
  syncSliderAndInput(elements.bathroomsSlider, elements.bathroomsInput);

  if (elements.pinSearchInput) {
    elements.pinSearchInput.addEventListener("input", () => {
      clearTimeout(searchDebounceTimer);
      const q = elements.pinSearchInput.value;
      searchDebounceTimer = setTimeout(() => searchIndianPincodes(q), 160);
    });

    document.addEventListener("click", (event) => {
      if (
        !elements.pinSearchResults.contains(event.target) &&
        event.target !== elements.pinSearchInput
      ) {
        elements.pinSearchResults.hidden = true;
      }
    });
  }

  elements.pincodeInput.addEventListener("input", () => {
    const digitsOnly = elements.pincodeInput.value.replace(/\D/g, "").slice(0, 6);
    if (elements.pincodeInput.value !== digitsOnly) {
      elements.pincodeInput.value = digitsOnly;
    }
    if (PINCODE_REGEX.test(digitsOnly)) {
      applyPincodeLookupAndPredict(digitsOnly);
    }
  });

  elements.lookupPinBtn.addEventListener("click", () => {
    applyPincodeLookupAndPredict(elements.pincodeInput.value);
  });

  elements.stateInput.addEventListener("change", () => {
    setSelectedState(elements.stateInput.value, true);
    applyPincodeLookupAndPredict(elements.pincodeInput.value);
  });

  elements.presetChips.forEach((chip) => {
    chip.addEventListener("click", () => {
      applyValuesToForm(
        chip.dataset.area,
        chip.dataset.bedrooms,
        chip.dataset.bathrooms,
        chip.dataset.pincode
      );
    });
  });

  elements.form.addEventListener("submit", (event) => {
    event.preventDefault();
    triggerPrediction(true);
  });

  elements.reloadBtn.addEventListener("click", () => {
    initializeDashboard();
  });
}

bindEvents();
initializeDashboard();
