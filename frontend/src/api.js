const rawBaseUrl = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

export const API_BASE_URL = rawBaseUrl.replace(/\/+$/, "");

function formatApiError(data, fallbackMessage) {
  if (!data) {
    return fallbackMessage;
  }

  if (typeof data.detail === "string" && data.detail.trim()) {
    return data.detail;
  }

  if (Array.isArray(data.detail) && data.detail.length > 0) {
    return data.detail
      .map((item) => {
        const field = Array.isArray(item.loc)
          ? item.loc[item.loc.length - 1]
          : null;
        return field ? `${field}: ${item.msg}` : item.msg;
      })
      .join(" | ");
  }

  if (typeof data.message === "string" && data.message.trim()) {
    return data.message;
  }

  return fallbackMessage;
}

async function fetchWithTimeout(url, options = {}, timeoutMs = 15000) {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs);

  try {
    return await fetch(url, {
      ...options,
      signal: controller.signal,
    });
  } catch (err) {
    if (err.name === "AbortError") {
      throw new Error(
        "The request timed out. The API server may be waking up—please try again.",
        { cause: err }
      );
    }
    throw new Error(
      "Unable to reach the prediction API. Please check your connection or server status.",
      { cause: err }
    );
  } finally {
    clearTimeout(timeoutId);
  }
}

export async function checkApiHealth() {
  const response = await fetchWithTimeout(
    `${API_BASE_URL}/health`,
    { method: "GET", headers: { Accept: "application/json" } },
    10000
  );

  let data;
  try {
    data = await response.json();
  } catch {
    data = null;
  }

  if (!response.ok || !data?.model_loaded) {
    throw new Error(formatApiError(data, "API health check failed."));
  }

  return data;
}

export async function predictSurvival(passengerData) {
  const response = await fetchWithTimeout(
    `${API_BASE_URL}/predict`,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
      },
      body: JSON.stringify(passengerData),
    },
    20000
  );

  let data;
  try {
    data = await response.json();
  } catch {
    data = null;
  }

  if (!response.ok) {
    throw new Error(
      formatApiError(data, `Prediction request failed (HTTP ${response.status}).`)
    );
  }

  return data;
}
