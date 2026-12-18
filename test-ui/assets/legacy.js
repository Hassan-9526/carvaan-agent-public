const backendTarget = document.querySelector("#backendTarget");
const healthBtn = document.querySelector("#healthBtn");
const chatBtn = document.querySelector("#chatBtn");
const blankBtn = document.querySelector("#blankBtn");
const newConversationBtn = document.querySelector("#newConversationBtn");
const tourPlanBtn = document.querySelector("#tourPlanBtn");
const healthOutput = document.querySelector("#healthOutput");
const chatOutput = document.querySelector("#chatOutput");
const blankOutput = document.querySelector("#blankOutput");
const tourPlanOutput = document.querySelector("#tourPlanOutput");
const chatMessage = document.querySelector("#chatMessage");
const conversationIdOutput = document.querySelector("#conversationId");
const startCity = document.querySelector("#startCity");
const destination = document.querySelector("#destination");
const days = document.querySelector("#days");
const bikeType = document.querySelector("#bikeType");
const budgetPkr = document.querySelector("#budgetPkr");
const groupSize = document.querySelector("#groupSize");
const tourNotes = document.querySelector("#tourNotes");

const conversationStorageKey = "carvaanConversationId";
let conversationId = localStorage.getItem(conversationStorageKey);

async function loadConfig() {
  const result = await request("/api/config");
  backendTarget.textContent = result.ok
    ? `Backend: ${result.data.backendUrl}`
    : "Backend: config unavailable";
}

async function request(path, options = {}) {
  try {
    const response = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    const data = await response.json();
    return { ok: response.ok, status: response.status, data };
  } catch (error) {
    return {
      ok: false,
      status: "network",
      data: { detail: error instanceof Error ? error.message : String(error) },
    };
  }
}

function render(target, result) {
  const label = result.ok ? "OK" : "ERROR";
  target.textContent = `${label} ${result.status}\n\n${JSON.stringify(result.data, null, 2)}`;
  target.dataset.state = result.ok ? "ok" : "error";

  if (result.ok && result.data.conversation_id) {
    conversationId = result.data.conversation_id;
    localStorage.setItem(conversationStorageKey, conversationId);
    conversationIdOutput.textContent = `Conversation: ${conversationId}`;
  }
}

function renderConversationId() {
  conversationIdOutput.textContent = conversationId
    ? `Conversation: ${conversationId}`
    : "Conversation: new";
}

function setBusy(button, busy) {
  button.disabled = busy;
  button.textContent = busy ? "Running..." : button.dataset.label;
}

async function run(button, output, action) {
  setBusy(button, true);
  output.dataset.state = "";
  output.textContent = "Running request...";
  try {
    render(output, await action());
  } finally {
    setBusy(button, false);
  }
}

for (const button of [healthBtn, chatBtn, blankBtn, newConversationBtn, tourPlanBtn]) {
  button.dataset.label = button.textContent;
}

healthBtn.addEventListener("click", () => {
  run(healthBtn, healthOutput, () => request("/api/health"));
});

chatBtn.addEventListener("click", () => {
  run(chatBtn, chatOutput, () =>
    request("/api/chat", {
      method: "POST",
      body: JSON.stringify({
        message: chatMessage.value,
        conversation_id: conversationId,
      }),
    }),
  );
});

blankBtn.addEventListener("click", () => {
  run(blankBtn, blankOutput, () =>
    request("/api/chat", {
      method: "POST",
      body: JSON.stringify({ message: "   " }),
    }),
  );
});

tourPlanBtn.addEventListener("click", () => {
  run(tourPlanBtn, tourPlanOutput, () =>
    request("/api/tours/plan", {
      method: "POST",
      body: JSON.stringify({
        start_city: startCity.value,
        destination: destination.value,
        days: Number(days.value),
        bike_type: bikeType.value,
        budget_pkr: Number(budgetPkr.value),
        riding_style: "balanced",
        group_size: Number(groupSize.value),
        notes: tourNotes.value,
      }),
    }),
  );
});

newConversationBtn.addEventListener("click", () => {
  conversationId = null;
  localStorage.removeItem(conversationStorageKey);
  renderConversationId();
  chatOutput.dataset.state = "";
  chatOutput.textContent = "New conversation ready.";
});

renderConversationId();
loadConfig();
