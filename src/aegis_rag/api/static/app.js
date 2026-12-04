const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

async function fetchStatus() {
  try {
    const res = await fetch("/api/status");
    const json = await res.json();
    if (!json.success) return;
    const d = json.data;
    $("#stat-chunks").textContent = d.vector_store?.total_chunks ?? 0;
    $("#stat-docs").textContent = d.vector_store?.unique_documents ?? 0;
    $("#privacy-mode").value = d.privacy_mode;
    $("#active-policy-pill").textContent = d.privacy_mode.toUpperCase();
    $("#status-line").textContent = `Online · ${d.model}`;
  } catch {
    $("#status-line").textContent = "API offline";
  }
}

async function fetchAudit() {
  const res = await fetch("/api/privacy/audit?limit=40");
  const json = await res.json();
  const tbody = $("#audit-tbody");
  if (json.success && $("#chain-badge")) {
    const ok = json.data.chain_valid;
    $("#chain-badge").textContent = ok
      ? `CHAIN VERIFIED (${json.data.verified_entries})`
      : "CHAIN TAMPERED!";
  }
  if (!json.success || !json.data.events.length) {
    tbody.innerHTML = '<tr><td colspan="6" class="muted">No audit events recorded yet.</td></tr>';
    return;
  }
  tbody.innerHTML = json.data.events
    .map((ev) => {
      const ts = new Date(ev.timestamp * 1000).toLocaleTimeString();
      return `<tr>
        <td>${ts}</td>
        <td>${ev.event_type}</td>
        <td>${ev.privacy_mode}</td>
        <td><code>${ev.query_fingerprint}</code></td>
        <td>${ev.interventions}</td>
        <td><code>${JSON.stringify(ev.details.pii_redactions || {})}</code></td>
      </tr>`;
    })
    .join("");
}

function appendMessage(role, text, meta = "") {
  const div = document.createElement("div");
  div.className = `msg ${role === "user" ? "msg-user" : "msg-bot"}`;
  div.textContent = text;
  if (meta) {
    const m = document.createElement("div");
    m.className = "msg-meta";
    m.textContent = meta;
    div.appendChild(m);
  }
  $("#chat-feed").appendChild(div);
  $("#chat-feed").scrollTop = $("#chat-feed").scrollHeight;
  return div;
}

async function sendQuestion(question) {
  if (!question.trim()) return;
  appendMessage("user", question);
  const botEl = appendMessage("bot", "Retrieving under privacy guardrails…");

  try {
    const res = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        privacy_mode: $("#privacy-mode").value,
      }),
    });
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let full = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n\n");
      buffer = lines.pop() || "";
      for (const block of lines) {
        if (!block.startsWith("data: ")) continue;
        const ev = JSON.parse(block.slice(6));
        if (ev.type === "token") {
          full += ev.data;
          botEl.textContent = full;
        } else if (ev.type === "done") {
          botEl.textContent = ev.data.final_answer || full;
          const r = ev.data.privacy_report || {};
          const v = ev.data.verification || {};
          const meta = document.createElement("div");
          meta.className = "msg-meta";
          meta.textContent = `Policy: ${r.mode} · Faithfulness: ${v.faithfulness_score ?? "—"} · Interventions: ${r.total_interventions ?? 0} · ${ev.data.latency_ms}ms`;
          botEl.appendChild(meta);
        }
      }
      $("#chat-feed").scrollTop = $("#chat-feed").scrollHeight;
    }
    fetchAudit();
  } catch (err) {
    botEl.textContent = `Request failed: ${err}`;
  }
}

$$(".nav-item").forEach((btn) => {
  btn.addEventListener("click", () => {
    $$(".nav-item").forEach((b) => b.classList.remove("active"));
    $$(".view").forEach((v) => v.classList.remove("active"));
    btn.classList.add("active");
    $(`#view-${btn.dataset.view}`).classList.add("active");
    if (btn.dataset.view === "audit") fetchAudit();
  });
});

$$(".chip").forEach((c) => {
  c.addEventListener("click", () => sendQuestion(c.dataset.q));
});

$("#chat-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const q = $("#chat-input").value;
  $("#chat-input").value = "";
  sendQuestion(q);
});

$("#search-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const query = $("#search-input").value.trim();
  if (!query) return;
  $("#search-output").textContent = "Running Dense + BM25 RRF fusion…";
  const res = await fetch("/api/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, top_k: 6 }),
  });
  const json = await res.json();
  $("#search-output").textContent = JSON.stringify(json.data, null, 2);
  fetchAudit();
});

$("#privacy-mode").addEventListener("change", async (e) => {
  const mode = e.target.value;
  await fetch("/api/privacy/mode", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mode }),
  });
  $("#active-policy-pill").textContent = mode.toUpperCase();
});

$("#btn-rebuild").addEventListener("click", async () => {
  $("#status-line").textContent = "Rebuilding hybrid index…";
  await fetch("/api/index/rebuild", { method: "POST" });
  await fetchStatus();
});

$("#btn-clear-chat").addEventListener("click", async () => {
  await fetch("/api/history/clear", { method: "POST" });
  $("#chat-feed").innerHTML = "";
});

$("#btn-refresh-audit").addEventListener("click", fetchAudit);

$("#btn-run-redteam")?.addEventListener("click", async () => {
  const out = $("#redteam-output");
  out.style.display = "block";
  out.textContent = "Executing 12-vector adversarial red-team suite (injection, exfiltration, PII echo, RBAC, hash-chain)…";
  const res = await fetch("/api/security/redteam", { method: "POST" });
  const json = await res.json();
  out.textContent = JSON.stringify(json.data, null, 2);
  fetchAudit();
});

fetchStatus();
