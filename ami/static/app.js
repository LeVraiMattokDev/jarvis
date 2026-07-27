/* A.M.I. — UI vanilla : chat WebSocket, dashboard quotas, Gmail, mémoire. */
"use strict";

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

const state = {
  ws: null,
  conversationId: null,
  streaming: false,
  bubble: null,
  reconnectDelay: 1000,
  routeTimer: null,
  mails: [],
};

/* ----------------------------------------------------------------- helpers */

function escapeHtml(text) {
  return String(text).replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

/**
 * Rendu Markdown minimal et sûr : tout est échappé avant transformation.
 * Les blocs de code sont mis de côté derrière une sentinelle \u0000 — impossible
 * dans du texte déjà échappé, donc aucune collision avec un nombre du message.
 */
function renderMarkdown(raw) {
  const blocks = [];
  let text = escapeHtml(raw);

  text = text.replace(/```(\w*)\n?([\s\S]*?)```/g, (_, lang, code) => {
    blocks.push(`<pre><code class="lang-${escapeHtml(lang)}">${code.replace(/\n$/, "")}</code></pre>`);
    return `\u0000${blocks.length - 1}\u0000`;
  });

  text = text
    .replace(/`([^`\n]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>")
    .replace(/(^|[\s(])\*([^*\n]+)\*/g, "$1<i>$2</i>")
    .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
      '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');

  const html = text
    .split(/\n{2,}/)
    .map((para) => {
      if (/^\u0000\d+\u0000$/.test(para.trim())) return para;
      const lines = para.split("\n");
      if (lines.every((l) => /^\s*([-*+]|\d+\.)\s+/.test(l))) {
        const ordered = /^\s*\d+\./.test(lines[0]);
        const items = lines.map((l) => `<li>${l.replace(/^\s*([-*+]|\d+\.)\s+/, "")}</li>`).join("");
        return ordered ? `<ol>${items}</ol>` : `<ul>${items}</ul>`;
      }
      return `<p>${lines.join("<br>")}</p>`;
    })
    .join("");

  return html.replace(/\u0000(\d+)\u0000/g, (_, i) => blocks[Number(i)] ?? "");
}

function notify(message, level = "info", title = "") {
  const box = document.createElement("div");
  box.className = `alert ${level}`;
  box.innerHTML = (title ? `<b>${escapeHtml(title)}</b>` : "") + escapeHtml(message);
  $("#alerts").append(box);
  setTimeout(() => {
    box.style.transition = "opacity .3s";
    box.style.opacity = "0";
    setTimeout(() => box.remove(), 320);
  }, level === "warning" || level === "critical" || level === "exhausted" ? 9000 : 5000);
}

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const payload = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(payload.detail || `HTTP ${res.status}`);
  return payload;
}

/* -------------------------------------------------------------- websocket */

function connect() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${location.host}/ws/chat`);
  state.ws = ws;

  ws.onopen = () => {
    setConnection(true);
    state.reconnectDelay = 1000;
  };

  ws.onclose = () => {
    setConnection(false);
    endStream();
    setTimeout(connect, state.reconnectDelay);
    state.reconnectDelay = Math.min(state.reconnectDelay * 2, 15000);
  };

  ws.onerror = () => setConnection(false);

  ws.onmessage = (event) => {
    let data;
    try {
      data = JSON.parse(event.data);
    } catch {
      return;
    }
    handleEvent(data);
  };
}

function setConnection(online) {
  const el = $("#connection");
  el.textContent = online ? "connecté" : "hors ligne";
  el.className = `conn ${online ? "online" : "offline"}`;
}

function handleEvent(data) {
  switch (data.type) {
    case "ready":
    case "quotas":
      renderQuotas(data.quotas || data);
      break;

    case "conversation":
      if (state.conversationId !== data.conversation_id) {
        state.conversationId = data.conversation_id;
        loadConversations();
      }
      break;

    case "route": {
      const ctx = data.context || {};
      const bits = [`→ ${data.label} · ${data.reason}`];
      if (ctx.memory?.length) bits.push(`${ctx.memory.length} rappel(s) mémoire`);
      if (ctx.gmail) bits.push(`${ctx.gmail} email(s) en contexte`);
      $("#route-hint").textContent = bits.join(" · ");
      startBubble(data.provider);
      break;
    }

    case "fallback":
      addSystem(`Bascule ${data.from} → ${data.to} : ${data.reason}`);
      startBubble(data.to);
      break;

    case "token":
      appendToken(data.text);
      break;

    case "done":
      finishBubble(data);
      renderQuotas(null, data.quota);
      loadConversations();
      break;

    case "error":
      if (state.bubble && !state.bubble.textContent.trim()) state.bubble.closest(".msg").remove();
      state.bubble = null;
      addError(data.message, data.kind);
      break;

    case "quota_alert":
      renderQuotas(null, data);
      notify(
        `${data.label} : ${data.used}/${data.limit} requêtes (${data.percent} %).`,
        data.level,
        data.level === "exhausted" ? "Quota épuisé" : "Alerte quota"
      );
      break;

    case "end":
      endStream();
      break;
  }
}

/* ------------------------------------------------------------------- chat */

function clearEmptyState() {
  $("#messages .empty")?.remove();
}

function addMessage(role, badge, html, extraClass = "") {
  clearEmptyState();
  const wrap = document.createElement("div");
  wrap.className = `msg ${role} ${extraClass}`.trim();
  wrap.innerHTML = `
    <div class="msg-head"><span class="badge ${badge.cls}">${escapeHtml(badge.text)}</span>
      <span class="meta"></span></div>
    <div class="bubble"></div>`;
  wrap.querySelector(".bubble").innerHTML = html;
  $("#messages").append(wrap);
  scrollDown();
  return wrap;
}

function addUser(text) {
  addMessage("user", { cls: "user", text: "Toi" }, renderMarkdown(text));
}

function addSystem(text) {
  addMessage("system", { cls: "sys", text: "Système" }, escapeHtml(text));
}

function addError(message, kind) {
  const hints = {
    auth: "Vérifie l'authentification : `claude login` pour Claude, KIMI_API_KEY dans .env pour Kimi.",
    quota: "Quota mensuel atteint. Attends la remise à zéro ou ajuste `quotas.monthly_limit`.",
    unavailable: "Provider injoignable. Contrôle l'onglet État dans la barre latérale.",
    timeout: "Le provider n'a pas répondu à temps. Réessaie.",
  };
  const hint = hints[kind] ? `<p class="small muted">${escapeHtml(hints[kind])}</p>` : "";
  addMessage("assistant", { cls: "sys", text: "Erreur" }, `<p>${escapeHtml(message)}</p>${hint}`, "error");
}

function startBubble(provider) {
  if (state.bubble) return;
  const label = provider === "claude" ? "Claude" : "Kimi";
  const wrap = addMessage("assistant", { cls: provider, text: label }, "");
  wrap.dataset.raw = "";
  state.bubble = wrap.querySelector(".bubble");
  state.bubble.classList.add("cursor");
}

function appendToken(text) {
  if (!state.bubble) startBubble("kimi");
  const wrap = state.bubble.closest(".msg");
  wrap.dataset.raw += text;
  state.bubble.innerHTML = renderMarkdown(wrap.dataset.raw);
  state.bubble.classList.add("cursor");
  scrollDown();
}

function finishBubble(data) {
  if (!state.bubble) return;
  const wrap = state.bubble.closest(".msg");
  state.bubble.classList.remove("cursor");
  state.bubble.innerHTML = renderMarkdown(wrap.dataset.raw || "");
  const usage = data.usage || {};
  const parts = [];
  if (usage.input_tokens || usage.output_tokens) {
    parts.push(`${usage.input_tokens || 0} ↓ / ${usage.output_tokens || 0} ↑ tokens`);
  }
  if (usage.cost_usd) parts.push(`$${Number(usage.cost_usd).toFixed(4)}`);
  if (data.quota) parts.push(`${data.quota.used}/${data.quota.limit} ce mois`);
  wrap.querySelector(".meta").textContent = parts.join(" · ");
  state.bubble = null;
}

function endStream() {
  state.streaming = false;
  $("#send").disabled = false;
  $("#stop").hidden = true;
  if (state.bubble) {
    state.bubble.classList.remove("cursor");
    state.bubble = null;
  }
}

function scrollDown() {
  const box = $("#messages");
  if (box.scrollHeight - box.scrollTop - box.clientHeight < 240) {
    box.scrollTop = box.scrollHeight;
  }
}

function send() {
  const input = $("#input");
  const content = input.value.trim();
  if (!content || state.streaming) return;
  if (!state.ws || state.ws.readyState !== WebSocket.OPEN) {
    notify("Connexion au serveur perdue.", "error");
    return;
  }

  addUser(content);
  input.value = "";
  input.style.height = "auto";
  $("#route-hint").textContent = "";

  state.streaming = true;
  $("#send").disabled = true;
  $("#stop").hidden = false;

  state.ws.send(JSON.stringify({
    type: "chat",
    content,
    conversation_id: state.conversationId,
    provider: $("#provider").value || null,
  }));
}

/* ---------------------------------------------------------------- quotas */

function renderQuotas(snapshot, single) {
  const list = $("#quota-list");
  if (snapshot) {
    $("#quota-period").textContent = snapshot.period || "";
    list.innerHTML = "";
    (snapshot.providers || []).forEach((p) => list.append(quotaCard(p)));
    return;
  }
  if (!single) return;
  const existing = list.querySelector(`[data-provider="${single.provider}"]`);
  if (existing) existing.replaceWith(quotaCard(single));
  else list.append(quotaCard(single));
}

function quotaCard(p) {
  const el = document.createElement("div");
  el.className = `quota ${p.provider}`;
  el.dataset.provider = p.provider;
  const reset = p.resets_at
    ? new Date(p.resets_at * 1000).toLocaleDateString("fr-FR", { day: "2-digit", month: "short" })
    : "—";
  el.innerHTML = `
    <div class="quota-head">
      <span class="name">${escapeHtml(p.label || p.provider)}</span>
      <span class="count">${p.used}/${p.limit}</span>
    </div>
    <div class="bar"><span class="${p.level}" style="width:${Math.min(100, p.percent)}%"></span></div>
    <div class="quota-meta">
      <span>${p.remaining} restantes</span>
      <span class="spacer"></span>
      <span>reset ${reset}</span>
    </div>`;
  return el;
}

async function loadQuotas() {
  try {
    renderQuotas(await api("/api/quotas"));
  } catch (err) {
    console.warn("quotas:", err);
  }
}

/* --------------------------------------------------------- conversations */

async function loadConversations() {
  let items = [];
  try {
    items = await api("/api/conversations?limit=60");
  } catch {
    return;
  }
  const list = $("#conversation-list");
  list.innerHTML = "";
  if (!items.length) {
    list.innerHTML = '<li class="muted">Aucune conversation.</li>';
    return;
  }
  items.forEach((conv) => {
    const li = document.createElement("li");
    li.className = conv.id === state.conversationId ? "active" : "";
    li.innerHTML = `<span class="title">${escapeHtml(conv.title)}</span>
                    <button class="del" title="Supprimer">×</button>`;
    li.querySelector(".title").onclick = () => openConversation(conv.id);
    li.querySelector(".del").onclick = async (event) => {
      event.stopPropagation();
      if (!confirm(`Supprimer « ${conv.title} » ?`)) return;
      await api(`/api/conversations/${conv.id}`, { method: "DELETE" });
      if (state.conversationId === conv.id) newConversation();
      loadConversations();
    };
    list.append(li);
  });
}

async function openConversation(id) {
  const data = await api(`/api/conversations/${id}`);
  state.conversationId = id;
  $("#messages").innerHTML = "";
  data.messages.forEach((m) => {
    if (m.role === "user") addUser(m.content);
    else {
      const provider = m.provider === "claude" ? "claude" : "kimi";
      addMessage(
        "assistant",
        { cls: provider, text: provider === "claude" ? "Claude" : "Kimi" },
        renderMarkdown(m.content)
      );
    }
  });
  $("#messages").scrollTop = $("#messages").scrollHeight;
  loadConversations();
}

function newConversation() {
  state.conversationId = null;
  $("#messages").innerHTML = `
    <div class="empty">
      <h1>Nouvelle conversation</h1>
      <p class="muted">Code &amp; technique → Claude · Discussion &amp; analyse → Kimi</p>
    </div>`;
  $("#route-hint").textContent = "";
  loadConversations();
}

/* --------------------------------------------------------------- status */

async function loadStatus() {
  const list = $("#status-list");
  let health;
  try {
    health = await api("/api/health");
  } catch (err) {
    list.innerHTML = `<li class="muted">Serveur injoignable</li>`;
    return;
  }
  const rows = [];
  health.providers.forEach((p) =>
    rows.push({ ok: p.ok, label: p.provider === "claude" ? "Claude CLI" : "Kimi API", detail: p.detail })
  );
  (health.skills || []).forEach((s) => rows.push({ ok: s.ok, label: `Skill ${s.skill}`, detail: s.detail }));
  const mem = health.memory || {};
  rows.push({
    ok: true,
    label: `Mémoire (${mem.backend || "?"})`,
    detail: `${mem.msgs || 0} messages · ${mem.embedded || 0} passages indexés`,
  });

  list.innerHTML = "";
  rows.forEach((r) => {
    const li = document.createElement("li");
    li.innerHTML = `<span class="dot ${r.ok ? "up" : "down"}"></span><span>${escapeHtml(r.label)}</span>`;
    li.title = r.detail || "";
    list.append(li);
  });
  $("#memory-backend").textContent = mem.rag_ready
    ? `RAG sémantique · ${mem.model}`
    : `Repli lexical (${mem.backend})`;
}

/* ----------------------------------------------------------------- gmail */

async function loadMail() {
  const list = $("#mail-list");
  list.innerHTML = '<li class="muted">Chargement…</li>';
  const params = new URLSearchParams({ limit: "15" });
  if ($("#mail-unread").checked) params.set("unread", "true");
  const query = $("#mail-search").value.trim();
  if (query) params.set("q", query);

  try {
    const data = await api(`/api/mail?${params}`);
    state.mails = data.mails;
    if (!data.mails.length) {
      list.innerHTML = '<li class="muted">Aucun message.</li>';
      return;
    }
    list.innerHTML = "";
    data.mails.forEach((mail, i) => {
      const li = document.createElement("li");
      li.className = mail.unread ? "unread" : "";
      li.innerHTML = `
        <div class="from">${escapeHtml(mail.from)}</div>
        <div class="subject">${escapeHtml(mail.subject)}</div>
        <div class="date">${escapeHtml(mail.date)}</div>`;
      li.onclick = () => {
        $$("#mail-list li").forEach((n) => n.classList.remove("active"));
        li.classList.add("active");
        showMail(i);
      };
      list.append(li);
    });
  } catch (err) {
    list.innerHTML = `<li class="muted">${escapeHtml(err.message)}</li>`;
  }
}

function showMail(index) {
  const mail = state.mails[index];
  if (!mail) return;
  const detail = $("#mail-detail");
  detail.classList.remove("muted");
  detail.innerHTML = `
    <h3>${escapeHtml(mail.subject)}</h3>
    <div class="meta">De ${escapeHtml(mail.from)} &lt;${escapeHtml(mail.from_email)}&gt;<br>
      À ${escapeHtml(mail.to)} · ${escapeHtml(mail.date)}</div>
    <pre>${escapeHtml(mail.body || mail.snippet || "(vide)")}</pre>`;
}

async function sendMail(form) {
  const data = Object.fromEntries(new FormData(form));
  const button = $("#compose-send");
  button.disabled = true;
  try {
    await api("/api/mail/send", { method: "POST", body: JSON.stringify(data) });
    notify(`Email envoyé à ${data.to}.`, "success", "Gmail");
    form.reset();
  } catch (err) {
    notify(err.message, "error", "Envoi impossible");
  } finally {
    button.disabled = false;
  }
}

/* ---------------------------------------------------------------- memory */

async function searchMemory() {
  const query = $("#memory-query").value.trim();
  const box = $("#memory-results");
  if (!query) return;
  box.innerHTML = '<p class="muted">Recherche…</p>';
  try {
    const data = await api(`/api/memory/search?q=${encodeURIComponent(query)}&k=10`);
    if (!data.results.length) {
      box.innerHTML = '<p class="muted">Aucun passage trouvé.</p>';
      return;
    }
    box.innerHTML = "";
    data.results.forEach((r) => {
      const el = document.createElement("div");
      el.className = "recall";
      el.innerHTML = `
        <div class="meta">
          <span>${escapeHtml(r.conversation_title)}</span>
          <span>${r.role === "user" ? "toi" : "assistant"}</span>
          <span>${escapeHtml(r.method)}</span>
          <span class="score">${r.score.toFixed(3)}</span>
        </div>
        <div>${escapeHtml(r.content)}</div>`;
      el.onclick = () => {
        switchView("chat");
        openConversation(r.conversation_id);
      };
      box.append(el);
    });
  } catch (err) {
    box.innerHTML = `<p class="muted">${escapeHtml(err.message)}</p>`;
  }
}

/* ------------------------------------------------------------------ views */

function switchView(name) {
  $$(".tab").forEach((t) => t.classList.toggle("active", t.dataset.view === name));
  $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${name}`));
  if (name === "mail" && !state.mails.length) loadMail();
}

/* ------------------------------------------------------------------- init */

function bind() {
  $("#composer").addEventListener("submit", (e) => {
    e.preventDefault();
    send();
  });

  const input = $("#input");
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send();
    }
  });
  input.addEventListener("input", () => {
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 220)}px`;
    clearTimeout(state.routeTimer);
    const text = input.value.trim();
    if (text.length < 6) {
      $("#route-hint").textContent = "";
      return;
    }
    state.routeTimer = setTimeout(async () => {
      try {
        const preview = await api(`/api/route?prompt=${encodeURIComponent(text.slice(0, 800))}`);
        $("#route-hint").textContent = preview.available
          ? `Sera routé vers ${preview.label} — ${preview.reason}`
          : preview.message;
      } catch {
        /* aperçu non bloquant */
      }
    }, 400);
  });

  $("#stop").onclick = () => {
    // Le flux serveur n'est pas interruptible côté provider : on ferme la socket,
    // la reconnexion automatique repart proprement.
    state.ws?.close();
    endStream();
  };

  $("#new-chat").onclick = newConversation;
  $$(".tab").forEach((t) => (t.onclick = () => switchView(t.dataset.view)));

  $("#mail-refresh").onclick = loadMail;
  $("#mail-unread").onchange = loadMail;
  $("#mail-search").addEventListener("keydown", (e) => e.key === "Enter" && loadMail());
  $("#mail-compose").onclick = () => $("#compose-dialog").showModal();
  $("#compose-form").addEventListener("submit", (e) => {
    if (e.submitter?.value !== "send") return;
    e.preventDefault();
    sendMail(e.target).then(() => $("#compose-dialog").close());
  });

  $("#memory-search").onclick = searchMemory;
  $("#memory-query").addEventListener("keydown", (e) => e.key === "Enter" && searchMemory());
}

bind();
connect();
loadQuotas();
loadConversations();
loadStatus();
setInterval(loadStatus, 60000);
