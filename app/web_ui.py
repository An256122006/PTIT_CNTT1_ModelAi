"""Self-contained, lightweight Web Chat UI served directly by the FastAPI Gateway."""

from __future__ import annotations

WEB_CHAT_HTML = r"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>TrongAn AI — Multi-Model Chat</title>
  <style>
    :root {
      --bg: #0b0f17;
      --surface: #111827;
      --surface-2: #172033;
      --border: rgba(255, 255, 255, 0.09);
      --border-focus: rgba(99, 102, 241, 0.65);
      --text: #eef2f7;
      --muted: #94a3b8;
      --accent: #6366f1;
      --accent-hover: #4f46e5;
      --green: #10b981;
      --amber: #f59e0b;
      --red: #ef4444;
      --user-bg: #1e293b;
      --code-bg: #070b12;
      --radius: 14px;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }

    html, body {
      height: 100%;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      font-size: 15px;
      line-height: 1.6;
      -webkit-font-smoothing: antialiased;
    }

    .app {
      display: flex;
      flex-direction: column;
      height: 100dvh;
      max-width: 960px;
      margin: 0 auto;
    }

    /* Header */
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 12px 16px;
      border-bottom: 1px solid var(--border);
      background: rgba(11, 15, 23, 0.92);
      backdrop-filter: blur(10px);
      flex-wrap: wrap;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 10px;
      font-weight: 700;
      font-size: 16px;
      letter-spacing: -0.01em;
    }

    .brand-dot {
      width: 10px;
      height: 10px;
      border-radius: 50%;
      background: var(--green);
      box-shadow: 0 0 10px rgba(16, 185, 129, 0.7);
      flex-shrink: 0;
    }

    .controls {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }

    select, button.ctrl-btn {
      background: var(--surface);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 7px 11px;
      font-size: 13px;
      outline: none;
      cursor: pointer;
      transition: border-color 0.15s, background 0.15s;
    }

    select { max-width: 270px; }
    select:hover, button.ctrl-btn:hover {
      border-color: rgba(255, 255, 255, 0.22);
      background: var(--surface-2);
    }

    /* Chat Area */
    main {
      flex: 1;
      overflow-y: auto;
      padding: 20px 16px 28px;
      display: flex;
      flex-direction: column;
      gap: 16px;
      scroll-behavior: smooth;
    }

    .empty-state {
      margin: auto;
      text-align: center;
      max-width: 560px;
      padding: 24px 12px;
    }

    .empty-state h1 {
      font-size: 24px;
      font-weight: 700;
      margin-bottom: 8px;
      background: linear-gradient(135deg, #fff 20%, #a5b4fc 100%);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
    }

    .empty-state p {
      color: var(--muted);
      font-size: 14px;
      margin-bottom: 20px;
    }

    .chips {
      display: flex;
      flex-wrap: wrap;
      justify-content: center;
      gap: 8px;
    }

    .chip {
      background: var(--surface);
      border: 1px solid var(--border);
      color: var(--text);
      padding: 8px 13px;
      border-radius: 999px;
      font-size: 13px;
      cursor: pointer;
      transition: background 0.15s, border-color 0.15s, transform 0.1s;
    }

    .chip:hover {
      background: var(--surface-2);
      border-color: var(--border-focus);
      transform: translateY(-1px);
    }

    .msg-row {
      display: flex;
      flex-direction: column;
      gap: 6px;
      max-width: 100%;
    }

    .msg-row.user { align-items: flex-end; }
    .msg-row.assistant { align-items: flex-start; }

    .bubble {
      padding: 12px 16px;
      border-radius: var(--radius);
      max-width: 88%;
      word-break: break-word;
      border: 1px solid var(--border);
    }

    .msg-row.user .bubble {
      background: var(--user-bg);
      border-bottom-right-radius: 4px;
      white-space: pre-wrap;
    }

    .msg-row.assistant .bubble {
      background: var(--surface);
      border-bottom-left-radius: 4px;
      width: min(100%, 820px);
    }

    .meta {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 12px;
      color: var(--muted);
      padding: 0 4px;
      flex-wrap: wrap;
    }

    .badge {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 2px 8px;
      border-radius: 999px;
      background: rgba(99, 102, 241, 0.14);
      color: #c7d2fe;
      font-size: 11px;
      font-weight: 500;
    }

    .badge.fallback {
      background: rgba(245, 158, 11, 0.16);
      color: #fde68a;
    }

    .copy-mini {
      background: transparent;
      border: none;
      color: var(--muted);
      cursor: pointer;
      font-size: 12px;
      padding: 2px 6px;
      border-radius: 6px;
    }
    .copy-mini:hover { color: var(--text); background: rgba(255,255,255,0.07); }

    /* Rendered Markdown inside Assistant Bubble */
    .md h1, .md h2, .md h3, .md h4 {
      margin: 12px 0 6px;
      font-weight: 700;
      color: #f8fafc;
      line-height: 1.35;
    }
    .md h1 { font-size: 18px; }
    .md h2 { font-size: 16.5px; }
    .md h3, .md h4 { font-size: 15.5px; color: #c7d2fe; }
    .md p { margin: 7px 0; }
    .md p:first-child, .md h1:first-child, .md h2:first-child, .md h3:first-child { margin-top: 0; }
    .md p:last-child { margin-bottom: 0; }
    .md ul, .md ol { margin: 6px 0 8px 22px; }
    .md li { margin: 4px 0; }
    .md strong { color: #ffffff; font-weight: 600; }
    .md code {
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 13px;
      background: rgba(255, 255, 255, 0.08);
      color: #fde68a;
      padding: 1px 5px;
      border-radius: 5px;
    }
    .code-wrap {
      margin: 10px 0;
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
      background: var(--code-bg);
    }
    .code-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 6px 12px;
      background: rgba(255, 255, 255, 0.04);
      border-bottom: 1px solid var(--border);
      font-size: 12px;
      color: var(--muted);
    }
    .code-wrap pre {
      padding: 12px;
      overflow-x: auto;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 13px;
      line-height: 1.5;
      color: #e2e8f0;
    }
    .code-wrap pre code { background: none; color: inherit; padding: 0; }

    .md table {
      width: 100%;
      border-collapse: collapse;
      margin: 10px 0;
      font-size: 13.5px;
      display: block;
      overflow-x: auto;
    }
    .md th, .md td {
      border: 1px solid var(--border);
      padding: 6px 10px;
      text-align: left;
    }
    .md th { background: rgba(255, 255, 255, 0.05); font-weight: 600; }

    .typing {
      display: inline-flex;
      gap: 4px;
      align-items: center;
      padding: 4px 0;
    }
    .typing span {
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: var(--muted);
      animation: bounce 1.2s infinite ease-in-out;
    }
    .typing span:nth-child(2) { animation-delay: 0.15s; }
    .typing span:nth-child(3) { animation-delay: 0.3s; }
    @keyframes bounce {
      0%, 80%, 100% { transform: scale(0.6); opacity: 0.4; }
      40% { transform: scale(1); opacity: 1; }
    }

    /* Composer */
    footer {
      padding: 12px 16px 16px;
      border-top: 1px solid var(--border);
      background: rgba(11, 15, 23, 0.96);
    }

    .composer {
      display: flex;
      align-items: flex-end;
      gap: 10px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 10px 12px;
      transition: border-color 0.15s;
    }

    .composer:focus-within { border-color: var(--border-focus); }

    textarea {
      flex: 1;
      background: transparent;
      border: none;
      color: var(--text);
      font-family: inherit;
      font-size: 15px;
      line-height: 1.5;
      resize: none;
      outline: none;
      max-height: 180px;
      min-height: 24px;
    }

    textarea::placeholder { color: var(--muted); }

    .send-btn {
      background: var(--accent);
      color: #fff;
      border: none;
      border-radius: 11px;
      padding: 9px 16px;
      font-weight: 600;
      font-size: 14px;
      cursor: pointer;
      transition: background 0.15s, opacity 0.15s;
      flex-shrink: 0;
    }
    .send-btn:hover { background: var(--accent-hover); }
    .send-btn.stop { background: var(--red); }
    .send-btn:disabled { opacity: 0.5; cursor: not-allowed; }

    .foot-note {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-top: 8px;
      font-size: 12px;
      color: var(--muted);
      gap: 8px;
      flex-wrap: wrap;
    }

    .foot-note a { color: #a5b4fc; text-decoration: none; }
    .foot-note a:hover { text-decoration: underline; }

    .key-bar {
      display: none;
      padding: 10px 16px;
      background: rgba(245, 158, 11, 0.12);
      border-bottom: 1px solid rgba(245, 158, 11, 0.3);
      align-items: center;
      gap: 8px;
      font-size: 13px;
      flex-wrap: wrap;
    }
    .key-bar.show { display: flex; }
    .key-bar input {
      flex: 1;
      min-width: 200px;
      background: var(--surface);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 6px 10px;
      font-size: 13px;
    }

    @media (max-width: 600px) {
      .bubble { max-width: 96%; }
      select { max-width: 190px; }
    }
  </style>
</head>
<body>
  <div class="app">
    <header>
      <div class="brand">
        <span class="brand-dot" id="statusDot"></span>
        <span>TrongAn AI</span>
      </div>
      <div class="controls">
        <select id="modelSelect" title="Chọn model (xếp từ nhanh đến chậm)">
          <option value="1">#1 Mặc định (nhanh nhất)</option>
        </select>
        <button class="ctrl-btn" id="newChatBtn" title="Bắt đầu cuộc trò chuyện mới">+ Mới</button>
        <button class="ctrl-btn" id="keyBtn" title="Cài đặt API Key (nếu bật bảo mật)">Key</button>
      </div>
    </header>

    <div class="key-bar" id="keyBar">
      <span>API Key:</span>
      <input type="password" id="apiKeyInput" placeholder="Để trống nếu đang mở tự do, hoặc nhập sk-..." />
      <button class="ctrl-btn" id="saveKeyBtn">Lưu</button>
    </div>

    <main id="chat">
      <div class="empty-state" id="emptyState">
        <h1>Hỏi đáp AI đa model</h1>
        <p>Gõ tiếng Việt tự nhiên, không cần mã hóa ký tự. Tự động chuyển model kế tiếp nếu quá tải hoặc hết token mà vẫn giữ trọn ngữ cảnh.</p>
        <div class="chips">
          <button class="chip" data-q="So sánh nhanh Docker và máy ảo VM trong 3 ý.">So sánh Docker và VM</button>
          <button class="chip" data-q="Viết hàm binary search bằng Python kèm giải thích ngắn.">Viết code Python</button>
          <button class="chip" data-q="Giải thích REST API là gì cho người mới bắt đầu.">REST API là gì?</button>
          <button class="chip" data-q="Cho mình 5 câu lệnh Git hay dùng nhất hằng ngày.">5 lệnh Git hay dùng</button>
        </div>
      </div>
    </main>

    <footer>
      <div class="composer">
        <textarea id="input" rows="1" placeholder="Nhập câu hỏi của bạn... (Enter để gửi, Shift+Enter xuống dòng)"></textarea>
        <button class="send-btn" id="sendBtn">Gửi</button>
      </div>
      <div class="foot-note">
        <span id="sessionInfo">Ngữ cảnh: tự động lưu theo phiên</span>
        <span>
          <a href="/docs" target="_blank">API Docs</a> ·
          <a href="/m" target="_blank">Danh sách model</a> ·
          <a href="/health" target="_blank">Health</a>
        </span>
      </div>
    </footer>
  </div>

  <script>
    const chatEl = document.getElementById("chat");
    const emptyEl = document.getElementById("emptyState");
    const inputEl = document.getElementById("input");
    const sendBtn = document.getElementById("sendBtn");
    const modelSelect = document.getElementById("modelSelect");
    const newChatBtn = document.getElementById("newChatBtn");
    const keyBtn = document.getElementById("keyBtn");
    const keyBar = document.getElementById("keyBar");
    const apiKeyInput = document.getElementById("apiKeyInput");
    const saveKeyBtn = document.getElementById("saveKeyBtn");
    const statusDot = document.getElementById("statusDot");

    let sid = localStorage.getItem("ai_sid") || ("web_" + Math.random().toString(36).slice(2, 10));
    localStorage.setItem("ai_sid", sid);
    let apiKey = localStorage.getItem("ai_api_key") || "";
    apiKeyInput.value = apiKey;
    let abortCtrl = null;

    function authHeaders() {
      const h = {};
      if (apiKey.trim()) h["X-API-Key"] = apiKey.trim();
      return h;
    }

    function escapeHtml(str) {
      return str
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
    }

    function renderInline(text) {
      let s = escapeHtml(text);
      s = s.replace(/`([^`\n]+)`/g, "<code>$1</code>");
      s = s.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
      s = s.replace(/__(.+?)__/g, "<strong>$1</strong>");
      s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener" style="color:#93c5fd">$1</a>');
      return s;
    }

    function renderMarkdown(raw) {
      const text = (raw || "").replace(/\r\n/g, "\n");
      const lines = text.split("\n");
      let html = "";
      let inCode = false;
      let codeLang = "";
      let codeBuf = [];
      let listType = null;

      function closeList() {
        if (listType) { html += `</${listType}>`; listType = null; }
      }

      for (let i = 0; i < lines.length; i++) {
        const line = lines[i];
        const trimmed = line.trim();

        if (trimmed.startsWith("```")) {
          closeList();
          if (!inCode) {
            inCode = true;
            codeLang = trimmed.slice(3).trim();
            codeBuf = [];
          } else {
            const codeEsc = escapeHtml(codeBuf.join("\n"));
            const langLabel = escapeHtml(codeLang || "code");
            html += `<div class="code-wrap"><div class="code-head"><span>${langLabel}</span><button class="copy-mini" onclick="copyCode(this)">Copy</button></div><pre><code>${codeEsc}</code></pre></div>`;
            inCode = false;
            codeLang = "";
            codeBuf = [];
          }
          continue;
        }

        if (inCode) {
          codeBuf.push(line);
          continue;
        }

        // Table block
        if (line.includes("|") && i + 1 < lines.length && /^\s*\|?(\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$/.test(lines[i + 1])) {
          closeList();
          const headers = line.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map(c => c.trim());
          html += "<table><thead><tr>" + headers.map(h => `<th>${renderInline(h)}</th>`).join("") + "</tr></thead><tbody>";
          i += 2;
          while (i < lines.length && lines[i].includes("|") && lines[i].trim()) {
            const cells = lines[i].trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map(c => c.trim());
            html += "<tr>" + cells.map(c => `<td>${renderInline(c)}</td>`).join("") + "</tr>";
            i++;
          }
          html += "</tbody></table>";
          i--;
          continue;
        }

        const heading = line.match(/^\s{0,3}(#{1,4})\s+(.*)$/);
        if (heading) {
          closeList();
          const lvl = heading[1].length;
          html += `<h${lvl}>${renderInline(heading[2])}</h${lvl}>`;
          continue;
        }

        const ul = line.match(/^\s*[-*+]\s+(.*)$/);
        if (ul) {
          if (listType !== "ul") { closeList(); html += "<ul>"; listType = "ul"; }
          html += `<li>${renderInline(ul[1])}</li>`;
          continue;
        }

        const ol = line.match(/^\s*\d+\.\s+(.*)$/);
        if (ol) {
          if (listType !== "ol") { closeList(); html += "<ol>"; listType = "ol"; }
          html += `<li>${renderInline(ol[1])}</li>`;
          continue;
        }

        if (!trimmed) {
          closeList();
          continue;
        }

        closeList();
        html += `<p>${renderInline(line)}</p>`;
      }

      if (inCode) {
        const codeEsc = escapeHtml(codeBuf.join("\n"));
        html += `<div class="code-wrap"><div class="code-head"><span>${escapeHtml(codeLang || "code")}</span></div><pre><code>${codeEsc}</code></pre></div>`;
      }
      closeList();
      return html || "<p></p>";
    }

    window.copyCode = function(btn) {
      const code = btn.closest(".code-wrap").querySelector("code").innerText;
      navigator.clipboard.writeText(code).then(() => {
        btn.textContent = "Đã copy!";
        setTimeout(() => btn.textContent = "Copy", 1200);
      });
    };

    async function loadModels() {
      try {
        const res = await fetch("/v1/models", { headers: authHeaders() });
        if (res.status === 401) {
          keyBar.classList.add("show");
          return;
        }
        if (!res.ok) return;
        const json = await res.json();
        const ranked = (json.data || []).filter(m => m.rank && m.tier !== "specialized");
        if (!ranked.length) return;
        modelSelect.innerHTML = "";
        ranked.forEach(m => {
          const opt = document.createElement("option");
          opt.value = m.id;
          const shortAlias = (m.aliases || []).filter(a => a !== String(m.rank))[0];
          const labelAlias = shortAlias ? ` (${shortAlias})` : "";
          opt.textContent = `#${m.rank} ${m.id}${labelAlias}`;
          modelSelect.appendChild(opt);
        });
        statusDot.style.background = "var(--green)";
      } catch {
        statusDot.style.background = "var(--amber)";
      }
    }

    function appendMessage(role, initialText = "") {
      if (emptyEl) emptyEl.style.display = "none";
      const row = document.createElement("div");
      row.className = `msg-row ${role}`;

      const bubble = document.createElement("div");
      bubble.className = role === "assistant" ? "bubble md" : "bubble";
      if (role === "user") {
        bubble.textContent = initialText;
      } else {
        bubble.innerHTML = '<div class="typing"><span></span><span></span><span></span></div>';
      }
      row.appendChild(bubble);

      const meta = document.createElement("div");
      meta.className = "meta";
      row.appendChild(meta);

      chatEl.appendChild(row);
      chatEl.scrollTop = chatEl.scrollHeight;
      return { row, bubble, meta };
    }

    async function sendMessage(text) {
      const q = (text || "").trim();
      if (!q || abortCtrl) return;

      appendMessage("user", q);
      inputEl.value = "";
      autoResize();

      const { bubble, meta } = appendMessage("assistant");
      abortCtrl = new AbortController();
      sendBtn.textContent = "Dừng";
      sendBtn.classList.add("stop");

      const model = modelSelect.value || "1";
      const url = `/q/${encodeURIComponent(model)}?stream=1&fmt=md&sid=${encodeURIComponent(sid)}`;
      const t0 = performance.now();
      let fullText = "";

      try {
        const res = await fetch(url, {
          method: "POST",
          headers: authHeaders(),
          body: q,
          signal: abortCtrl.signal,
        });

        if (res.status === 401) {
          keyBar.classList.add("show");
          bubble.innerHTML = "<p>Server đang bật bảo mật API Key. Hãy nhập API Key ở thanh phía trên rồi thử lại.</p>";
          return;
        }

        if (!res.ok) {
          const errText = await res.text();
          let msg = errText;
          try { msg = JSON.parse(errText).error.message || errText; } catch {}
          bubble.innerHTML = `<p style="color:#fca5a5">Lỗi (${res.status}): ${escapeHtml(msg)}</p>`;
          return;
        }

        const usedModel = res.headers.get("X-Model-Used") || model;
        const fallbackFrom = res.headers.get("X-Fallback-From");

        const reader = res.body.getReader();
        const decoder = new TextDecoder("utf-8");
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          fullText += decoder.decode(value, { stream: true });
          bubble.innerHTML = renderMarkdown(fullText);
          chatEl.scrollTop = chatEl.scrollHeight;
        }
        fullText += decoder.decode();
        bubble.innerHTML = renderMarkdown(fullText.trim() || "(Không có nội dung)");

        const elapsed = ((performance.now() - t0) / 1000).toFixed(2);
        let metaHtml = `<span class="badge">${escapeHtml(usedModel)}</span><span>${elapsed}s</span>`;
        if (fallbackFrom) {
          metaHtml += `<span class="badge fallback">fallback từ ${escapeHtml(fallbackFrom)}</span>`;
        }
        const copyBtn = document.createElement("button");
        copyBtn.className = "copy-mini";
        copyBtn.textContent = "Copy";
        copyBtn.onclick = () => {
          navigator.clipboard.writeText(fullText.trim()).then(() => {
            copyBtn.textContent = "Đã copy!";
            setTimeout(() => copyBtn.textContent = "Copy", 1200);
          });
        };
        meta.innerHTML = metaHtml;
        meta.appendChild(copyBtn);
      } catch (err) {
        if (err.name === "AbortError") {
          if (!fullText) bubble.innerHTML = '<p style="color:var(--muted)">Đã dừng.</p>';
        } else {
          bubble.innerHTML = `<p style="color:#fca5a5">Lỗi kết nối: ${escapeHtml(err.message)}</p>`;
        }
      } finally {
        abortCtrl = null;
        sendBtn.textContent = "Gửi";
        sendBtn.classList.remove("stop");
        chatEl.scrollTop = chatEl.scrollHeight;
        inputEl.focus();
      }
    }

    function autoResize() {
      inputEl.style.height = "auto";
      inputEl.style.height = Math.min(inputEl.scrollHeight, 180) + "px";
    }

    inputEl.addEventListener("input", autoResize);
    inputEl.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendMessage(inputEl.value);
      }
    });

    sendBtn.addEventListener("click", () => {
      if (abortCtrl) {
        abortCtrl.abort();
      } else {
        sendMessage(inputEl.value);
      }
    });

    document.querySelectorAll(".chip").forEach((btn) => {
      btn.addEventListener("click", () => sendMessage(btn.dataset.q));
    });

    newChatBtn.addEventListener("click", async () => {
      if (abortCtrl) abortCtrl.abort();
      try { await fetch(`/q/session/${encodeURIComponent(sid)}`, { method: "DELETE", headers: authHeaders() }); } catch {}
      sid = "web_" + Math.random().toString(36).slice(2, 10);
      localStorage.setItem("ai_sid", sid);
      chatEl.querySelectorAll(".msg-row").forEach(el => el.remove());
      if (emptyEl) emptyEl.style.display = "block";
      inputEl.focus();
    });

    keyBtn.addEventListener("click", () => keyBar.classList.toggle("show"));
    saveKeyBtn.addEventListener("click", () => {
      apiKey = apiKeyInput.value.trim();
      localStorage.setItem("ai_api_key", apiKey);
      keyBar.classList.remove("show");
      loadModels();
    });

    loadModels();
    inputEl.focus();
  </script>
</body>
</html>
"""
