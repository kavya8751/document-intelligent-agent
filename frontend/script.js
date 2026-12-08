/* Intelligent Document Intelligence Agent - Frontend Controller */

const state = {
  documents: [],
  activeDocId: null,
  activeDoc: null,
  pollTimer: null,
  maxFileSizeMb: 25,
};

const els = {
  engineText: document.getElementById("engineText"),
  maxSizeLabel: document.getElementById("maxSizeLabel"),
  themeToggle: document.getElementById("themeToggle"),
  mobileChatToggle: document.getElementById("mobileChatToggle"),
  chatPanel: document.getElementById("chatPanel"),
  dropZone: document.getElementById("dropZone"),
  fileInput: document.getElementById("fileInput"),
  uploadProgressBox: document.getElementById("uploadProgressBox"),
  uploadProgressLabel: document.getElementById("uploadProgressLabel"),
  uploadProgressPct: document.getElementById("uploadProgressPct"),
  uploadProgressFill: document.getElementById("uploadProgressFill"),
  documentList: document.getElementById("documentList"),
  docCountBadge: document.getElementById("docCountBadge"),
  emptyWorkspace: document.getElementById("emptyWorkspace"),
  activeWorkspace: document.getElementById("activeWorkspace"),
  activeFileBadge: document.getElementById("activeFileBadge"),
  activeDocTitle: document.getElementById("activeDocTitle"),
  activeDocMeta: document.getElementById("activeDocMeta"),
  deleteActiveBtn: document.getElementById("deleteActiveBtn"),
  processingBanner: document.getElementById("processingBanner"),
  processingMsg: document.getElementById("processingMsg"),
  processingPct: document.getElementById("processingPct"),
  processingFill: document.getElementById("processingFill"),
  errorBanner: document.getElementById("errorBanner"),
  shortSummaryText: document.getElementById("shortSummaryText"),
  detailedSummaryText: document.getElementById("detailedSummaryText"),
  summaryTopicsChips: document.getElementById("summaryTopicsChips"),
  summaryKeywordsChips: document.getElementById("summaryKeywordsChips"),
  infoTitle: document.getElementById("infoTitle"),
  infoAuthor: document.getElementById("infoAuthor"),
  infoDate: document.getElementById("infoDate"),
  infoTopics: document.getElementById("infoTopics"),
  infoKeywords: document.getElementById("infoKeywords"),
  entitiesTableBody: document.getElementById("entitiesTableBody"),
  numbersTableBody: document.getElementById("numbersTableBody"),
  factsList: document.getElementById("factsList"),
  analysisKeyPoints: document.getElementById("analysisKeyPoints"),
  analysisMainIdeas: document.getElementById("analysisMainIdeas"),
  analysisFindings: document.getElementById("analysisFindings"),
  analysisStructure: document.getElementById("analysisStructure"),
  prosConsBadge: document.getElementById("prosConsBadge"),
  prosConsContainer: document.getElementById("prosConsContainer"),
  analysisConclusions: document.getElementById("analysisConclusions"),
  searchForm: document.getElementById("searchForm"),
  searchInput: document.getElementById("searchInput"),
  searchScope: document.getElementById("searchScope"),
  searchTopK: document.getElementById("searchTopK"),
  searchResults: document.getElementById("searchResults"),
  pageFilterSelect: document.getElementById("pageFilterSelect"),
  textFilterInput: document.getElementById("textFilterInput"),
  extractedTextViewer: document.getElementById("extractedTextViewer"),
  chatDocLabel: document.getElementById("chatDocLabel"),
  clearChatBtn: document.getElementById("clearChatBtn"),
  starterPrompts: document.getElementById("starterPrompts"),
  chatMessages: document.getElementById("chatMessages"),
  chatForm: document.getElementById("chatForm"),
  chatInput: document.getElementById("chatInput"),
  chatSendBtn: document.getElementById("chatSendBtn"),
  toastContainer: document.getElementById("toastContainer"),
};

/* ---------- Utilities ---------- */

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text == null ? "" : String(text);
  return div.innerHTML;
}

function formatBytes(bytes) {
  if (!bytes) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  const idx = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)));
  return `${(bytes / Math.pow(1024, idx)).toFixed(idx === 0 ? 0 : 1)} ${units[idx]}`;
}

function showToast(message, type = "success") {
  const toast = document.createElement("div");
  toast.className = `toast ${type}`;
  toast.textContent = message;
  els.toastContainer.appendChild(toast);
  setTimeout(() => toast.remove(), 4500);
}

async function apiJson(url, options = {}) {
  const resp = await fetch(url, options);
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.detail || data.error || `Request failed (${resp.status})`);
  }
  return data;
}

/* ---------- Initialization & Theme ---------- */

function initTheme() {
  const saved = localStorage.getItem("dia-theme") || "dark";
  document.documentElement.setAttribute("data-theme", saved);
  els.themeToggle.addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("dia-theme", next);
  });
}

async function loadHealth() {
  try {
    const data = await apiJson("/api/health");
    state.maxFileSizeMb = data.max_file_size_mb || 25;
    els.maxSizeLabel.textContent = state.maxFileSizeMb;
    els.engineText.textContent = `${data.llm_provider.toUpperCase()} • ${data.embedding_backend}`;
  } catch {
    els.engineText.textContent = "Backend unreachable";
  }
}

/* ---------- Upload Handling ---------- */

function validateFilesClient(files) {
  const allowed = [".pdf", ".docx", ".txt"];
  const valid = [];
  for (const file of files) {
    const ext = "." + (file.name.split(".").pop() || "").toLowerCase();
    if (!allowed.includes(ext)) {
      showToast(`Skipped "${file.name}": only PDF, DOCX, and TXT are allowed.`, "error");
      continue;
    }
    if (file.size === 0) {
      showToast(`Skipped "${file.name}": file is empty.`, "error");
      continue;
    }
    if (file.size > state.maxFileSizeMb * 1024 * 1024) {
      showToast(`Skipped "${file.name}": exceeds ${state.maxFileSizeMb} MB limit.`, "error");
      continue;
    }
    valid.push(file);
  }
  return valid;
}

function uploadFiles(fileList) {
  const files = validateFilesClient(Array.from(fileList));
  if (!files.length) return;

  const formData = new FormData();
  files.forEach((f) => formData.append("files", f));

  els.uploadProgressBox.classList.remove("hidden");
  els.uploadProgressLabel.textContent = `Uploading ${files.length} file(s)...`;
  els.uploadProgressPct.textContent = "0%";
  els.uploadProgressFill.style.width = "0%";

  const xhr = new XMLHttpRequest();
  xhr.open("POST", "/api/upload");

  xhr.upload.onprogress = (evt) => {
    if (evt.lengthComputable) {
      const pct = Math.round((evt.loaded / evt.total) * 100);
      els.uploadProgressPct.textContent = `${pct}%`;
      els.uploadProgressFill.style.width = `${pct}%`;
    }
  };

  xhr.onload = async () => {
    els.uploadProgressBox.classList.add("hidden");
    els.fileInput.value = "";
    let payload = {};
    try {
      payload = JSON.parse(xhr.responseText || "{}");
    } catch {
      payload = {};
    }

    if (Array.isArray(payload.errors)) {
      payload.errors.forEach((e) => showToast(`${e.filename}: ${e.error}`, "error"));
    }

    if (xhr.status >= 200 && xhr.status < 300 && Array.isArray(payload.uploaded) && payload.uploaded.length) {
      showToast(`Uploaded ${payload.uploaded.length} document(s). Analysis started!`);
      await refreshDocumentList();
      await selectDocument(payload.uploaded[0].id);
      startPolling();
    } else if (!payload.errors?.length) {
      showToast(payload.detail || "Upload failed.", "error");
    }
  };

  xhr.onerror = () => {
    els.uploadProgressBox.classList.add("hidden");
    showToast("Network error while uploading files.", "error");
  };

  xhr.send(formData);
}

/* ---------- Document List & Polling ---------- */

async function refreshDocumentList() {
  try {
    const data = await apiJson("/api/documents");
    state.documents = data.documents || [];
    renderDocumentList();
  } catch (err) {
    showToast(err.message, "error");
  }
}

function renderDocumentList() {
  els.docCountBadge.textContent = state.documents.length;
  if (!state.documents.length) {
    els.documentList.innerHTML = `<div class="empty-list">No documents uploaded yet.</div>`;
    return;
  }

  els.documentList.innerHTML = state.documents
    .map((doc) => {
      const isActive = doc.id === state.activeDocId;
      const statusClass =
        doc.status === "completed"
          ? "status-completed"
          : doc.status === "failed"
          ? "status-failed"
          : "status-processing";
      const statusText = doc.status === "completed" ? "Ready" : doc.status === "failed" ? "Failed" : `${doc.progress}%`;
      return `
        <div class="doc-item ${isActive ? "active" : ""}" data-doc-id="${doc.id}">
          <div class="doc-item-top">
            <span class="doc-item-name">${escapeHtml(doc.filename)}</span>
            <button class="doc-delete-mini" data-delete-id="${doc.id}" title="Delete document" aria-label="Delete ${escapeHtml(doc.filename)}">&times;</button>
          </div>
          <div class="doc-item-sub">
            <span class="type-badge">${escapeHtml(doc.file_type)}</span>
            <span>${formatBytes(doc.file_size)}</span>
            ${doc.page_count ? `<span>${doc.page_count} pg</span>` : ""}
            <span class="status-pill ${statusClass}">${escapeHtml(statusText)}</span>
          </div>
        </div>
      `;
    })
    .join("");

  els.documentList.querySelectorAll(".doc-item").forEach((item) => {
    item.addEventListener("click", (e) => {
      if (e.target.closest("[data-delete-id]")) return;
      selectDocument(item.dataset.docId);
    });
  });

  els.documentList.querySelectorAll("[data-delete-id]").forEach((btn) => {
    btn.addEventListener("click", async (e) => {
      e.stopPropagation();
      await deleteDocument(btn.dataset.deleteId);
    });
  });
}

function startPolling() {
  if (state.pollTimer) return;
  state.pollTimer = setInterval(async () => {
    await refreshDocumentList();
    if (state.activeDocId) {
      const summaryEntry = state.documents.find((d) => d.id === state.activeDocId);
      if (summaryEntry) {
        const shouldReloadFull =
          !state.activeDoc ||
          state.activeDoc.status !== summaryEntry.status ||
          state.activeDoc.progress !== summaryEntry.progress;
        if (shouldReloadFull) {
          await loadDocumentDetail(state.activeDocId);
        }
      }
    }
    const stillProcessing = state.documents.some(
      (d) => d.status !== "completed" && d.status !== "failed"
    );
    if (!stillProcessing) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
    }
  }, 1300);
}

/* ---------- Document Selection & Rendering ---------- */

async function selectDocument(docId) {
  state.activeDocId = docId;
  renderDocumentList();
  await loadDocumentDetail(docId);
  await loadChatHistory(docId);
}

async function loadDocumentDetail(docId) {
  try {
    const data = await apiJson(`/api/documents/${docId}`);
    if (state.activeDocId !== docId) return;
    state.activeDoc = data.document;
    renderActiveWorkspace();
  } catch (err) {
    showToast(err.message, "error");
  }
}

async function deleteDocument(docId) {
  if (!confirm("Delete this document and all extracted data, embeddings, and chat history?")) {
    return;
  }
  try {
    await apiJson(`/api/documents/${docId}`, { method: "DELETE" });
    showToast("Document deleted.");
    if (state.activeDocId === docId) {
      state.activeDocId = null;
      state.activeDoc = null;
      els.activeWorkspace.classList.add("hidden");
      els.emptyWorkspace.classList.remove("hidden");
      resetChatUI();
    }
    await refreshDocumentList();
  } catch (err) {
    showToast(err.message, "error");
  }
}

function renderActiveWorkspace() {
  const doc = state.activeDoc;
  if (!doc) return;

  els.emptyWorkspace.classList.add("hidden");
  els.activeWorkspace.classList.remove("hidden");

  els.activeFileBadge.textContent = doc.file_type;
  els.activeDocTitle.textContent = doc.filename;
  els.activeDocMeta.innerHTML = [
    `<span>Size: ${formatBytes(doc.file_size)}</span>`,
    `<span>Pages: ${doc.page_count || "—"}</span>`,
    `<span>Words: ${(doc.word_count || 0).toLocaleString()}</span>`,
    `<span>Chunks: ${doc.chunk_count || 0}</span>`,
    `<span>AI: ${escapeHtml(doc.ai_mode || "local-nlp")}</span>`,
  ].join("");

  if (doc.status === "failed") {
    els.processingBanner.classList.add("hidden");
    els.errorBanner.classList.remove("hidden");
    els.errorBanner.textContent = doc.error_message || "Document processing failed.";
    updateChatAvailability(false, doc.filename);
    return;
  }

  els.errorBanner.classList.add("hidden");

  if (doc.status !== "completed") {
    els.processingBanner.classList.remove("hidden");
    els.processingMsg.textContent = doc.status_message || "Processing...";
    els.processingPct.textContent = `${doc.progress || 0}%`;
    els.processingFill.style.width = `${doc.progress || 0}%`;
    startPolling();
    updateChatAvailability(false, doc.filename);
  } else {
    els.processingBanner.classList.add("hidden");
    updateChatAvailability(true, doc.filename);
  }

  renderSummaries(doc);
  renderExtractedInfo(doc);
  renderAnalysis(doc);
  renderExtractedText(doc);
}

function renderChips(container, items) {
  if (!items || !items.length) {
    container.innerHTML = `<span class="chip">None identified</span>`;
    return;
  }
  container.innerHTML = items.map((item) => `<span class="chip">${escapeHtml(item)}</span>`).join("");
}

function renderList(container, items, emptyText = "No items identified.") {
  if (!items || !items.length) {
    container.innerHTML = `<li>${escapeHtml(emptyText)}</li>`;
    return;
  }
  container.innerHTML = items.map((item) => `<li>${escapeHtml(item)}</li>`).join("");
}

function renderSummaries(doc) {
  els.shortSummaryText.textContent = doc.short_summary || "Pending...";
  const paras = (doc.detailed_summary || "Pending...")
    .split(/\n{2,}/)
    .filter((p) => p.trim());
  els.detailedSummaryText.innerHTML = paras.map((p) => `<p>${escapeHtml(p)}</p>`).join("");

  const info = doc.extracted_info || {};
  renderChips(els.summaryTopicsChips, info.main_topics || []);
  renderChips(els.summaryKeywordsChips, info.keywords || []);
}

function renderExtractedInfo(doc) {
  const info = doc.extracted_info || {};
  els.infoTitle.textContent = info.title || doc.filename;
  els.infoAuthor.textContent = info.author || "Not specified";
  els.infoDate.textContent = info.date || "Not specified";
  els.infoTopics.textContent = (info.main_topics || []).join(", ") || "—";
  els.infoKeywords.textContent = (info.keywords || []).join(", ") || "—";

  const entities = info.names_and_organizations || [];
  els.entitiesTableBody.innerHTML = entities.length
    ? entities
        .map(
          (e) => `
          <tr>
            <td><strong>${escapeHtml(e.name)}</strong></td>
            <td><span class="chip">${escapeHtml(e.type || "Entity")}</span></td>
            <td>${escapeHtml(e.mentions || "—")}</td>
          </tr>`
        )
        .join("")
    : `<tr><td colspan="3">No prominent names or organizations extracted.</td></tr>`;

  const numbers = info.dates_and_numbers || [];
  els.numbersTableBody.innerHTML = numbers.length
    ? numbers
        .map(
          (n) => `
          <tr>
            <td><strong>${escapeHtml(n.value)}</strong></td>
            <td><span class="chip">${escapeHtml(n.category || "Metric")}</span></td>
            <td>${escapeHtml(n.context || "—")}</td>
          </tr>`
        )
        .join("")
    : `<tr><td colspan="3">No dates or quantitative metrics extracted.</td></tr>`;

  renderList(els.factsList, info.key_facts_and_conclusions, "No key facts extracted.");
}

function renderAnalysis(doc) {
  const analysis = doc.analysis || {};
  renderList(els.analysisKeyPoints, analysis.key_points);
  renderList(els.analysisMainIdeas, analysis.main_ideas);
  renderList(els.analysisFindings, analysis.important_findings);
  renderList(els.analysisStructure, analysis.document_structure);
  renderList(els.analysisConclusions, analysis.conclusions);

  const prosCons = analysis.advantages_and_disadvantages || {};
  if (!prosCons.applicable || (!prosCons.advantages?.length && !prosCons.disadvantages?.length)) {
    els.prosConsBadge.textContent = "Not Applicable";
    els.prosConsContainer.innerHTML = `<p class="muted-caption">This document does not explicitly compare advantages and disadvantages.</p>`;
  } else {
    els.prosConsBadge.textContent = "Detected";
    const advHtml = (prosCons.advantages || []).map((a) => `<li>${escapeHtml(a)}</li>`).join("") || "<li>None explicitly listed.</li>";
    const disHtml = (prosCons.disadvantages || []).map((d) => `<li>${escapeHtml(d)}</li>`).join("") || "<li>None explicitly listed.</li>";
    els.prosConsContainer.innerHTML = `
      <div class="pros-cons-split">
        <div class="pros-box">
          <h4>Advantages / Strengths</h4>
          <ul class="bullet-list">${advHtml}</ul>
        </div>
        <div class="cons-box">
          <h4>Disadvantages / Limitations</h4>
          <ul class="bullet-list">${disHtml}</ul>
        </div>
      </div>
    `;
  }
}

function renderExtractedText(doc) {
  const pages = doc.pages || [];
  const prevPage = els.pageFilterSelect.value;
  els.pageFilterSelect.innerHTML = `<option value="all">All Pages (${pages.length})</option>` +
    pages.map((p) => `<option value="${p.page_number}">Page ${p.page_number}</option>`).join("");
  if (Array.from(els.pageFilterSelect.options).some((o) => o.value === prevPage)) {
    els.pageFilterSelect.value = prevPage;
  }
  updateTextViewer();
}

function updateTextViewer() {
  const doc = state.activeDoc;
  if (!doc) return;
  const pages = doc.pages || [];
  const selectedPage = els.pageFilterSelect.value;
  const filter = els.textFilterInput.value.trim().toLowerCase();

  const filteredPages = selectedPage === "all"
    ? pages
    : pages.filter((p) => String(p.page_number) === selectedPage);

  if (!filteredPages.length) {
    els.extractedTextViewer.textContent = doc.extracted_text || "No text available.";
    return;
  }

  const htmlParts = filteredPages.map((p) => {
    let content = p.text || "";
    if (filter) {
      const matchingLines = content
        .split("\n")
        .filter((line) => line.toLowerCase().includes(filter));
      content = matchingLines.join("\n");
    }
    if (!content) return "";
    return `<span class="page-divider">Page ${p.page_number}${p.section_hint ? ` • ${escapeHtml(p.section_hint)}` : ""}</span>\n${escapeHtml(content)}`;
  }).filter(Boolean);

  els.extractedTextViewer.innerHTML = htmlParts.join("\n\n") || "No matching text found for your filter.";
}

/* ---------- Semantic Search ---------- */

function highlightQueryTerms(text, query) {
  let safe = escapeHtml(text);
  const terms = query
    .split(/\s+/)
    .map((t) => t.replace(/[^a-zA-Z0-9]/g, ""))
    .filter((t) => t.length >= 3);
  if (!terms.length) return safe;
  const regex = new RegExp(`(${terms.join("|")})`, "gi");
  return safe.replace(regex, "<mark>$1</mark>");
}

async function runSemanticSearch(e) {
  e.preventDefault();
  const query = els.searchInput.value.trim();
  if (!query) return;

  const scope = els.searchScope.value;
  if (scope === "current" && !state.activeDocId) {
    showToast("Select a document or switch search scope to 'All Documents'.", "error");
    return;
  }

  els.searchResults.innerHTML = `<div class="empty-list">Searching vector embeddings...</div>`;
  try {
    const data = await apiJson("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        doc_id: scope === "current" ? state.activeDocId : null,
        top_k: Number(els.searchTopK.value || 6),
      }),
    });

    const results = data.results || [];
    if (!results.length) {
      els.searchResults.innerHTML = `<div class="empty-list">No relevant passages matched your query.</div>`;
      return;
    }

    els.searchResults.innerHTML = results
      .map(
        (r) => `
        <div class="search-result-card">
          <div class="search-result-meta">
            <span>
              <strong>${escapeHtml(r.filename)}</strong> • Page ${r.page_number}
              ${r.section_title ? `• ${escapeHtml(r.section_title)}` : ""}
            </span>
            <span class="score-pill">${Math.round((r.score || 0) * 100)}% relevance</span>
          </div>
          <p class="readable-text">${highlightQueryTerms(r.content, query)}</p>
        </div>`
      )
      .join("");
  } catch (err) {
    els.searchResults.innerHTML = `<div class="empty-list">${escapeHtml(err.message)}</div>`;
  }
}

/* ---------- AI Chatbot ---------- */

function resetChatUI() {
  els.chatDocLabel.textContent = "Select a document to start asking questions";
  els.chatInput.disabled = true;
  els.chatSendBtn.disabled = true;
  els.starterPrompts.classList.add("hidden");
  els.chatMessages.innerHTML = `
    <div class="chat-empty">
      Upload and select a processed document to ask questions, request clarifications, or explore follow-up topics.
    </div>`;
}

function updateChatAvailability(ready, filename) {
  els.chatDocLabel.textContent = ready
    ? `Context: ${filename}`
    : `Analyzing ${filename}...`;
  els.chatInput.disabled = !ready;
  els.chatSendBtn.disabled = !ready;
  els.starterPrompts.classList.toggle("hidden", !ready);
}

function renderChatMessages(messages) {
  if (!messages.length) {
    els.chatMessages.innerHTML = `
      <div class="chat-empty">
        Ask any question about <strong>${escapeHtml(state.activeDoc?.filename || "this document")}</strong>.
      </div>`;
    return;
  }
  els.chatMessages.innerHTML = "";
  messages.forEach((m) => appendChatBubble(m.role, m.content, m.sources || []));
  els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
}

function appendChatBubble(role, content, sources = []) {
  const empty = els.chatMessages.querySelector(".chat-empty");
  if (empty) empty.remove();

  const bubble = document.createElement("div");
  bubble.className = `chat-bubble ${role}`;
  bubble.textContent = content;

  if (role === "assistant" && Array.isArray(sources) && sources.length) {
    const details = document.createElement("details");
    details.className = "chat-sources";
    details.innerHTML = `<summary>Sources (${sources.length} passage${sources.length > 1 ? "s" : ""})</summary>`;
    sources.forEach((src) => {
      const snip = document.createElement("div");
      snip.className = "source-snippet";
      snip.innerHTML = `<strong>Page ${src.page_number}</strong> (${Math.round((src.score || 0) * 100)}% match): ${escapeHtml(src.excerpt || "")}...`;
      details.appendChild(snip);
    });
    bubble.appendChild(details);
  }

  els.chatMessages.appendChild(bubble);
  els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
  return bubble;
}

async function loadChatHistory(docId) {
  try {
    const data = await apiJson(`/api/documents/${docId}/chat`);
    if (state.activeDocId !== docId) return;
    renderChatMessages(data.messages || []);
  } catch {
    // Ignore transient load error
  }
}

async function sendChatQuestion(questionText) {
  if (!state.activeDocId || !questionText.trim()) return;
  const question = questionText.trim();
  els.chatInput.value = "";
  els.chatSendBtn.disabled = true;

  appendChatBubble("user", question);
  const thinkingBubble = appendChatBubble("assistant", "Searching document and generating grounded answer...");

  try {
    const data = await apiJson(`/api/documents/${state.activeDocId}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    thinkingBubble.remove();
    const msg = data.assistant_message;
    appendChatBubble("assistant", msg.content, msg.sources || []);
  } catch (err) {
    thinkingBubble.remove();
    appendChatBubble("assistant", `Error: ${err.message}`);
  } finally {
    els.chatSendBtn.disabled = false;
    els.chatInput.focus();
  }
}

/* ---------- Event Wiring ---------- */

function wireEvents() {
  // Drag and drop
  els.dropZone.addEventListener("click", () => els.fileInput.click());
  els.dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      els.fileInput.click();
    }
  });
  els.fileInput.addEventListener("change", (e) => uploadFiles(e.target.files));

  ["dragenter", "dragover"].forEach((evtName) => {
    els.dropZone.addEventListener(evtName, (e) => {
      e.preventDefault();
      els.dropZone.classList.add("drag-over");
    });
  });
  ["dragleave", "drop"].forEach((evtName) => {
    els.dropZone.addEventListener(evtName, (e) => {
      e.preventDefault();
      els.dropZone.classList.remove("drag-over");
    });
  });
  els.dropZone.addEventListener("drop", (e) => {
    if (e.dataTransfer?.files?.length) {
      uploadFiles(e.dataTransfer.files);
    }
  });

  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`)?.classList.add("active");
    });
  });

  // Copy buttons
  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const target = document.getElementById(btn.dataset.copyTarget);
      if (!target) return;
      try {
        await navigator.clipboard.writeText(target.innerText || target.textContent || "");
        showToast("Copied to clipboard.");
      } catch {
        showToast("Unable to copy automatically.", "error");
      }
    });
  });

  els.deleteActiveBtn.addEventListener("click", () => {
    if (state.activeDocId) deleteDocument(state.activeDocId);
  });

  els.searchForm.addEventListener("submit", runSemanticSearch);
  els.pageFilterSelect.addEventListener("change", updateTextViewer);
  els.textFilterInput.addEventListener("input", updateTextViewer);

  // Chatbot
  els.chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    sendChatQuestion(els.chatInput.value);
  });
  els.chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendChatQuestion(els.chatInput.value);
    }
  });
  els.clearChatBtn.addEventListener("click", async () => {
    if (!state.activeDocId) return;
    await apiJson(`/api/documents/${state.activeDocId}/chat`, { method: "DELETE" });
    renderChatMessages([]);
    showToast("Conversation cleared.");
  });
  document.querySelectorAll(".starter-chip").forEach((chip) => {
    chip.addEventListener("click", () => sendChatQuestion(chip.textContent));
  });
  els.mobileChatToggle.addEventListener("click", () => {
    els.chatPanel.classList.toggle("open-mobile");
  });
}

(async function bootstrap() {
  initTheme();
  wireEvents();
  await loadHealth();
  await refreshDocumentList();
  if (state.documents.length) {
    await selectDocument(state.documents[0].id);
    if (state.documents.some((d) => d.status !== "completed" && d.status !== "failed")) {
      startPolling();
    }
  }
})();
