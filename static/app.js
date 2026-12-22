(function () {
  "use strict";

  const MAX_QUESTION_LEN = 500;
  const SVG_NS = "http://www.w3.org/2000/svg";

  const EXAMPLE_QUESTIONS = {
    en: [
      "What is the minimum attendance required to write semester-end exams?",
      "How is CGPA calculated from letter grades?",
      "What are the credit requirements to earn the B.Tech. degree?",
    ],
    hi: [
      "सेमेस्टर-एंड परीक्षा देने के लिए न्यूनतम उपस्थिति कितनी होनी चाहिए?",
      "लेटर ग्रेड से CGPA की गणना कैसे की जाती है?",
      "B.Tech. डिग्री प्राप्त करने के लिए कितने क्रेडिट आवश्यक हैं?",
    ],
  };

  const UI_STRINGS = {
    en: {
      placeholder: "Ask about attendance, grading, credits, exams…",
      micStart: "Start voice input (en-IN)",
      micStop: "Stop voice input",
      micUnsupported: "Speech recognition is not supported in this browser.",
      play: "Play",
      stop: "Stop",
      you: "You",
      assistant: "Assistant",
      noHiVoice:
        "No Hindi (hi-IN) text-to-speech voice is installed on this device. Chat still works normally; install a Hindi system voice to hear Hindi answers read aloud.",
      noTtsSupport:
        "Text-to-speech is not supported in this browser.",
      sttUnsupportedNotice:
        "Voice input (Web Speech API) is not supported in this browser. You can still type your question.",
      emptyQuestion: "Please enter a question before sending.",
      tooLong: "Question must be 500 characters or fewer.",
      networkError: "Unable to reach the server. Please check that the backend is running and try again.",
      fallbackBadge: "Fallback",
      fallbackTitle: "Answered using fallback model",
    },
    hi: {
      placeholder: "उपस्थिति, ग्रेडिंग, क्रेडिट, परीक्षा के बारे में पूछें…",
      micStart: "वॉइस इनपुट शुरू करें (hi-IN)",
      micStop: "वॉइस इनपुट रोकें",
      micUnsupported: "इस ब्राउज़र में स्पीच रिकग्निशन समर्थित नहीं है।",
      play: "सुनें",
      stop: "रोकें",
      you: "आप",
      assistant: "सहायक",
      noHiVoice:
        "इस डिवाइस पर कोई हिन्दी (hi-IN) टेक्स्ट-टू-स्पीच आवाज़ उपलब्ध नहीं है। चैट सामान्य रूप से काम करेगी; हिन्दी उत्तर सुनने के लिए सिस्टम में हिन्दी वॉइस इंस्टॉल करें।",
      noTtsSupport:
        "इस ब्राउज़र में टेक्स्ट-टू-स्पीच समर्थित नहीं है।",
      sttUnsupportedNotice:
        "इस ब्राउज़र में वॉइस इनपुट (Web Speech API) समर्थित नहीं है। आप अपना प्रश्न टाइप कर सकते हैं।",
      emptyQuestion: "कृपया भेजने से पहले एक प्रश्न लिखें।",
      tooLong: "प्रश्न 500 अक्षरों या उससे कम का होना चाहिए।",
      networkError: "सर्वर से संपर्क नहीं हो सका। कृपया जांचें कि बैकएंड चल रहा है और पुनः प्रयास करें।",
      fallbackBadge: "Fallback",
      fallbackTitle: "फ़ॉलबैक मॉडल से उत्तर दिया गया",
    },
  };

  // State
  let currentLang = "en";
  let isSending = false;
  let isListening = false;
  let recognition = null;
  let activeAudioBtn = null;
  let activeUtterance = null;
  let cachedVoices = [];
  let baseTextBeforeListening = "";

  // DOM references
  const statusBadge = document.getElementById("status-badge");
  const statusText = document.getElementById("status-text");
  const langEnBtn = document.getElementById("lang-en");
  const langHiBtn = document.getElementById("lang-hi");
  const autoSpeakToggle = document.getElementById("auto-speak-toggle");
  const apiKeyInput = document.getElementById("api-key-input");
  const apiKeyClearBtn = document.getElementById("api-key-clear");
  const noticeBanner = document.getElementById("notice-banner");
  const noticeText = document.getElementById("notice-text");
  const noticeDismiss = document.getElementById("notice-dismiss");
  const errorBanner = document.getElementById("error-banner");
  const errorText = document.getElementById("error-text");
  const errorDismiss = document.getElementById("error-dismiss");
  const chatMessages = document.getElementById("chat-messages");
  const welcomeCard = document.getElementById("welcome-card");
  const exampleChips = document.getElementById("example-chips");
  const chatForm = document.getElementById("chat-form");
  const questionInput = document.getElementById("question-input");
  const charCounter = document.getElementById("char-counter");
  const micBtn = document.getElementById("mic-btn");
  const sendBtn = document.getElementById("send-btn");
  const footerModels = document.getElementById("footer-models");

  const ttsSupported =
    typeof window !== "undefined" &&
    "speechSynthesis" in window &&
    typeof window.SpeechSynthesisUtterance === "function";

  const SpeechRecognitionCtor =
    typeof window !== "undefined"
      ? window.SpeechRecognition || window.webkitSpeechRecognition || null
      : null;

  function t(key) {
    const dict = UI_STRINGS[currentLang] || UI_STRINGS.en;
    return dict[key] || UI_STRINGS.en[key] || key;
  }

  function showNotice(message) {
    if (!message) return;
    noticeText.textContent = message;
    noticeBanner.hidden = false;
  }

  function hideNotice() {
    noticeBanner.hidden = true;
    noticeText.textContent = "";
  }

  function showError(message) {
    if (!message) return;
    errorText.textContent = sanitizeErrorText(message);
    errorBanner.hidden = false;
  }

  function hideError() {
    errorBanner.hidden = true;
    errorText.textContent = "";
  }

  function sanitizeErrorText(raw) {
    const text = String(raw || "").trim();
    if (!text) return t("networkError");
    // Ensure we never echo accidental API key-like tokens.
    return text.replace(/gsk_[A-Za-z0-9_-]{8,}/g, "[redacted]");
  }

  function createSvgIcon(paths, size) {
    const svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("width", String(size));
    svg.setAttribute("height", String(size));
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "2");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    svg.setAttribute("aria-hidden", "true");

    for (let i = 0; i < paths.length; i++) {
      const def = paths[i];
      const el = document.createElementNS(SVG_NS, def.tag);
      const keys = Object.keys(def.attrs);
      for (let j = 0; j < keys.length; j++) {
        el.setAttribute(keys[j], def.attrs[keys[j]]);
      }
      svg.appendChild(el);
    }
    return svg;
  }

  function setAudioButtonState(btn, playing) {
    if (!btn) return;
    btn.classList.toggle("playing", playing);
    btn.setAttribute("aria-pressed", playing ? "true" : "false");
    while (btn.firstChild) {
      btn.removeChild(btn.firstChild);
    }
    if (playing) {
      btn.appendChild(
        createSvgIcon([{ tag: "rect", attrs: { x: "6", y: "6", width: "12", height: "12", rx: "2", fill: "currentColor" } }], 12)
      );
      const label = document.createElement("span");
      label.textContent = t("stop");
      btn.appendChild(label);
    } else {
      btn.appendChild(
        createSvgIcon([{ tag: "polygon", attrs: { points: "6 4 20 12 6 20 6 4", fill: "currentColor" } }], 12)
      );
      const label = document.createElement("span");
      label.textContent = t("play");
      btn.appendChild(label);
    }
  }

  function loadVoices() {
    if (!ttsSupported) return [];
    cachedVoices = window.speechSynthesis.getVoices() || [];
    return cachedVoices;
  }

  function pickVoice(lang) {
    const voices = cachedVoices.length ? cachedVoices : loadVoices();
    if (!voices.length) return null;

    if (lang === "hi") {
      return (
        voices.find((v) => v.lang && v.lang.toLowerCase() === "hi-in") ||
        voices.find((v) => v.lang && v.lang.toLowerCase().startsWith("hi")) ||
        null
      );
    }

    return (
      voices.find((v) => v.lang && v.lang.toLowerCase() === "en-in") ||
      voices.find((v) => v.lang && v.lang.toLowerCase() === "en-us") ||
      voices.find((v) => v.lang && v.lang.toLowerCase().startsWith("en")) ||
      null
    );
  }

  function stopSpeech() {
    if (ttsSupported) {
      try {
        window.speechSynthesis.cancel();
      } catch (_err) {
        // Ignore cancellation errors in older browsers.
      }
    }
    if (activeAudioBtn) {
      setAudioButtonState(activeAudioBtn, false);
      activeAudioBtn = null;
    }
    activeUtterance = null;
  }

  function speakText(text, lang, btn) {
    if (!ttsSupported) {
      showNotice(t("noTtsSupport"));
      return;
    }

    const wasSameBtn = activeAudioBtn === btn;
    stopSpeech();
    if (wasSameBtn) return;

    const cleanText = String(text || "").trim();
    if (!cleanText) return;

    const voice = pickVoice(lang);
    if (lang === "hi" && !voice) {
      showNotice(t("noHiVoice"));
      return;
    }

    const utterance = new window.SpeechSynthesisUtterance(cleanText);
    utterance.lang = lang === "hi" ? "hi-IN" : (voice && voice.lang ? voice.lang : "en-IN");
    if (voice) {
      utterance.voice = voice;
    }

    activeUtterance = utterance;
    activeAudioBtn = btn || null;
    if (activeAudioBtn) {
      setAudioButtonState(activeAudioBtn, true);
    }

    utterance.onend = function () {
      if (activeUtterance === utterance) {
        if (activeAudioBtn) {
          setAudioButtonState(activeAudioBtn, false);
        }
        activeAudioBtn = null;
        activeUtterance = null;
      }
    };

    utterance.onerror = function () {
      if (activeUtterance === utterance) {
        if (activeAudioBtn) {
          setAudioButtonState(activeAudioBtn, false);
        }
        activeAudioBtn = null;
        activeUtterance = null;
      }
    };

    try {
      window.speechSynthesis.speak(utterance);
    } catch (_err) {
      if (activeAudioBtn) {
        setAudioButtonState(activeAudioBtn, false);
      }
      activeAudioBtn = null;
      activeUtterance = null;
    }
  }

  function updateCharCounter() {
    const len = questionInput.value.length;
    charCounter.textContent = len + "/" + MAX_QUESTION_LEN;
    charCounter.classList.toggle("near-limit", len >= 450);
  }

  function autoResizeTextarea() {
    questionInput.style.height = "auto";
    const nextHeight = Math.min(questionInput.scrollHeight, 140);
    questionInput.style.height = nextHeight + "px";
  }

  function renderExampleChips() {
    while (exampleChips.firstChild) {
      exampleChips.removeChild(exampleChips.firstChild);
    }
    const questions = EXAMPLE_QUESTIONS[currentLang] || EXAMPLE_QUESTIONS.en;
    for (let i = 0; i < questions.length; i++) {
      const q = questions[i];
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "chip-btn";
      chip.textContent = q;
      chip.addEventListener("click", function () {
        questionInput.value = q;
        updateCharCounter();
        autoResizeTextarea();
        submitQuestion(q);
      });
      exampleChips.appendChild(chip);
    }
  }

  function stopListening() {
    if (recognition && isListening) {
      try {
        recognition.stop();
      } catch (_err) {
        // Ignore stop errors.
      }
    }
    isListening = false;
    micBtn.classList.remove("listening");
    micBtn.setAttribute("aria-pressed", "false");
    if (SpeechRecognitionCtor) {
      micBtn.title = t("micStart");
    }
  }

  function setupSpeechRecognition() {
    if (!SpeechRecognitionCtor) {
      micBtn.disabled = true;
      micBtn.title = t("micUnsupported");
      micBtn.setAttribute("aria-label", t("micUnsupported"));
      return;
    }

    recognition = new SpeechRecognitionCtor();
    recognition.continuous = false;
    recognition.interimResults = true;
    recognition.maxAlternatives = 1;
    recognition.lang = currentLang === "hi" ? "hi-IN" : "en-IN";

    recognition.onstart = function () {
      isListening = true;
      baseTextBeforeListening = questionInput.value.trim();
      micBtn.classList.add("listening");
      micBtn.setAttribute("aria-pressed", "true");
      micBtn.title = t("micStop");
    };

    recognition.onresult = function (event) {
      let transcript = "";
      for (let i = event.resultIndex; i < event.results.length; i++) {
        transcript += event.results[i][0].transcript;
      }
      const combined = baseTextBeforeListening
        ? baseTextBeforeListening + " " + transcript.trim()
        : transcript.trim();
      questionInput.value = combined.slice(0, MAX_QUESTION_LEN);
      updateCharCounter();
      autoResizeTextarea();
    };

    recognition.onerror = function (event) {
      if (event && event.error === "not-allowed") {
        showNotice("Microphone permission was denied. Please allow microphone access to use voice input.");
      } else if (event && event.error && event.error !== "no-speech" && event.error !== "aborted") {
        showNotice("Voice input error: " + String(event.error));
      }
      stopListening();
    };

    recognition.onend = function () {
      stopListening();
    };
  }

  function toggleListening() {
    if (!SpeechRecognitionCtor || !recognition) {
      showNotice(t("sttUnsupportedNotice"));
      return;
    }
    if (isListening) {
      stopListening();
      return;
    }
    stopSpeech();
    recognition.lang = currentLang === "hi" ? "hi-IN" : "en-IN";
    try {
      recognition.start();
    } catch (_err) {
      stopListening();
    }
  }

  function checkHindiVoiceNotice() {
    if (currentLang === "hi" && ttsSupported) {
      const voice = pickVoice("hi");
      if (!voice) {
        showNotice(t("noHiVoice"));
      }
    }
  }

  function setLanguage(lang) {
    if (lang !== "en" && lang !== "hi") return;
    if (currentLang === lang) return;

    stopSpeech();
    stopListening();
    hideNotice();

    currentLang = lang;
    const isEn = lang === "en";
    langEnBtn.classList.toggle("active", isEn);
    langEnBtn.setAttribute("aria-pressed", isEn ? "true" : "false");
    langHiBtn.classList.toggle("active", !isEn);
    langHiBtn.setAttribute("aria-pressed", !isEn ? "true" : "false");

    questionInput.placeholder = t("placeholder");
    if (SpeechRecognitionCtor) {
      micBtn.title = t("micStart");
      if (recognition) {
        recognition.lang = lang === "hi" ? "hi-IN" : "en-IN";
      }
    } else {
      micBtn.title = t("micUnsupported");
    }

    renderExampleChips();
    checkHindiVoiceNotice();
  }

  function scrollToBottom() {
    chatMessages.scrollTop = chatMessages.scrollHeight;
  }

  function appendUserMessage(text) {
    if (welcomeCard && welcomeCard.parentNode) {
      welcomeCard.style.display = "none";
    }

    const row = document.createElement("article");
    row.className = "msg msg-user";

    const role = document.createElement("div");
    role.className = "msg-role";
    role.textContent = t("you");

    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";
    bubble.textContent = text;

    row.appendChild(role);
    row.appendChild(bubble);
    chatMessages.appendChild(row);
    scrollToBottom();
  }

  function appendLoadingIndicator() {
    const row = document.createElement("article");
    row.className = "msg msg-assistant";
    row.setAttribute("aria-label", "Assistant is thinking");

    const role = document.createElement("div");
    role.className = "msg-role";
    role.textContent = t("assistant");

    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";

    const dots = document.createElement("div");
    dots.className = "typing-dots";
    for (let i = 0; i < 3; i++) {
      const dot = document.createElement("span");
      dot.className = "typing-dot";
      dots.appendChild(dot);
    }

    bubble.appendChild(dots);
    row.appendChild(role);
    row.appendChild(bubble);
    chatMessages.appendChild(row);
    scrollToBottom();
    return row;
  }

  function parsePositiveInt(val) {
    const num = Number(val);
    if (Number.isInteger(num) && num > 0) return num;
    return null;
  }

  function buildCitationLabel(src) {
    const section =
      src && (src.section || src.section_title || src.heading || src.title)
        ? String(src.section || src.section_title || src.heading || src.title).trim()
        : "Regulations";
    const printedPage =
      src && src.printed_page !== undefined && src.printed_page !== null && String(src.printed_page).trim() !== ""
        ? String(src.printed_page).trim()
        : null;
    const pdfPage = src ? parsePositiveInt(src.pdf_page) : null;

    if (printedPage) {
      return section + " — p." + printedPage;
    }
    if (pdfPage) {
      return section + " — p." + pdfPage;
    }
    return section;
  }

  function appendAssistantMessage(data, msgLang) {
    const row = document.createElement("article");
    row.className = "msg msg-assistant";
    if (data && data.found === false) {
      row.classList.add("not-found");
    }

    const role = document.createElement("div");
    role.className = "msg-role";
    role.textContent = t("assistant");
    row.appendChild(role);

    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";
    const answerText = data && data.answer ? String(data.answer) : "";
    bubble.textContent = answerText;
    row.appendChild(bubble);

    // Clickable citations
    const sources = data && Array.isArray(data.sources) ? data.sources : [];
    if (sources.length > 0) {
      const citationsWrap = document.createElement("div");
      citationsWrap.className = "citations-wrap";
      citationsWrap.setAttribute("aria-label", "Sources");

      for (let i = 0; i < sources.length; i++) {
        const src = sources[i];
        if (!src || typeof src !== "object") continue;

        const pdfPage = parsePositiveInt(src.pdf_page);
        const label = buildCitationLabel(src);

        if (pdfPage !== null) {
          const link = document.createElement("a");
          link.className = "citation-pill";
          link.href = "/pdf#page=" + String(pdfPage);
          link.target = "_blank";
          link.rel = "noopener noreferrer";
          link.textContent = label;
          citationsWrap.appendChild(link);
        } else {
          const pill = document.createElement("span");
          pill.className = "citation-pill";
          pill.textContent = label;
          citationsWrap.appendChild(pill);
        }
      }

      if (citationsWrap.childNodes.length > 0) {
        row.appendChild(citationsWrap);
      }
    }

    // Metadata + Play/Stop audio button
    const footer = document.createElement("div");
    footer.className = "msg-footer";

    const audioBtn = document.createElement("button");
    audioBtn.type = "button";
    audioBtn.className = "audio-btn";
    audioBtn.setAttribute("aria-pressed", "false");
    setAudioButtonState(audioBtn, false);
    audioBtn.addEventListener("click", function () {
      speakText(answerText, msgLang, audioBtn);
    });
    footer.appendChild(audioBtn);

    const meta = document.createElement("span");
    meta.className = "msg-meta";

    const metaParts = [];
    if (data && typeof data.latency_ms === "number" && Number.isFinite(data.latency_ms)) {
      metaParts.push(Math.round(data.latency_ms) + " ms");
    }
    if (data && data.model_used) {
      metaParts.push(String(data.model_used));
    }

    if (metaParts.length > 0) {
      const metaText = document.createElement("span");
      metaText.textContent = metaParts.join(" · ");
      meta.appendChild(metaText);
    }

    if (data && data.fallback_used) {
      const badge = document.createElement("span");
      badge.className = "meta-badge";
      badge.textContent = t("fallbackBadge");
      badge.title = data.fallback_reason ? String(data.fallback_reason) : t("fallbackTitle");
      meta.appendChild(badge);
    }

    if (meta.childNodes.length > 0) {
      footer.appendChild(meta);
    }

    row.appendChild(footer);
    chatMessages.appendChild(row);
    scrollToBottom();

    if (autoSpeakToggle.checked && answerText) {
      speakText(answerText, msgLang, audioBtn);
    }
  }

  function setBusy(busy) {
    isSending = busy;
    sendBtn.disabled = busy;
    questionInput.disabled = busy;
    if (SpeechRecognitionCtor) {
      micBtn.disabled = busy;
    }
  }

  async function submitQuestion(rawQuestion) {
    if (isSending) return;
    hideError();

    const question = String(rawQuestion || "").trim();
    if (!question) {
      showError(t("emptyQuestion"));
      return;
    }
    if (question.length > MAX_QUESTION_LEN) {
      showError(t("tooLong"));
      return;
    }

    stopListening();
    stopSpeech();

    const reqLang = currentLang;
    appendUserMessage(question);
    questionInput.value = "";
    updateCharCounter();
    autoResizeTextarea();

    const loadingRow = appendLoadingIndicator();
    setBusy(true);

    const headers = {
      "Content-Type": "application/json",
    };

    // Optional API key lives strictly in memory and is sent only via header.
    const inMemoryApiKey = apiKeyInput.value.trim();
    if (inMemoryApiKey) {
      headers["X-Groq-Api-Key"] = inMemoryApiKey;
    }

    try {
      const response = await fetch("/api/ask", {
        method: "POST",
        headers: headers,
        body: JSON.stringify({
          question: question,
          language: reqLang,
        }),
      });

      let payload = null;
      try {
        payload = await response.json();
      } catch (_parseErr) {
        payload = null;
      }

      if (loadingRow && loadingRow.parentNode) {
        loadingRow.parentNode.removeChild(loadingRow);
      }

      if (!response.ok) {
        const errMsg =
          (payload && (payload.detail || payload.error || payload.message)) ||
          "Request failed (HTTP " + response.status + ").";
        showError(typeof errMsg === "string" ? errMsg : "Request failed.");
        return;
      }

      appendAssistantMessage(payload || {}, reqLang);
    } catch (_err) {
      if (loadingRow && loadingRow.parentNode) {
        loadingRow.parentNode.removeChild(loadingRow);
      }
      showError(t("networkError"));
    } finally {
      setBusy(false);
      questionInput.focus();
    }
  }

  function setStatus(state, label) {
    statusBadge.classList.remove("status-loading", "status-ok", "status-warn", "status-error");
    statusBadge.classList.add(state);
    statusText.textContent = label;
  }

  async function fetchHealth() {
    try {
      const response = await fetch("/api/health", { method: "GET" });
      if (!response.ok) {
        setStatus("status-warn", "Status: HTTP " + response.status);
        footerModels.textContent = "Health check unavailable.";
        return;
      }

      const data = await response.json();
      const chunks =
        typeof data.chunks === "number"
          ? data.chunks
          : typeof data.chunk_count === "number"
            ? data.chunk_count
            : typeof data.index_chunks === "number"
              ? data.index_chunks
              : null;

      const isOk = !data.status || data.status === "ok" || data.status === "ready" || data.status === "healthy";
      if (isOk) {
        const label = chunks !== null ? "Ready · " + chunks + " chunks" : "Ready";
        setStatus("status-ok", label);
      } else {
        setStatus("status-warn", "Status: " + String(data.status));
      }

      const modelParts = [];
      const activeModel = data.model || data.groq_model || data.active_model;
      if (activeModel) {
        modelParts.push("Model: " + String(activeModel));
      }
      if (data.fallback_model) {
        modelParts.push("Fallback: " + String(data.fallback_model));
      }
      if (data.embed_model) {
        modelParts.push("Embeddings: " + String(data.embed_model));
      }
      if (modelParts.length > 0) {
        footerModels.textContent = modelParts.join(" · ");
      } else {
        footerModels.textContent = "Connected to Academic Rules RAG backend.";
      }
    } catch (_err) {
      setStatus("status-error", "Backend offline");
      footerModels.textContent = "Could not connect to /api/health.";
    }
  }

  // Event listeners
  langEnBtn.addEventListener("click", function () {
    setLanguage("en");
  });

  langHiBtn.addEventListener("click", function () {
    setLanguage("hi");
  });

  apiKeyClearBtn.addEventListener("click", function () {
    apiKeyInput.value = "";
    apiKeyInput.focus();
  });

  noticeDismiss.addEventListener("click", hideNotice);
  errorDismiss.addEventListener("click", hideError);

  questionInput.addEventListener("input", function () {
    updateCharCounter();
    autoResizeTextarea();
  });

  questionInput.addEventListener("keydown", function (event) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submitQuestion(questionInput.value);
    }
  });

  chatForm.addEventListener("submit", function (event) {
    event.preventDefault();
    submitQuestion(questionInput.value);
  });

  micBtn.addEventListener("click", toggleListening);

  if (ttsSupported) {
    loadVoices();
    if (typeof window.speechSynthesis.addEventListener === "function") {
      window.speechSynthesis.addEventListener("voiceschanged", loadVoices);
    } else {
      window.speechSynthesis.onvoiceschanged = loadVoices;
    }
  }

  window.addEventListener("beforeunload", function () {
    stopSpeech();
    stopListening();
  });

  // Init
  updateCharCounter();
  renderExampleChips();
  setupSpeechRecognition();
  fetchHealth();
})();
