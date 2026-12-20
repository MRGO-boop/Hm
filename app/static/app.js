/*
 * Nova Harbor Labs HR & IT Helpdesk — single-screen browser UI.
 *
 * Privacy notes:
 *   - Nothing is written to localStorage, sessionStorage, cookies or IndexedDB.
 *   - Conversations are rendered in memory only and disappear on reload.
 *   - Recordings and transcripts are never logged to the console.
 *   - The microphone is opened only while the user records.
 */
(() => {
  "use strict";

  const OUTCOME_LABELS = {
    answered_policy: "Policy · cited",
    answered_employee: "Leave record",
    unanswerable: "Not in the policy library",
    no_leave_record: "No leave record",
    refused_out_of_scope: "Out of scope",
    refused_injection: "Blocked · prompt injection",
    refused_identity: "Blocked · access boundary",
    refused_invalid_input: "Invalid input",
    tool_unavailable: "Leave service unavailable",
    retrieval_unavailable: "Policy library unavailable",
    answer_unverified: "Blocked · citation check failed",
    provider_unavailable: "AI provider unavailable",
    internal_error: "Error",
  };

  const AUDIO_ERROR_TEXT = {
    tts_unavailable: "Spoken reply unavailable: text-to-speech failed. The text answer above is still valid.",
    tts_timeout: "Spoken reply unavailable: text-to-speech timed out. The text answer above is still valid.",
  };

  const RECORDING_MIME_CANDIDATES = [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/mp4",
    "audio/ogg;codecs=opus",
  ];

  const MAX_ANSWER_AUDIO_LABEL = "AI-generated voice";

  const state = {
    session: null,
    busy: false,
    recording: null,
    uploadInProgress: false,
  };

  const el = {};

  function cacheElements() {
    el.configBanner = document.getElementById("config-banner");
    el.demoEmployeeId = document.getElementById("demo-employee-id");
    el.examples = document.getElementById("examples");
    el.chatLog = document.getElementById("chat-log");
    el.voiceBanner = document.getElementById("voice-banner");
    el.composer = document.getElementById("composer");
    el.input = document.getElementById("message-input");
    el.sendButton = document.getElementById("send-button");
    el.recordButton = document.getElementById("record-button");
    el.recordLabel = document.getElementById("record-label");
    el.recordStatus = document.getElementById("record-status");
    el.speakToggle = document.getElementById("speak-toggle");
    el.sourcesList = document.getElementById("sources-list");
    el.sourcesEmpty = document.getElementById("sources-empty");
  }

  // --------------------------------------------------------------- helpers

  function show(element, visible) {
    element.classList.toggle("hidden", !visible);
  }

  function outcomeTone(outcome) {
    if (outcome.startsWith("answered_")) return "ok";
    if (outcome === "unanswerable" || outcome === "no_leave_record") return "neutral";
    if (outcome.startsWith("refused_")) return "warn";
    return "error";
  }

  function outcomeLabel(outcome) {
    return OUTCOME_LABELS[outcome] || outcome;
  }

  function describeRedactions(redactions) {
    if (!redactions) return "";
    const parts = Object.entries(redactions)
      .filter(([, count]) => count > 0)
      .map(([kind, count]) => `${count} ${kind.replace(/_/g, " ")}`);
    return parts.join(", ");
  }

  function scrollChatToBottom() {
    el.chatLog.scrollTop = el.chatLog.scrollHeight;
  }

  async function parseJsonSafe(response) {
    try {
      return await response.json();
    } catch (error) {
      return null;
    }
  }

  function demoId() {
    return (state.session && state.session.demo_employee_id) || "E102";
  }

  // --------------------------------------------------------------- chrome

  function renderSession(session) {
    el.demoEmployeeId.textContent = session.demo_employee_id;
    el.input.maxLength = session.max_message_chars;
    el.examples.replaceChildren();
    session.examples.forEach((question) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "example-chip";
      chip.textContent = question;
      chip.title = question;
      chip.addEventListener("click", () => sendText(question));
      el.examples.appendChild(chip);
    });
    const keyName = session.required_key || "OPENAI_API_KEY";
    if (!session.voice_enabled) {
      el.recordButton.disabled = true;
      el.recordButton.title = `Voice needs ${keyName} to be configured on the server.`;
      el.recordStatus.textContent = "Voice is unavailable until the AI provider is configured.";
    }
  }

  function showConfigBanner(message) {
    el.configBanner.textContent = message;
    show(el.configBanner, true);
  }

  function renderHealth(health) {
    const messages = [];
    const keyName = health.required_key || "OPENAI_API_KEY";
    if (!health.provider_configured) {
      messages.push(
        `${keyName} is not configured. Policy answers, routing and voice need it — see README setup. Refusals, privacy redaction and access checks still work.`
      );
    } else if (health.policy_chunks === 0) {
      messages.push(
        "The policy index is empty. Run `python -m scripts.ingest` with your API key set, then reload this page."
      );
    }
    if (messages.length > 0) showConfigBanner(messages.join(" "));
    else show(el.configBanner, false);
  }

  function showVoiceBanner(message) {
    el.voiceBanner.textContent = message;
    show(el.voiceBanner, true);
  }

  function clearVoiceBanner() {
    el.voiceBanner.textContent = "";
    show(el.voiceBanner, false);
  }

  // ----------------------------------------------------------- chat bubbles

  function addUserMessage(text, options = {}) {
    const bubble = document.createElement("article");
    bubble.className = "bubble bubble-user";
    if (options.label) {
      const label = document.createElement("span");
      label.className = "bubble-label";
      label.textContent = options.label;
      bubble.appendChild(label);
    }
    const body = document.createElement("div");
    body.className = "bubble-text";
    body.textContent = text;
    bubble.appendChild(body);
    el.chatLog.appendChild(bubble);
    scrollChatToBottom();
  }

  function addPending(text) {
    const bubble = document.createElement("article");
    bubble.className = "bubble bubble-assistant pending";
    bubble.setAttribute("aria-busy", "true");
    const body = document.createElement("p");
    body.className = "bubble-text";
    const label = document.createTextNode(text + " ");
    const dots = document.createElement("span");
    dots.className = "dots";
    dots.setAttribute("aria-hidden", "true");
    body.append(label, dots);
    bubble.appendChild(body);
    el.chatLog.appendChild(bubble);
    scrollChatToBottom();
    return bubble;
  }

  function addErrorBubble(message) {
    const bubble = document.createElement("article");
    bubble.className = "bubble bubble-assistant";
    const head = document.createElement("div");
    head.className = "bubble-head";
    const badge = document.createElement("span");
    badge.className = "badge badge-error";
    badge.textContent = "Request failed";
    head.appendChild(badge);
    const body = document.createElement("p");
    body.className = "bubble-text";
    body.textContent = message;
    bubble.append(head, body);
    el.chatLog.appendChild(bubble);
    scrollChatToBottom();
  }

  function addAssistantMessage(resp, options = {}) {
    const bubble = document.createElement("article");
    bubble.className = "bubble bubble-assistant" + (options.greeting ? " greeting" : "");

    if (resp.outcome) {
      const head = document.createElement("div");
      head.className = "bubble-head";
      const badge = document.createElement("span");
      badge.className = `badge badge-${outcomeTone(resp.outcome)}`;
      badge.textContent = outcomeLabel(resp.outcome);
      head.appendChild(badge);
      bubble.appendChild(head);
    }

    const body = document.createElement("p");
    body.className = "bubble-text";
    body.textContent = resp.answer;
    bubble.appendChild(body);

    if (Array.isArray(resp.citations) && resp.citations.length > 0) {
      const row = document.createElement("div");
      row.className = "citations";
      row.setAttribute("aria-label", "Citations");
      resp.citations.forEach((citation) => {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "cite-chip";
        chip.dataset.sectionId = citation.section_id;
        chip.title = `${citation.document_title} — ${citation.section_title}`;
        const idSpan = document.createElement("span");
        idSpan.className = "cite-id";
        idSpan.textContent = `[${citation.section_id}]`;
        const titleSpan = document.createElement("span");
        const shortTitle =
          citation.section_title.length > 30
            ? citation.section_title.slice(0, 29) + "…"
            : citation.section_title;
        titleSpan.textContent = shortTitle;
        chip.append(idSpan, titleSpan);
        chip.addEventListener("click", () => focusSource(citation.section_id));
        row.appendChild(chip);
      });
      bubble.appendChild(row);
    }

    const redactionText = describeRedactions(resp.redactions);
    if (redactionText) {
      const note = document.createElement("div");
      note.className = "bubble-note";
      note.textContent = `Privacy filter applied: ${redactionText}.`;
      bubble.appendChild(note);
    }

    if (resp.audio && resp.audio.base64_data) {
      const audioRow = document.createElement("div");
      audioRow.className = "audio-row";
      const audio = document.createElement("audio");
      audio.controls = true;
      audio.preload = "metadata";
      audio.src = `data:${resp.audio.mime_type};base64,${resp.audio.base64_data}`;
      audio.setAttribute("aria-label", "Spoken reply");
      const caption = document.createElement("span");
      caption.className = "audio-caption";
      caption.textContent = MAX_ANSWER_AUDIO_LABEL;
      audioRow.append(audio, caption);
      bubble.appendChild(audioRow);
      // Play the reply automatically. Browsers may still block sound without a
      // recent user gesture; in that case the normal controls stay available.
      document.querySelectorAll("audio").forEach((other) => {
        if (other !== audio) other.pause();
      });
      const playback = audio.play();
      if (playback && typeof playback.catch === "function") playback.catch(() => {});
    }

    if (resp.audio_error) {
      const note = document.createElement("div");
      note.className = "bubble-note audio-problem";
      note.textContent = AUDIO_ERROR_TEXT[resp.audio_error] || AUDIO_ERROR_TEXT.tts_unavailable;
      bubble.appendChild(note);
    }

    el.chatLog.appendChild(bubble);
    scrollChatToBottom();

    if (!options.greeting && resp.outcome) {
      updateSources(resp);
    }
  }

  // --------------------------------------------------------------- sources

  function setSourcesContent(nodes) {
    el.sourcesList.replaceChildren(...nodes);
  }

  function renderSourceNotice(title, text) {
    const box = document.createElement("div");
    box.className = "source-notice";
    const heading = document.createElement("h3");
    heading.textContent = title;
    const paragraph = document.createElement("p");
    paragraph.textContent = text;
    box.append(heading, paragraph);
    setSourcesContent([box]);
  }

  function renderSourceCards(citations) {
    const cards = citations.map((citation) => {
      const card = document.createElement("article");
      card.className = "source-card";
      card.dataset.sectionId = citation.section_id;
      card.tabIndex = 0;

      const head = document.createElement("div");
      head.className = "source-card-head";
      const id = document.createElement("span");
      id.className = "source-id";
      id.textContent = `[${citation.section_id}]`;
      const title = document.createElement("h3");
      title.className = "source-title";
      title.textContent = citation.section_title;
      head.append(id, title);

      const meta = document.createElement("p");
      meta.className = "source-meta";
      meta.textContent = `${citation.document_title} · ${citation.source}`;

      const text = document.createElement("p");
      text.className = "source-text";
      text.textContent = citation.text;

      card.append(head, meta, text);
      card.addEventListener("click", () => highlightCard(card));
      card.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          highlightCard(card);
        }
      });
      return card;
    });
    setSourcesContent(cards);
  }

  function highlightCard(card) {
    el.sourcesList.querySelectorAll(".source-card.highlight").forEach((node) => {
      node.classList.remove("highlight");
    });
    card.classList.add("highlight");
    card.scrollIntoView({ behavior: "smooth", block: "center" });
  }

  function focusSource(sectionId) {
    const cards = Array.from(el.sourcesList.querySelectorAll(".source-card"));
    const card = cards.find((node) => node.dataset.sectionId === sectionId);
    if (card) highlightCard(card);
  }

  function updateSources(resp) {
    if (Array.isArray(resp.citations) && resp.citations.length > 0) {
      renderSourceCards(resp.citations);
      return;
    }
    switch (resp.outcome) {
      case "answered_employee":
        renderSourceNotice(
          "Leave record source",
          `Balances come from the HR leave database, read through the read-only MCP tool get_leave_balance for demo employee ${demoId()}. They are not generated from policy documents, and shared HR contact details are removed by the privacy filter.`
        );
        break;
      case "refused_identity":
        renderSourceNotice(
          "No sources used",
          "This request was refused by the access boundary before any employee lookup ran. Only the signed-in demo employee's own leave balance can be read."
        );
        break;
      case "refused_injection":
        renderSourceNotice(
          "No sources used",
          "The message was blocked by the prompt-injection guard before any model call or data lookup ran."
        );
        break;
      case "refused_out_of_scope":
        renderSourceNotice(
          "No sources used",
          "The request is outside the HR and IT policy topics and the demo leave lookup this helpdesk supports."
        );
        break;
      case "unanswerable":
        renderSourceNotice(
          "No supporting policy section",
          "No retrieved policy section supported an answer, so no answer was given and nothing was guessed."
        );
        break;
      case "answer_unverified":
        renderSourceNotice(
          "Draft withheld",
          "The model's draft cited a section that was not among the retrieved evidence, or cited nothing. Citation validation rejected it and the draft was not shown or spoken."
        );
        break;
      case "tool_unavailable":
        renderSourceNotice(
          "Leave tool unavailable",
          "The read-only MCP tool get_leave_balance could not be reached or returned an error. No balance was guessed."
        );
        break;
      case "retrieval_unavailable":
        renderSourceNotice(
          "Policy library unavailable",
          "The policy index is empty or could not be searched. Run python -m scripts.ingest and try again."
        );
        break;
      case "provider_unavailable":
        renderSourceNotice(
          "AI provider unavailable",
          "An AI provider call failed or the provider is not configured. Nothing was guessed."
        );
        break;
      default:
        renderSourceNotice("No sources used", "No policy sources were used for this response.");
    }
  }

  // ------------------------------------------------------------------- chat

  function setBusy(busy) {
    state.busy = busy;
    el.sendButton.disabled = busy;
    el.examples.querySelectorAll(".example-chip").forEach((chip) => {
      chip.disabled = busy;
    });
    if (!state.session || state.session.voice_enabled) {
      el.recordButton.disabled = busy || state.uploadInProgress;
    }
  }

  async function sendText(rawText) {
    const message = (rawText || "").trim();
    if (!message || state.busy || state.recording) return;
    if (!state.session) {
      addErrorBubble("The app is still starting. Please try again in a second.");
      return;
    }
    clearVoiceBanner();
    addUserMessage(message);
    el.input.value = "";
    autoSizeInput();
    const pending = addPending("Thinking");
    setBusy(true);
    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message, speak: el.speakToggle.checked }),
      });
      const data = await parseJsonSafe(response);
      pending.remove();
      if (!response.ok || !data || data.error) {
        const detail = data && data.error && data.error.message ? data.error.message : "The request failed. Please try again.";
        addErrorBubble(detail);
        return;
      }
      addAssistantMessage(data);
    } catch (error) {
      pending.remove();
      addErrorBubble("Couldn't reach the local server. Make sure the app is running at http://localhost:8000.");
    } finally {
      setBusy(false);
    }
  }

  function autoSizeInput() {
    el.input.style.height = "auto";
    el.input.style.height = Math.min(el.input.scrollHeight, 120) + "px";
  }

  // ---------------------------------------------------------------- recording

  function pickRecordingMime() {
    if (typeof MediaRecorder === "undefined") return null;
    const supports =
      typeof MediaRecorder.isTypeSupported === "function"
        ? MediaRecorder.isTypeSupported.bind(MediaRecorder)
        : null;
    if (!supports) return "";
    for (const candidate of RECORDING_MIME_CANDIDATES) {
      if (supports(candidate)) return candidate;
    }
    return null;
  }

  function extensionForMime(mime) {
    const value = (mime || "").toLowerCase();
    if (value.includes("webm")) return "webm";
    if (value.includes("mp4") || value.includes("m4a")) return "m4a";
    if (value.includes("ogg")) return "ogg";
    if (value.includes("wav")) return "wav";
    return "webm";
  }

  function setRecordButton(recording) {
    el.recordButton.classList.toggle("recording", recording);
    el.recordButton.setAttribute("aria-pressed", recording ? "true" : "false");
    el.recordLabel.textContent = recording ? "Stop & send" : "Record";
  }

  function formatSeconds(totalSeconds) {
    const minutes = Math.floor(totalSeconds / 60);
    const seconds = totalSeconds % 60;
    return `${minutes}:${String(seconds).padStart(2, "0")}`;
  }

  function updateRecordingStatus() {
    if (!state.recording) return;
    const elapsedMs = Date.now() - state.recording.startedAt;
    const elapsed = Math.min(Math.floor(elapsedMs / 1000), state.recording.maxSeconds);
    el.recordStatus.textContent = `Recording… ${formatSeconds(elapsed)} / ${formatSeconds(state.recording.maxSeconds)} — click “Stop & send” when done.`;
  }

  function cleanupRecording() {
    const rec = state.recording;
    state.recording = null;
    if (!rec) return;
    clearInterval(rec.timerId);
    clearTimeout(rec.limitId);
    rec.stream.getTracks().forEach((track) => track.stop());
    setRecordButton(false);
  }

  async function startRecording() {
    clearVoiceBanner();
    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function") {
      showVoiceBanner(
        "Voice recording isn't supported here. Open the app at http://localhost:8000 in a current browser (Chrome, Edge, or Firefox)."
      );
      return;
    }
    if (window.isSecureContext === false) {
      showVoiceBanner("Microphone access requires a secure context. Open the app at http://localhost:8000.");
      return;
    }
    const mimeType = pickRecordingMime();
    if (mimeType === null) {
      showVoiceBanner("Voice recording isn't supported in this browser (no compatible MediaRecorder format).");
      return;
    }
    // Request the microphone before showing the recording state.
    el.recordButton.disabled = true;
    el.recordStatus.textContent = "Waiting for microphone permission…";
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true },
      });
    } catch (error) {
      el.recordStatus.textContent = "";
      el.recordButton.disabled = false;
      const name = (error && error.name) || "";
      if (name === "NotAllowedError" || name === "SecurityError") {
        showVoiceBanner(
          "Microphone permission was blocked. Allow microphone access for http://localhost:8000 in your browser's site settings, then click Record again."
        );
      } else if (name === "NotFoundError" || name === "OverconstrainedError") {
        showVoiceBanner("No microphone was found. Connect a microphone and try again.");
      } else if (name === "NotReadableError") {
        showVoiceBanner("The microphone is busy or can't be read (another app may be using it). Close it and try again.");
      } else {
        showVoiceBanner("Couldn't start the microphone. Check browser permissions and your audio device, then try again.");
      }
      return;
    }

    let recorder;
    try {
      recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
    } catch (error) {
      stream.getTracks().forEach((track) => track.stop());
      el.recordStatus.textContent = "";
      el.recordButton.disabled = false;
      showVoiceBanner("Couldn't start recording with this microphone. Try a different browser or audio device.");
      return;
    }

    const maxSeconds = (state.session && state.session.max_voice_seconds) || 60;
    const rec = {
      recorder,
      stream,
      chunks: [],
      startedAt: Date.now(),
      maxSeconds,
      timerId: 0,
      limitId: 0,
      mimeType: recorder.mimeType || mimeType || "audio/webm",
    };
    state.recording = rec;

    recorder.addEventListener("dataavailable", (event) => {
      if (event.data && event.data.size > 0) rec.chunks.push(event.data);
    });
    recorder.addEventListener("error", () => {
      const wasRecording = state.recording === rec;
      if (wasRecording) cleanupRecording();
      el.recordStatus.textContent = "";
      showVoiceBanner("The recording stopped unexpectedly. Please try again.");
      rec.stream.getTracks().forEach((track) => track.stop());
    });
    recorder.addEventListener("stop", () => {
      const chunks = rec.chunks.slice();
      const type = rec.mimeType || "audio/webm";
      // Stop the microphone immediately when recording ends.
      rec.stream.getTracks().forEach((track) => track.stop());
      if (state.recording === rec) {
        clearInterval(rec.timerId);
        clearTimeout(rec.limitId);
        state.recording = null;
      }
      setRecordButton(false);
      el.recordStatus.textContent = "";
      if (chunks.length === 0) {
        showVoiceBanner("No audio was captured. Check that your microphone is working and try again.");
        return;
      }
      uploadVoice(new Blob(chunks, { type }));
    });

    try {
      recorder.start(250);
    } catch (error) {
      cleanupRecording();
      el.recordStatus.textContent = "";
      el.recordButton.disabled = false;
      showVoiceBanner("Couldn't start recording. Please try again.");
      return;
    }
    setRecordButton(true);
    el.recordButton.disabled = false;
    updateRecordingStatus();
    rec.timerId = setInterval(updateRecordingStatus, 250);
    rec.limitId = setTimeout(() => {
      if (state.recording === rec && rec.recorder.state !== "inactive") {
        el.recordStatus.textContent = "Maximum length reached — sending recording…";
        rec.recorder.stop();
      }
    }, maxSeconds * 1000);
  }

  function stopRecording() {
    const rec = state.recording;
    if (!rec) return;
    clearInterval(rec.timerId);
    clearTimeout(rec.limitId);
    el.recordStatus.textContent = "Stopping recording…";
    try {
      if (rec.recorder.state !== "inactive") rec.recorder.stop();
    } catch (error) {
      cleanupRecording();
      el.recordStatus.textContent = "";
      showVoiceBanner("Couldn't stop the recording cleanly. Please try again.");
    }
  }

  function toggleRecording() {
    if (state.busy) return;
    if (state.recording) {
      stopRecording();
    } else {
      startRecording();
    }
  }

  // Decode the browser recording and re-encode it as 16-bit PCM WAV.
  // Browsers typically record WebM/Opus (Chrome) or MP4 (Safari), and Gemini
  // only accepts WAV/MP3/AIFF/AAC/OGG/FLAC/M4A/Opus. WAV works for both
  // providers, so the upload format is predictable. Falls back to the
  // original blob if the browser cannot decode it.
  async function toWavBlob(blob) {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx || typeof blob.arrayBuffer !== "function") return blob;
    let ctx;
    try {
      ctx = new Ctx();
      const decoded = await ctx.decodeAudioData(await blob.arrayBuffer());
      const channels = decoded.numberOfChannels;
      const length = decoded.length;
      const mono = new Float32Array(length);
      for (let c = 0; c < channels; c += 1) {
        const data = decoded.getChannelData(c);
        for (let i = 0; i < length; i += 1) mono[i] += data[i] / channels;
      }
      const sampleRate = decoded.sampleRate;
      const view = new DataView(new ArrayBuffer(44 + length * 2));
      const writeText = (offset, text) => {
        for (let i = 0; i < text.length; i += 1) view.setUint8(offset + i, text.charCodeAt(i));
      };
      writeText(0, "RIFF");
      view.setUint32(4, 36 + length * 2, true);
      writeText(8, "WAVE");
      writeText(12, "fmt ");
      view.setUint32(16, 16, true);
      view.setUint16(20, 1, true); // PCM
      view.setUint16(22, 1, true); // mono
      view.setUint32(24, sampleRate, true);
      view.setUint32(28, sampleRate * 2, true);
      view.setUint16(32, 2, true);
      view.setUint16(34, 16, true);
      writeText(36, "data");
      view.setUint32(40, length * 2, true);
      let offset = 44;
      for (let i = 0; i < length; i += 1) {
        const sample = Math.max(-1, Math.min(1, mono[i]));
        view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
        offset += 2;
      }
      return new Blob([view], { type: "audio/wav" });
    } catch (error) {
      return blob;
    } finally {
      if (ctx && typeof ctx.close === "function") ctx.close().catch(() => {});
    }
  }

  async function uploadVoice(blob) {
    state.uploadInProgress = true;
    el.recordButton.disabled = true;
    clearVoiceBanner();
    const pending = addPending("Transcribing");
    try {
      const upload = await toWavBlob(blob);
      const form = new FormData();
      const type = upload.type || "audio/webm";
      form.append("audio", upload, `recording.${extensionForMime(type)}`);
      const response = await fetch("/api/voice", { method: "POST", body: form });
      const data = await parseJsonSafe(response);
      pending.remove();
      if (!response.ok || !data || data.error) {
        const message = (data && data.error && data.error.message) || "The voice request failed. Please try recording again.";
        const code = data && data.error && data.error.code ? ` (${data.error.code})` : "";
        showVoiceBanner(message + code);
        return;
      }
      if (data.transcript) {
        addUserMessage(data.transcript, { label: "Voice question · transcript" });
      } else {
        addUserMessage("(no speech detected)", { label: "Voice question" });
      }
      addAssistantMessage(data);
    } catch (error) {
      pending.remove();
      showVoiceBanner("Couldn't send the recording to the local server. Check that the app is running and try again.");
    } finally {
      // The Blob and FormData go out of scope here; nothing is persisted.
      state.uploadInProgress = false;
      el.recordButton.disabled = state.busy;
    }
  }

  // ------------------------------------------------------------------- init

  function bindEvents() {
    el.composer.addEventListener("submit", (event) => {
      event.preventDefault();
      sendText(el.input.value);
    });
    el.input.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        sendText(el.input.value);
      }
    });
    el.input.addEventListener("input", autoSizeInput);
    el.recordButton.addEventListener("click", toggleRecording);
    window.addEventListener("beforeunload", () => {
      if (state.recording) {
        try {
          state.recording.recorder.stop();
        } catch (error) {
          /* ignore */
        }
        state.recording.stream.getTracks().forEach((track) => track.stop());
      }
    });
  }

  async function init() {
    cacheElements();
    bindEvents();
    try {
      const [sessionResponse, healthResponse] = await Promise.all([
        fetch("/api/session"),
        fetch("/api/health"),
      ]);
      if (!sessionResponse.ok) throw new Error("session unavailable");
      state.session = await sessionResponse.json();
      renderSession(state.session);
      if (healthResponse.ok) renderHealth(await healthResponse.json());
    } catch (error) {
      showConfigBanner(
        "Couldn't reach the local API. Make sure the app is running and open http://localhost:8000."
      );
    }
    addAssistantMessage(
      {
        answer:
          "Hi! Ask me about Nova Harbor Labs HR or IT policies, or about your own leave balance. I show the policy sections I used, and I say so when something isn't covered. You can type a question or click Record to ask by voice.",
        outcome: null,
        citations: [],
      },
      { greeting: true }
    );
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
