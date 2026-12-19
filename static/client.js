/**
 * Alex Healthcare Voice Assistant & Latency Benchmark Platform Client
 * Handles real-time audio/text WebSocket communication, stateful healthcare tool execution,
 * configurable VAD & model selection, and session latency benchmark reporting.
 */

class PipecatWebClient {
  constructor() {
    this.ws = null;
    this.audioCtx = null;
    this.micStream = null;
    this.scriptProcessor = null;
    this.audioQueue = [];
    this.isPlaying = false;
    this.isMuted = false;
    this.callTimerInterval = null;
    this.callStartTime = null;
    this.nextPlayTime = 0;
    this.activeAudioSources = [];

    // DOM Elements
    this.statusDot = document.getElementById("statusDot");
    this.statusText = document.getElementById("statusText");
    this.connectBtn = document.getElementById("connectBtn");
    this.waveformCanvas = document.getElementById("waveformCanvas");
    this.audioModeTag = document.getElementById("audioModeTag");

    // Sliders
    this.vadConfidence = document.getElementById("vadConfidence");
    this.vadStartSecs = document.getElementById("vadStartSecs");
    this.vadStopSecs = document.getElementById("vadStopSecs");
    this.vadMinVolume = document.getElementById("vadMinVolume");

    this.valVadConfidence = document.getElementById("valVadConfidence");
    this.valVadStartSecs = document.getElementById("valVadStartSecs");
    this.valVadStopSecs = document.getElementById("valVadStopSecs");
    this.valVadMinVolume = document.getElementById("valVadMinVolume");

    // Dashboard & Modal Elements
    this.dbBookingsContainer = document.getElementById("dbBookingsContainer");
    this.refreshDbBtn = document.getElementById("refreshDbBtn");

    this.itineraryModal = document.getElementById("itineraryModal");
    this.closeModalBtn = document.getElementById("closeModalBtn");
    this.modalTitle = document.getElementById("modalTitle");
    this.modalBody = document.getElementById("modalBody");

    this.metricsModal = document.getElementById("metricsModal");
    this.closeMetricsModalBtn = document.getElementById("closeMetricsModalBtn");
    this.metricsModalBody = document.getElementById("metricsModalBody");
    this.turnMetricsHistory = [];

    // Pipeline Step Elements
    this.stepMic = document.getElementById("stepMic");
    this.stepVAD = document.getElementById("stepVAD");
    this.stepSTT = document.getElementById("stepSTT");
    this.stepLLM = document.getElementById("stepLLM");
    this.stepTool = document.getElementById("stepTool");
    this.stepTTS = document.getElementById("stepTTS");

    this.activeTab = "patients";

    // Tab Buttons
    this.tabPatientsBtn = document.getElementById("tabPatientsBtn");
    this.tabAppointmentsBtn = document.getElementById("tabAppointmentsBtn");
    this.tabReportsBtn = document.getElementById("tabReportsBtn");

    this.canvasCtx = this.waveformCanvas ? this.waveformCanvas.getContext("2d") : null;
    this.analyser = null;

    this.initEvents();
    this.startWaveformAnimation();
    this.fetchActiveModelConfig();
    this.fetchDashboardData();
  }

  initEvents() {
    this.connectBtn.addEventListener("click", () => this.toggleConnection());

    if (this.tabPatientsBtn) {
      this.tabPatientsBtn.addEventListener("click", () => {
        this.activeTab = "patients";
        this.setActiveTabButton(this.tabPatientsBtn);
        this.fetchPatients();
      });
    }

    if (this.tabAppointmentsBtn) {
      this.tabAppointmentsBtn.addEventListener("click", () => {
        this.activeTab = "appointments";
        this.setActiveTabButton(this.tabAppointmentsBtn);
        this.fetchAppointments();
      });
    }

    if (this.tabReportsBtn) {
      this.tabReportsBtn.addEventListener("click", () => {
        this.activeTab = "reports";
        this.setActiveTabButton(this.tabReportsBtn);
        this.fetchBenchmarkReports();
      });
    }

    if (this.refreshDbBtn) {
      this.refreshDbBtn.addEventListener("click", () => this.fetchDashboardData());
    }

    if (this.closeModalBtn) {
      this.closeModalBtn.addEventListener("click", () => this.hideModal());
    }

    if (this.itineraryModal) {
      this.itineraryModal.addEventListener("click", (e) => {
        if (e.target === this.itineraryModal) this.hideModal();
      });
    }

    if (this.closeMetricsModalBtn) {
      this.closeMetricsModalBtn.addEventListener("click", () => this.hideMetricsModal());
    }

    if (this.metricsModal) {
      this.metricsModal.addEventListener("click", (e) => {
        if (e.target === this.metricsModal) this.hideMetricsModal();
      });
    }

    // Slider Event Listeners
    if (this.vadConfidence) {
      this.vadConfidence.addEventListener("input", () => {
        if (this.valVadConfidence) this.valVadConfidence.textContent = parseFloat(this.vadConfidence.value).toFixed(2);
      });
    }
    if (this.vadStartSecs) {
      this.vadStartSecs.addEventListener("input", () => {
        if (this.valVadStartSecs) this.valVadStartSecs.textContent = `${parseFloat(this.vadStartSecs.value).toFixed(2)}s`;
      });
    }
    if (this.vadStopSecs) {
      this.vadStopSecs.addEventListener("input", () => {
        if (this.valVadStopSecs) this.valVadStopSecs.textContent = `${parseFloat(this.vadStopSecs.value).toFixed(2)}s`;
      });
    }
    if (this.vadMinVolume) {
      this.vadMinVolume.addEventListener("input", () => {
        if (this.valVadMinVolume) this.valVadMinVolume.textContent = parseFloat(this.vadMinVolume.value).toFixed(2);
      });
    }
  }

  setActiveTabButton(activeBtn) {
    [this.tabPatientsBtn, this.tabAppointmentsBtn, this.tabReportsBtn].forEach((btn) => {
      if (btn) btn.classList.remove("active");
    });
    if (activeBtn) activeBtn.classList.add("active");
  }

  toggleConnection() {
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      this.disconnect();
    } else {
      this.connect();
    }
  }

  async connect() {
    this.updateStatus("connecting", "Connecting Call...");
    this.turnMetricsHistory = []; // Reset current session metrics history

    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const params = new URLSearchParams({
      vad_confidence: this.vadConfidence?.value || "0.70",
      vad_start_secs: this.vadStartSecs?.value || "0.25",
      vad_stop_secs: this.vadStopSecs?.value || "0.60",
      vad_min_volume: this.vadMinVolume?.value || "0.10",
    });

    const wsUrl = `${protocol}//${window.location.host}/ws?${params.toString()}`;

    try {
      if (!this.audioCtx) {
        this.audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
      }
      if (this.audioCtx.state === "suspended") {
        await this.audioCtx.resume();
      }

      this.ws = new WebSocket(wsUrl);
      this.ws.binaryType = "arraybuffer";

      this.ws.onopen = async () => {
        this.updateStatus("connected", "Call Active");
        this.connectBtn.querySelector("span").textContent = "End Voice Call";
        this.connectBtn.classList.add("connected");
        this.startCallTimer();
        await this.initMicrophone();
      };

      this.ws.onmessage = (event) => this.handleMessage(event);

      this.ws.onerror = (error) => {
        console.error("WebSocket error:", error);
        this.updateStatus("disconnected", "Connection Error");
      };

      this.ws.onclose = () => {
        this.updateStatus("disconnected", "Disconnected");
        this.resetControls();
        this.stopMicrophone();
        this.stopCallTimer();
        this.showLatencyBenchmarkModal();
        if (this.activeTab === "reports") {
          setTimeout(() => this.fetchBenchmarkReports(), 800);
        }
      };
    } catch (err) {
      console.error("Failed to connect WebSocket:", err);
      this.updateStatus("disconnected", "Connection Failed");
    }
  }

  disconnect() {
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
    this.stopMicrophone();
    this.resetControls();
    this.updateStatus("disconnected", "Disconnected");
    this.showLatencyBenchmarkModal();
    if (this.activeTab === "reports") {
      setTimeout(() => this.fetchBenchmarkReports(), 800);
    }
  }

  resetControls() {
    this.connectBtn.querySelector("span").textContent = "Start Voice Call";
    this.connectBtn.classList.remove("connected");
    this.highlightStep(null);
  }

  updateStatus(state, label) {
    if (this.statusDot) this.statusDot.className = `status-dot ${state}`;
    if (this.statusText) this.statusText.textContent = label;
  }

  highlightStep(stepElem) {
    [this.stepMic, this.stepVAD, this.stepSTT, this.stepLLM, this.stepTool, this.stepTTS].forEach((elem) => {
      if (elem) elem.classList.remove("active");
    });
    if (stepElem) {
      stepElem.classList.add("active");
    }
  }

  async initMicrophone() {
    try {
      this.audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
      this.analyser = this.audioCtx.createAnalyser();
      this.analyser.fftSize = 64;

      this.micStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          noiseSuppression: true,
          echoCancellation: true,
          autoGainControl: true,
          sampleRate: 16000
        },
        video: false
      });
      const source = this.audioCtx.createMediaStreamSource(this.micStream);
      source.connect(this.analyser);

      const gainNode = this.audioCtx.createGain();
      gainNode.gain.value = 1.0;
      source.connect(gainNode);

      const bufferSize = 4096;
      this.scriptProcessor = this.audioCtx.createScriptProcessor(bufferSize, 1, 1);

      this.scriptProcessor.onaudioprocess = (e) => {
        if (this.isMuted || !this.ws || this.ws.readyState !== WebSocket.OPEN) return;

        const inputBuffer = e.inputBuffer.getChannelData(0);
        const pcmData = new Int16Array(inputBuffer.length);
        for (let i = 0; i < inputBuffer.length; i++) {
          let s = Math.max(-1, Math.min(1, inputBuffer[i]));
          pcmData[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
        }

        this.ws.send(pcmData.buffer);
        this.highlightStep(this.stepMic);
      };

      gainNode.connect(this.scriptProcessor);
      // Route through a 0-gain node so Chrome keeps scriptProcessor running without echoing mic to speakers
      const muteGain = this.audioCtx.createGain();
      muteGain.gain.value = 0;
      this.scriptProcessor.connect(muteGain);
      muteGain.connect(this.audioCtx.destination);
      if (this.audioModeTag) this.audioModeTag.textContent = "Listening";
    } catch (err) {
      console.warn("Microphone access denied or error:", err);
      if (this.audioModeTag) this.audioModeTag.textContent = "Mic Error";
    }
  }

  startCallTimer() {
    this.callStartTime = Date.now();
    const timerEl = document.getElementById("callTimer");
    if (!timerEl) return;
    timerEl.textContent = "00:00";
    timerEl.classList.add("active");
    this.callTimerInterval = setInterval(() => {
      const elapsed = Math.floor((Date.now() - this.callStartTime) / 1000);
      const mm = String(Math.floor(elapsed / 60)).padStart(2, "0");
      const ss = String(elapsed % 60).padStart(2, "0");
      timerEl.textContent = `${mm}:${ss}`;
    }, 1000);
  }

  stopCallTimer() {
    if (this.callTimerInterval) {
      clearInterval(this.callTimerInterval);
      this.callTimerInterval = null;
    }
    this.callStartTime = null;
    const timerEl = document.getElementById("callTimer");
    if (timerEl) {
      timerEl.textContent = "00:00";
      timerEl.classList.remove("active");
    }
  }

  stopMicrophone() {
    if (this.scriptProcessor) {
      this.scriptProcessor.disconnect();
      this.scriptProcessor = null;
    }
    if (this.micStream) {
      this.micStream.getTracks().forEach((track) => track.stop());
      this.micStream = null;
    }
    if (this.audioCtx) {
      this.audioCtx.close();
      this.audioCtx = null;
    }
  }

  handleMessage(event) {
    if (typeof event.data === "string") {
      try {
        const msg = JSON.parse(event.data);

        if (msg.type === "metrics_update") {
          if (msg.data) this.turnMetricsHistory.push(msg.data);
        } else if (msg.type === "transcript") {
          this.highlightStep(this.stepSTT);
          if (msg.text) {
            this.appendTranscriptMessage("user", msg.text);
          }
        } else if (msg.type === "text") {
          if (typeof msg.text === "string" && msg.text.startsWith("__METRICS__:")) {
            try {
              const rawJson = msg.text.replace("__METRICS__:", "").replace(/'/g, '"');
              const metricsObj = JSON.parse(rawJson);
              if (metricsObj && metricsObj.data) {
                this.turnMetricsHistory.push(metricsObj.data);
              }
            } catch (e) {
              console.log("Metrics payload parse notice:", e);
            }
          } else {
            this.highlightStep(this.stepLLM);
            this.appendTranscriptMessage("assistant", msg.text);
          }
        } else if (msg.type === "tool_call") {
          this.handleToolCallEvent(msg);
        } else if (msg.type === "audio") {
          this.highlightStep(this.stepTTS);
          this.playAudioChunk(msg.data, msg.sample_rate || 24000);
        } else if (msg.type === "vad") {
          if (msg.event === "user_started_speaking") {
            this.highlightStep(this.stepVAD);
            this.stopAudioPlayback();
            this.currentAssistantTranscriptElem = null;
          }
        } else if (msg.type === "pipeline_event") {
          if (msg.event === "interruption") {
            this.stopAudioPlayback();
            this.currentAssistantTranscriptElem = null;
          }
        }
      } catch (err) {
        console.error("Error parsing WebSocket JSON message:", err);
      }
    } else if (event.data instanceof ArrayBuffer) {
      this.playAudioArrayBuffer(event.data);
    }
  }

  appendTranscriptMessage(role, text) {
    const container = document.getElementById("transcriptFeedBox");
    if (!container) return;
    const placeholder = container.querySelector(".transcript-placeholder");
    if (placeholder) placeholder.remove();

    if (role === "assistant" && this.currentAssistantTranscriptElem) {
      this.currentAssistantTranscriptElem.textContent += text;
      container.scrollTop = container.scrollHeight;
      return;
    }

    const item = document.createElement("div");
    item.className = `transcript-item ${role}`;
    
    if (role === "user") {
      item.innerHTML = `<strong>🗣️ User (STT):</strong> "${text}"`;
      this.currentAssistantTranscriptElem = null;
    } else {
      item.innerHTML = `<strong>🧠 Alex (LLM):</strong> <span>${text}</span>`;
      this.currentAssistantTranscriptElem = item.querySelector("span");
    }

    container.appendChild(item);
    container.scrollTop = container.scrollHeight;
  }

  handleToolCallEvent(msg) {
    this.highlightStep(this.stepTool);

    const toolMeta = {
      "end_call":                     { name: "End Call",                badgeId: "badgeEndCall" },
      "lookup_patient":               { name: "Lookup Patient",           badgeId: "badgeLookupPatient" },
      "create_patient":               { name: "Create Patient",           badgeId: "badgeLookupPatient" },
      "get_patient_record":           { name: "Get Patient Record",       badgeId: "badgePatientRecord" },
      "check_appointment_availability": { name: "Check Availability",    badgeId: "badgeCheckAvailability" },
      "book_appointment":             { name: "Book Appointment",         badgeId: "badgeBookAppointment" },
    };

    const meta = toolMeta[msg.name] || { name: msg.name, badgeId: null };

    if (meta.badgeId) {
      const badgeElem = document.getElementById(meta.badgeId);
      if (badgeElem) {
        badgeElem.classList.add("active");
        setTimeout(() => badgeElem.classList.remove("active"), 6000);
      }
    }

    if (msg.status === "completed") {
      if (["book_appointment", "create_patient", "lookup_patient"].includes(msg.name)) {
        this.fetchDashboardData();
      }
    }
  }

  async fetchDashboardData() {
    if (this.activeTab === "appointments") {
      await this.fetchAppointments();
    } else if (this.activeTab === "reports") {
      await this.fetchBenchmarkReports();
    } else {
      await this.fetchPatients();
    }
  }

  async fetchActiveModelConfig() {
    try {
      const res = await fetch("/api/config");
      if (!res.ok) return;
      const data = await res.json();

      const sttEl = document.getElementById("activeSttModel");
      const llmEl = document.getElementById("activeLlmModel");
      const ttsEl = document.getElementById("activeTtsModel");

      if (sttEl && data.stt) sttEl.textContent = data.stt;
      if (llmEl && data.llm) llmEl.textContent = data.llm;
      if (ttsEl && data.tts) ttsEl.textContent = data.tts;

      // Update flow sub-labels
      const stepSttSub = document.querySelector("#stepSTT .step-sub");
      const stepLlmSub = document.querySelector("#stepLLM .step-sub");
      const stepTtsSub = document.querySelector("#stepTTS .step-sub");

      if (stepSttSub && data.stt_provider) {
        stepSttSub.textContent = data.stt_provider === "parakeet" ? "Parakeet TDT" : "Faster-Whisper";
      }
      if (stepLlmSub && data.llm_provider) {
        stepLlmSub.textContent = data.llm_provider === "anthropic" ? "Claude 3.5" : "Ollama LLM";
      }
      if (stepTtsSub && data.tts_provider) {
        stepTtsSub.textContent = data.tts_provider === "chatterbox" ? "Chatterbox" : (data.tts_provider === "kokoro" ? "Kokoro 82M" : "EdgeTTS");
      }
    } catch (err) {
      console.warn("Could not fetch active model config:", err);
    }
  }

  async fetchPatients() {
    if (!this.dbBookingsContainer) return;
    try {
      const res = await fetch("/api/patients");
      if (!res.ok) return;
      const patients = await res.json();

      if (!patients || patients.length === 0) {
        this.dbBookingsContainer.innerHTML = `
          <div class="db-placeholder">
            <div class="placeholder-icon">🏥</div>
            <h3>No Patient Profiles Found</h3>
            <p>Click <strong>Start Voice Call</strong> to interact with the healthcare assistant.</p>
          </div>
        `;
        return;
      }

      this.dbBookingsContainer.innerHTML = "";
      patients.forEach((p) => {
        const card = document.createElement("div");
        card.className = "patient-card";

        card.innerHTML = `
          <div class="card-top">
            <div class="card-title">👤 ${p.name}</div>
            <span class="id-badge">${p.patient_id}</span>
          </div>
          <div class="card-grid">
            <div class="card-grid-item">
              <span>DATE OF BIRTH</span>
              <strong>${p.date_of_birth}</strong>
            </div>
            <div class="card-grid-item">
              <span>ASSIGNED DOCTOR</span>
              <strong>${p.doctor_name} (${p.doctor_id})</strong>
            </div>
          </div>
          <div style="font-size:0.8rem; color:#475569;">
            <strong>History Summary:</strong> ${p.history_summary || 'None'}
          </div>
          <button class="view-itin-btn" style="margin-top:10px;">📋 View Medical Record Details</button>
        `;

        card.querySelector(".view-itin-btn").addEventListener("click", () => {
          const detailText = `### Patient Profile: ${p.name}\n- **ID**: ${p.patient_id}\n- **Date of Birth**: ${p.date_of_birth}\n- **Assigned Doctor**: ${p.doctor_name} (${p.doctor_id})\n\n### Clinical History\n${p.history_summary}\n\n### Access Status\nVerified in SQLite Database.`;
          this.showItineraryModal(`Medical Record: ${p.name}`, detailText);
        });

        this.dbBookingsContainer.appendChild(card);
      });
    } catch (err) {
      console.error("Error fetching patients:", err);
    }
  }

  async fetchAppointments() {
    if (!this.dbBookingsContainer) return;
    try {
      const res = await fetch("/api/appointments");
      if (!res.ok) return;
      const appointments = await res.json();

      if (!appointments || appointments.length === 0) {
        this.dbBookingsContainer.innerHTML = `
          <div class="db-placeholder">
            <div class="placeholder-icon">📅</div>
            <h3>No Appointments Booked Yet</h3>
            <p>Click <strong>Start Voice Call</strong> and say: <em>"I'd like to book an appointment with Dr. Sarah for Thursday."</em></p>
          </div>
        `;
        return;
      }

      this.dbBookingsContainer.innerHTML = "";
      appointments.forEach((a) => {
        const card = document.createElement("div");
        card.className = "appointment-card";

        card.innerHTML = `
          <div class="card-top">
            <div class="card-title">📅 Appointment #${a.appointment_id}</div>
            <span class="id-badge" style="background:#dcfce7; color:#166534;">CONFIRMED</span>
          </div>
          <div class="card-grid">
            <div class="card-grid-item">
              <span>PATIENT</span>
              <strong>${a.patient_name} (${a.patient_id})</strong>
            </div>
            <div class="card-grid-item">
              <span>DOCTOR</span>
              <strong>${a.doctor_name} (${a.doctor_id})</strong>
            </div>
            <div class="card-grid-item">
              <span>DATE</span>
              <strong>${a.date}</strong>
            </div>
            <div class="card-grid-item">
              <span>TIME SLOT</span>
              <strong>${a.time}</strong>
            </div>
          </div>
        `;

        this.dbBookingsContainer.appendChild(card);
      });
    } catch (err) {
      console.error("Error fetching appointments:", err);
    }
  }

  async fetchBenchmarkReports() {
    if (!this.dbBookingsContainer) return;
    try {
      const res = await fetch("/api/benchmark-reports");
      if (!res.ok) return;
      const reports = await res.json();

      if (!reports || reports.length === 0) {
        this.dbBookingsContainer.innerHTML = `
          <div class="db-placeholder">
            <div class="placeholder-icon">📊</div>
            <h3>No Benchmark Sessions Recorded</h3>
            <p>Click <strong>Start Voice Call</strong> to run a latency benchmark test.</p>
          </div>
        `;
        return;
      }

      this.dbBookingsContainer.innerHTML = "";
      reports.forEach((rep) => {
        const card = document.createElement("div");
        card.className = "report-card";

        const dt = new Date(rep.created_at || Date.now()).toLocaleString();
        const stt = rep.stt_model || "Parakeet TDT 0.6B";
        const llm = rep.llm_model || "Qwen 2.5 14B";
        const tts = rep.tts_model || "Kokoro 82M";

        // Support both new nested latency_performance_metrics and legacy top-level fields
        const perf = rep.latency_performance_metrics || rep;
        const e2eVal = perf.e2e_p50_ms ?? rep.e2e_p50_ms;
        const toolMeta = rep.tool_calling_metrics;

        const toolAccuracyBadge = toolMeta && toolMeta.total_tool_calls > 0
          ? `<span class="id-badge" style="background:#e0f2fe; color:#0369a1; font-weight:600;">🎯 Tools: ${toolMeta.tool_calling_accuracy_pct}% (${toolMeta.successful_tool_calls}/${toolMeta.total_tool_calls})</span>`
          : "";

        card.innerHTML = `
          <div class="card-top">
            <div class="card-title">📊 Session #${rep.session_id}</div>
            <div style="display:flex; gap:6px; align-items:center;">
              ${toolAccuracyBadge}
              <span class="id-badge">${rep.total_turns} Turns</span>
            </div>
          </div>
          <div class="card-grid">
            <div class="card-grid-item">
              <span>E2E MEDIAN (P50)</span>
              <strong style="color: #6366f1; font-size: 1.05rem;">${e2eVal != null ? Number(e2eVal).toFixed(0) + ' ms' : '-'}</strong>
            </div>
            <div class="card-grid-item">
              <span>CREATED AT</span>
              <strong>${dt}</strong>
            </div>
            <div class="card-grid-item" style="grid-column: span 2;">
              <span>MODELS EVALUATED</span>
              <strong style="font-size:0.82rem; color: #475569;">STT: ${stt} • LLM: ${llm} • TTS: ${tts}</strong>
            </div>
          </div>
          <button class="view-report-btn">📊 View Benchmark Report</button>
        `;

        card.querySelector(".view-report-btn").addEventListener("click", () => {
          const reportData = rep.report || rep;
          const turns = reportData.latency_performance_metrics?.turns || reportData.turns;
          if (turns && turns.length > 0) {
            this.renderBenchmarkModalContent(turns, reportData);
          } else {
            alert("No turn-by-turn metrics details stored for this session.");
          }
        });

        this.dbBookingsContainer.appendChild(card);
      });
    } catch (err) {
      console.error("Error fetching benchmark reports:", err);
    }
  }

  showItineraryModal(title, itineraryText) {
    if (!this.itineraryModal) return;
    this.modalTitle.textContent = title;
    
    let html = (itineraryText || "No record text available.")
      .replace(/### (.*)/g, '<h3>$1</h3>')
      .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
      .replace(/\n\n/g, '<br/><br/>')
      .replace(/\n/g, '<br/>');

    this.modalBody.innerHTML = html;
    this.itineraryModal.classList.remove("hidden");
  }

  hideModal() {
    if (this.itineraryModal) this.itineraryModal.classList.add("hidden");
  }

  hideMetricsModal() {
    if (this.metricsModal) this.metricsModal.classList.add("hidden");
  }

  renderBenchmarkModalContent(turns, summaryInfo = null) {
    if (!turns || turns.length === 0) return;
    if (!this.metricsModal || !this.metricsModalBody) return;

    const calcPercentile = (arr, p) => {
      if (!arr || arr.length === 0) return 0;
      const sorted = [...arr].sort((a, b) => a - b);
      const idx = Math.floor((sorted.length - 1) * (p / 100));
      return sorted[idx] || 0;
    };

    const stts = turns.map((t) => t.stt?.turnaround_ms || 0).filter((v) => v > 0);
    const llms = turns.map((t) => t.llm?.ttft_ms || 0).filter((v) => v > 0);
    const ttss = turns.map((t) => t.tts?.ttfa_ms || 0).filter((v) => v > 0);
    const e2es = turns.map((t) => t.e2e_latency_ms || 0).filter((v) => v > 0);

    const perf = summaryInfo?.latency_performance_metrics || summaryInfo || {};

    const sttP50 = Number(perf.stt_p50_ms ?? calcPercentile(stts, 50)).toFixed(0);
    const sttP95 = Number(perf.stt_p95_ms ?? calcPercentile(stts, 95)).toFixed(0);
    const llmP50 = Number(perf.llm_p50_ms ?? calcPercentile(llms, 50)).toFixed(0);
    const llmP95 = Number(perf.llm_p95_ms ?? calcPercentile(llms, 95)).toFixed(0);
    const ttsP50 = Number(perf.tts_p50_ms ?? calcPercentile(ttss, 50)).toFixed(0);
    const ttsP95 = Number(perf.tts_p95_ms ?? calcPercentile(ttss, 95)).toFixed(0);
    const e2eP50 = Number(perf.e2e_p50_ms ?? calcPercentile(e2es, 50)).toFixed(0);
    const e2eP95 = Number(perf.e2e_p95_ms ?? calcPercentile(e2es, 95)).toFixed(0);

    const latest = turns[turns.length - 1];
    const sttModel = summaryInfo?.stt_model || latest.stt?.model || "Parakeet TDT 0.6B";
    const llmModel = summaryInfo?.llm_model || latest.llm?.model || "Claude / Qwen";
    const ttsModel = summaryInfo?.tts_model || latest.tts?.model || "Kokoro / Chatterbox";
    const toolMeta = summaryInfo?.tool_calling_metrics;

    let toolCallingCardHtml = "";
    if (toolMeta && toolMeta.total_tool_calls > 0) {
      toolCallingCardHtml = `
        <div class="percentiles-container" style="margin-top: 12px; border-left: 4px solid #0284c7;">
          <div class="percentiles-header" style="color: #0369a1;">🛠️ Tool Calling Performance Metrics</div>
          <div class="percentile-rows">
            <div class="percentile-row">
              <span class="percentile-name">Tool Executions</span>
              <div class="percentile-badges">
                <span class="p-badge">Total: <strong>${toolMeta.total_tool_calls}</strong></span>
                <span class="p-badge" style="background:#dcfce7; color:#15803d;">Success: <strong>${toolMeta.successful_tool_calls}</strong></span>
                ${toolMeta.failed_tool_calls > 0 ? `<span class="p-badge" style="background:#fee2e2; color:#991b1b;">Failed: <strong>${toolMeta.failed_tool_calls}</strong></span>` : ''}
              </div>
            </div>
            <div class="percentile-row">
              <span class="percentile-name">Tool Calling Accuracy Rate</span>
              <div class="percentile-badges">
                <span class="p-badge" style="background:#e0f2fe; color:#0369a1; font-weight:700; font-size:0.95rem;">${toolMeta.tool_calling_accuracy_pct}% Accuracy</span>
              </div>
            </div>
          </div>
        </div>
      `;
    }

    let rowsHtml = turns.map((t) => `
      <tr>
        <td>#${t.turn_id}</td>
        <td>${t.vad?.stop_delay_ms ? t.vad.stop_delay_ms.toFixed(0) + ' ms' : '300 ms'}</td>
        <td>${t.stt?.audio_duration_ms ? (t.stt.audio_duration_ms / 1000).toFixed(1) + 's' + (t.stt?.rtf ? ' (' + t.stt.rtf.toFixed(2) + ' RTF)' : '') : '—'}</td>
        <td>${t.stt?.turnaround_ms ? t.stt.turnaround_ms.toFixed(0) + ' ms' : '-'}</td>
        <td>${t.llm?.ttft_ms ? t.llm.ttft_ms.toFixed(0) + ' ms' : '-'}</td>
        <td>${t.tts?.ttfa_ms ? t.tts.ttfa_ms.toFixed(0) + ' ms' : '-'}</td>
        <td>${t.interrupted ? '<span class="id-badge" style="background:#fee2e2; color:#991b1b; padding:2px 6px;">⚡ Yes</span>' : '<span style="color:#64748b;">No</span>'}</td>
        <td><strong>${t.e2e_latency_ms ? t.e2e_latency_ms.toFixed(0) + ' ms' : '-'}</strong></td>
      </tr>
    `).join("");

    this.metricsModalBody.innerHTML = `
      <div class="benchmark-summary-grid">
        <div class="metric-stat-card highlight-card">
          <div class="metric-card-label">Speech-to-Speech E2E</div>
          <div class="metric-card-val">${e2eP50} ms</div>
          <div class="metric-card-sub">p50 Median Response</div>
        </div>
        <div class="metric-stat-card">
          <div class="metric-card-label">STT Turnaround</div>
          <div class="metric-card-val">${sttP50} ms</div>
          <div class="metric-card-sub">${sttModel}</div>
        </div>
        <div class="metric-stat-card">
          <div class="metric-card-label">LLM TTFT</div>
          <div class="metric-card-val">${llmP50} ms</div>
          <div class="metric-card-sub">${llmModel}</div>
        </div>
        <div class="metric-stat-card">
          <div class="metric-card-label">TTS TTFA</div>
          <div class="metric-card-val">${ttsP50} ms</div>
          <div class="metric-card-sub">${ttsModel}</div>
        </div>
      </div>

      <div class="percentiles-container">
        <div class="percentiles-header">Session Benchmark Percentiles (p50 / p95)</div>
        <div class="percentile-rows">
          <div class="percentile-row">
            <span class="percentile-name">Speech-to-Speech E2E Latency</span>
            <div class="percentile-badges">
              <span class="p-badge">p50: <strong>${e2eP50}ms</strong></span>
              <span class="p-badge">p95: <strong>${e2eP95}ms</strong></span>
            </div>
          </div>
          <div class="percentile-row">
            <span class="percentile-name">STT Turnaround (${sttModel})</span>
            <div class="percentile-badges">
              <span class="p-badge">p50: <strong>${sttP50}ms</strong></span>
              <span class="p-badge">p95: <strong>${sttP95}ms</strong></span>
            </div>
          </div>
          <div class="percentile-row">
            <span class="percentile-name">LLM Time-To-First-Token (${llmModel})</span>
            <div class="percentile-badges">
              <span class="p-badge">p50: <strong>${llmP50}ms</strong></span>
              <span class="p-badge">p95: <strong>${llmP95}ms</strong></span>
            </div>
          </div>
          <div class="percentile-row">
            <span class="percentile-name">TTS Time-To-First-Audio (${ttsModel})</span>
            <div class="percentile-badges">
              <span class="p-badge">p50: <strong>${ttsP50}ms</strong></span>
              <span class="p-badge">p95: <strong>${ttsP95}ms</strong></span>
            </div>
          </div>
        </div>
      </div>

      ${toolCallingCardHtml}

      <div class="turns-table-wrapper">
        <table class="turns-table">
          <thead>
            <tr>
              <th>Turn</th>
              <th>VAD Delay</th>
              <th>Audio Duration (RTF)</th>
              <th>STT Latency</th>
              <th>LLM TTFT</th>
              <th>TTS TTFA</th>
              <th>Barge-In</th>
              <th>E2E Latency</th>
            </tr>
          </thead>
          <tbody>
            ${rowsHtml}
          </tbody>
        </table>
      </div>
    `;

    this.metricsModal.classList.remove("hidden");
  }

  showLatencyBenchmarkModal() {
    if (!this.turnMetricsHistory || this.turnMetricsHistory.length === 0) {
      console.log("No completed turn metrics recorded for this session.");
      return;
    }
    this.renderBenchmarkModalContent(this.turnMetricsHistory);
  }

  // Audio Waveform Visualizer & Audio Playback Helpers
  startWaveformAnimation() {
    if (!this.waveformCanvas || !this.canvasCtx) return;
    const canvas = this.waveformCanvas;
    const ctx = this.canvasCtx;

    const draw = () => {
      requestAnimationFrame(draw);

      ctx.fillStyle = "#0f172a";
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      if (!this.analyser) {
        ctx.strokeStyle = "#334155";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(0, canvas.height / 2);
        ctx.lineTo(canvas.width, canvas.height / 2);
        ctx.stroke();
        return;
      }

      const bufferLength = this.analyser.frequencyBinCount;
      const dataArray = new Uint8Array(bufferLength);
      this.analyser.getByteFrequencyData(dataArray);

      const barWidth = (canvas.width / bufferLength) * 2.5;
      let x = 0;

      for (let i = 0; i < bufferLength; i++) {
        const barHeight = (dataArray[i] / 255) * canvas.height;

        const gradient = ctx.createLinearGradient(0, canvas.height, 0, 0);
        gradient.addColorStop(0, "#6366f1");
        gradient.addColorStop(1, "#a855f7");

        ctx.fillStyle = gradient;
        ctx.fillRect(x, canvas.height - barHeight, barWidth - 1, barHeight);

        x += barWidth;
      }
    };

    draw();
  }

  playAudioChunk(base64Data, sampleRate = 24000) {
    try {
      const binary = atob(base64Data);
      const len = binary.length;
      const bytes = new Uint8Array(len);
      for (let i = 0; i < len; i++) {
        bytes[i] = binary.charCodeAt(i);
      }
      this.playAudioArrayBuffer(bytes.buffer, sampleRate);
    } catch (e) {
      console.error("Error decoding audio chunk:", e);
    }
  }

  async playAudioArrayBuffer(arrayBuffer, sampleRate = 24000) {
    if (!this.audioCtx) {
      this.audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: sampleRate });
      this.nextStartTime = 0;
    }
    if (this.audioCtx.state === "suspended") {
      await this.audioCtx.resume();
    }

    this.audioCtx.decodeAudioData(
      arrayBuffer.slice(0),
      (buffer) => {
        const source = this.audioCtx.createBufferSource();
        source.buffer = buffer;
        source.connect(this.audioCtx.destination);
        const currentTime = this.audioCtx.currentTime;
        if (!this.nextStartTime || this.nextStartTime < currentTime) {
          this.nextStartTime = currentTime + 0.05;
        }
        source.start(this.nextStartTime);
        this.nextStartTime += buffer.duration;
        if (!this.activeAudioSources) this.activeAudioSources = [];
        this.activeAudioSources.push(source);
        source.onended = () => {
          const idx = this.activeAudioSources.indexOf(source);
          if (idx !== -1) this.activeAudioSources.splice(idx, 1);
        };
      },
      (err) => {
        this.playRawPCM(arrayBuffer, sampleRate);
      }
    );
  }

  playRawPCM(arrayBuffer, sampleRate = 24000) {
    if (!this.audioCtx) return;
    const int16Array = new Int16Array(arrayBuffer);
    if (int16Array.length === 0) return;

    const buffer = this.audioCtx.createBuffer(1, int16Array.length, sampleRate);
    const channelData = buffer.getChannelData(0);
    for (let i = 0; i < int16Array.length; i++) {
      channelData[i] = int16Array[i] / 32768.0;
    }

    const source = this.audioCtx.createBufferSource();
    source.buffer = buffer;
    source.connect(this.audioCtx.destination);

    const currentTime = this.audioCtx.currentTime;
    if (!this.nextStartTime || this.nextStartTime < currentTime) {
      this.nextStartTime = currentTime + 0.05;
    }
    source.start(this.nextStartTime);
    this.nextStartTime += buffer.duration;

    if (!this.activeAudioSources) this.activeAudioSources = [];
    this.activeAudioSources.push(source);
    source.onended = () => {
      const idx = this.activeAudioSources.indexOf(source);
      if (idx !== -1) this.activeAudioSources.splice(idx, 1);
    };
  }

  stopAudioPlayback() {
    if (this.activeAudioSources && this.activeAudioSources.length > 0) {
      this.activeAudioSources.forEach((src) => {
        try {
          src.stop();
        } catch (e) {}
      });
      this.activeAudioSources = [];
    }
    if (this.audioCtx) {
      this.nextStartTime = this.audioCtx.currentTime;
    } else {
      this.nextStartTime = 0;
    }
  }
}

document.addEventListener("DOMContentLoaded", () => {
  window.pipecatClient = new PipecatWebClient();
});
