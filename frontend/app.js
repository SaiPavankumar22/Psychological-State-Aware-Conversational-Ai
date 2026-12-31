const $ = (id) => document.getElementById(id);
/* ============================================================
   Application Logic
   ============================================================ */

// --- State ---
let mediaRecorder;
let audioChunks = [];
let ws;
let isRecording = false;
let stream;
let playback;
let reveal = 0;
const mobile = matchMedia('(max-width:800px)');
function toggleSidebar() {
  document.body.classList.toggle(mobile.matches ? 'drawer' : 'collapsed');
}
function closeSidebar() {
  document.body.classList.remove('drawer');
}
const voice = $('voiceSelect');
const voiceList = $('voiceList');
const voiceOptions = [...voiceList.querySelectorAll('button')];
const voicePicker = voice.parentElement;
function selectVoice(option) {
  voice.value = option.value;
  const name = option.querySelector('span').textContent;
  $('voiceLabel').textContent = name;
  voice.setAttribute('aria-label', `Assistant voice: ${name}`);
  voiceOptions.forEach((item) => item.setAttribute('aria-pressed', item === option));
}
function setPickerOpen(open) {
  voiceList.hidden = !open;
  voice.setAttribute('aria-expanded', open);
  if (open) voiceList.querySelector('[aria-pressed="true"]').focus();
}
selectVoice(voiceList.querySelector('[aria-pressed="true"]'));
voice.onclick = () => setPickerOpen(voiceList.hidden);
voiceOptions.forEach((option) => {
  option.onclick = () => {
    selectVoice(option);
    setPickerOpen(false);
    voice.focus();
  };
});
voicePicker.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && !voiceList.hidden) {
    setPickerOpen(false);
    voice.focus();
  } else if (['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(event.key)) {
    event.preventDefault();
    if (voiceList.hidden) return setPickerOpen(true);
    const count = voiceOptions.length;
    const delta = event.key === 'ArrowDown' ? 1 : -1;
    const next = (voiceOptions.indexOf(event.target) + delta + count) % count;
    voiceOptions[event.key === 'Home' ? 0 : event.key === 'End' ? count - 1 : next].focus();
  }
});
function dismissVoicePicker(event) {
  if (!voiceList.hidden && !voicePicker.contains(event.target)) setPickerOpen(false);
}
document.addEventListener('pointerdown', dismissVoicePicker);
document.addEventListener('focusin', dismissVoicePicker);
let lastSentPayload = null;
let wsReconnectAttempts = 0;
const WS_MAX_RECONNECT = 5;
const WS_BASE_DELAY = 1000;

// --- DOM References ---

const ringArea = document.querySelector('.ring-area');
const ring = $('assistantRing');
const statusEl = $('status');
const startBtn = $('startBtn');
const stopBtn = $('stopBtn');
const transcriptEl = $('transcript');
const responseEl = $('response');
const errorBox = $('errorBox');
const transcriptBox = $('transcriptBox');
const responseBox = $('responseBox');
const stateInfo = $('stateInfo');
const turnCount = $('turnCount');
const modeBadge = $('modeBadge');
const thinkingIndicator = $('thinkingIndicator');
const thinkingText = $('thinkingText');
const emotionHistory = [];

// ============================================================
// SESSION PERSISTENCE (localStorage)
// ============================================================

// Only the selected ID lives in browser storage. The server owns the archive.
let sessionId = null;
let sessionsCache = [];
let sessionsBusy = false;
let completedTurn = null;

async function sessionsApi(path = '', method = 'GET') {
  const response = await fetch(`/api/sessions${path}`, { method, cache: 'no-store' });
  if (!response.ok) throw new Error(`Session request failed (${response.status})`);
  return response.json();
}

function upsertLocalSession(id, title, turns) {
  const sessions = sessionsCache;
  const existing = sessions.find((s) => s.session_id === id);
  if (existing) {
    if (title && existing.title === 'New Conversation') existing.title = title.slice(0, 50);
    if (turns !== undefined) existing.turn_count = turns;
    existing.last_updated = new Date().toISOString();
  } else {
    sessions.unshift({
      session_id: id,
      title: title?.slice(0, 50) || 'New Conversation',
      turn_count: turns || 0,
      created_at: new Date().toISOString(),
      last_updated: new Date().toISOString(),
    });
  }
  sessions.sort((a, b) => (b.last_updated || '').localeCompare(a.last_updated || ''));
}

// ============================================================
// SIDEBAR
// ============================================================

function renderSidebar() {
  let sessions = sessionsCache;
  const sessionList = $('sessionList');
  const searchInput = $('sessionSearchInput');

  if (searchInput && searchInput.value.trim()) {
    const q = searchInput.value.toLowerCase().trim();
    sessions = sessions.filter((s) => (s.title || '').toLowerCase().includes(q));
  }

  if (sessions.length === 0) {
    const isSearching = searchInput && searchInput.value.trim();
    sessionList.innerHTML = `<div class="session-empty">${isSearching ? 'No matches' : 'No conversations yet'}</div>`;
    return;
  }

  sessionList.innerHTML = sessions
    .map((s) => {
      const isActive = s.session_id === sessionId;
      const date = new Date(s.last_updated);
      const timeStr = date.toLocaleString('en-US', {
        month: 'short',
        day: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
      });
      const title = s.title || 'New Conversation';
      const turns = s.turn_count || 0;
      return `
      <div class="session-item ${isActive ? 'active' : ''}">
        <button class="session-info" data-session="${escapeHtml(s.session_id)}">
          <div class="session-title">${escapeHtml(title)}</div>
          <div class="session-meta">${timeStr} · ${turns} turn${turns !== 1 ? 's' : ''}</div>
        </button>
        <button class="delete-btn" aria-label="Delete conversation" title="Delete">✕</button>
      </div>`;
    })
    .join('');
}

$('sessionList').onclick = (event) => {
  const row = event.target.closest('.session-item');
  if (!row) return;
  const id = row.querySelector('[data-session]').dataset.session;
  if (event.target.closest('.delete-btn')) deleteSession(event, id);
  else switchToSession(id);
};

async function sessionAction(action, failure) {
  if (sessionsBusy) return;
  if (startBtn.disabled) return showStatus('Finish the current turn first');
  sessionsBusy = true;
  try {
    await action();
  } catch {
    showError(failure);
  } finally {
    sessionsBusy = false;
  }
}

function activateSession(id) {
  sessionId = id;
  if (id) localStorage.setItem('sonaSession', id);
  else localStorage.removeItem('sonaSession');
  clearConversationUI();
  renderSidebar();
}

function addEarlierTurn(turn) {
  const item = document.createElement('div');
  for (const [name, text] of [
    ['You', turn.user_utterance],
    ['Sona', turn.system_response],
  ]) {
    const heading = document.createElement('h2');
    heading.textContent = name;
    const message = document.createElement('p');
    message.textContent = stripMarkdown(text);
    item.append(heading, message);
  }
  $('pastTurns').append(item);
  $('history').hidden = false;
  $('historyTitle').textContent = `Earlier turns (${$('pastTurns').childElementCount})`;
}

async function restoreSession(id) {
  const { turns } = await sessionsApi('/' + encodeURIComponent(id));
  activateSession(id);
  if (!turns.length) return;
  for (const turn of turns.slice(0, -1)) addEarlierTurn(turn);
  $('history').open = turns.length > 1;
  $('pastTurns').scrollTop = $('pastTurns').scrollHeight;
  completedTurn = turns.at(-1);
  transcriptBox.classList.remove('hidden');
  responseBox.classList.remove('hidden');
  transcriptEl.textContent = completedTurn.user_utterance;
  responseEl.textContent = stripMarkdown(completedTurn.system_response);
  updateState(completedTurn);
  const option = voiceOptions.find((o) => o.value === completedTurn.voice_name);
  if (option) selectVoice(option);
  const t = completedTurn.tts_params;
  $('voiceDetail').textContent = `${t.mode} · ${t.style} · rate ${t.rate} · pitch ${t.pitch}`;
  $('memSessionId').textContent = id.slice(0, 12) + '…';
  $('memTurnCount').textContent = turns.length;
  for (const turn of turns.slice(-20)) emotionHistory.push({ ...turn.adaptive_state, turn: turn.turn_count });
  drawSparkline();
}

function loadSessions() {
  return sessionAction(async () => {
    sessionsCache = (await sessionsApi()).sessions;
    renderSidebar();
    const current = localStorage.getItem('sonaSession');
    if (sessionsCache.some((s) => s.session_id === current)) await restoreSession(current);
  }, 'Could not load saved conversations. Reload to retry.');
}

async function newSession() {
  const meta = await sessionsApi('/new', 'POST');
  if (!meta.session_id) throw new Error('Session was not created');
  sessionsCache.unshift(meta);
  return meta.session_id;
}

function createNewSession() {
  return sessionAction(async () => {
    closeSidebar();
    const id = await newSession();
    $('sessionSearchInput').value = '';
    activateSession(id);
    showStatus('New session created', 'success');
  }, 'Could not create a conversation. Please retry.');
}

function switchToSession(id) {
  return sessionAction(async () => {
    closeSidebar();
    await restoreSession(id);
  }, 'Could not load that conversation. Please retry.');
}

function deleteSession(event, id) {
  event.stopPropagation();
  return sessionAction(async () => {
    if (!confirm('Delete this conversation and its saved memories?')) return;
    const result = await sessionsApi('/' + encodeURIComponent(id), 'DELETE');
    if (result.success !== true) throw new Error('Deletion not confirmed');
    sessionsCache = sessionsCache.filter((s) => s.session_id !== id);
    if (id === sessionId) activateSession(null);
    else renderSidebar();
    showStatus('Session deleted', 'success');
  }, 'Deletion not confirmed. Please retry.');
}

const originalDebug = $('debugSection').innerHTML;
function clearConversationUI() {
  reveal++;
  completedTurn = null;
  $('pastTurns').replaceChildren();
  $('history').hidden = true;
  $('history').open = false;
  emotionHistory.length = 0;
  $('debugSection').innerHTML = originalDebug;
  turnCount.textContent = sessionsCache.find((s) => s.session_id === sessionId)?.turn_count || 0;
  modeBadge.textContent = 'Instant';
  document.querySelectorAll('.meters strong').forEach((el) => (el.textContent = '—'));
  document.querySelectorAll('.track div').forEach((el) => (el.style.width = '0'));
  transcriptEl.textContent = '';
  responseEl.textContent = '';
  transcriptBox.classList.add('hidden');
  responseBox.classList.add('hidden');

  hideThinking();
}

// ============================================================
// SEARCH / EXPORT / DEBUG
// ============================================================

function filterSessions() {
  renderSidebar();
}

function exportConversation() {
  return sessionAction(async () => {
    const archive = await sessionsApi('/export');
    const blob = new Blob([JSON.stringify(archive, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `sona_${new Date().toISOString().slice(0, 10)}.json`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
    showStatus('Conversation export prepared', 'success');
  }, 'Export failed. Please retry.');
}

function toggleDebugPanels() {
  const section = $('debugSection');
  closeSidebar();
  const open = section.style.display === 'none';
  section.style.display = open ? '' : 'none';
  $('details').setAttribute('aria-expanded', open);
  if (open) {
    section.scrollIntoView();
    drawSparkline();
  }
}

// ============================================================
// STATUS / THINKING
// ============================================================

let toastTimer;
function showError(message) {
  const text = message.startsWith('❌') ? message : '❌ ' + message;
  errorBox.textContent = text;
  errorBox.className = 'toast error';
  errorBox.classList.remove('hidden');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => errorBox.classList.add('hidden'), 5000);
}

function showStatus(message, type = 'info') {
  const icons = { success: '✓', error: '✕', info: 'ℹ' };
  errorBox.textContent = (icons[type] || '') + ' ' + message;
  errorBox.className = `toast ${type}`;
  errorBox.classList.remove('hidden');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => errorBox.classList.add('hidden'), 3000);
}

function showThinking(text) {
  thinkingText.textContent = text || 'Thinking...';
  thinkingIndicator.classList.remove('hidden');
}

function hideThinking() {
  thinkingIndicator.classList.add('hidden');
}

// ============================================================
// MARKDOWN STRIPPING
// ============================================================

function stripMarkdown(text) {
  if (!text) return '';
  return text
    .replace(/\*{3}(.+?)\*{3}/g, '$1')
    .replace(/\*\*(.+?)\*\*/g, '$1')
    .replace(/\*(.+?)\*/g, '$1')
    .replace(/_{3}(.+?)_{3}/g, '$1')
    .replace(/__(.+?)__/g, '$1')
    .replace(/(?<!\w)_(.+?)_(?!\w)/g, '$1')
    .replace(/~~(.+?)~~/g, '$1')
    .replace(/`([^`]+)`/g, '$1')
    .replace(/```[\s\S]*?```/g, '')
    .replace(/^#{1,6}\s+/gm, '')
    .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
    .replace(/!\[([^\]]*)\]\([^)]+\)/g, '$1')
    .trim();
}

// ============================================================
// PROGRESSIVE TEXT REVEAL
// ============================================================

async function streamText(element, text) {
  const token = ++reveal;
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) {
    element.textContent = stripMarkdown(text);
    return;
  }
  const clean = stripMarkdown(text);
  element.textContent = '';
  const words = clean.split(/(\s+)/);
  for (let i = 0; i < words.length; i++) {
    if (token !== reveal) return;
    element.textContent += words[i];
    const delay = words[i].trim() ? Math.random() * 18 + 8 : 4;
    await new Promise((r) => setTimeout(r, delay));
  }
}

// ============================================================
// BROWSER TTS FALLBACK
// ============================================================

function browserSpeak(text, onEnd) {
  if (!('speechSynthesis' in window) || !text) {
    if (onEnd) onEnd();
    return;
  }
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(stripMarkdown(text));
  utterance.rate = 1.0;
  const voices = window.speechSynthesis.getVoices();
  const preferred = voices.find((v) => v.lang.startsWith('en')) || voices[0];
  if (preferred) utterance.voice = preferred;
  setRingState('speaking');
  statusEl.textContent = 'Speaking...';
  utterance.onend = () => {
    if (onEnd) onEnd();
  };
  utterance.onerror = () => {
    if (onEnd) onEnd();
  };
  window.speechSynthesis.speak(utterance);
}
if ('speechSynthesis' in window) {
  window.speechSynthesis.onvoiceschanged = () => window.speechSynthesis.getVoices();
}

// ============================================================
// RING STATE
// ============================================================

function setRingState(state) {
  ringArea.className = 'ring-area';
  if (state) ringArea.classList.add(state);
}

// ============================================================
// EMOTION SPARKLINE
// ============================================================

function drawSparkline() {
  const canvas = $('emotionSparkline');
  if (!canvas || emotionHistory.length < 2) return;
  const container = $('sparklineContainer');
  container.style.display = 'block';
  const ctx = canvas.getContext('2d');
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = rect.width * dpr;
  canvas.height = rect.height * dpr;
  ctx.scale(dpr, dpr);
  const w = rect.width,
    h = rect.height,
    pad = 4;
  ctx.clearRect(0, 0, w, h);

  const vals = emotionHistory.map((d) => (d.valence + 1) / 2);
  const strs = emotionHistory.map((d) => d.stress);

  function drawLine(data, color) {
    const step = (w - pad * 2) / Math.max(data.length - 1, 1);
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.lineJoin = 'round';
    for (let i = 0; i < data.length; i++) {
      const x = pad + i * step;
      const y = h - pad - data[i] * (h - pad * 2);
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
  drawLine(vals, '#34d399');
  drawLine(strs, '#f87171');
}

// ============================================================
// CIRCULAR EMOTION RING UPDATE
// ============================================================

function updateEmotionRing(ringId, value, maxVal) {
  const el = $(ringId);
  if (!el) return;
  const pct = Math.min(Math.abs(value) / maxVal, 1);
  el.style.width = `${pct * 100}%`;
}

// ============================================================
// UI UPDATE HELPERS
// ============================================================

function updateState(data) {
  stateInfo.classList.remove('hidden');
  const s = data.adaptive_state;

  const val = s.valence;
  $('valence').textContent = val > 0 ? `+${val.toFixed(2)}` : val.toFixed(2);
  updateEmotionRing('valenceRing', (val + 1) / 2, 1);

  const ar = s.arousal;
  $('arousal').textContent = `${(ar * 100).toFixed(0)}%`;
  updateEmotionRing('arousalRing', ar, 1);

  const cl = s.clarity;
  $('clarity').textContent = `${(cl * 100).toFixed(0)}%`;
  updateEmotionRing('clarityRing', cl, 1);

  const st = s.stress;
  $('stress').textContent = `${(st * 100).toFixed(0)}%`;
  updateEmotionRing('stressRing', st, 1);

  turnCount.textContent = data.turn_count;

  if ((data.emotional_mode || s.mode) === 'trend') {
    modeBadge.innerHTML = '<span class="mode-dot"></span>Trend';
    modeBadge.className = 'mode-pill trend';
  } else {
    modeBadge.innerHTML = '<span class="mode-dot"></span>Instant';
    modeBadge.className = 'mode-pill';
  }
}

function updateTrendIndicator(elementId, trend) {
  const el = $(elementId);
  if (!el) return;
  if (trend > 0.05) {
    el.textContent = '↗';
    el.className = 'trend trend-up';
  } else if (trend < -0.05) {
    el.textContent = '↘';
    el.className = 'trend trend-down';
  } else {
    el.textContent = '→';
    el.className = 'trend trend-stable';
  }
}

function updateMemoryView(data) {
  if (!data.memory_view) return;
  const mem = data.memory_view;

  $('memSessionId').textContent = mem.session_id.substring(0, 12) + '…';
  $('memTurnCount').textContent = mem.dialogue_state.turn_count;
  $('memTopic').textContent = mem.topic_info.current_topic;
  $('memTopicConf').textContent = (mem.topic_info.confidence * 100).toFixed(0) + '%';
  $('memMode').textContent = mem.emotional_trends.mode;
  $('memModeConf').textContent = (mem.emotional_trends.confidence * 100).toFixed(0) + '%';

  const valence = mem.emotional_trends.valence;
  $('memValence').textContent = valence.current.toFixed(2);
  updateTrendIndicator('memValenceTrend', valence.trend);
  const arousal = mem.emotional_trends.arousal;
  $('memArousal').textContent = arousal.current.toFixed(2);
  updateTrendIndicator('memArousalTrend', arousal.trend);
  const stress = mem.emotional_trends.stress;
  $('memStress').textContent = stress.current.toFixed(2);
  updateTrendIndicator('memStressTrend', stress.trend);
  const clarity = mem.emotional_trends.clarity;
  $('memClarity').textContent = clarity.current.toFixed(2);
  updateTrendIndicator('memClarityTrend', clarity.trend);

  emotionHistory.push({ valence: valence.current, stress: stress.current, turn: data.turn_count });
  if (emotionHistory.length > 20) emotionHistory.shift();
  drawSparkline();

  const turnsContainer = $('memRecentTurns');
  if (mem.recent_turns.length > 0) {
    turnsContainer.innerHTML = mem.recent_turns
      .map((turn, idx) => {
        const turnNum = data.turn_count - mem.recent_turns.length + idx + 1;
        return `<div class="debug-turn">
        <div class="debug-turn-meta">Turn ${turnNum} · ${turn.topic}</div>
        <div class="debug-turn-user">👤 ${escapeHtml(turn.user)}</div>
        <div class="debug-turn-ai">🤖 ${escapeHtml(turn.ai)}</div>
      </div>`;
      })
      .join('');
  }

  if (mem.dialogue_state.recent_intents.length > 0) {
    $('memIntents').textContent = mem.dialogue_state.recent_intents.slice(-3).join(', ');
  }
  $('memCoherence').textContent = mem.dialogue_state.coherence_score.toFixed(2);

  if (mem.long_term_memory) {
    const stats = mem.long_term_memory.stats;
    $('memEpisodic').textContent = stats.episodic_count || 0;
    $('memSemantic').textContent = stats.semantic_count || 0;
    $('memLastRetrieval').textContent = mem.long_term_memory.last_retrieval || 'N/A';
  }
}

function updateModelOutputs(data) {
  if (!data.model_outputs) return;
  const m = data.model_outputs;

  if (m.asr) {
    $('modelASR').innerHTML = `
      <div class="debug-row"><span class="dl">Text</span><span class="dv">${escapeHtml(m.asr.transcript.substring(0, 40))}…</span></div>
      <div class="debug-row"><span class="dl">Latency</span><span class="dv">${m.asr.latency_ms.toFixed(0)}ms</span></div>`;
  }

  if (m.text_emotion && m.text_emotion.top_emotions) {
    let html = '';
    for (const [emotion, score] of Object.entries(m.text_emotion.top_emotions)) {
      html += `<div class="debug-row"><span class="dl">${emotion}</span><span class="dv">${(score * 100).toFixed(1)}%</span></div>
        <div class="ebar"><div class="ebar-fill" style="width:${score * 100}%"></div></div>`;
    }
    $('modelTextEmotion').innerHTML = html;
  }

  if (m.audio_analysis && m.audio_analysis.ser) {
    const ser = m.audio_analysis.ser;
    $('modelSER').innerHTML = `
      <div class="debug-row"><span class="dl">Angry</span><span class="dv">${(ser.angry * 100).toFixed(1)}%</span></div>
      <div class="debug-row"><span class="dl">Happy</span><span class="dv">${(ser.happy * 100).toFixed(1)}%</span></div>
      <div class="debug-row"><span class="dl">Neutral</span><span class="dv">${(ser.neutral * 100).toFixed(1)}%</span></div>
      <div class="debug-row"><span class="dl">Sad</span><span class="dv">${(ser.sad * 100).toFixed(1)}%</span></div>`;
  }

  if (m.audio_analysis && m.audio_analysis.ast) {
    const ast = m.audio_analysis.ast;
    if (Object.keys(ast).length > 0) {
      let html = '';
      for (const [event, score] of Object.entries(ast)) {
        html += `<div class="debug-row"><span class="dl">${event}</span><span class="dv">${(score * 100).toFixed(1)}%</span></div>`;
      }
      $('modelAST').innerHTML = html;
    } else {
      $('modelAST').innerHTML = '<div class="debug-row"><span>No events</span></div>';
    }
  }

  if (m.acoustic_features) {
    const a = m.acoustic_features;
    $('modelAcoustic').innerHTML = `
      <div class="debug-row"><span class="dl">Rate</span><span class="dv">${a.speech_rate.toFixed(1)} WPS</span></div>
      <div class="debug-row"><span class="dl">Pauses</span><span class="dv">${a.pause_duration.toFixed(2)}s</span></div>
      <div class="debug-row"><span class="dl">Jitter</span><span class="dv">${a.jitter.toFixed(3)}</span></div>
      <div class="debug-row"><span class="dl">Words</span><span class="dv">${a.word_count}</span></div>
      <div class="debug-row"><span class="dl">Duration</span><span class="dv">${a.audio_duration.toFixed(1)}s</span></div>`;
  }

  if (m.fusion && m.fusion.instant_state) {
    const s = m.fusion.instant_state;
    $('modelFusion').innerHTML = `
      <div class="debug-row"><span class="dl">Valence</span><span class="dv">${s.valence.toFixed(3)}</span></div>
      <div class="debug-row"><span class="dl">Arousal</span><span class="dv">${s.arousal.toFixed(3)}</span></div>
      <div class="debug-row"><span class="dl">Stress</span><span class="dv">${s.stress.toFixed(3)}</span></div>
      <div class="debug-row"><span class="dl">Clarity</span><span class="dv">${s.clarity.toFixed(3)}</span></div>`;
  }
}

// ============================================================
// WEBSOCKET
// ============================================================

function connectWebSocket() {
  return new Promise((resolve, reject) => {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    ws = new WebSocket(`${protocol}//${window.location.host}/ws/conversation`);

    const socket = ws;
    ws.onopen = () => resolve(socket);

    let fullReply = '';
    ws.onmessage = async (event) => {
      try {
        const data = JSON.parse(event.data);

        if (data.error) {
          hideThinking();
          showError(data.error);
          resetUI();
          lastSentPayload = null;
          return;
        }

        // --- thinking ---
        if (data.status === 'thinking') {
          showThinking('Analyzing your voice...');
          setRingState('processing');
          statusEl.textContent = 'Processing…';
          return;
        }

        // --- transcript ready ---
        if (data.status === 'transcript') {
          hideThinking();
          showThinking('Generating response...');
          if (completedTurn) {
            addEarlierTurn(completedTurn);
            completedTurn = null;
            $('history').open = false;
          }
          lastSentPayload = null;
          transcriptBox.classList.remove('hidden');
          transcriptEl.textContent = data.transcript;
          responseBox.classList.remove('hidden');
          responseEl.textContent = '';
          if (data.adaptive_state) updateState(data);
          if (data.model_outputs) updateModelOutputs(data);
          statusEl.textContent = 'Generating...';
          return;
        }

        // --- response text ready (no audio yet) ---
        if (data.status === 'response_text') {
          hideThinking();
          transcriptBox.classList.remove('hidden');
          transcriptEl.textContent = data.transcript;
          responseBox.classList.remove('hidden');
          completedTurn = { user_utterance: data.transcript, system_response: data.llm_reply };
          fullReply = data.llm_reply_clean || data.llm_reply;
          const t = data.tts_params;
          if (t) $('voiceDetail').textContent = `${t.mode} · ${t.style} · rate ${t.rate} · pitch ${t.pitch}`;
          streamText(responseEl, data.llm_reply);
          updateState(data);
          updateMemoryView(data);
          updateModelOutputs(data);
          upsertLocalSession(sessionId, data.transcript, data.turn_count);
          renderSidebar();
          statusEl.textContent = 'Generating audio...';
          setRingState('processing');
          return;
        }

        // --- audio ready ---
        if (data.status === 'audio_ready') {
          hideThinking();
          lastSentPayload = null;
          $('voiceDetail').textContent += data.tts_audio ? ' · Azure' : ' · browser fallback';
          if (data.tts_audio) {
            playAzureAudio(data.tts_audio, fullReply);
          } else {
            browserSpeak(fullReply, () => {
              resetUI();
            });
          }
          return;
        }

        // --- fallback: legacy full response ---
        hideThinking();
        lastSentPayload = null;
        transcriptBox.classList.remove('hidden');
        transcriptEl.textContent = data.transcript;
        responseBox.classList.remove('hidden');
        streamText(responseEl, data.llm_reply);
        updateState(data);
        updateMemoryView(data);
        updateModelOutputs(data);
        upsertLocalSession(sessionId, data.transcript, data.turn_count);
        renderSidebar();
        if (data.tts_audio) {
          playAzureAudio(data.tts_audio, data.llm_reply);
        } else {
          browserSpeak(data.llm_reply, () => {
            resetUI();
          });
        }
      } catch (e) {
        console.error('WS error:', e);
        hideThinking();
        showError('Error processing response');
        resetUI();
      }
    };

    ws.onerror = () => reject(new Error('WebSocket failed'));
    ws.onclose = () => {
      if (socket !== ws || isRecording || ringArea.classList.contains('speaking')) return;
      if (lastSentPayload && wsReconnectAttempts < WS_MAX_RECONNECT) {
        const delay = WS_BASE_DELAY * Math.pow(2, wsReconnectAttempts);
        wsReconnectAttempts++;
        statusEl.textContent = `Reconnecting (${wsReconnectAttempts}/${WS_MAX_RECONNECT})...`;
        setRingState('processing');
        setTimeout(async () => {
          try {
            await connectWebSocket();
            ws.send(lastSentPayload);
          } catch {
            showError('Connection lost');
            lastSentPayload = null;
            resetUI();
          }
        }, delay);
      } else {
        if (lastSentPayload) showError('Connection lost');
        lastSentPayload = null;
        hideThinking();
        resetUI();
      }
    };
  });
}

function playAzureAudio(base64Audio, fallbackText) {
  const audioData = atob(base64Audio);
  const audioArray = new Uint8Array(audioData.length);
  for (let i = 0; i < audioData.length; i++) audioArray[i] = audioData.charCodeAt(i);
  const audioBlob = new Blob([audioArray], { type: 'audio/wav' });
  const audioUrl = URL.createObjectURL(audioBlob);
  const audio = (playback = new Audio(audioUrl));
  setRingState('speaking');
  statusEl.textContent = 'Speaking...';
  audio.play().catch(() => {
    if (playback !== audio) return;
    URL.revokeObjectURL(audioUrl);
    playback = null;
    $('voiceDetail').textContent = 'Browser fallback · Azure playback failed';
    browserSpeak(fallbackText, () => {
      resetUI();
    });
  });
  audio.onended = stopPlayback;
}

function stopPlayback() {
  if (playback) {
    playback.pause();
    URL.revokeObjectURL(playback.src);
    playback = null;
  }
  window.speechSynthesis?.cancel();
  resetUI();
}

function resetUI() {
  voice.disabled = false;
  hideThinking();
  setRingState('');
  statusEl.textContent = 'Ready to listen';
  startBtn.disabled = false;
  stopBtn.disabled = true;
}

// ============================================================
// RECORDING
// ============================================================

async function startRecording() {
  if (isRecording || startBtn.disabled || sessionsBusy) return;
  setPickerOpen(false);
  startBtn.disabled = voice.disabled = true;
  clearTimeout(toastTimer);
  errorBox.classList.add('hidden');
  wsReconnectAttempts = 0;
  statusEl.textContent = 'Preparing microphone…';
  try {
    hideThinking();

    stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        sampleRate: 16000,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });

    const type = ['audio/webm;codecs=opus', 'audio/mp4', 'audio/ogg;codecs=opus'].find((t) =>
      MediaRecorder.isTypeSupported(t),
    );
    mediaRecorder = new MediaRecorder(stream, type ? { mimeType: type } : {});
    audioChunks = [];
    mediaRecorder.ondataavailable = (e) => {
      if (e.data.size > 0) audioChunks.push(e.data);
    };

    mediaRecorder.onstop = async () => {
      stream.getTracks().forEach((track) => track.stop());
      showThinking('Connecting…');
      try {
        const audioBlob = new Blob(audioChunks, { type: mediaRecorder.mimeType });
        const arrayBuffer = await audioBlob.arrayBuffer();
        setRingState('processing');
        statusEl.textContent = 'Processing...';
        const base64Audio = btoa(
          new Uint8Array(arrayBuffer).reduce((data, byte) => data + String.fromCharCode(byte), ''),
        );
        if (!sessionId) {
          sessionId = await newSession();
          localStorage.setItem('sonaSession', sessionId);
          renderSidebar();
        }
        const selectedVoice = $('voiceSelect').value;
        const payload = JSON.stringify({
          audio: base64Audio,
          session_id: sessionId,
          voice_name: selectedVoice,
        });
        await connectWebSocket();
        lastSentPayload = payload;
        ws.send(payload);
      } catch {
        lastSentPayload = null;
        showError('Could not send recording');
        resetUI();
      }
    };

    mediaRecorder.start();
    isRecording = true;
    setRingState('listening');
    ringArea.classList.add('active');
    statusEl.textContent = 'Listening…';
    startBtn.disabled = true;
    stopBtn.disabled = false;
  } catch (error) {
    stream?.getTracks().forEach((track) => track.stop());
    console.error('Recording error:', error);
    showError('Could not record. Check microphone access and browser support.');
    resetUI();
  }
}

function cancelRecording() {
  if (!isRecording) return;
  mediaRecorder.onstop = null;
  mediaRecorder.stop();
  stream.getTracks().forEach((track) => track.stop());
  isRecording = false;
  resetUI();
  showStatus('Recording discarded');
}

function stopRecording() {
  if (!isRecording || !mediaRecorder) return;
  mediaRecorder.stop();
  isRecording = false;
  ringArea.classList.remove('active');
  stopBtn.disabled = true;
}

// ============================================================
// UTILITIES
// ============================================================

function escapeHtml(str) {
  if (!str) return '';
  return str.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

// ============================================================
// KEYBOARD SHORTCUTS
// ============================================================

document.addEventListener('keydown', (e) => {
  if (e.code === 'Escape') closeSidebar();
  if (e.code === 'Escape' && isRecording) {
    cancelRecording();
    return;
  }
  if (e.target.matches('input, textarea, select, summary, button:not(#startBtn):not(#stopBtn)')) return;
  if (e.code === 'Space' && !e.repeat) {
    e.preventDefault();
    if (isRecording) stopRecording();
    else if (!startBtn.disabled) startRecording();
  }
});

// ============================================================
// INIT
// ============================================================

document.addEventListener('DOMContentLoaded', () => {
  startBtn.addEventListener('click', startRecording);
  stopBtn.addEventListener('click', stopRecording);
  clearConversationUI();
  loadSessions();
});

// Draw the voice illustration once at high resolution. Motion uses CSS transforms.
function paintOrb() {
  const ctx = ring.getContext('2d');
  const { PI, sin, cos } = Math;
  ctx.translate(360, 360);
  ctx.scale(3.5, 3.5);
  ctx.beginPath();
  ctx.arc(0, 0, 99, 0, PI * 2);
  ctx.clip();
  function wash(x, y, r, color) {
    const g = ctx.createRadialGradient(x, y, 0, x, y, r);
    g.addColorStop(0, color);
    g.addColorStop(1, color.slice(0, 7) + '00');
    ctx.fillStyle = g;
    ctx.fillRect(-100, -100, 200, 200);
  }
  ctx.fillStyle = '#78d9c8';
  ctx.fillRect(-100, -100, 200, 200);
  wash(-55, -65, 140, '#ebffbd');
  wash(65, -42, 100, '#c8f8e1');
  wash(15, 65, 125, '#006766');
  // Overlapping translucent silk folds with fine contour lines.
  function fold(angle, offset, amp, phase, start, end) {
    ctx.save();
    ctx.rotate(angle);
    for (let n = 0; n <= 140; n++) {
      const t = n / 140;
      ctx.beginPath();
      ctx.moveTo(-130, 120);
      for (let x = -130; x <= 130; x += 2) {
        const y = offset + amp * sin(x * 0.026 + phase + t * 1.9) + t * 68 + 13 * cos(x * 0.041 - t * 3);
        ctx.lineTo(x, y);
      }
      ctx.lineTo(130, 120);
      ctx.fillStyle = t < 0.45 ? start : end;
      ctx.fill();
      if (n % 3 === 0) {
        ctx.strokeStyle = '#f0fff957';
        ctx.lineWidth = 0.18;
        ctx.stroke();
      }
    }
    ctx.restore();
  }
  fold(-0.52, -52, 35, 1.3, '#00999609', '#03585709');
  fold(0.58, -37, 38, -1.8, '#f3ffac08', '#0087800a');
  fold(-0.68, -13, 30, 0.12, '#b6ffe609', '#0057590b');
  fold(0.26, 25, 22, 1.6, '#6fffd409', '#053d4609');
  wash(-69, -48, 70, '#fbffd19a');
  wash(80, 20, 64, '#40d8dd8c');
  wash(0, 90, 76, '#06555a92');
  const rim = ctx.createRadialGradient(0, 0, 79, 0, 0, 99);
  rim.addColorStop(0, '#ffffff00');
  rim.addColorStop(0.86, '#e6ffef42');
  rim.addColorStop(1, '#ffffffac');
  ctx.fillStyle = rim;
  ctx.fillRect(-100, -100, 200, 200);
  const pixels = ctx.getImageData(0, 0, 720, 720);
  for (let i = 0; i < pixels.data.length; i += 4) {
    const noise = (Math.random() - 0.5) * 12;
    for (let c = 0; c < 3; c++) pixels.data[i + c] += noise;
  }
  ctx.putImageData(pixels, 0, 0);
}
paintOrb();
const waves = $('waves');
new ResizeObserver(() => {
  const w = waves.clientWidth,
    h = waves.clientHeight;
  waves.width = w * 2;
  waves.height = h * 2;
  const ctx = waves.getContext('2d');
  ctx.scale(2, 2);
  for (let i = 0; i < 36; i++) {
    ctx.beginPath();
    for (let x = 0; x <= w; x += 2) {
      const u = (x - w / 2) / h,
        t = i / 36;
      const y =
        h *
        (0.5 + 0.16 * Math.sin(4 * u + t * 2.7) * Math.cos(2 * u - t * 0.8) + 0.07 * Math.sin(8 * u + t * 2));
      ctx.lineTo(x, y);
    }
    ctx.lineWidth = 0.65;
    ctx.strokeStyle = i < 18 ? '#58af9f40' : '#82b89144';
    ctx.stroke();
  }
}).observe(waves);
