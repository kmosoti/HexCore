(() => {
  'use strict';

  const authGate = document.getElementById('auth-gate');
  const authForm = document.getElementById('auth-form');
  const tokenInput = document.getElementById('token-input');
  const authError = document.getElementById('auth-error');
  const chatMain = document.getElementById('chat-main');
  const transcript = document.getElementById('transcript');
  const composerForm = document.getElementById('composer-form');
  const promptInput = document.getElementById('prompt-input');
  const btnSend = document.getElementById('btn-send');
  const btnLogout = document.getElementById('btn-logout');
  const chipThink = document.getElementById('chip-think');
  const chipFollowup = document.getElementById('chip-followup');
  const chipAbort = document.getElementById('chip-abort');
  const chipBottom = document.getElementById('chip-bottom');
  const modelLabel = document.getElementById('model-label');
  const postureLabel = document.getElementById('posture-label');
  const statusPill = document.getElementById('status-pill');
  const statusText = document.getElementById('status-text');
  const confirmDialog = document.getElementById('confirm-dialog');
  const confirmReason = document.getElementById('confirm-reason');

  let eventSource = null;
  let showReasoning = true;
  let turnState = 'idle';
  let activeTurnId = 0;
  let parkedTurnId = 0;
  let autoScroll = true;
  let currentAssistantEl = null;
  let currentReasoningBody = null;

  function setStatus(state, label) {
    turnState = state;
    statusPill.dataset.state = state;
    statusText.textContent = label;
    const active = state === 'active';
    chipAbort.hidden = !active;
    chipFollowup.hidden = !active;
    btnSend.textContent = active ? 'Steer' : 'Send';
  }

  function scrollToBottom() {
    transcript.scrollTop = transcript.scrollHeight;
    chipBottom.hidden = true;
    autoScroll = true;
  }

  function appendMessage(role, text) {
    const el = document.createElement('div');
    el.className = `msg msg-${role}`;
    el.textContent = text;
    transcript.appendChild(el);
    if (autoScroll) scrollToBottom();
    return el;
  }

  function appendDrawer(title, initialText, isReasoning) {
    const details = document.createElement('details');
    details.className = 'msg-drawer';
    if (isReasoning) {
      details.dataset.reasoning = '1';
      details.hidden = !showReasoning;
    }
    const summary = document.createElement('summary');
    summary.textContent = title;
    const body = document.createElement('div');
    body.className = 'msg-drawer-body';
    body.textContent = initialText;
    details.appendChild(summary);
    details.appendChild(body);
    transcript.appendChild(details);
    if (autoScroll) scrollToBottom();
    return body;
  }

  function updateReasoningVisibility() {
    chipThink.setAttribute('aria-pressed', String(showReasoning));
    chipThink.textContent = showReasoning ? 'Think: ON' : 'Think: OFF';
    for (const el of transcript.querySelectorAll('details[data-reasoning="1"]')) {
      el.hidden = !showReasoning;
    }
  }

  async function apiPost(path, payload) {
    const res = await fetch(path, {
      method: 'POST',
      credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (res.status === 401) {
      showAuthGate('Session expired. Unlock again.');
      return null;
    }
    if (!res.ok) {
      const msg = await res.text();
      appendMessage('system', `Request error (${res.status}): ${msg}`);
      return null;
    }
    return res.json();
  }

  function showAuthGate(message) {
    if (eventSource) {
      eventSource.close();
      eventSource = null;
    }
    chatMain.hidden = true;
    btnLogout.hidden = true;
    authGate.hidden = false;
    if (message) {
      authError.textContent = message;
      authError.hidden = false;
    } else {
      authError.hidden = true;
    }
    tokenInput.focus();
  }

  function showChat(meta) {
    authGate.hidden = true;
    authError.hidden = true;
    chatMain.hidden = false;
    btnLogout.hidden = false;
    if (meta) {
      modelLabel.textContent = `${meta.provider} · ${meta.model}`;
      postureLabel.textContent = meta.posture;
      showReasoning = Boolean(meta.show_reasoning);
      updateReasoningVisibility();
    }
    connectEvents();
    promptInput.focus();
  }

  function connectEvents() {
    if (eventSource) eventSource.close();
    eventSource = new EventSource('/api/events', { withCredentials: true });
    eventSource.onmessage = (ev) => {
      let data;
      try {
        data = JSON.parse(ev.data);
      } catch {
        return;
      }
      handleSurfaceEvent(data);
    };
    eventSource.onerror = () => {
      if (eventSource && eventSource.readyState === EventSource.CLOSED) {
        showAuthGate('Disconnected from HexCore.');
      }
    };
  }

  function handleSurfaceEvent(ev) {
    switch (ev.type) {
      case 'turn_started':
        activeTurnId = ev.turn_id || 0;
        currentAssistantEl = null;
        currentReasoningBody = null;
        setStatus('active', `ACTIVE #${activeTurnId}`);
        break;
      case 'reasoning_delta':
        if (!currentReasoningBody) {
          currentReasoningBody = appendDrawer(`Reasoning · Turn #${ev.turn_id || activeTurnId}`, '', true);
        }
        currentReasoningBody.textContent += ev.delta || '';
        if (autoScroll) scrollToBottom();
        break;
      case 'text_delta':
        if (!currentAssistantEl) {
          currentAssistantEl = appendMessage('assistant', '');
        }
        currentAssistantEl.textContent += ev.delta || '';
        if (autoScroll) scrollToBottom();
        break;
      case 'tool_progress':
        appendDrawer('Tool Activity', ev.preview || '', false);
        break;
      case 'turn_parked':
        parkedTurnId = ev.turn_id || activeTurnId;
        setStatus('parked', 'CONFIRM');
        confirmReason.textContent = ev.reason || 'Action requires confirmation.';
        if (!confirmDialog.open) {
          confirmDialog.showModal();
        }
        break;
      case 'turn_finished':
        currentAssistantEl = null;
        currentReasoningBody = null;
        if (confirmDialog.open) confirmDialog.close('');
        setStatus(ev.status === 'Interrupted' ? 'interrupted' : 'idle', ev.status === 'Interrupted' ? 'STOPPED' : 'IDLE');
        break;
      case 'backpressure':
        appendMessage('system', `Event stream resynced (${ev.dropped || 0} lagged).`);
        break;
      default:
        break;
    }
  }

  async function submitPrompt(mode) {
    const text = promptInput.value.trim();
    if (!text) return;
    promptInput.value = '';
    promptInput.style.height = 'auto';
    const label = mode === 'followup' ? `[follow-up] ${text}` : mode === 'steer' ? `[steer] ${text}` : text;
    appendMessage('user', label);
    await apiPost('/api/submit', { kind: mode, text });
  }

  authForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const token = tokenInput.value.trim();
    if (!token) return;
    const res = await fetch('/api/auth', {
      method: 'POST',
      credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ token }),
    });
    tokenInput.value = '';
    if (!res.ok) {
      authError.textContent = 'Invalid session token.';
      authError.hidden = false;
      return;
    }
    const meta = await res.json();
    showChat(meta);
  });

  composerForm.addEventListener('submit', (e) => {
    e.preventDefault();
    const mode = turnState === 'active' ? 'steer' : 'new_turn';
    submitPrompt(mode);
  });

  promptInput.addEventListener('input', () => {
    promptInput.style.height = 'auto';
    promptInput.style.height = `${Math.min(promptInput.scrollHeight, 140)}px`;
  });

  promptInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      composerForm.requestSubmit();
    }
  });

  chipThink.addEventListener('click', () => {
    showReasoning = !showReasoning;
    updateReasoningVisibility();
  });

  chipFollowup.addEventListener('click', () => {
    submitPrompt('followup');
  });

  chipAbort.addEventListener('click', async () => {
    await apiPost('/api/submit', { kind: 'abort', turn_id: activeTurnId });
  });

  chipBottom.addEventListener('click', scrollToBottom);

  btnLogout.addEventListener('click', async () => {
    await fetch('/api/logout', { method: 'POST', credentials: 'same-origin' });
    showAuthGate('Signed out.');
  });

  transcript.addEventListener('scroll', () => {
    const gap = transcript.scrollHeight - transcript.scrollTop - transcript.clientHeight;
    autoScroll = gap < 48;
    chipBottom.hidden = autoScroll;
  });

  confirmDialog.addEventListener('close', async () => {
    const choice = confirmDialog.returnValue;
    confirmDialog.returnValue = '';
    const approved = choice === 'approve';
    if (parkedTurnId) {
      const tid = parkedTurnId;
      parkedTurnId = 0;
      await apiPost('/api/submit', { kind: 'resolve_park', turn_id: tid, approved });
    }
  });

  // Check if an existing HttpOnly session cookie is already active
  fetch('/api/meta', { credentials: 'same-origin' })
    .then(async (res) => {
      if (res.ok) {
        const meta = await res.json();
        showChat(meta);
      } else {
        showAuthGate('');
      }
    })
    .catch(() => showAuthGate('Unable to reach HexCore server.'));
})();
