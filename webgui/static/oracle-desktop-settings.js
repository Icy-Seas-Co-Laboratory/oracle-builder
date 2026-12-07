const invoke = (command, args) => window.__TAURI__.core.invoke(command, args);
const q = (id) => document.getElementById(id);

let busy = false;
let folder = '';
let hasSavedRuntime = false;
const events = [];
const eventTime = new Intl.DateTimeFormat(undefined, { timeStyle: 'medium' });
const stateLabels = { idle: 'Setup', working: 'In progress', ready: 'Ready', error: 'Needs attention' };

function setStatus(message, state = 'idle') {
  q('result').textContent = message;
  q('result').hidden = !message;
  q('setup-state').dataset.state = state;
  q('setup-state').textContent = stateLabels[state];
}

function appendEvent(event) {
  if (events.some(({ time, level, message }) =>
    time === event.time && level === event.level && message === event.message)) return;
  events.push(event);
  events.sort((left, right) => left.time - right.time);
  if (events.length > 60) events.shift();
  const log = q('events');
  const atBottom = log.scrollHeight - log.scrollTop - log.clientHeight <= 8;
  const rows = events.map(({ time, level, message }) => {
    const item = document.createElement('li');
    const timestamp = document.createElement('time');
    timestamp.dateTime = new Date(time).toISOString();
    timestamp.textContent = eventTime.format(time);
    const text = document.createElement('span');
    text.textContent = message;
    item.dataset.level = level;
    item.append(timestamp, text);
    return item;
  });
  log.replaceChildren(...rows);
  q('events-empty').hidden = Boolean(rows.length);
  if (atBottom) log.scrollTop = log.scrollHeight;
  if (event.level === 'warning' && Date.now() - event.time < 60000) {
    const warning = q('warning');
    // Preserve the more specific warning when setup also reports that it changed ports.
    if (!warning.textContent || event.message.includes('Oracle Builder')) {
      warning.textContent = event.message;
      warning.hidden = false;
    }
  }
}

function setFolder(value) {
  folder = value;
  q('folder').textContent = folder || 'No folder selected';
}

function setMode(remote) {
  q('local-mode').checked = !remote;
  q('remote-mode').checked = remote;
  q('local').hidden = remote;
  q('remote').hidden = !remote;
  setStatus('');
}

function updateControls() {
  for (const element of document.querySelectorAll('form button, form input, .mode input')) {
    element.disabled = busy;
  }
  q('local-open').disabled ||= !folder;
  q('stop').disabled ||= !hasSavedRuntime;
  q('runtime-logs').disabled = !hasSavedRuntime;
}

async function run(operation, pending = '') {
  if (busy) return;
  busy = true;
  updateControls();
  setStatus(pending, pending ? 'working' : 'idle');
  try {
    await operation();
  } catch (error) {
    setStatus(String(error), 'error');
  } finally {
    busy = false;
    updateControls();
  }
}

q('local-mode').onchange = () => setMode(false);
q('remote-mode').onchange = () => setMode(true);
q('url').oninput = () => { q('token').value = ''; };

q('choose').onclick = () => run(async () => {
  const selected = await invoke('desktop_choose_folder', { initial: folder || null });
  if (selected !== null) setFolder(selected);
});

q('stop').onclick = () => run(async () => {
  await invoke('desktop_stop_runtime');
  setStatus('Local services stopped.');
}, 'Checking active work and stopping local services…');

function remoteCredentials() {
  return { address: q('url').value, operatorToken: q('token').value };
}

q('check').onclick = () => {
  if (!q('url').reportValidity()) return;
  return run(async () => {
    const connection = await invoke('desktop_check_remote', remoteCredentials());
    setStatus(`${connection.message} API address: ${connection.address}`, 'ready');
  }, 'Checking the server…');
};

q('browser').onclick = () => {
  if (!q('url').reportValidity()) return;
  return run(async () => {
    await invoke('desktop_open_browser', { address: q('url').value });
    setStatus('Opened the server address in your browser.');
  });
};

function confirmReconnect() {
  return new Promise((resolve) => {
    const dialog = document.createElement('dialog');
    dialog.setAttribute('aria-label', 'Reconnect Oracle Builder');
    const message = document.createElement('p');
    message.textContent = 'Reconnect the open workspace? Unsaved model-definition edits in that window will be lost. Running server work continues.';
    const actions = document.createElement('div');
    actions.className = 'actions';
    const cancel = document.createElement('button');
    cancel.textContent = 'Cancel';
    const reconnect = document.createElement('button');
    reconnect.textContent = 'Reconnect';
    reconnect.className = 'primary';
    const finish = (value) => {
      dialog.close();
      dialog.remove();
      resolve(value);
    };
    cancel.onclick = () => finish(false);
    reconnect.onclick = () => finish(true);
    dialog.addEventListener('cancel', (event) => {
      event.preventDefault();
      finish(false);
    }, { once: true });
    actions.append(cancel, reconnect);
    dialog.append(message, actions);
    document.body.append(dialog);
    dialog.showModal();
    cancel.focus();
  });
}

function openWorkspace(launch, pending) {
  return run(async () => {
    try {
      let message = await invoke('desktop_open_main', { launch, reconnect: false });
      if (message === null) {
        if (!await confirmReconnect()) {
          setStatus('Kept the existing workspace.');
          return;
        }
        message = await invoke('desktop_open_main', { launch, reconnect: true });
      }
      setStatus(message, 'ready');
    } finally {
      if (launch.mode === 'local') {
        // Configuration can succeed even when starting or opening fails.
        const settings = await invoke('desktop_settings').catch(() => null);
        if (settings) {
          hasSavedRuntime = Boolean(settings.runtimeDir);
          q('orchestrator-port').value = settings.orchestratorPort;
          q('inference-port').value = settings.inferencePort;
        }
      }
    }
  }, pending);
}

q('local').onsubmit = async (event) => {
  event.preventDefault();
  if (!folder || busy) return;
  q('warning').hidden = true;
  q('warning').textContent = '';
  await openWorkspace({
    mode: 'local',
    folder,
    orchestratorPort: q('orchestrator-port').valueAsNumber,
    inferencePort: q('inference-port').valueAsNumber,
  }, 'Preparing the workspace and starting local services…');
};

q('remote').onsubmit = (event) => {
  event.preventDefault();
  return openWorkspace({
    mode: 'remote',
    ...remoteCredentials(),
  }, 'Checking the server and opening Oracle Builder…');
};

async function openLogs(runtime) {
  try {
    await invoke('desktop_open_logs', { runtime });
  } catch (error) {
    setStatus(String(error), 'error');
  }
}
q('launcher-logs').onclick = () => openLogs(false);
q('runtime-logs').onclick = () => openLogs(true);

async function loadSettings() {
  const settings = await invoke('desktop_settings');
  q('url').value = settings.orchestratorUrl;
  q('token').value = settings.operatorToken;
  q('orchestrator-port').value = settings.orchestratorPort;
  q('inference-port').value = settings.inferencePort;
  setFolder(settings.workspaceRoot);
  hasSavedRuntime = Boolean(settings.runtimeDir);
  return settings;
}

run(async () => {
  const settings = await loadSettings();
  setMode(settings.mode === 'remote' || (!settings.mode && Boolean(settings.orchestratorUrl)));
}, 'Loading desktop settings…');

async function listenForSetupEvents() {
  await window.__TAURI__.event.listen('oracle-setup-event', ({ payload }) => appendEvent(payload));
  const recent = await invoke('desktop_setup_events');
  recent.forEach(appendEvent);
}
listenForSetupEvents().catch((error) => setStatus(String(error), 'error'));
