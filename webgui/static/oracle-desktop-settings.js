const invoke = (command, args) => window.__TAURI__.core.invoke(command, args);
const q = (id) => document.getElementById(id);
const values = () => ({ orchestratorUrl: q('url').value.trim(), operatorToken: q('token').value, runtimeDir: q('runtime').value.trim(), workspaceRoot: q('workspace').value.trim(), orchestratorPort: Number(q('orchestrator-port').value), inferencePort: Number(q('inference-port').value) });
async function save() { await invoke('desktop_save_settings', { settings: values() }); }
let busy = false;
async function run(operation, pending) {
  if (busy) return;
  busy = true;
  document.querySelectorAll('button,input').forEach((element) => { element.disabled = true; });
  q('result').textContent = pending;
  try { await save(); await operation(); }
  catch (error) { q('result').textContent = String(error); }
  finally {
    busy = false;
    document.querySelectorAll('button,input').forEach((element) => { element.disabled = false; });
  }
}
function act(command, pending) {
  return run(async () => { q('result').textContent = JSON.stringify(await invoke(command), null, 2); }, pending);
}
q('save').onclick = () => run(async () => { q('result').textContent = 'Service address and folders saved. The access token stays only until the app closes.'; }, 'Saving connection…');
q('configure').onclick = () => act('desktop_configure_runtime', 'Setting up a new local runtime…');
q('start').onclick = () => act('desktop_start_runtime', 'Starting local services…');
q('stop').onclick = () => act('desktop_stop_runtime', 'Checking work and stopping local services…');
async function confirmReconnect() {
  return new Promise((resolve) => {
    const dialog = document.createElement('dialog');
    const message = document.createElement('p');
    message.textContent = 'Reconnect the open workspace with these settings? Unsaved model-definition edits in that window will be lost. Running server work continues.';
    const cancel = document.createElement('button'); cancel.type = 'button'; cancel.textContent = 'Cancel';
    const reconnect = document.createElement('button'); reconnect.type = 'button'; reconnect.textContent = 'Reconnect';
    const finish = (value) => { dialog.close(); dialog.remove(); resolve(value); };
    cancel.onclick = () => finish(false); reconnect.onclick = () => finish(true);
    dialog.addEventListener('cancel', (event) => { event.preventDefault(); finish(false); }, { once: true });
    dialog.append(message, cancel, reconnect); document.body.append(dialog); dialog.showModal(); cancel.focus();
  });
}
q('open').onclick = () => run(async () => {
  if (!await invoke('desktop_open_main', { reconnect: false })) {
    if (!await confirmReconnect()) { q('result').textContent = 'Kept the existing workspace.'; return; }
    await invoke('desktop_open_main', { reconnect: true });
  }
  q('result').textContent = 'Opened Oracle Builder.';
}, 'Opening Oracle Builder…');
invoke('desktop_settings').then((settings) => { q('url').value = settings.orchestratorUrl; q('token').value = settings.operatorToken; q('runtime').value = settings.runtimeDir; q('workspace').value = settings.workspaceRoot; q('orchestrator-port').value = settings.orchestratorPort || 8110; q('inference-port').value = settings.inferencePort || 8111; }).catch((error) => { q('result').textContent = String(error); });
