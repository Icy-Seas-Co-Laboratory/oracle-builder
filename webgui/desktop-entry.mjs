// Desktop-only loopback launcher. Bind both literal loopback families while
// keeping the browser origin on an unguessable *.localhost hostname.
import { createServer } from 'node:http';
import { handler } from './build/handler.js';

const port = Number(process.env.PORT);
if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error('A private loopback port is required.');
const parent = Number(process.env.ORACLE_DESKTOP_PARENT_PID || process.ppid);
const listeners = [];
let accepting = false;
for (const host of ['127.0.0.1', '::1']) {
  try {
    const server = createServer((request, response) => {
      if (!accepting) { response.writeHead(503); response.end('Starting'); return; }
      handler(request, response);
    });
    await new Promise((resolve, reject) => { server.once('error', reject); server.listen(port, host, resolve); });
    listeners.push(server);
  } catch (error) {
    if (host === '127.0.0.1' || !['EAFNOSUPPORT', 'EADDRNOTAVAIL'].includes(error.code)) throw error;
  }
}
accepting = true;
function stop() { for (const server of listeners) { server.closeAllConnections(); server.close(); } process.exit(0); }
process.on('SIGTERM', stop); process.on('SIGINT', stop);
setInterval(() => { try { process.kill(parent, 0); } catch { stop(); } }, 2000).unref();
