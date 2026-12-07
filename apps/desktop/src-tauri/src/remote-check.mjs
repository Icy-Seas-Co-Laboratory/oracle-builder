// Use the same network and TLS stack as the desktop GUI proxy.
const supplied = process.env.ORCHESTRATOR_URL;
const token = process.env.ORCHESTRATOR_OPERATOR_TOKEN;
const signal = AbortSignal.timeout(8000);
const headers = { accept: 'application/json' };
if (token) headers.authorization = `Bearer ${token}`;

async function probe(address, path) {
  const response = await fetch(`${address}/${path}`, { headers, signal, redirect: 'manual' });
  if (response.status === 401 || response.status === 403) {
    await response.body?.cancel();
    return { denied: true };
  }
  if (response.ok && response.headers.get('content-type')?.includes('application/json')) {
    try {
      return { body: await response.json() };
    } catch (error) {
      if (!(error instanceof SyntaxError)) throw error;
      return {};
    }
  }
  await response.body?.cancel();
  return {};
}

async function check(address) {
  const access = await probe(address, 'health/desktop-access');
  if (access.denied) return access;
  if (access.body?.service === 'oracle-orchestrator'
      && typeof access.body.operator_token_required === 'boolean'
      && typeof access.body.can_operate === 'boolean') {
    if (!access.body.can_operate && token) {
      throw new Error('This token does not grant operator access. Ask your server administrator for the Oracle Builder operator token.');
    }
    return { message: access.body.can_operate
      ? 'Connected to Oracle Builder.'
      : 'Connected with read access. Get an operator token from your server administrator to make changes.' };
  }
  const ready = await probe(address, 'health/ready');
  if (ready.denied) return ready;
  if (ready.body?.database === 'ready') {
    return { message: token
      ? 'Connected to Oracle Builder. This server does not report operator access during the connection check.'
      : 'Connected to Oracle Builder. If the server requires a token for changes, get one from your server administrator.' };
  }
  return {};
}

try {
  const addresses = [supplied];
  if (!new URL(supplied).pathname.endsWith('/api')) addresses.push(`${supplied}/api`);
  let denied = false;
  let connection;
  for (const address of addresses) {
    const result = await check(address);
    denied ||= Boolean(result.denied);
    if (result.message) {
      connection = { address, message: result.message };
      break;
    }
  }
  if (!connection) throw new Error(denied
    ? 'The server denied access. Ask your server administrator for the Oracle Builder operator token.'
    : 'No Oracle API was found at this address. Check the server address or choose Open web interface.');
  console.log(JSON.stringify(connection));
} catch (error) {
  if (error.name === 'TimeoutError' || error instanceof TypeError) {
    console.log('Could not reach the Oracle API. Check the server address, network connection, and TLS certificate.');
  } else {
    console.log(error.message);
  }
  process.exitCode = 1;
}
