#!/usr/bin/env node
/** Run Tauri with Linux-only search paths for auditwheel private-runtime libraries. */
import { existsSync, readdirSync } from 'node:fs';
import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const [app, ...args] = process.argv.slice(2);
if (!app) throw new Error('usage: desktop_tauri_build.mjs <desktop-app-path> [tauri args...]');

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const appDirectory = resolve(root, app);
const environment = { ...process.env };
if (process.platform === 'linux') {
  const resourceRoot = join(appDirectory, 'resources');
  const sitePackages = [
    join(resourceRoot, 'lib', 'python3.12', 'site-packages'),
    join(resourceRoot, 'python-runtime', 'lib', 'python3.12', 'site-packages')
  ].find(existsSync);
  const auditwheelDirs = sitePackages
    ? readdirSync(sitePackages, { withFileTypes: true })
        .filter((entry) => entry.isDirectory() && entry.name.endsWith('.libs'))
        .map((entry) => join(sitePackages, entry.name))
    : [];
  environment.LD_LIBRARY_PATH = [...auditwheelDirs, environment.LD_LIBRARY_PATH]
    .filter(Boolean)
    .join(':');
}

const requireFromApp = createRequire(join(appDirectory, 'package.json'));
const tauriCli = requireFromApp.resolve('@tauri-apps/cli/tauri.js');
const child = spawn(process.execPath, [tauriCli, ...args], {
  cwd: appDirectory,
  env: environment,
  stdio: 'inherit'
});
child.on('error', (error) => {
  console.error(`Could not launch Tauri CLI: ${error.message}`);
  process.exit(1);
});
child.on('exit', (code, signal) => process.exit(code ?? (signal ? 1 : 0)));
