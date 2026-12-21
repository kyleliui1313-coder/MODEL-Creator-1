/**
 * Node bridge to ToyCreatorStudio's real TypeScript assembly & L2 validation-core.
 *
 * Usage:
 *   node bridge/verify_with_tcs.mjs <path/to/assembly.json> [--interfaces-only]
 *   node bridge/verify_with_tcs.mjs --parity <path/to/parity_cases.json>
 */

import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createRequire } from 'node:module';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const modelCreatorRoot = path.resolve(__dirname, '..');
const webRoot = path.resolve(modelCreatorRoot, '..', 'web');

const requireFromWeb = createRequire(path.join(webRoot, 'package.json'));
const { build } = requireFromWeb('esbuild');

const bundleDir = path.join(webRoot, '.sites-runtime');
const bundleFile = path.join(bundleDir, 'model-creator-bridge.mjs');

async function ensureBundle() {
  fs.mkdirSync(bundleDir, { recursive: true });
  const srcAssembly = path.join(webRoot, 'src', 'assembly.ts');
  const srcValidation = path.join(webRoot, 'src', 'validation-core.ts');
  let needsBuild = !fs.existsSync(bundleFile);
  if (!needsBuild) {
    const bm = fs.statSync(bundleFile).mtimeMs;
    needsBuild =
      fs.statSync(__filename).mtimeMs > bm ||
      fs.statSync(srcAssembly).mtimeMs > bm ||
      fs.statSync(srcValidation).mtimeMs > bm;
  }
  if (needsBuild) {
    await build({
      stdin: {
        contents: `
          export {
            assemblyConnectivity,
            compatible,
            freePorts,
            mateError,
            matingWorld,
            portWorld,
            solveMate,
            validateAssembly,
          } from './src/assembly';
          export { portsForPart, portById, supportedConnectionPartIds } from './src/connection-catalog';
          export { loadPartCatalog } from './src/part-libraries';
          export { inspectInterfaces, inspectLocally } from './src/validation-core';
        `,
        resolveDir: webRoot,
      },
      outfile: bundleFile,
      bundle: true,
      packages: 'external',
      platform: 'node',
      format: 'esm',
    });
  }
}

function setupWebFetchPolyfill() {
  const origFetch = globalThis.fetch.bind(globalThis);
  globalThis.fetch = async (input, init) => {
    const raw = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
    if (raw.startsWith('data:') || raw.startsWith('blob:')) {
      return origFetch(input, init);
    }
    const p = raw.startsWith('http') ? new URL(raw).pathname : raw;
    if (!p.startsWith('/') || p.includes('..')) {
      throw new Error(`Invalid local asset path: ${p}`);
    }
    const fullPath = path.join(webRoot, 'public', p.slice(1));
    return new Response(fs.readFileSync(fullPath));
  };
  globalThis.ProgressEvent ??= class extends Event {
    constructor(type, init) {
      super(type);
      Object.assign(this, init);
    }
  };
}

async function main() {
  const args = process.argv.slice(2);
  if (!args.length) {
    console.error('Usage: node bridge/verify_with_tcs.mjs <assembly.json> [--interfaces-only] | --parity <cases.json>');
    process.exit(2);
  }

  await ensureBundle();
  setupWebFetchPolyfill();
  const tcs = await import(pathToFileURL(bundleFile).href);

  if (args[0] === '--daemon') {
    const catalog = await tcs.loadPartCatalog();
    process.stdout.write(JSON.stringify({ ready: true, catalogCount: catalog.length }) + '\n');
    const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
    for await (const line of rl) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      let req;
      try {
        req = JSON.parse(trimmed);
      } catch (err) {
        process.stdout.write(JSON.stringify({ ok: false, error: 'invalid_json', issues: [] }) + '\n');
        continue;
      }
      if (req.op === 'quit') {
        break;
      }
      try {
        const doc = req.doc;
        const ifaceIssues = tcs.inspectInterfaces(doc);
        if (req.op === 'check' && Array.isArray(req.changed) && req.changed.length > 0) {
          if (ifaceIssues.length > 0) {
            process.stdout.write(
              JSON.stringify({
                ok: false,
                interfaceIssueCount: ifaceIssues.length,
                totalIssueCount: ifaceIssues.length,
                issues: ifaceIssues,
              }) + '\n',
            );
            continue;
          }
          const changedSet = new Set(req.changed);
          const meshIssues = await tcs.inspectLocally(doc, catalog, changedSet);
          process.stdout.write(
            JSON.stringify({
              ok: meshIssues.length === 0,
              interfaceIssueCount: 0,
              totalIssueCount: meshIssues.length,
              issues: meshIssues,
            }) + '\n',
          );
        } else {
          const allIssues = await tcs.inspectLocally(doc, catalog);
          process.stdout.write(
            JSON.stringify({
              ok: allIssues.length === 0,
              interfaceIssueCount: ifaceIssues.length,
              totalIssueCount: allIssues.length,
              issues: allIssues,
            }) + '\n',
          );
        }
      } catch (err) {
        process.stdout.write(
          JSON.stringify({
            ok: false,
            error: err instanceof Error ? err.message : String(err),
            issues: [{ kind: 'geometry', message: String(err), instanceIds: [] }],
          }) + '\n',
        );
      }
    }
    return;
  }

  if (args[0] === '--dump-ports') {
    const outPath = path.resolve(args[1]);
    const dumped = {};
    for (const id of tcs.supportedConnectionPartIds) {
      dumped[id] = tcs.portsForPart(id);
    }
    fs.mkdirSync(path.dirname(outPath), { recursive: true });
    fs.writeFileSync(outPath, JSON.stringify(dumped));
    console.log(JSON.stringify({ ok: true, count: Object.keys(dumped).length, outPath }));
    return;
  }

  if (args[0] === '--parity') {
    const casesPath = path.resolve(args[1]);
    const cases = JSON.parse(fs.readFileSync(casesPath, 'utf8'));
    const results = cases.map((c) => {
      const targetInst = c.targetInstance;
      const sourcePort = tcs.portById(c.sourcePartId, c.sourcePortId);
      const targetPort = tcs.portById(targetInst.partId, c.targetPortId);
      if (!sourcePort || !targetPort) {
        return { error: `Port not found: ${c.sourcePartId}:${c.sourcePortId} -> ${targetInst.partId}:${c.targetPortId}` };
      }
      const isCompat = tcs.compatible(sourcePort, targetPort);
      if (!isCompat) {
        return { compatible: false };
      }
      const solved = tcs.solveMate(sourcePort, targetPort, targetInst, c.twist ?? 0);
      const sourceInst = {
        id: 'source-inst',
        partId: c.sourcePartId,
        position: solved.position,
        rotation: solved.rotation,
        color: '#888888',
        visible: true,
      };
      const mate = {
        id: 'm0',
        a: { instanceId: targetInst.id, portId: targetPort.id },
        b: { instanceId: sourceInst.id, portId: sourcePort.id },
      };
      const err = tcs.mateError(mate, [targetInst, sourceInst]);
      const worldSource = tcs.portWorld(sourcePort, sourceInst);
      return {
        compatible: true,
        position: solved.position,
        rotation: solved.rotation,
        mateError: err,
        worldPos: worldSource.position.toArray(),
        worldNormal: worldSource.normal.toArray(),
      };
    });
    console.log(JSON.stringify(results));
    return;
  }

  const docPath = path.resolve(args[0]);
  const interfacesOnly = args.includes('--interfaces-only');
  const doc = JSON.parse(fs.readFileSync(docPath, 'utf8'));

  const interfaceIssues = tcs.inspectInterfaces(doc);
  let allIssues = interfaceIssues;
  if (!interfacesOnly) {
    const catalog = await tcs.loadPartCatalog();
    allIssues = await tcs.inspectLocally(doc, catalog);
  }

  const output = {
    ok: allIssues.length === 0,
    file: docPath,
    instanceCount: doc.instances?.length ?? 0,
    connectionCount: doc.connections?.length ?? 0,
    interfaceIssueCount: interfaceIssues.length,
    totalIssueCount: allIssues.length,
    issues: allIssues,
  };
  console.log(JSON.stringify(output, null, 2));
  process.exitCode = output.ok ? 0 : 1;
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
