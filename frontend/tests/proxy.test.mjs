/**
 * Tests of the server proxy (lib/server/gatewayProxy.ts) against a production build served on loopback, with a stand-in
 * gateway. Run from frontend/:  npm run test:proxy      (builds first; tokens are random per run)
 * Optional end-to-end part through a real gateway and backend:
 *   PROXY_E2E_GATEWAY_SCRIPT=<path to run.py> PROXY_E2E_PYTHON=<python.exe> PROXY_E2E_BACKEND=http://127.0.0.1:8001 PROXY_E2E_IMAGE=<leaf.jpg>
 */
import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import { createHash, randomBytes } from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import net from "node:net";
import path from "node:path";
import { after, before, test } from "node:test";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const NEXT = path.join(ROOT, "node_modules", "next", "dist", "bin", "next");
const BRANCH = "vercel-deployment-trial";
const MiB = 1024 * 1024;
const TOKEN = randomBytes(32).toString("base64url");
const BUILD_TOKEN = randomBytes(32).toString("base64url"); // present during the build, to prove it is not baked in
const BUILD_HOST = `sentinel-${randomBytes(6).toString("hex")}.trycloudflare.com`;
const PDF = Buffer.concat([Buffer.from("%PDF-1.7\n"), randomBytes(200_000), Buffer.from("\n%%EOF\n")]);

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const sha = (b) => createHash("sha256").update(b).digest("hex");
const cleanEnv = () => Object.fromEntries(Object.entries(process.env).filter(([k]) => !/^(PHYTORYX_|VERCEL|NEXT_PUBLIC_|PROXY_E2E_)/.test(k)));
const freePort = () => new Promise((r) => { const s = net.createServer().listen(0, "127.0.0.1", () => { const { port } = s.address(); s.close(() => r(port)); }); });

const seen = [];
let mode = "ok";
let stub, stubUrl;
const running = [];
const serverLogs = [];

async function startNext(extra = {}) {
  const port = await freePort();
  const env = { ...cleanEnv(), VERCEL_ENV: "preview", VERCEL_GIT_COMMIT_REF: BRANCH, VERCEL_URL: `127.0.0.1:${port}`, PHYTORYX_GATE_TOKEN: TOKEN, PHYTORYX_GATEWAY_URL: stubUrl, ...extra };
  for (const [k, v] of Object.entries(env)) if (v === undefined) delete env[k];
  const child = spawn(process.execPath, [NEXT, "start", "--hostname", "127.0.0.1", "--port", String(port)], { cwd: ROOT, env });
  const server = { port, log: "", stop: () => child.kill() };
  child.stdout.on("data", (d) => (server.log += d));
  child.stderr.on("data", (d) => (server.log += d));
  running.push(server);
  serverLogs.push(server);
  for (let i = 0; i < 300; i++) {
    try { await call(server, "GET", "/"); return server; } catch { await sleep(200); }
  }
  throw new Error("next start did not come up:\n" + server.log);
}

/** Raw HTTP, so that Host, Origin and framing headers can be chosen freely. */
function call(server, method, target, { headers = {}, body, chunked = false } = {}) {
  const h = { ...(method === "GET" || method === "HEAD" ? {} : { origin: `http://127.0.0.1:${server.port}` }), ...headers };
  if (body && !chunked) h["content-length"] = String(body.length);
  for (const [k, v] of Object.entries(h)) if (v === undefined) delete h[k];
  return new Promise((resolve, reject) => {
    let answered = false;
    const req = http.request({ host: "127.0.0.1", port: server.port, method, path: target, headers: h, agent: false, timeout: 30_000 }, (res) => {
      answered = true;
      const chunks = [];
      res.on("data", (c) => chunks.push(c));
      res.on("end", () => {
        const data = Buffer.concat(chunks);
        let json;
        try { json = JSON.parse(data); } catch {}
        resolve({ status: res.statusCode, headers: res.headers, data, json });
      });
      res.on("error", reject);
    });
    req.on("timeout", () => req.destroy(new Error("client timeout")));
    req.on("error", (e) => { if (!answered) reject(e); });
    if (body && chunked) { for (let i = 0; i < body.length; i += 256 * 1024) req.write(body.subarray(i, i + 256 * 1024)); req.end(); }
    else req.end(body);
  });
}

async function multipart(files, fields = {}) {
  const fd = new FormData();
  for (const [name, bytes] of Object.entries(files)) fd.append(name, new Blob([bytes], { type: "image/jpeg" }), `${name}.jpg`);
  for (const [k, v] of Object.entries(fields)) fd.append(k, v);
  const r = new Response(fd);
  return { body: Buffer.from(await r.arrayBuffer()), headers: { "content-type": r.headers.get("content-type") } };
}
const asJson = (value) => ({ body: Buffer.from(JSON.stringify(value)), headers: { "content-type": "application/json" } });

async function operations() {
  return [
    { method: "GET", path: "/api/backend/health", upstream: "/health" },
    { method: "POST", path: "/api/backend/predict?explain=true", upstream: "/predict?explain=true", ...(await multipart({ file: randomBytes(5000) })) },
    { method: "POST", path: "/api/backend/v2/analyze", upstream: "/v2/analyze", ...(await multipart({ file: randomBytes(150_000), ftir_file: randomBytes(3000) }, { place: "Gurugram", lat: "28.46" })) },
    { method: "POST", path: "/api/backend/v2/report/pdf", upstream: "/v2/report/pdf", ...asJson({ report_id: "T1", note: "é ✓" }) },
  ];
}

async function expectRefused(server, status, code, op, options = {}) {
  const count = seen.length;
  const r = await call(server, options.method ?? op.method, options.path ?? op.path, { headers: { ...op.headers, ...options.headers }, body: options.body ?? op.body, chunked: options.chunked });
  assert.equal(r.status, status, `${options.method ?? op.method} ${options.path ?? op.path} -> ${r.status}`);
  if (code) assert.equal(r.json?.code, code);
  assert.equal(seen.length, count, "a refused request reached the gateway");
  assert.ok(!r.data.includes(TOKEN));
  return r;
}

let main;

before(async () => {
  const build = spawnSync(process.execPath, [NEXT, "build"], {
    cwd: ROOT, encoding: "utf8",
    env: { ...cleanEnv(), NEXT_PUBLIC_API_URL: "/api/backend", VERCEL_ENV: "preview", VERCEL_GIT_COMMIT_REF: BRANCH, PHYTORYX_GATE_TOKEN: BUILD_TOKEN, PHYTORYX_GATEWAY_URL: `https://${BUILD_HOST}` },
  });
  assert.equal(build.status, 0, build.stdout + build.stderr);
  stub = http.createServer((req, res) => {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", async () => {
      seen.push({ method: req.method, url: req.url, headers: req.headers, body: Buffer.concat(chunks) });
      const send = (status, headers, body) => { res.writeHead(status, headers); res.end(body); };
      const json = { "content-type": "application/json" };
      if (mode === "slow") await sleep(4000);
      if (mode === "slowbody") { res.writeHead(200, json); res.write("{"); await sleep(4000); return res.end("}"); }
      if (mode === "html530") return send(530, { "content-type": "text/html" }, "<h1>tunnel error: internal-host</h1>");
      if (mode === "html200") return send(200, { "content-type": "text/html" }, "<h1>not the gateway</h1>");
      if (mode === "401") return send(401, json, '{"code":"UNAUTHORIZED"}');
      if (mode === "redirect") return send(302, { location: `${stubUrl}/stolen` }, "");
      if (mode === "huge") return send(200, json, Buffer.alloc(5 * MiB, 32));
      if (mode === "429") return send(429, { ...json, "retry-after": "17" }, '{"detail":"Too many requests.","code":"RATE_LIMITED"}');
      if (mode === "badpdf") return send(200, { "content-type": "application/pdf" }, "not a pdf");
      if (req.url === "/v2/report/pdf") return send(200, { "content-type": "application/pdf", "content-disposition": 'attachment; filename="PHYTORYX-T1.pdf"', "set-cookie": "internal=1", "x-internal": "1", "access-control-allow-origin": "*" }, PDF);
      send(200, { ...json, "set-cookie": "internal=1", "x-internal": "1", "access-control-allow-origin": "*" }, JSON.stringify({ stub: true, url: req.url }));
    });
  });
  await new Promise((r) => stub.listen(0, "127.0.0.1", r));
  stubUrl = `http://127.0.0.1:${stub.address().port}`;
  main = await startNext();
});

after(() => {
  running.forEach((s) => s.stop());
  stub?.closeAllConnections();
  stub?.close();
});

test("each supported operation is forwarded with a server-side token and nothing from the visitor", async () => {
  mode = "ok";
  for (const op of await operations()) {
    const count = seen.length;
    const r = await call(main, op.method, op.path, { body: op.body, headers: { ...op.headers, cookie: "session=visitor", authorization: "Bearer visitor-supplied", "x-forwarded-for": "9.9.9.9", "x-custom": "1", "sec-fetch-site": "same-origin" } });
    assert.equal(r.status, 200, `${op.path}: ${r.status} ${r.data.subarray(0, 200)}`);
    assert.equal(seen.length, count + 1);
    const got = seen.at(-1);
    assert.equal(got.method, op.method);
    assert.equal(got.url, op.upstream);
    assert.equal(got.headers.authorization, `Bearer ${TOKEN}`);
    for (const name of ["cookie", "x-forwarded-for", "x-custom", "origin", "sec-fetch-site", "referer"]) assert.equal(got.headers[name], undefined, name);
    if (op.body) {
      assert.equal(got.headers["content-type"], op.headers["content-type"]);
      assert.equal(sha(got.body), sha(op.body), "the upload was altered");
    }
    for (const name of ["set-cookie", "x-internal", "access-control-allow-origin"]) assert.equal(r.headers[name], undefined, name);
    assert.equal(r.headers["cache-control"], "no-store");
    assert.ok(!r.data.includes(TOKEN) && !JSON.stringify(r.headers).includes(TOKEN));
  }
});

test("PDF response arrives byte for byte", async () => {
  mode = "ok";
  const op = (await operations())[3];
  const r = await call(main, op.method, op.path, op);
  assert.equal(r.status, 200);
  assert.equal(r.headers["content-type"], "application/pdf");
  assert.equal(r.headers["content-disposition"], 'attachment; filename="PHYTORYX-T1.pdf"');
  assert.equal(r.data.length, PDF.length);
  assert.equal(sha(r.data), sha(PDF));
});

test("missing or weak server token: safe 503, nothing forwarded", async () => {
  for (const value of [undefined, "", "short"]) {
    const s = await startNext({ PHYTORYX_GATE_TOKEN: value });
    for (const op of await operations()) await expectRefused(s, 503, "PROXY_NOT_CONFIGURED", op);
    s.stop();
  }
});

test("missing or disallowed gateway URL: safe 503, nothing forwarded", async () => {
  const bad = [undefined, "", "not a url", "http://example.com", "https://example.com", "http://abc.trycloudflare.com",
    "https://abc.trycloudflare.com.evil.example", "https://abc.trycloudflare.com/path", "https://u:p@abc.trycloudflare.com",
    "https://abc.trycloudflare.com:8443", "http://10.0.0.5:8010", `${stubUrl}/v2`, `${stubUrl}?x=1`];
  for (const value of bad) {
    const s = await startNext({ PHYTORYX_GATEWAY_URL: value });
    const [health, , analyze] = await operations();
    for (const op of [health, analyze]) {
      const r = await expectRefused(s, 503, "PROXY_NOT_CONFIGURED", op);
      assert.ok(!r.data.toString().includes("PHYTORYX_"));
    }
    s.stop();
  }
});

test("on Vercel itself a loopback gateway address is refused", async () => {
  const s = await startNext({ VERCEL: "1" });
  const [health, , analyze] = await operations();
  for (const op of [health, analyze]) await expectRefused(s, 503, "PROXY_NOT_CONFIGURED", op);
  s.stop();
});

test("the upload boxes display the 4 MB limit that is enforced", async () => {
  for (const [page, wanted] of [["/lab", "JPG or PNG, up to 4 MB"], ["/v2", "up to 4 MB (including any FTIR file)"]]) {
    const html = (await call(main, "GET", page)).data.toString();
    assert.ok(html.includes(wanted), `${page} does not say: ${wanted}`);
    assert.ok(!/10\s?MB/.test(html), `${page} still mentions 10 MB`);
  }
});

test("production, development, other branches and unknown hosts are rejected", async () => {
  const environments = [{ VERCEL_ENV: "production" }, { VERCEL_ENV: "production", VERCEL_GIT_COMMIT_REF: "release/1.1.0" },
    { VERCEL_ENV: "development" }, { VERCEL_ENV: undefined }, { VERCEL_GIT_COMMIT_REF: "main" },
    { VERCEL_GIT_COMMIT_REF: undefined }, { VERCEL_URL: undefined }, { VERCEL_URL: "phytoryx.vercel.app" }];
  for (const env of environments) {
    const s = await startNext(env);
    for (const op of await operations()) await expectRefused(s, 404, "NOT_FOUND", op);
    await expectRefused(s, 404, "NOT_FOUND", { method: "DELETE", path: "/api/backend/health" });
    s.stop();
  }
  // a custom or forged host name on the right deployment
  const [health] = await operations();
  await expectRefused(main, 404, "NOT_FOUND", health, { headers: { host: "phytoryx.vercel.app" } });
  // the branch address is accepted too
  const s = await startNext({ VERCEL_URL: "other.vercel.app", VERCEL_BRANCH_URL: "branch.vercel.app" });
  assert.equal((await call(s, "GET", "/api/backend/health", { headers: { host: "branch.vercel.app" } })).status, 200);
  s.stop();
});

test("arbitrary routes, methods, queries, content types and other origins are rejected", async () => {
  mode = "ok";
  const [health, predict, analyze, pdf] = await operations();
  const paths = ["/api/backend", "/api/backend/docs", "/api/backend/openapi.json", "/api/backend/results", "/api/backend/static/index.html",
    "/api/backend/v2", "/api/backend/v2/modules", "/api/backend/v2/geocode", "/api/backend/v2/ftir/analyse", "/api/backend/aqi/compute",
    "/api/backend/health/extra", "/api/backend/%64ocs", "/api/backend/v2%2Fanalyze", "/api/backend/http://example.com", "/api/gate/health"];
  for (const p of paths) for (const method of ["GET", "POST"]) {
    const count = seen.length;
    const r = await call(main, method, p);
    assert.ok([404, 308].includes(r.status), `${method} ${p} -> ${r.status}`);
    assert.equal(seen.length, count);
  }
  const traversal = await call(main, "GET", "/api/backend/v2/../docs");
  assert.notEqual(traversal.status, 200);
  for (const op of [health, predict, analyze, pdf]) {
    for (const method of ["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"].filter((m) => m !== op.method)) {
      await expectRefused(main, 405, null, { method, path: op.path.split("?")[0] });
    }
  }
  for (const q of ["?show_exploratory_aqi=true", "?explain=true&show_exploratory_aqi=true", "?explain=1", "?url=http://example.com"]) {
    await expectRefused(main, 400, "BAD_QUERY", predict, { path: `/api/backend/predict${q}` });
  }
  await expectRefused(main, 400, "BAD_QUERY", analyze, { path: "/api/backend/v2/analyze?explain=true" });
  await expectRefused(main, 400, "BAD_QUERY", health, { path: "/api/backend/health?target=http://example.com" });
  await expectRefused(main, 415, "BAD_CONTENT_TYPE", analyze, { headers: { "content-type": "application/json" } });
  await expectRefused(main, 415, "BAD_CONTENT_TYPE", pdf, { headers: { "content-type": "text/plain" } });
  await expectRefused(main, 415, "BAD_CONTENT_TYPE", predict, { headers: { "content-type": "application/x-www-form-urlencoded" } });
  for (const headers of [{ origin: undefined }, { origin: "https://evil.example" }, { origin: "null" }, { "sec-fetch-site": "cross-site" }, { "sec-fetch-site": "same-site" }]) {
    await expectRefused(main, 403, "CROSS_ORIGIN", analyze, { headers });
  }
  await expectRefused(main, 403, "CROSS_ORIGIN", health, { headers: { origin: "https://evil.example" } });
});

test("4 MB upload limit: exact limit accepted, anything larger rejected before the gateway", async () => {
  mode = "ok";
  const [, predict, analyze, pdf] = await operations();
  const ok = await multipart({ file: Buffer.alloc(4 * MiB, 7) });
  assert.equal((await call(main, "POST", analyze.path, ok)).status, 200);
  assert.equal(sha(seen.at(-1).body), sha(ok.body));
  for (const op of [predict, analyze]) {
    await expectRefused(main, 413, "TOO_LARGE", { ...op, ...(await multipart({ file: Buffer.alloc(4 * MiB + 1, 7) })) });
  }
  await expectRefused(main, 413, "TOO_LARGE", { ...analyze, ...(await multipart({ file: Buffer.alloc(3 * MiB, 1), ftir_file: Buffer.alloc(MiB + 10, 2) })) });
  const big = await multipart({ file: Buffer.alloc(6 * MiB, 7) });
  await expectRefused(main, 413, "TOO_LARGE", { ...analyze, ...big });
  await expectRefused(main, 413, "TOO_LARGE", { ...analyze, ...big }, { chunked: true });
  await expectRefused(main, 413, "TOO_LARGE", { ...pdf, ...asJson({ x: "a".repeat(2 * MiB) }) });
  await expectRefused(main, 413, "TOO_LARGE", { ...pdf, ...asJson({ x: "a".repeat(2 * MiB) }) }, { chunked: true });
  await expectRefused(main, 400, "BAD_UPLOAD", analyze, { body: Buffer.from("this is not multipart") });
});

test("gateway errors become safe replies", async () => {
  const [health, , analyze, pdf] = await operations();
  for (const [m, status, code] of [["html530", 502, "GATEWAY_UNAVAILABLE"], ["html200", 502, "GATEWAY_UNAVAILABLE"], ["redirect", 502, "GATEWAY_UNAVAILABLE"], ["huge", 502, "GATEWAY_UNAVAILABLE"], ["401", 503, "PROXY_NOT_CONFIGURED"]]) {
    mode = m;
    const count = seen.length;
    const r = await call(main, analyze.method, analyze.path, analyze);
    assert.equal(r.status, status, m);
    assert.equal(r.json?.code, code, m);
    assert.ok(!/internal-host|trycloudflare|127\.0\.0\.1|stolen/.test(r.data.toString()), m);
    assert.equal(r.headers.location, undefined);
    assert.equal(seen.length, count + 1, `${m}: the redirect was followed`);
  }
  mode = "badpdf";
  assert.equal((await call(main, pdf.method, pdf.path, pdf)).status, 502);
  mode = "429";
  const limited = await call(main, analyze.method, analyze.path, analyze);
  assert.equal(limited.status, 429);
  assert.equal(limited.headers["retry-after"], "17");
  mode = "ok";
  const down = await startNext({ PHYTORYX_GATEWAY_URL: `http://127.0.0.1:${await freePort()}` });
  for (const op of [health, analyze, pdf]) {
    const r = await call(down, op.method, op.path, op);
    assert.equal(r.status, 502);
    assert.deepEqual(r.json, { detail: "The analysis service is unavailable. Please try again later.", code: "GATEWAY_UNAVAILABLE" });
  }
  down.stop();
});

test("a slow gateway times out with a safe 504", async () => {
  const s = await startNext({ PHYTORYX_PROXY_TIMEOUT_MS: "1000" });
  const [health, , analyze] = await operations();
  for (const m of ["slow", "slowbody"]) {
    mode = m;
    for (const op of [health, analyze]) {
      const started = Date.now();
      const r = await call(s, op.method, op.path, op);
      assert.equal(r.status, 504, `${m} ${op.path}`);
      assert.equal(r.json?.code, "GATEWAY_TIMEOUT");
      assert.ok(Date.now() - started < 3500);
    }
  }
  mode = "ok";
  await sleep(3500);
  s.stop();
});

test("no token or gateway address in browser files, pages, build output or server logs", async () => {
  const walk = (dir) => fs.readdirSync(dir, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(path.join(dir, e.name)) : [path.join(dir, e.name)]));
  const client = walk(path.join(ROOT, ".next", "static"));
  assert.ok(client.some((f) => f.endsWith(".js")));
  assert.ok(!client.some((f) => f.endsWith(".map")), "browser source maps are published");
  let usesProxy = false;
  for (const file of client) {
    const text = fs.readFileSync(file, "latin1");
    usesProxy ||= text.includes("/api/backend");
    for (const secret of [BUILD_TOKEN, BUILD_HOST, TOKEN, "PHYTORYX_GATE_TOKEN", "PHYTORYX_GATEWAY_URL", "trycloudflare", "Bearer "]) {
      assert.ok(!text.includes(secret), `${path.relative(ROOT, file)} contains ${secret === BUILD_TOKEN || secret === TOKEN ? "a token" : secret}`);
    }
  }
  assert.ok(usesProxy, "the browser bundle was not built for the proxy");
  for (const file of walk(path.join(ROOT, ".next"))) {
    const text = fs.readFileSync(file, "latin1");
    for (const secret of [BUILD_TOKEN, BUILD_HOST, TOKEN]) assert.ok(!text.includes(secret), `a build-time or runtime secret is stored in ${path.relative(ROOT, file)}`);
  }
  for (const page of ["/", "/lab", "/v2"]) {
    const r = await call(main, "GET", page);
    assert.equal(r.status, 200);
    assert.ok(!r.data.includes(TOKEN) && !r.data.includes(stubUrl));
  }
  const logs = serverLogs.map((s) => s.log).join("\n");
  assert.ok(logs.includes("phytoryx-proxy:"), "expected proxy log lines");
  for (const secret of [TOKEN, BUILD_TOKEN, "Bearer ", "visitor-supplied", "session=visitor", "Gurugram", stubUrl]) assert.ok(!logs.includes(secret), "secret or visitor data in a server log");
});

const e2e = process.env.PROXY_E2E_BACKEND;
test("end to end: proxy -> real gateway -> real backend", { skip: !e2e && "set PROXY_E2E_* to run" }, async () => {
  const gatewayPort = await freePort();
  const gateway = spawn(process.env.PROXY_E2E_PYTHON, ["-B", process.env.PROXY_E2E_GATEWAY_SCRIPT], { env: { ...cleanEnv(), PHYTORYX_GATE_TOKEN: TOKEN, PHYTORYX_BACKEND_URL: e2e, GATE_PORT: String(gatewayPort) } });
  let log = "";
  gateway.stdout.on("data", (d) => (log += d));
  gateway.stderr.on("data", (d) => (log += d));
  running.push({ stop: () => gateway.kill() });
  const url = `http://127.0.0.1:${gatewayPort}`;
  for (let i = 0; i < 100; i++) { try { await fetch(url); break; } catch { await sleep(100); } }

  const direct = await fetch(`${url}/health`, { headers: { origin: "https://example.vercel.app" } });
  assert.equal(direct.status, 401, "the gateway must still require its token");
  assert.equal(direct.headers.get("access-control-allow-origin"), null);

  const s = await startNext({ PHYTORYX_GATEWAY_URL: url });
  const image = fs.readFileSync(process.env.PROXY_E2E_IMAGE);
  assert.equal((await call(s, "GET", "/api/backend/health")).json?.status, "healthy");
  const analysed = await call(s, "POST", "/api/backend/v2/analyze", await multipart({ file: image }));
  assert.equal(analysed.status, 200, analysed.data.subarray(0, 200).toString());
  const ph = analysed.json.phyllotaxy;
  console.log(`# analyze: ${ph.decision_status} ${ph.label} ${ph.calibrated_confidence}`);
  const report = await call(s, "POST", "/api/backend/v2/report/pdf", asJson(analysed.json));
  assert.equal(report.status, 200);
  assert.equal(report.data.subarray(0, 5).toString(), "%PDF-");
  assert.ok(report.data.subarray(-1024).includes("%%EOF"));
  const predicted = await call(s, "POST", "/api/backend/predict?explain=true", await multipart({ file: image }));
  assert.equal(predicted.status, 200);
  assert.ok(predicted.json.explanation.heatmap_png_base64);
  console.log(`# reply sizes: analyze ${analysed.data.length} B, pdf ${report.data.length} B, predict ${predicted.data.length} B`);
  const wrong = await startNext({ PHYTORYX_GATEWAY_URL: url, PHYTORYX_GATE_TOKEN: randomBytes(32).toString("base64url") });
  assert.equal((await call(wrong, "GET", "/api/backend/health")).status, 503);
  assert.ok(!log.includes(TOKEN));
  s.stop();
  wrong.stop();
  gateway.kill();
});
