/**
 * Server-only proxy from this site to the token-protected PHYTORYX demo gateway.
 *
 * It works only on the Vercel Preview deployment of one branch, forwards four fixed operations to one fixed server-side
 * address, and adds the gateway token on the server. Access control for visitors is Vercel Deployment Protection:
 * anyone who can open the preview can use these operations.
 */
import "server-only";

const PREVIEW_BRANCH = "vercel-deployment-trial";
const MiB = 1024 * 1024;
const UPLOAD_LIMIT = 4 * MiB; // total size of the uploaded files, same as the limit shown in the browser
const FORM_ALLOWANCE = 64 * 1024; // multipart boundaries and text fields
const JSON_LIMIT = 2 * MiB; // same as the gateway
const REPLY_LIMIT = 4 * MiB; // Vercel Functions cannot return more than 4.5 MB
const TOKEN_PATTERN = /^[A-Za-z0-9_-]{43,256}$/;

interface Operation {
  method: "GET" | "POST";
  path: string; // fixed gateway path: nothing from the request is ever used to build the destination
  bodyType: "multipart/form-data" | "application/json" | null;
  bodyLimit: number;
  timeoutMs: number;
  replyType: "application/json" | "application/pdf";
  allowExplain?: boolean;
}

const OPERATIONS = {
  health: { method: "GET", path: "/health", bodyType: null, bodyLimit: 0, timeoutMs: 10_000, replyType: "application/json" },
  predict: { method: "POST", path: "/predict", bodyType: "multipart/form-data", bodyLimit: UPLOAD_LIMIT + FORM_ALLOWANCE, timeoutMs: 55_000, replyType: "application/json", allowExplain: true },
  analyze: { method: "POST", path: "/v2/analyze", bodyType: "multipart/form-data", bodyLimit: UPLOAD_LIMIT + FORM_ALLOWANCE, timeoutMs: 55_000, replyType: "application/json" },
  reportPdf: { method: "POST", path: "/v2/report/pdf", bodyType: "application/json", bodyLimit: JSON_LIMIT, timeoutMs: 30_000, replyType: "application/pdf" },
} satisfies Record<string, Operation>;

function fail(status: number, code: string, detail: string, extra: Record<string, string> = {}): Response {
  return new Response(JSON.stringify({ detail, code }), {
    status,
    headers: { "content-type": "application/json", "cache-control": "no-store", "x-content-type-options": "nosniff", ...extra },
  });
}

const tooLarge = (limit: number) => fail(413, "TOO_LARGE", `The upload is too large. This online deployment accepts at most ${Math.floor(limit / MiB)} MB per request.`);
const unavailable = () => fail(502, "GATEWAY_UNAVAILABLE", "The analysis service is unavailable. Please try again later.");
const notConfigured = () => fail(503, "PROXY_NOT_CONFIGURED", "The analysis service is not configured for this site. Please tell the site owner.");

/** Only the Preview deployment of the trial branch, reached through its own Vercel-generated (login-protected) address. */
function inTrialPreview(request: Request): boolean {
  const env = process.env;
  if (env.VERCEL_ENV !== "preview" || env.VERCEL_GIT_COMMIT_REF !== PREVIEW_BRANCH) return false;
  const host = request.headers.get("host")?.toLowerCase();
  return !!host && [env.VERCEL_URL, env.VERCEL_BRANCH_URL].some((u) => !!u && u.toLowerCase() === host);
}

/** Stops other websites from driving these routes with a signed-in visitor's browser. Not a substitute for authentication. */
function fromThisSite(request: Request, method: "GET" | "POST"): boolean {
  const site = request.headers.get("sec-fetch-site");
  if (site && site !== "same-origin" && !(method === "GET" && site === "none")) return false;
  const origin = request.headers.get("origin");
  if (!origin) return method === "GET";
  try {
    return new URL(origin).host === request.headers.get("host")?.toLowerCase();
  } catch {
    return false;
  }
}

/** Server-side settings. The destination must be a Cloudflare Quick Tunnel address (or this machine, for local tests). */
function settings(): { base: string; token: string } | null {
  const token = process.env.PHYTORYX_GATE_TOKEN ?? "";
  if (!TOKEN_PATTERN.test(token)) return null;
  let url: URL;
  try {
    url = new URL((process.env.PHYTORYX_GATEWAY_URL ?? "").trim());
  } catch {
    return null;
  }
  const tunnel = url.protocol === "https:" && /^[a-z0-9-]+\.trycloudflare\.com$/.test(url.hostname) && !url.port;
  const local = url.protocol === "http:" && url.hostname === "127.0.0.1" && process.env.VERCEL !== "1"; // never on Vercel itself
  if (!(tunnel || local) || url.username || url.password || url.pathname !== "/" || url.search || url.hash) return null;
  return { base: url.origin, token };
}

/** Reads a stream into memory, giving up (null) as soon as it passes the limit. */
async function readCapped(stream: ReadableStream<Uint8Array> | null, limit: number): Promise<Buffer | null> {
  if (!stream) return Buffer.alloc(0);
  const reader = stream.getReader();
  const chunks: Uint8Array[] = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return Buffer.concat(chunks);
    size += value.byteLength;
    if (size > limit) {
      reader.cancel().catch(() => {});
      return null;
    }
    chunks.push(value);
  }
}

/** Total size of the files inside a multipart body, or null if the body is not valid multipart. */
async function uploadedFileBytes(body: Buffer, contentType: string): Promise<number | null> {
  try {
    const form = await new Response(new Uint8Array(body), { headers: { "content-type": contentType } }).formData();
    let total = 0;
    form.forEach((value) => {
      if (typeof value !== "string") total += value.size;
    });
    return total;
  } catch {
    return null;
  }
}

function timeoutFor(op: Operation): number {
  const lower = Number(process.env.PHYTORYX_PROXY_TIMEOUT_MS); // may only shorten a timeout
  return lower > 0 ? Math.min(lower, op.timeoutMs) : op.timeoutMs;
}

/** Sends the request to the gateway with a fresh header set and returns only a vetted reply. */
async function forward(op: Operation, query: string, contentType: string | null, body: Buffer | null): Promise<Response> {
  const config = settings();
  if (!config) {
    console.error("phytoryx-proxy: PHYTORYX_GATEWAY_URL or PHYTORYX_GATE_TOKEN is missing or invalid");
    return notConfigured();
  }
  // No cookies, no client Authorization header and no forwarding headers: nothing is copied from the visitor's request.
  const headers: Record<string, string> = { authorization: `Bearer ${config.token}`, accept: op.replyType };
  if (contentType) headers["content-type"] = contentType;
  try {
    const upstream = await fetch(`${config.base}${op.path}${query}`, {
      method: op.method,
      headers,
      body: body ? new Uint8Array(body) : undefined,
      redirect: "manual", // never follow a redirect with the token
      cache: "no-store",
      signal: AbortSignal.timeout(timeoutFor(op)),
    });
    const type = upstream.headers.get("content-type")?.split(";")[0].trim().toLowerCase() ?? "";
    if (upstream.status === 401 || upstream.status === 403) {
      upstream.body?.cancel().catch(() => {});
      console.error("phytoryx-proxy: the gateway rejected the server token");
      return notConfigured();
    }
    const acceptable = upstream.status === 200 ? type === op.replyType : upstream.status >= 400 && type === "application/json";
    if (!acceptable) {
      upstream.body?.cancel().catch(() => {});
      console.error(`phytoryx-proxy: unexpected gateway reply, status ${upstream.status}`);
      return unavailable(); // for example a tunnel provider's HTML error page
    }
    const data = await readCapped(upstream.body, REPLY_LIMIT);
    if (!data || (upstream.status === 200 && op.replyType === "application/pdf" && data.subarray(0, 5).toString("latin1") !== "%PDF-")) {
      console.error("phytoryx-proxy: gateway reply was oversized or malformed");
      return unavailable();
    }
    const out: Record<string, string> = { "content-type": upstream.headers.get("content-type")!, "cache-control": "no-store", "x-content-type-options": "nosniff", "content-length": String(data.length) };
    for (const name of ["content-disposition", "retry-after"]) {
      const value = upstream.headers.get(name);
      if (value) out[name] = value;
    }
    return new Response(new Uint8Array(data), { status: upstream.status, headers: out });
  } catch (error) {
    const name = error instanceof Error ? error.name : "unknown";
    console.error(`phytoryx-proxy: gateway request failed (${name})`);
    if (name === "TimeoutError") return fail(504, "GATEWAY_TIMEOUT", "The analysis service did not answer in time. Please try again.");
    return unavailable();
  }
}

async function handle(op: Operation, request: Request): Promise<Response> {
  if (!inTrialPreview(request)) return fail(404, "NOT_FOUND", "Not found.");
  if (request.method !== op.method) return fail(405, "METHOD_NOT_ALLOWED", "Method not allowed.", { allow: op.method });
  if (!fromThisSite(request, op.method)) return fail(403, "CROSS_ORIGIN", "This request must come from the site itself.");

  const query = new URL(request.url).search;
  if (query && !(op.allowExplain && (query === "?explain=true" || query === "?explain=false"))) {
    return fail(400, "BAD_QUERY", "This query string is not allowed.");
  }
  if (!op.bodyType) return forward(op, query, null, null);

  const contentType = request.headers.get("content-type") ?? "";
  if (contentType.split(";")[0].trim().toLowerCase() !== op.bodyType) {
    return fail(415, "BAD_CONTENT_TYPE", `This request must be ${op.bodyType}.`);
  }
  const limitShown = op.bodyType === "multipart/form-data" ? UPLOAD_LIMIT : op.bodyLimit;
  if (Number(request.headers.get("content-length") ?? 0) > op.bodyLimit) return tooLarge(limitShown);

  let body: Buffer | null;
  try {
    body = await readCapped(request.body, op.bodyLimit);
  } catch {
    return fail(400, "UPLOAD_INTERRUPTED", "The upload was interrupted.");
  }
  if (!body) return tooLarge(limitShown);
  if (op.bodyType === "multipart/form-data") {
    const fileBytes = await uploadedFileBytes(body, contentType);
    if (fileBytes === null) return fail(400, "BAD_UPLOAD", "The upload could not be read.");
    if (fileBytes > UPLOAD_LIMIT) return tooLarge(UPLOAD_LIMIT);
  }
  return forward(op, query, contentType, body);
}

/** Handlers for every method, so that nothing falls back to automatic HEAD or OPTIONS behaviour. */
export function proxyRoute(name: keyof typeof OPERATIONS) {
  const handler = (request: Request) => handle(OPERATIONS[name], request);
  return { GET: handler, HEAD: handler, POST: handler, PUT: handler, PATCH: handler, DELETE: handler, OPTIONS: handler };
}
