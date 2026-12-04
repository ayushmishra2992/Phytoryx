/** Backend address and upload limit. NEXT_PUBLIC_* values are public and fixed at build time (never put secrets in them). */

const configured = (process.env.NEXT_PUBLIC_API_URL ?? "").trim().replace(/\/+$/, "");

// The local default applies to `next dev` only, so a production build never silently calls the visitor's own machine.
export const API_BASE_URL = configured || (process.env.NODE_ENV === "development" ? "http://127.0.0.1:8000" : "");

/** Largest image the upload boxes accept when no deployment cap applies, in MB. */
const UPLOAD_BOX_MB = 10;

/** NEXT_PUBLIC_API_URL=/api/backend sends requests through this site's own server proxy (see lib/server/gatewayProxy.ts). */
const PROXY_BASE = "/api/backend";
const PROXY_LIMIT_MB = 4;

/** Optional request-size cap of the backend host in MB (e.g. 4 on Vercel Functions, whose limit is 4.5 MB). 0 = no extra cap. */
const configuredMb = Math.max(Number(process.env.NEXT_PUBLIC_MAX_UPLOAD_MB ?? 0) || 0, 0);
// Through the proxy the cap always applies and can only be lowered.
const maxUploadMb = API_BASE_URL.endsWith(PROXY_BASE) ? Math.min(configuredMb || PROXY_LIMIT_MB, PROXY_LIMIT_MB) : configuredMb;

/** The limit that the upload boxes both display and enforce (1 MB = 1,048,576 bytes, as on the server). */
export const UPLOAD_LIMIT_MB = maxUploadMb > 0 ? Math.min(maxUploadMb, UPLOAD_BOX_MB) : UPLOAD_BOX_MB;
export const UPLOAD_LIMIT_BYTES = UPLOAD_LIMIT_MB * 1024 * 1024;
/** True when that number is also the cap on all files of one analysis together (image plus FTIR). */
export const LIMIT_IS_TOTAL = maxUploadMb > 0 && maxUploadMb <= UPLOAD_BOX_MB;

/** Returns a message if the request cannot be sent, otherwise null. */
export function requestProblem(...files: (File | null | undefined)[]): string | null {
  if (!API_BASE_URL) {
    return "This site was built without a backend address (NEXT_PUBLIC_API_URL), so analysis is unavailable. Please tell the site owner.";
  }
  const total = files.reduce((n, f) => n + (f?.size ?? 0), 0);
  if (maxUploadMb > 0 && total > maxUploadMb * 1024 * 1024) {
    return `The selected file(s) total ${(total / 1048576).toFixed(1)} MB. This online deployment accepts at most ${maxUploadMb} MB per analysis. Please choose a smaller or resized image (nothing was uploaded or altered).`;
  }
  return null;
}
