/** Backend address and upload limit. NEXT_PUBLIC_* values are public and fixed at build time (never put secrets in them). */

const configured = (process.env.NEXT_PUBLIC_API_URL ?? "").trim().replace(/\/+$/, "");

// The local default applies to `next dev` only, so a production build never silently calls the visitor's own machine.
export const API_BASE_URL = configured || (process.env.NODE_ENV === "development" ? "http://127.0.0.1:8000" : "");

/** Optional request-size cap of the backend host in MB (e.g. 4 on Vercel Functions, whose limit is 4.5 MB). 0 = no extra cap. */
const maxUploadMb = Number(process.env.NEXT_PUBLIC_MAX_UPLOAD_MB ?? 0) || 0;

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
