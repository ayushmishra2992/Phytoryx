/** Shared, user-friendly error messages for backend calls (no stack traces or server internals are ever shown). */

/** fetch() itself failed: the server is down, unreachable, or its reply was blocked by the browser (e.g. CORS). */
export async function describeNetworkFailure(baseUrl: string, doing: string): Promise<string> {
  // A "no-cors" request resolves (opaque) whenever a server answers at all, and rejects only when nothing is listening.
  let answered = false;
  try {
    await fetch(`${baseUrl}/health`, { mode: "no-cors", cache: "no-store", signal: AbortSignal.timeout(4000) });
    answered = true;
  } catch {
    answered = false;
  }
  if (answered) {
    return (
      `The PHYTORYX backend at ${baseUrl} answered, but its reply to the request (${doing}) was lost or blocked by the browser. ` +
      `This can happen when the service fails mid-request or does not allow requests from this page (CORS). ` +
      `Please try again; if it persists, contact the site owner.`
    );
  }
  return (
    `Could not reach the PHYTORYX backend at ${baseUrl} (${doing}). ` +
    `Check your connection and try again; if it persists, the analysis service may be offline.`
  );
}

/** The backend answered with a non-2xx status. Returns a short, safe message. */
export async function describeHttpError(res: Response, doing: string): Promise<string> {
  let detail = "";
  let code = "";
  let ref = "";
  try {
    const b = await res.json();
    if (typeof b?.detail === "string") detail = b.detail;
    if (typeof b?.code === "string") code = b.code;
    if (typeof b?.error_ref === "string") ref = b.error_ref;
  } catch {
    /* body was not JSON: ignore it */
  }
  const refText = ref ? ` (reference ${ref})` : "";
  if (res.status === 429) {
    const wait = res.headers.get("Retry-After");
    return `Too many requests. Please wait${wait ? ` about ${wait} seconds` : " a moment"} and try again.`;
  }
  if (res.status === 413) return detail || "The file is too large for the backend.";
  if (res.status >= 400 && res.status < 500) {
    return (detail || `The backend rejected the request (${res.status}).`).slice(0, 300);
  }
  if (code === "GPU_ERROR") return `${detail}${refText}`;
  if (res.status >= 500) {
    return `${detail || `The backend had an internal error while ${doing} (${res.status}). Please try again; if it repeats, contact the site owner.`}${refText}`;
  }
  return `The backend returned an unexpected response (${res.status}).`;
}
