import type {
  ArtifactItem,
  JobResponse,
  JobStatus,
  ModelsStatusResponse,
  PullTaskRecord,
  ReadinessResponse,
  RuntimeConfig,
  SegmentItem,
  SpeakerProfile,
  StageCheckpoint,
  StatsResponse,
  VoiceInfo,
} from "../types/api";

let apiBaseOverride: string | null = null;

function resolveApiBase(): string {
  if (apiBaseOverride !== null) {
    return apiBaseOverride;
  }
  return typeof window !== "undefined" && window.location.protocol.startsWith("http")
    ? ""
    : "http://127.0.0.1:8000";
}

export function setApiBaseOverride(baseUrl: string | null): void {
  apiBaseOverride = baseUrl ? baseUrl.replace(/\/+$/, "") : null;
}

export interface TauriSidecarConfig {
  apiBase: string;
  apiKey: string;
  port: number;
  status: string;
  offlineMode: boolean;
  launchMode: string;
}

/**
 * When running inside the Tauri v2 desktop shell, retrieve the ephemeral
 * loopback sidecar URL and OS-CSPRNG session token exposed by Rust.
 */
export async function loadTauriSidecarConfig(): Promise<TauriSidecarConfig | null> {
  if (typeof window === "undefined") {
    return null;
  }
  const tauri = (
    window as Window & {
      __TAURI_INTERNALS__?: {
        invoke?: <T>(cmd: string, args?: Record<string, unknown>) => Promise<T>;
      };
    }
  ).__TAURI_INTERNALS__;
  if (!tauri || typeof tauri.invoke !== "function") {
    return null;
  }
  try {
    const cfg = await tauri.invoke<TauriSidecarConfig>("get_sidecar_config");
    if (cfg && typeof cfg.status === "string") {
      if (typeof cfg.apiBase === "string" && cfg.apiBase.startsWith("http://127.0.0.1:")) {
        setApiBaseOverride(cfg.apiBase);
      }
      return cfg;
    }
  } catch {
    // Fall back to standard web auth flow if Tauri bridge is unavailable
  }
  return null;
}

const API_KEY_STORAGE = "vaaniflow_api_key";

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export function getStoredApiKey(): string {
  try {
    return window.localStorage.getItem(API_KEY_STORAGE) ?? "";
  } catch {
    return "";
  }
}

export function setStoredApiKey(key: string): void {
  try {
    if (key.trim()) {
      window.localStorage.setItem(API_KEY_STORAGE, key.trim());
    } else {
      window.localStorage.removeItem(API_KEY_STORAGE);
    }
  } catch {
    // Ignore storage errors (private mode / restricted sandbox)
  }
}

function authHeaders(apiKey: string, extra?: Record<string, string>): Record<string, string> {
  const headers: Record<string, string> = { ...(extra ?? {}) };
  if (apiKey.trim()) {
    headers["X-API-Key"] = apiKey.trim();
  }
  return headers;
}

async function parseErrorDetail(resp: Response): Promise<string> {
  try {
    const data = (await resp.json()) as { detail?: unknown };
    if (typeof data?.detail === "string") return data.detail;
    if (Array.isArray(data?.detail)) {
      return data.detail
        .map((item) => (typeof item === "object" && item && "msg" in item ? String(item.msg) : String(item)))
        .join("; ");
    }
  } catch {
    // Fall back to HTTP status text
  }
  return resp.statusText || `HTTP ${resp.status}`;
}

async function requestJson<T>(
  path: string,
  apiKey: string,
  init?: RequestInit
): Promise<T> {
  const resp = await fetch(`${resolveApiBase()}${path}`, {
    ...init,
    headers: authHeaders(apiKey, init?.headers as Record<string, string> | undefined),
  });
  if (!resp.ok) {
    throw new ApiError(resp.status, await parseErrorDetail(resp));
  }
  return (await resp.json()) as T;
}

export function fetchRuntimeConfig(apiKey: string): Promise<RuntimeConfig> {
  return requestJson<RuntimeConfig>("/config", apiKey);
}

export function fetchReadiness(apiKey: string): Promise<ReadinessResponse> {
  return requestJson<ReadinessResponse>("/health/ready", apiKey);
}

export function fetchModelsStatus(apiKey: string): Promise<ModelsStatusResponse> {
  return requestJson<ModelsStatusResponse>("/models/status", apiKey);
}

export function startModelPull(
  apiKey: string,
  payload: { model_ids?: string[]; tier?: string }
): Promise<PullTaskRecord> {
  return requestJson<PullTaskRecord>("/models/pull", apiKey, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function fetchModelPullStatus(apiKey: string, pullId: string): Promise<PullTaskRecord> {
  return requestJson<PullTaskRecord>(`/models/pull/${encodeURIComponent(pullId)}`, apiKey);
}

export function fetchStats(apiKey: string): Promise<StatsResponse> {
  return requestJson<StatsResponse>("/stats", apiKey);
}

export async function fetchVoices(
  apiKey: string,
  provider?: string,
  gender?: string
): Promise<VoiceInfo[]> {
  const params = new URLSearchParams();
  if (provider) params.set("provider", provider);
  if (gender) params.set("gender", gender);
  const qs = params.toString() ? `?${params.toString()}` : "";
  const data = await requestJson<{ voices: VoiceInfo[] | Record<string, VoiceInfo[]> }>(
    `/voices/${qs}`,
    apiKey
  );
  if (Array.isArray(data.voices)) return data.voices;
  return Object.values(data.voices).flat();
}

export function fetchJobs(
  apiKey: string,
  opts?: { limit?: number; offset?: number; status?: JobStatus | ""; active_only?: boolean }
): Promise<JobResponse[]> {
  const params = new URLSearchParams();
  params.set("limit", String(opts?.limit ?? 50));
  params.set("offset", String(opts?.offset ?? 0));
  if (opts?.active_only) params.set("active_only", "true");
  else if (opts?.status) params.set("status", opts.status);
  return requestJson<JobResponse[]>(`/jobs/?${params.toString()}`, apiKey);
}

export function fetchJob(apiKey: string, jobId: string): Promise<JobResponse> {
  return requestJson<JobResponse>(`/jobs/${encodeURIComponent(jobId)}`, apiKey);
}

export function cancelJob(
  apiKey: string,
  jobId: string
): Promise<{ job_id: string; status: JobStatus; message: string }> {
  return requestJson(`/jobs/${encodeURIComponent(jobId)}`, apiKey, { method: "DELETE" });
}

export function fetchJobStages(apiKey: string, jobId: string): Promise<StageCheckpoint[]> {
  return requestJson<StageCheckpoint[]>(`/jobs/${encodeURIComponent(jobId)}/stages`, apiKey);
}

export function fetchJobSegments(apiKey: string, jobId: string): Promise<SegmentItem[]> {
  return requestJson<SegmentItem[]>(`/jobs/${encodeURIComponent(jobId)}/segments`, apiKey);
}

export function patchJobSegment(
  apiKey: string,
  jobId: string,
  idx: number,
  payload: Partial<Pick<SegmentItem, "speaker_id" | "start_ms" | "end_ms" | "original_text" | "translated_text">>
): Promise<SegmentItem> {
  return requestJson<SegmentItem>(
    `/jobs/${encodeURIComponent(jobId)}/segments/${idx}`,
    apiKey,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }
  );
}

export function resynthesizeSegment(
  apiKey: string,
  jobId: string,
  idx: number,
  payload?: { text?: string; voice_id?: string; tts_provider?: string }
): Promise<{ segment: SegmentItem; artifact_id: string; download_url: string; size_bytes: number }> {
  return requestJson(
    `/jobs/${encodeURIComponent(jobId)}/segments/${idx}/resynthesize`,
    apiKey,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload ?? {}),
    }
  );
}

export function exportSubtitles(
  apiKey: string,
  jobId: string
): Promise<{ job_id: string; srt_url: string; vtt_url: string; segment_count: number }> {
  return requestJson(`/jobs/${encodeURIComponent(jobId)}/subtitles/export`, apiKey, {
    method: "POST",
  });
}

export function fetchJobSpeakers(apiKey: string, jobId: string): Promise<SpeakerProfile[]> {
  return requestJson<SpeakerProfile[]>(`/jobs/${encodeURIComponent(jobId)}/speakers`, apiKey);
}

export function patchJobSpeaker(
  apiKey: string,
  jobId: string,
  speakerId: string,
  payload: Partial<
    Pick<
      SpeakerProfile,
      "display_name" | "detected_gender" | "target_voice_id" | "clone_reference_artifact_id" | "clone_consent_attested"
    >
  >
): Promise<SpeakerProfile> {
  return requestJson<SpeakerProfile>(
    `/jobs/${encodeURIComponent(jobId)}/speakers/${encodeURIComponent(speakerId)}`,
    apiKey,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }
  );
}

export function fetchJobArtifacts(apiKey: string, jobId: string): Promise<ArtifactItem[]> {
  return requestJson<ArtifactItem[]>(`/jobs/${encodeURIComponent(jobId)}/artifacts`, apiKey);
}

export async function fetchAuthenticatedBlob(
  apiKey: string,
  urlPath: string,
  options?: { inline?: boolean }
): Promise<{ blob: Blob; contentType: string }> {
  // Default to inline disposition for fetch()-based media streams and blob downloads
  // so browser download-manager interceptors cannot hijack audio/video responses into 204.
  const useInline = options?.inline ?? true;
  const isDownloadEndpoint = /(?:\/download|\/subtitles\/(?:srt|vtt))(?:$|\?)/.test(urlPath);
  let targetPath = urlPath;
  if (useInline && isDownloadEndpoint && !/[?&]inline=/.test(urlPath)) {
    targetPath = `${urlPath}${urlPath.includes("?") ? "&" : "?"}inline=1`;
  }
  const resp = await fetch(`${resolveApiBase()}${targetPath}`, {
    headers: authHeaders(apiKey),
  });
  if (!resp.ok) {
    throw new ApiError(resp.status, await parseErrorDetail(resp));
  }
  if (resp.status === 204) {
    throw new ApiError(204, "Media response was empty or intercepted before reaching the app.");
  }
  const blob = await resp.blob();
  if (blob.size === 0) {
    throw new ApiError(resp.status, "Media response returned 0 bytes.");
  }
  return { blob, contentType: resp.headers.get("content-type") ?? blob.type };
}

export function submitJobWithProgress(
  apiKey: string,
  formData: FormData,
  onUploadProgress: (pct: number) => void,
  signal?: AbortSignal
): Promise<JobResponse> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${resolveApiBase()}/jobs/`, true);
    if (apiKey.trim()) {
      xhr.setRequestHeader("X-API-Key", apiKey.trim());
    }
    const onAbort = () => xhr.abort();
    if (signal) {
      if (signal.aborted) {
        reject(new ApiError(0, "Upload cancelled."));
        return;
      }
      signal.addEventListener("abort", onAbort, { once: true });
    }
    const cleanup = () => {
      if (signal) signal.removeEventListener("abort", onAbort);
    };
    xhr.upload.onprogress = (evt) => {
      if (evt.lengthComputable && evt.total > 0) {
        onUploadProgress(Math.min(100, Math.round((evt.loaded / evt.total) * 100)));
      }
    };
    xhr.onerror = () => {
      cleanup();
      reject(new ApiError(0, "Network error while uploading media."));
    };
    xhr.onabort = () => {
      cleanup();
      reject(new ApiError(0, "Upload cancelled."));
    };
    xhr.onload = () => {
      cleanup();
      let parsed: unknown = null;
      try {
        parsed = JSON.parse(xhr.responseText);
      } catch {
        parsed = null;
      }
      if (xhr.status >= 200 && xhr.status < 300 && parsed && typeof parsed === "object") {
        resolve(parsed as JobResponse);
        return;
      }
      const detail =
        parsed && typeof parsed === "object" && "detail" in parsed && typeof (parsed as { detail: unknown }).detail === "string"
          ? (parsed as { detail: string }).detail
          : xhr.statusText || `HTTP ${xhr.status}`;
      reject(new ApiError(xhr.status, detail));
    };
    xhr.send(formData);
  });
}

/**
 * Authenticated Server-Sent Events stream using fetch() + ReadableStream
 * (avoids placing X-API-Key in query strings).
 * Returns true if a terminal `done` event was received, false if stream ended early.
 */
export async function streamJobEvents(
  apiKey: string,
  jobId: string,
  handlers: {
    onProgress: (payload: JobResponse) => void;
    onDone: (payload: JobResponse) => void;
    onError: (err: Error) => void;
  },
  signal: AbortSignal
): Promise<boolean> {
  const resp = await fetch(`${resolveApiBase()}/jobs/${encodeURIComponent(jobId)}/events`, {
    headers: authHeaders(apiKey, { Accept: "text/event-stream" }),
    signal,
  });
  if (!resp.ok || !resp.body) {
    throw new ApiError(resp.status, await parseErrorDetail(resp));
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let receivedDone = false;

  try {
    while (!signal.aborted) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");

      const chunks = buffer.split("\n\n");
      buffer = chunks.pop() ?? "";

      for (const chunk of chunks) {
        const lines = chunk.split("\n");
        let eventName = "message";
        const dataLines: string[] = [];
        for (const line of lines) {
          if (line.startsWith(":")) continue;
          if (line.startsWith("event:")) {
            eventName = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            dataLines.push(line.slice(5).trim());
          }
        }
        if (!dataLines.length) continue;
        const raw = dataLines.join("\n");
        try {
          const parsed = JSON.parse(raw) as JobResponse;
          if (eventName === "progress") handlers.onProgress(parsed);
          else if (eventName === "done") {
            receivedDone = true;
            handlers.onDone(parsed);
            return true;
          } else if (eventName === "timeout") {
            return false;
          } else if (eventName === "error") {
            handlers.onError(new Error((parsed as unknown as { detail?: string }).detail || "Stream error"));
            return true;
          }
        } catch {
          // Ignore malformed frame
        }
      }
    }
    return receivedDone;
  } finally {
    try {
      await reader.cancel();
    } catch {
      // Already closed
    }
  }
}

export function filenameExtFromMime(contentType: string, fallback: string): string {
  const mime = (contentType || "").split(";")[0].trim().toLowerCase();
  const map: Record<string, string> = {
    "video/mp4": ".mp4",
    "video/webm": ".webm",
    "video/x-matroska": ".mkv",
    "video/x-msvideo": ".avi",
    "video/quicktime": ".mov",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/ogg": ".ogg",
    "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/flac": ".flac",
  };
  return map[mime] ?? fallback;
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  const idx = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)));
  const value = bytes / Math.pow(1024, idx);
  return `${value >= 10 || idx === 0 ? value.toFixed(0) : value.toFixed(1)} ${units[idx]}`;
}

export function formatTimecode(ms: number): string {
  const safe = Math.max(0, ms);
  const totalSec = Math.floor(safe / 1000);
  const minutes = Math.floor(totalSec / 60);
  const seconds = totalSec % 60;
  const tenths = Math.floor((safe % 1000) / 100);
  return `${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}.${tenths}`;
}
