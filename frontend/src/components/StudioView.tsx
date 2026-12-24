import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ApiError,
  cancelJob,
  fetchAuthenticatedBlob,
  fetchJob,
  fetchVoices,
  filenameExtFromMime,
  formatBytes,
  streamJobEvents,
  submitJobWithProgress,
} from "../api/client";
import type {
  JobResponse,
  JobStatus,
  LanguageInfo,
  RuntimeConfig,
  VoiceInfo,
} from "../types/api";
import { AcousticGateway } from "./AcousticGateway";
import { IndicScriptRibbon } from "./IndicScriptRibbon";

const FALLBACK_LANGUAGES: LanguageInfo[] = [
  { code: "auto", name: "Auto-detect", native: "Auto" },
  { code: "en", name: "English", native: "English" },
  { code: "hi", name: "Hindi", native: "हिन्दी" },
  { code: "bn", name: "Bengali", native: "বাংলা" },
  { code: "te", name: "Telugu", native: "తెలుగు" },
  { code: "mr", name: "Marathi", native: "मराठी" },
  { code: "ta", name: "Tamil", native: "தமிழ்" },
  { code: "gu", name: "Gujarati", native: "ગુજરાતી" },
  { code: "kn", name: "Kannada", native: "ಕನ್ನಡ" },
  { code: "ml", name: "Malayalam", native: "മലയാളം" },
  { code: "pa", name: "Punjabi", native: "ਪੰਜਾਬੀ" },
  { code: "or", name: "Odia", native: "ଓଡ଼ିଆ" },
];

const PIPELINE_STEPS: { key: string; label: string; statuses: JobStatus[] }[] = [
  { key: "queued", label: "Queued", statuses: ["pending", "queued"] },
  { key: "transcribing", label: "Transcribe", statuses: ["transcribing"] },
  { key: "translating", label: "Translate", statuses: ["translating"] },
  { key: "synthesizing", label: "Synthesize", statuses: ["synthesizing"] },
  { key: "stitching", label: "Mix & Stitch", statuses: ["stitching"] },
  { key: "completed", label: "Ready", statuses: ["completed"] },
];

const TERMINAL_STATUSES = new Set<JobStatus>(["completed", "failed", "cancelled"]);

function stepIndexForStatus(status: JobStatus): number {
  const found = PIPELINE_STEPS.findIndex((s) => s.statuses.includes(status));
  return found >= 0 ? found : 0;
}

interface StudioViewProps {
  apiKey: string;
  config: RuntimeConfig | null;
  onAuthError: (msg: string) => void;
  onOpenWorkbench: (jobId: string) => void;
  onJobCreated: () => void;
}

export function StudioView({
  apiKey,
  config,
  onAuthError,
  onOpenWorkbench,
  onJobCreated,
}: StudioViewProps) {
  const languages = config?.supported_languages?.length ? config.supported_languages : FALLBACK_LANGUAGES;
  const targetLanguages = useMemo(() => languages.filter((l) => l.code !== "auto"), [languages]);
  const allowedExts = config?.allowed_upload_formats ?? [
    ".mp3", ".mp4", ".wav", ".webm", ".ogg", ".m4a", ".flac", ".mkv",
  ];
  const maxUploadMb = config?.max_upload_size_mb ?? 2048;

  const [file, setFile] = useState<File | null>(null);
  const [sourcePreviewUrl, setSourcePreviewUrl] = useState<string | null>(null);
  const [isDragOver, setIsDragOver] = useState(false);

  const [sourceLang, setSourceLang] = useState("auto");
  const [targetLang, setTargetLang] = useState("hi");
  const [ttsProvider, setTtsProvider] = useState<string>(config?.offline_mode ? "indic_parler" : "sarvam");
  const userTouchedTtsRef = useRef(false);
  const [translationProvider, setTranslationProvider] = useState<string>("");
  const [transcriptionProvider, setTranscriptionProvider] = useState<string>("");
  const [speakerGender, setSpeakerGender] = useState<"Male" | "Female">("Male");
  const [translationMode, setTranslationMode] = useState<"formal" | "informal">("formal");
  const [voiceId, setVoiceId] = useState("");
  const [loudness, setLoudness] = useState(1.5);
  const [preserveAmbient, setPreserveAmbient] = useState(true);
  const [preserveTiming, setPreserveTiming] = useState(true);
  const [enableDiarization, setEnableDiarization] = useState(true);
  const [burnSubtitles, setBurnSubtitles] = useState(false);
  const [enableVoiceCloning, setEnableVoiceCloning] = useState(false);
  const [cloneConsentAttested, setCloneConsentAttested] = useState(false);
  const [glossaryText, setGlossaryText] = useState("");
  const [advancedOpen, setAdvancedOpen] = useState(false);

  const [voices, setVoices] = useState<VoiceInfo[]>([]);
  const [voicesNote, setVoicesNote] = useState("");

  const [uploading, setUploading] = useState(false);
  const [uploadPct, setUploadPct] = useState(0);
  const [activeJob, setActiveJob] = useState<JobResponse | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [streamMode, setStreamMode] = useState<"sse" | "poll" | null>(null);

  const [resultMediaUrl, setResultMediaUrl] = useState<string | null>(null);
  const [resultIsVideo, setResultIsVideo] = useState(false);
  const [resultDownloadExt, setResultDownloadExt] = useState(".wav");
  const [resultSrtUrl, setResultSrtUrl] = useState<string | null>(null);
  const [resultVttUrl, setResultVttUrl] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const advPanelRef = useRef<HTMLDivElement>(null);
  const uploadAbortRef = useRef<AbortController | null>(null);
  const streamAbortRef = useRef<AbortController | null>(null);
  const sourcePreviewUrlRef = useRef<string | null>(null);
  const resultUrlsRef = useRef<string[]>([]);

  useEffect(() => {
    if (!userTouchedTtsRef.current && config) {
      setTtsProvider(config.offline_mode ? "indic_parler" : "sarvam");
    }
  }, [config]);

  useEffect(() => {
    const el = advPanelRef.current;
    if (!el) return;
    if (advancedOpen) {
      el.removeAttribute("inert");
    } else {
      el.setAttribute("inert", "");
    }
  }, [advancedOpen]);

  const revokeResultUrls = useCallback(() => {
    for (const url of resultUrlsRef.current) {
      URL.revokeObjectURL(url);
    }
    resultUrlsRef.current = [];
    setResultMediaUrl(null);
    setResultSrtUrl(null);
    setResultVttUrl(null);
  }, []);

  useEffect(() => {
    return () => {
      uploadAbortRef.current?.abort();
      streamAbortRef.current?.abort();
      if (sourcePreviewUrlRef.current) URL.revokeObjectURL(sourcePreviewUrlRef.current);
      revokeResultUrls();
    };
  }, [revokeResultUrls]);

  // Reset selected voice when engine or gender changes so stale voice IDs are never sent
  useEffect(() => {
    setVoiceId("");
  }, [ttsProvider, speakerGender]);

  // Load voices dynamically whenever provider, gender, or auth key changes
  useEffect(() => {
    if (!apiKey.trim()) {
      setVoices([]);
      setVoicesNote("Connect your API key to load the live voice catalog.");
      return;
    }
    let cancelled = false;
    setVoicesNote("Loading voices...");
    fetchVoices(apiKey, ttsProvider, speakerGender)
      .then((list) => {
        if (cancelled) return;
        setVoices(list);
        setVoicesNote(list.length ? `${list.length} voices ready` : "Using provider default voice");
      })
      .catch((err) => {
        if (cancelled) return;
        if (err instanceof ApiError && err.status === 401) {
          onAuthError("API key rejected while loading voices.");
        }
        setVoices([]);
        setVoicesNote("Could not load voices");
      });
    return () => {
      cancelled = true;
    };
  }, [apiKey, ttsProvider, speakerGender, onAuthError]);

  const handleSelectFile = (chosen: File | null) => {
    setErrorMsg(null);
    if (sourcePreviewUrlRef.current) {
      URL.revokeObjectURL(sourcePreviewUrlRef.current);
      sourcePreviewUrlRef.current = null;
    }
    if (!chosen) {
      setFile(null);
      setSourcePreviewUrl(null);
      if (fileInputRef.current) fileInputRef.current.value = "";
      return;
    }
    const dotIdx = chosen.name.lastIndexOf(".");
    const ext = dotIdx >= 0 ? chosen.name.slice(dotIdx).toLowerCase() : "";
    const normalizedAllowed = allowedExts.map((a) => (a.startsWith(".") ? a.toLowerCase() : `.${a.toLowerCase()}`));
    if (ext && normalizedAllowed.length > 0 && !normalizedAllowed.includes(ext)) {
      setFile(null);
      setSourcePreviewUrl(null);
      if (fileInputRef.current) fileInputRef.current.value = "";
      setErrorMsg(`Unsupported format "${ext}". Allowed: ${normalizedAllowed.join(", ")}.`);
      return;
    }
    const sizeMb = chosen.size / (1024 * 1024);
    if (sizeMb > maxUploadMb) {
      setFile(null);
      setSourcePreviewUrl(null);
      if (fileInputRef.current) fileInputRef.current.value = "";
      setErrorMsg(`File is ${sizeMb.toFixed(1)} MB, exceeding the server limit of ${maxUploadMb} MB.`);
      return;
    }
    const url = URL.createObjectURL(chosen);
    sourcePreviewUrlRef.current = url;
    setFile(chosen);
    setSourcePreviewUrl(url);
  };

  const loadCompletedResult = useCallback(
    async (jobId: string) => {
      revokeResultUrls();
      try {
        const { blob, contentType } = await fetchAuthenticatedBlob(apiKey, `/jobs/${jobId}/download`);
        const url = URL.createObjectURL(blob);
        resultUrlsRef.current.push(url);
        const isVid = contentType.startsWith("video/") || Boolean(file?.type.startsWith("video/"));
        setResultMediaUrl(url);
        setResultIsVideo(isVid);
        setResultDownloadExt(filenameExtFromMime(contentType, isVid ? ".mp4" : ".wav"));
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : "Could not load dubbed media preview.");
      }
      for (const fmt of ["srt", "vtt"] as const) {
        try {
          const { blob } = await fetchAuthenticatedBlob(apiKey, `/jobs/${jobId}/subtitles/${fmt}`);
          const url = URL.createObjectURL(blob);
          resultUrlsRef.current.push(url);
          if (fmt === "srt") setResultSrtUrl(url);
          else setResultVttUrl(url);
        } catch {
          // Subtitle artifact optional
        }
      }
    },
    [apiKey, file, revokeResultUrls]
  );

  const watchJob = useCallback(
    async (jobId: string) => {
      streamAbortRef.current?.abort();
      const ac = new AbortController();
      streamAbortRef.current = ac;
      setStreamMode("sse");

      let completedViaSse = false;
      try {
        completedViaSse = await streamJobEvents(
          apiKey,
          jobId,
          {
            onProgress: (payload) => setActiveJob(payload),
            onDone: (payload) => {
              setActiveJob(payload);
              setStreamMode(null);
              if (payload.status === "completed") {
                void loadCompletedResult(payload.job_id);
              } else if (payload.status === "failed") {
                setErrorMsg(payload.error || "Dubbing pipeline failed.");
              }
              onJobCreated();
            },
            onError: (err) => setErrorMsg(err.message),
          },
          ac.signal
        );
      } catch {
        completedViaSse = false;
      }

      if (completedViaSse || ac.signal.aborted) return;

      // Graceful fallback to exponential-backoff polling if SSE disconnects or ends early
      setStreamMode("poll");
      let delay = 1500;
      for (let attempt = 0; attempt < 300 && !ac.signal.aborted; attempt++) {
        await new Promise((r) => window.setTimeout(r, delay));
        if (ac.signal.aborted) return;
        try {
          const latest = await fetchJob(apiKey, jobId);
          setActiveJob(latest);
          delay = 1800;
          if (TERMINAL_STATUSES.has(latest.status)) {
            setStreamMode(null);
            if (latest.status === "completed") {
              void loadCompletedResult(latest.job_id);
            } else if (latest.status === "failed") {
              setErrorMsg(latest.error || "Dubbing pipeline failed.");
            }
            onJobCreated();
            return;
          }
        } catch {
          delay = Math.min(delay * 1.4, 8000);
        }
      }
    },
    [apiKey, loadCompletedResult, onJobCreated]
  );

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);
    if (!apiKey.trim()) {
      onAuthError("Connect your API key before starting a dubbing job.");
      return;
    }
    if (!file) {
      setErrorMsg("Choose an audio or video file first.");
      return;
    }
    if (sourceLang !== "auto" && sourceLang === targetLang) {
      setErrorMsg("Source and target languages must be different.");
      return;
    }
    const isCloning = ttsProvider === "indicf5" || ttsProvider === "chatterbox" || enableVoiceCloning;
    if (isCloning && !cloneConsentAttested) {
      setErrorMsg("Zero-shot voice cloning requires explicit speaker consent attestation.");
      return;
    }

    let glossaryPayload = "";
    if (glossaryText.trim()) {
      const map: Record<string, string> = {};
      for (const rawLine of glossaryText.split("\n")) {
        const line = rawLine.trim();
        if (!line) continue;
        const idx = line.indexOf("=");
        if (idx <= 0 || idx === line.length - 1) {
          setErrorMsg(`Invalid glossary line "${line}". Use source=target format.`);
          return;
        }
        map[line.slice(0, idx).trim()] = line.slice(idx + 1).trim();
      }
      if (Object.keys(map).length) {
        glossaryPayload = JSON.stringify(map);
      }
    }

    const fd = new FormData();
    fd.append("file", file);
    fd.append("source_language", sourceLang);
    fd.append("target_language", targetLang);
    fd.append("tts_provider", ttsProvider);
    if (translationProvider) fd.append("translation_provider", translationProvider);
    if (transcriptionProvider) fd.append("transcription_provider", transcriptionProvider);
    if (voiceId) fd.append("voice_id", voiceId);
    fd.append("speaker_gender", speakerGender);
    fd.append("translation_mode", translationMode);
    fd.append("loudness", String(loudness));
    fd.append("preserve_ambient", String(preserveAmbient));
    fd.append("preserve_timing", String(preserveTiming));
    fd.append("enable_diarization", String(enableDiarization));
    fd.append("burn_subtitles", String(burnSubtitles));
    fd.append("enable_voice_cloning", String(enableVoiceCloning));
    fd.append("clone_consent_attested", String(cloneConsentAttested));
    if (glossaryPayload) fd.append("glossary", glossaryPayload);

    revokeResultUrls();
    uploadAbortRef.current?.abort();
    const uploadAc = new AbortController();
    uploadAbortRef.current = uploadAc;
    setUploading(true);
    setUploadPct(0);

    try {
      const created = await submitJobWithProgress(apiKey, fd, setUploadPct, uploadAc.signal);
      setActiveJob(created);
      onJobCreated();
      void watchJob(created.job_id);
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        onAuthError("API key required or invalid.");
      }
      setErrorMsg(err instanceof Error ? err.message : "Failed to submit job.");
    } finally {
      uploadAbortRef.current = null;
      setUploading(false);
    }
  };

  const handleCancel = async () => {
    if (!activeJob) return;
    try {
      const res = await cancelJob(apiKey, activeJob.job_id);
      setActiveJob((prev) => (prev ? { ...prev, status: res.status } : prev));
      if (res.status === "cancelled") {
        streamAbortRef.current?.abort();
        setStreamMode(null);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not cancel job.");
    }
  };

  const handleCardSpotlight = (e: React.PointerEvent<HTMLElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    e.currentTarget.style.setProperty("--mx", `${e.clientX - rect.left}px`);
    e.currentTarget.style.setProperty("--my", `${e.clientY - rect.top}px`);
  };

  const isRunning = Boolean(activeJob && !TERMINAL_STATUSES.has(activeJob.status));
  const currentStep = activeJob ? stepIndexForStatus(activeJob.status) : -1;

  return (
    <div className="view-aperture">
      {/* Editorial Hero with Signature Acoustic Gateway */}
      <section className="gateway-hero" aria-label="Studio introduction">
        <div className="hero-copy">
          <div className="hero-stagger-1">
            <IndicScriptRibbon />
          </div>

          <h1 className="hero-headline hero-stagger-2">
            Human-grade dubbing across India&rsquo;s voices
          </h1>

          <p className="hero-lead hero-stagger-3">
            Transform audio and video seamlessly across {config?.indic_language_count ?? 10} Indian languages and English — with multi-speaker diarization, ambient stem preservation, and offline-first local AI execution.
          </p>

          <div className="language-pill-strip hero-stagger-3" role="group" aria-label="Quick select target language">
            {targetLanguages.map((lang) => (
              <button
                key={lang.code}
                type="button"
                aria-pressed={targetLang === lang.code}
                className={`lang-chip${targetLang === lang.code ? " is-selected" : ""}`}
                onClick={() => setTargetLang(lang.code)}
              >
                <span>{lang.native}</span>
                {lang.native !== lang.name ? (
                  <span className="lang-chip-code">{lang.name}</span>
                ) : null}
              </button>
            ))}
          </div>
        </div>

        <AcousticGateway
          excited={isDragOver || isRunning || uploading}
          caption={
            isRunning
              ? `Live: ${activeJob?.current_stage || activeJob?.status} (${Math.round(activeJob?.progress_pct ?? 0)}%)`
              : config
                ? `${config.offline_mode ? "Air-gapped offline ready" : "Hybrid local + cloud"} · ${config.hardware_tier}`
                : "Offline-first ready · Local & hybrid"
          }
        />
      </section>

      {/* Main Two-Column Workstation Creation Grid */}
      <form onSubmit={handleSubmit} className="studio-grid">
        {/* Left: Architectural Media Portal */}
        <section className="panel surface-sheen" onPointerMove={handleCardSpotlight} style={{ display: "flex", flexDirection: "column" }}>
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Media portal</h2>
              <p className="panel-desc">Drop source audio or video to inspect before dubbing</p>
            </div>
            {file ? (
              <button type="button" className="btn btn-ghost btn-sm" onClick={() => handleSelectFile(null)}>
                Clear
              </button>
            ) : null}
          </div>

          <button
            type="button"
            className={`drop-portal${isDragOver ? " is-dragover" : ""}`}
            onClick={() => fileInputRef.current?.click()}
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragOver(true);
            }}
            onDragLeave={() => setIsDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setIsDragOver(false);
              if (e.dataTransfer.files.length) handleSelectFile(e.dataTransfer.files[0]);
            }}
          >
            <div className="drop-portal-arch" aria-hidden="true">
              <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M12 3v12" />
                <path d="m7 8 5-5 5 5" />
                <path d="M5 17v2a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2v-2" />
              </svg>
            </div>
            <p className="drop-title">{file ? "Replace media file" : "Drop media here or click to browse"}</p>
            <p className="drop-meta">
              {allowedExts.join(", ")} · up to {maxUploadMb} MB
            </p>
          </button>

          <input
            ref={fileInputRef}
            type="file"
            accept="audio/*,video/*"
            hidden
            aria-label="Media file input"
            onChange={(e) => {
              if (e.target.files?.length) handleSelectFile(e.target.files[0]);
            }}
          />

          {file && sourcePreviewUrl ? (
            <div className="source-preview">
              <div className="source-preview-row">
                <span className="source-file-name" title={file.name}>{file.name}</span>
                <span className="source-file-meta">{formatBytes(file.size)}</span>
              </div>
              {file.type.startsWith("video/") ? (
                <video className="media-player" controls playsInline src={sourcePreviewUrl} />
              ) : (
                <audio className="media-player" controls src={sourcePreviewUrl} />
              )}
            </div>
          ) : null}

          {uploading ? (
            <div style={{ marginTop: 16 }} role="status" aria-live="polite">
              <div className="field-label" style={{ marginBottom: 6 }}>
                <span>Uploading to workspace</span>
                <span style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <span className="field-val">{uploadPct}%</span>
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={() => uploadAbortRef.current?.abort()}
                  >
                    Cancel upload
                  </button>
                </span>
              </div>
              <div className="gauge-track" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={uploadPct}>
                <div className="gauge-fill" style={{ width: `${uploadPct}%` }} />
              </div>
            </div>
          ) : null}

          <div
            style={{
              marginTop: "auto",
              paddingTop: 18,
              display: "grid",
              gridTemplateColumns: "repeat(3, minmax(0, 1fr))",
              gap: 10,
            }}
          >
            <div style={{ padding: "12px 12px", borderRadius: "var(--radius-md)", background: "var(--bg-subtle)" }}>
              <div style={{ fontSize: 12.5, fontWeight: 600, color: "var(--ink-primary)" }}>Multi-speaker</div>
              <div style={{ fontSize: 11.5, color: "var(--ink-muted)", marginTop: 2 }}>Diarized casting</div>
            </div>
            <div style={{ padding: "12px 12px", borderRadius: "var(--radius-md)", background: "var(--bg-subtle)" }}>
              <div style={{ fontSize: 12.5, fontWeight: 600, color: "var(--ink-primary)" }}>Ambient mix</div>
              <div style={{ fontSize: 11.5, color: "var(--ink-muted)", marginTop: 2 }}>Music ducking</div>
            </div>
            <div style={{ padding: "12px 12px", borderRadius: "var(--radius-md)", background: "var(--bg-subtle)" }}>
              <div style={{ fontSize: 12.5, fontWeight: 600, color: "var(--ink-primary)" }}>Subtitles</div>
              <div style={{ fontSize: 11.5, color: "var(--ink-muted)", marginTop: 2 }}>Wrapped SRT/VTT</div>
            </div>
          </div>
        </section>

        {/* Right: Dubbing Console */}
        <section className="panel surface-sheen" onPointerMove={handleCardSpotlight}>
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Dubbing console</h2>
              <p className="panel-desc">Configure language routing, engines, and acoustic controls</p>
            </div>
          </div>

          <div className="form-grid">
            <div className="field">
              <label htmlFor="studio-src-lang" className="field-label">Source language</label>
              <select id="studio-src-lang" className="select" value={sourceLang} onChange={(e) => setSourceLang(e.target.value)}>
                {languages.map((lang) => (
                  <option key={lang.code} value={lang.code}>
                    {lang.name} ({lang.native})
                  </option>
                ))}
              </select>
            </div>
            <div className="field">
              <label htmlFor="studio-tgt-lang" className="field-label">Target language</label>
              <select id="studio-tgt-lang" className="select" value={targetLang} onChange={(e) => setTargetLang(e.target.value)}>
                {targetLanguages.map((lang) => (
                  <option key={lang.code} value={lang.code}>
                    {lang.name} ({lang.native})
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="form-grid">
            <div className="field">
              <label htmlFor="studio-tts" className="field-label">Voice engine (TTS)</label>
              <select
                id="studio-tts"
                className="select"
                value={ttsProvider}
                onChange={(e) => {
                  userTouchedTtsRef.current = true;
                  setTtsProvider(e.target.value);
                }}
              >
                <option value="sarvam">Sarvam AI (bulbul:v3)</option>
                <option value="elevenlabs">ElevenLabs</option>
                <option value="indic_parler">Indic-Parler (Local Apache-2.0)</option>
                <option value="kokoro">Kokoro ONNX (Local Fast CPU)</option>
                <option value="piper">Piper ONNX (Local CPU)</option>
                <option value="indicf5">IndicF5 Zero-Shot Clone (Consent)</option>
                <option value="chatterbox">Chatterbox Clone (EN/HI, Consent)</option>
              </select>
            </div>
            <div className="field">
              <label htmlFor="studio-mt" className="field-label">Translation engine</label>
              <select id="studio-mt" className="select" value={translationProvider} onChange={(e) => setTranslationProvider(e.target.value)}>
                <option value="">Auto-select (recommended)</option>
                <option value="sarvam">Sarvam AI (mayura:v1)</option>
                <option value="google">Google Cloud Translation</option>
                <option value="indictrans2">IndicTrans2 (Local MIT)</option>
              </select>
            </div>
          </div>

          <div className="form-grid">
            <div className="field">
              <label htmlFor="studio-voice" className="field-label">
                <span>Voice cast</span>
                {voices.length > 0 ? (
                  <span className="field-val" style={{ fontSize: 11.5, fontWeight: 500, color: "var(--ink-muted)" }}>{voicesNote}</span>
                ) : null}
              </label>
              <select
                id="studio-voice"
                className="select"
                value={voiceId}
                aria-describedby={voices.length === 0 && voicesNote ? "studio-voice-hint" : undefined}
                onChange={(e) => setVoiceId(e.target.value)}
              >
                <option value="">Auto (match speaker)</option>
                {voices.map((v) => (
                  <option key={v.id} value={v.id}>
                    {v.name} — {v.gender}
                  </option>
                ))}
              </select>
              {voices.length === 0 && voicesNote ? (
                <p id="studio-voice-hint" className="field-hint">
                  {voicesNote}
                </p>
              ) : null}
            </div>
            <div className="field">
              <label htmlFor="studio-gender" className="field-label">Default gender</label>
              <select id="studio-gender" className="select" value={speakerGender} onChange={(e) => setSpeakerGender(e.target.value as "Male" | "Female")}>
                <option value="Male">Male</option>
                <option value="Female">Female</option>
              </select>
            </div>
          </div>

          {/* Smooth Accordion for Studio Parameters */}
          <button
            type="button"
            className="accordion-trigger"
            aria-expanded={advancedOpen}
            aria-controls="studio-advanced-panel"
            onClick={() => setAdvancedOpen((prev) => !prev)}
          >
            <span>Studio parameters (diarization, loudness, glossary, cloning)</span>
            <svg
              className={`chevron${advancedOpen ? " is-open" : ""}`}
              width="16"
              height="16"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2.2"
              aria-hidden="true"
            >
              <path d="m6 9 6 6 6-6" />
            </svg>
          </button>

          <div
            ref={advPanelRef}
            id="studio-advanced-panel"
            aria-hidden={!advancedOpen}
            className={`accordion-shell${advancedOpen ? " is-open" : ""}`}
          >
            <div className="accordion-inner">
              <div style={{ paddingTop: 6, paddingBottom: 14, display: "flex", flexDirection: "column", gap: 12 }}>
                <div className="form-grid" style={{ marginBottom: 0 }}>
                  <div className="field">
                    <label htmlFor="studio-asr" className="field-label">Transcription (ASR)</label>
                    <select id="studio-asr" className="select" value={transcriptionProvider} onChange={(e) => setTranscriptionProvider(e.target.value)}>
                      <option value="">Auto (Whisper / IndicConformer for Odia)</option>
                      <option value="whisper">Whisper (Local)</option>
                      <option value="indic_conformer">IndicConformer-600M (Local)</option>
                      <option value="assemblyai">AssemblyAI (Cloud)</option>
                    </select>
                  </div>
                  <div className="field">
                    <label htmlFor="studio-mode" className="field-label">Register / tone</label>
                    <select id="studio-mode" className="select" value={translationMode} onChange={(e) => setTranslationMode(e.target.value as "formal" | "informal")}>
                      <option value="formal">Formal</option>
                      <option value="informal">Informal</option>
                    </select>
                  </div>
                </div>

                <div className="field">
                  <label htmlFor="studio-loudness" className="field-label">
                    <span>Voice loudness multiplier</span>
                    <span className="field-val">{loudness.toFixed(1)}×</span>
                  </label>
                  <input
                    id="studio-loudness"
                    type="range"
                    min="0.5"
                    max="2.5"
                    step="0.1"
                    value={loudness}
                    className="range-input"
                    onChange={(e) => setLoudness(parseFloat(e.target.value))}
                  />
                </div>

                <label className="checkbox-row">
                  <span>Preserve background music &amp; ambiance</span>
                  <input type="checkbox" checked={preserveAmbient} onChange={(e) => setPreserveAmbient(e.target.checked)} />
                </label>

                <label className="checkbox-row">
                  <span>Enable multi-speaker diarization</span>
                  <input type="checkbox" checked={enableDiarization} onChange={(e) => setEnableDiarization(e.target.checked)} />
                </label>

                <label className="checkbox-row">
                  <span>Preserve source pacing &amp; timing</span>
                  <input type="checkbox" checked={preserveTiming} onChange={(e) => setPreserveTiming(e.target.checked)} />
                </label>

                <label className="checkbox-row">
                  <span>Burn wrapped subtitles into output video</span>
                  <input type="checkbox" checked={burnSubtitles} onChange={(e) => setBurnSubtitles(e.target.checked)} />
                </label>

                <label className="checkbox-row">
                  <span>Enable zero-shot voice cloning</span>
                  <input type="checkbox" checked={enableVoiceCloning} onChange={(e) => setEnableVoiceCloning(e.target.checked)} />
                </label>

                {enableVoiceCloning || ttsProvider === "indicf5" || ttsProvider === "chatterbox" ? (
                  <label className="checkbox-row" style={{ background: "var(--accent-terracotta-soft)" }}>
                    <span>I attest explicit speaker consent for voice cloning</span>
                    <input type="checkbox" checked={cloneConsentAttested} onChange={(e) => setCloneConsentAttested(e.target.checked)} />
                  </label>
                ) : null}

                <div className="field">
                  <label htmlFor="studio-glossary" className="field-label">Glossary (one source=target per line)</label>
                  <textarea
                    id="studio-glossary"
                    className="textarea"
                    placeholder={"VaaniFlow=वाणीफ़्लो\nMumbai=मुंबई"}
                    value={glossaryText}
                    onChange={(e) => setGlossaryText(e.target.value)}
                  />
                </div>
              </div>
            </div>
          </div>

          {errorMsg ? (
            <div className="banner banner--error" role="alert" style={{ marginBottom: 14 }}>
              <span>{errorMsg}</span>
              <button type="button" className="btn btn-ghost btn-sm" onClick={() => setErrorMsg(null)}>
                Dismiss
              </button>
            </div>
          ) : null}

          <button type="submit" className="btn btn-primary" disabled={uploading || isRunning}>
            {uploading ? (
              <>
                <span className="spinner-ring" aria-hidden="true" />
                <span>Uploading {uploadPct}%...</span>
              </>
            ) : isRunning ? (
              <>
                <span className="spinner-ring" aria-hidden="true" />
                <span>Pipeline running...</span>
              </>
            ) : (
              <span>Start dubbing</span>
            )}
          </button>
        </section>
      </form>

      {/* Live SSE Pipeline Flow Card */}
      {activeJob ? (
        <section className="pipeline-card view-aperture" role="status" aria-live="polite">
          <div className="panel-header" style={{ marginBottom: 6 }}>
            <div>
              <h2 className="panel-title">
                Job {activeJob.job_id.slice(0, 8)} — {activeJob.status.charAt(0).toUpperCase() + activeJob.status.slice(1)}
              </h2>
              <p className="panel-desc">
                {activeJob.source_language ?? sourceLang} → {activeJob.target_language ?? targetLang}
                {streamMode ? ` · Live via ${streamMode.toUpperCase()}` : ""}
              </p>
            </div>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
              {isRunning ? (
                <button
                  type="button"
                  className="btn btn-danger btn-sm"
                  disabled={activeJob.status === "cancelling"}
                  onClick={handleCancel}
                >
                  {activeJob.status === "cancelling" ? "Cancelling..." : "Cancel job"}
                </button>
              ) : null}
              <button type="button" className="btn btn-secondary btn-sm" onClick={() => onOpenWorkbench(activeJob.job_id)}>
                Open in workbench
              </button>
            </div>
          </div>

          <div
            className="pipeline-beam"
            role="progressbar"
            aria-label="Job progress"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round(activeJob.progress_pct)}
          >
            <div className="pipeline-beam-fill" style={{ width: `${Math.max(2, activeJob.progress_pct)}%` }} />
          </div>

          <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5, color: "var(--ink-muted)" }}>
            <span>Stage: {activeJob.current_stage || activeJob.status}</span>
            <span style={{ fontVariantNumeric: "tabular-nums", fontWeight: 600, color: "var(--accent-indigo)" }}>
              {Math.round(activeJob.progress_pct)}%
            </span>
          </div>

          <div className="stage-rail">
            {PIPELINE_STEPS.map((step, idx) => {
              const isDone = activeJob.status === "completed" || (currentStep > idx && activeJob.status !== "failed");
              const isActive = !TERMINAL_STATUSES.has(activeJob.status) && currentStep === idx;
              return (
                <div
                  key={step.key}
                  className={`stage-node${isDone ? " is-done" : ""}${isActive ? " is-active" : ""}`}
                >
                  <span className="stage-node-dot" aria-hidden="true" />
                  <span>{step.label}</span>
                </div>
              );
            })}
          </div>

          {activeJob.status === "completed" && resultMediaUrl ? (
            <div className="source-preview" style={{ marginTop: 18 }}>
              <div className="source-preview-row">
                <span className="source-file-name">Dubbed output ready</span>
                <span className="qc-badge qc-badge--pass">Verified</span>
              </div>
              {resultIsVideo ? (
                <video className="media-player" controls playsInline src={resultMediaUrl} />
              ) : (
                <audio className="media-player" controls src={resultMediaUrl} />
              )}
              <div style={{ display: "flex", flexWrap: "wrap", gap: 8, marginTop: 12 }}>
                <a
                  className="btn btn-teal btn-sm"
                  href={resultMediaUrl}
                  download={`dubbed_${activeJob.job_id.slice(0, 8)}${resultDownloadExt}`}
                >
                  Download {resultIsVideo ? "video" : "audio"}
                </a>
                {resultSrtUrl ? (
                  <a className="btn btn-secondary btn-sm" href={resultSrtUrl} download={`${activeJob.job_id.slice(0, 8)}.srt`}>
                    Download .srt
                  </a>
                ) : null}
                {resultVttUrl ? (
                  <a className="btn btn-secondary btn-sm" href={resultVttUrl} download={`${activeJob.job_id.slice(0, 8)}.vtt`}>
                    Download .vtt
                  </a>
                ) : null}
              </div>
            </div>
          ) : null}
        </section>
      ) : null}
    </div>
  );
}
