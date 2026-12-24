import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  exportSubtitles,
  fetchAuthenticatedBlob,
  fetchJob,
  fetchJobArtifacts,
  fetchJobs,
  fetchJobSegments,
  fetchJobSpeakers,
  fetchVoices,
  filenameExtFromMime,
  formatBytes,
  formatTimecode,
  patchJobSegment,
  patchJobSpeaker,
  resynthesizeSegment,
} from "../api/client";
import type {
  ArtifactItem,
  JobResponse,
  SegmentItem,
  SpeakerProfile,
  VoiceInfo,
} from "../types/api";
import { WaveformTimeline } from "./WaveformTimeline";

type WorkbenchTab = "segments" | "speakers" | "subtitles";
type StemMode = "dubbed" | "original" | "vocals" | "ambient";

interface WorkbenchViewProps {
  apiKey: string;
  selectedJobId: string | null;
  maxCharsPerLine?: number;
  onSelectJob: (jobId: string) => void;
  onAuthError: (msg: string) => void;
}

const STEM_MODES: StemMode[] = ["dubbed", "original", "vocals", "ambient"];
const WORKBENCH_TABS: WorkbenchTab[] = ["segments", "speakers", "subtitles"];

function formatEmotionBadge(emotion: Record<string, unknown> | null): string | null {
  if (!emotion) return null;
  const label = emotion.primary_emotion ?? emotion.emotion ?? emotion.label;
  if (typeof label !== "string" || !label.trim()) return null;
  const conf = emotion.confidence ?? emotion.score;
  if (typeof conf === "number" && Number.isFinite(conf)) {
    const pct = conf <= 1 ? Math.round(conf * 100) : Math.round(conf);
    return `${label} (${pct}%)`;
  }
  return label;
}

export function WorkbenchView({
  apiKey,
  selectedJobId,
  maxCharsPerLine = 42,
  onSelectJob,
  onAuthError,
}: WorkbenchViewProps) {
  const [jobs, setJobs] = useState<JobResponse[]>([]);
  const [job, setJob] = useState<JobResponse | null>(null);
  const [segments, setSegments] = useState<SegmentItem[]>([]);
  const [speakers, setSpeakers] = useState<SpeakerProfile[]>([]);
  const [artifacts, setArtifacts] = useState<ArtifactItem[]>([]);
  const [voices, setVoices] = useState<VoiceInfo[]>([]);

  const [tab, setTab] = useState<WorkbenchTab>("segments");
  const [stemMode, setStemMode] = useState<StemMode>("dubbed");
  const [activeMedia, setActiveMedia] = useState<{
    url: string;
    blob: Blob;
    isVideo: boolean;
  } | null>(null);
  const [mediaLoading, setMediaLoading] = useState(false);
  const [currentTimeMs, setCurrentTimeMs] = useState(0);
  const [durationMs, setDurationMs] = useState(0);
  const [activeSegmentIdx, setActiveSegmentIdx] = useState<number | null>(null);

  const [savingIdx, setSavingIdx] = useState<number | null>(null);
  const [resynthIdx, setResynthIdx] = useState<number | null>(null);
  const [dirtySegs, setDirtySegs] = useState<Set<number>>(() => new Set());
  const [resynthPreview, setResynthPreview] = useState<{ idx: number; url: string } | null>(null);
  const [exportingSubs, setExportingSubs] = useState(false);
  const [toast, setToast] = useState<{ kind: "info" | "success" | "error"; text: string } | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadedJobId, setLoadedJobId] = useState<string | null>(null);

  const mediaRef = useRef<HTMLVideoElement | HTMLAudioElement | null>(null);
  const activeBlobUrlRef = useRef<string | null>(null);
  const resynthUrlRef = useRef<string | null>(null);
  const pendingSeekSecRef = useRef<number | null>(null);
  const lastMediaJobIdRef = useRef<string | null>(null);

  const replaceMedia = useCallback((next: { url: string; blob: Blob; isVideo: boolean } | null) => {
    if (activeBlobUrlRef.current && activeBlobUrlRef.current !== next?.url) {
      URL.revokeObjectURL(activeBlobUrlRef.current);
    }
    activeBlobUrlRef.current = next?.url ?? null;
    setActiveMedia(next);
  }, []);

  const replaceResynthPreview = useCallback((next: { idx: number; url: string } | null) => {
    if (resynthUrlRef.current && resynthUrlRef.current !== next?.url) {
      URL.revokeObjectURL(resynthUrlRef.current);
    }
    resynthUrlRef.current = next?.url ?? null;
    setResynthPreview(next);
  }, []);

  useEffect(() => {
    return () => {
      if (activeBlobUrlRef.current) URL.revokeObjectURL(activeBlobUrlRef.current);
      if (resynthUrlRef.current) URL.revokeObjectURL(resynthUrlRef.current);
    };
  }, []);

  // Load jobs list for selector (only on mount / apiKey change)
  useEffect(() => {
    if (!apiKey.trim()) return;
    let cancelled = false;
    fetchJobs(apiKey, { limit: 100 })
      .then((list) => {
        if (cancelled) return;
        setJobs(list);
        if (!selectedJobId && list.length > 0) {
          onSelectJob(list[0].job_id);
        }
      })
      .catch((err) => {
        if (!cancelled && err?.status === 401) onAuthError("API key required to open Workbench.");
      });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [apiKey]);

  // Load selected job details
  useEffect(() => {
    if (!apiKey.trim() || !selectedJobId) return;
    let cancelled = false;
    setLoading(true);
    setLoadedJobId(null);
    setJob(null);
    setSegments([]);
    setSpeakers([]);
    setArtifacts([]);
    setVoices([]);
    setCurrentTimeMs(0);
    setDurationMs(0);
    setActiveSegmentIdx(null);
    setStemMode("dubbed");
    setToast(null);
    setDirtySegs(new Set());
    pendingSeekSecRef.current = null;
    lastMediaJobIdRef.current = null;
    replaceMedia(null);
    replaceResynthPreview(null);

    Promise.all([
      fetchJob(apiKey, selectedJobId),
      fetchJobSegments(apiKey, selectedJobId),
      fetchJobSpeakers(apiKey, selectedJobId),
      fetchJobArtifacts(apiKey, selectedJobId),
    ])
      .then(([j, segs, spks, arts]) => {
        if (cancelled) return;
        setJob(j);
        setSegments(segs);
        setSpeakers(spks);
        setArtifacts(arts);
        setLoadedJobId(j.job_id);
        if (j.tts_provider) {
          fetchVoices(apiKey, j.tts_provider)
            .then((v) => {
              if (!cancelled) setVoices(v);
            })
            .catch(() => {
              if (!cancelled) setVoices([]);
            });
        }
      })
      .catch((err) => {
        if (cancelled) return;
        setToast({ kind: "error", text: err instanceof Error ? err.message : "Could not load job." });
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [apiKey, selectedJobId, replaceMedia, replaceResynthPreview]);

  // Map A/B stem switcher to artifact download URLs (only for the currently loaded job)
  const stemUrls = useMemo(() => {
    if (!job || loadedJobId !== selectedJobId) {
      return { dubbed: null, original: null, vocals: null, ambient: null };
    }
    const pick = (kind: string) => {
      const matches = artifacts.filter((a) => a.kind === kind);
      return matches.length ? matches[matches.length - 1].download_url : null;
    };
    return {
      dubbed: job.status === "completed" ? `/jobs/${job.job_id}/download` : pick("output"),
      original: pick("input"),
      vocals: pick("vocals"),
      ambient: pick("ambient"),
    };
  }, [artifacts, job, loadedJobId, selectedJobId]);

  // Automatically pick the first available stem if the current stem doesn't exist on the loaded job
  useEffect(() => {
    if (!job || loadedJobId !== selectedJobId) return;
    if (stemUrls[stemMode]) return;
    const firstAvailable = STEM_MODES.find((m) => Boolean(stemUrls[m]));
    if (firstAvailable && firstAvailable !== stemMode) {
      setStemMode(firstAvailable);
    }
  }, [job, loadedJobId, selectedJobId, stemUrls, stemMode]);

  const targetStemUrl = stemUrls[stemMode];

  // Fetch authenticated media blob whenever the resolved stem URL changes
  useEffect(() => {
    if (!apiKey.trim() || !selectedJobId || loadedJobId !== selectedJobId || !targetStemUrl) {
      replaceMedia(null);
      setMediaLoading(false);
      return;
    }
    let cancelled = false;
    const sameJob = lastMediaJobIdRef.current === selectedJobId;
    const prevTime = sameJob ? (mediaRef.current?.currentTime ?? 0) : 0;
    pendingSeekSecRef.current = sameJob && prevTime > 0 ? prevTime : null;
    lastMediaJobIdRef.current = selectedJobId;
    setMediaLoading(true);

    fetchAuthenticatedBlob(apiKey, targetStemUrl)
      .then(({ blob, contentType }) => {
        if (cancelled) return;
        const url = URL.createObjectURL(blob);
        replaceMedia({ url, blob, isVideo: contentType.startsWith("video/") });
      })
      .catch((err) => {
        if (!cancelled) {
          pendingSeekSecRef.current = null;
          replaceMedia(null);
          setToast({
            kind: "error",
            text: err instanceof Error ? err.message : `Could not load "${stemMode}" media stream.`,
          });
        }
      })
      .finally(() => {
        if (!cancelled) setMediaLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [apiKey, selectedJobId, loadedJobId, targetStemUrl, stemMode, replaceMedia]);

  const activeSubtitle = useMemo(() => {
    const seg = segments.find((s) => currentTimeMs >= s.start_ms && currentTimeMs <= s.end_ms);
    if (!seg) return "";
    return seg.translated_text || seg.original_text;
  }, [segments, currentTimeMs]);

  const handleSeek = (ms: number) => {
    setCurrentTimeMs(ms);
    if (mediaRef.current) {
      mediaRef.current.currentTime = ms / 1000;
    }
  };

  const handleMediaTimeUpdate = (el: HTMLVideoElement | HTMLAudioElement) => {
    const ms = el.currentTime * 1000;
    setCurrentTimeMs(ms);
    const active = segments.find((s) => ms >= s.start_ms && ms <= s.end_ms);
    if (active && active.idx !== activeSegmentIdx) {
      setActiveSegmentIdx(active.idx);
    }
  };

  const handleMediaLoadedMetadata = (el: HTMLVideoElement | HTMLAudioElement) => {
    if (Number.isFinite(el.duration)) setDurationMs(el.duration * 1000);
    if (pendingSeekSecRef.current !== null) {
      const target = pendingSeekSecRef.current;
      pendingSeekSecRef.current = null;
      try {
        el.currentTime = Math.min(target, Number.isFinite(el.duration) ? el.duration : target);
      } catch {
        // Ignore seek failure
      }
    }
  };

  const handleSegmentChange = (idx: number, patch: Partial<SegmentItem>) => {
    setSegments((prev) => prev.map((s) => (s.idx === idx ? { ...s, ...patch } : s)));
    setDirtySegs((prev) => {
      const next = new Set(prev);
      next.add(idx);
      return next;
    });
  };

  const handleSaveSegment = async (seg: SegmentItem): Promise<SegmentItem | null> => {
    if (!job) return null;
    if (!Number.isFinite(seg.start_ms) || !Number.isFinite(seg.end_ms) || seg.end_ms <= seg.start_ms) {
      setToast({ kind: "error", text: `Segment #${seg.idx + 1}: end time must be greater than start time.` });
      return null;
    }
    setSavingIdx(seg.idx);
    try {
      const updated = await patchJobSegment(apiKey, job.job_id, seg.idx, {
        speaker_id: seg.speaker_id,
        start_ms: seg.start_ms,
        end_ms: seg.end_ms,
        original_text: seg.original_text,
        translated_text: seg.translated_text,
      });
      setSegments((prev) => prev.map((s) => (s.idx === seg.idx ? { ...s, ...updated } : s)));
      setDirtySegs((prev) => {
        const next = new Set(prev);
        next.delete(seg.idx);
        return next;
      });
      setToast({ kind: "success", text: `Saved segment #${seg.idx + 1}.` });
      return updated;
    } catch (err) {
      setToast({ kind: "error", text: err instanceof Error ? err.message : "Failed to save segment." });
      return null;
    } finally {
      setSavingIdx(null);
    }
  };

  const handleResynthSegment = async (seg: SegmentItem) => {
    if (!job) return;
    setResynthIdx(seg.idx);
    try {
      // Persist any unsaved text/speaker edits first so backend uses latest speaker voice & text
      let effectiveSeg: SegmentItem = seg;
      if (dirtySegs.has(seg.idx)) {
        const saved = await handleSaveSegment(seg);
        if (!saved) return;
        effectiveSeg = saved;
      }
      const res = await resynthesizeSegment(apiKey, job.job_id, effectiveSeg.idx, {
        text: effectiveSeg.translated_text || effectiveSeg.original_text,
      });
      setSegments((prev) => prev.map((s) => (s.idx === effectiveSeg.idx ? { ...s, ...res.segment } : s)));
      setToast({
        kind: "success",
        text: `Re-synthesized segment #${effectiveSeg.idx + 1} (${formatBytes(res.size_bytes)}). Use inline player below to audition.`,
      });
      const { blob } = await fetchAuthenticatedBlob(apiKey, res.download_url);
      const url = URL.createObjectURL(blob);
      replaceResynthPreview({ idx: effectiveSeg.idx, url });
    } catch (err) {
      setToast({ kind: "error", text: err instanceof Error ? err.message : "Re-synthesis failed." });
    } finally {
      setResynthIdx(null);
    }
  };

  const handleSpeakerSave = async (spk: SpeakerProfile) => {
    if (!job) return;
    try {
      const updated = await patchJobSpeaker(apiKey, job.job_id, spk.speaker_id, {
        display_name: spk.display_name,
        detected_gender: spk.detected_gender,
        target_voice_id: spk.target_voice_id,
        clone_reference_artifact_id: spk.clone_reference_artifact_id,
        clone_consent_attested: spk.clone_consent_attested,
      });
      setSpeakers((prev) => prev.map((s) => (s.speaker_id === spk.speaker_id ? updated : s)));
      setToast({ kind: "success", text: `Updated voice casting for ${spk.speaker_id}.` });
    } catch (err) {
      setToast({ kind: "error", text: err instanceof Error ? err.message : "Speaker update failed." });
    }
  };

  const handleExportSubtitles = async (downloadFormat?: "srt" | "vtt") => {
    if (!job) return;
    setExportingSubs(true);
    try {
      // Flush any unsaved segment/subtitle edits before server-side export
      if (dirtySegs.size > 0) {
        const pending = segments.filter((s) => dirtySegs.has(s.idx));
        for (const seg of pending) {
          const saved = await handleSaveSegment(seg);
          if (!saved) {
            setExportingSubs(false);
            return;
          }
        }
      }
      const res = await exportSubtitles(apiKey, job.job_id);
      setToast({ kind: "success", text: `Exported ${res.segment_count} subtitle cues (.srt & .vtt).` });
      if (downloadFormat) {
        const { blob } = await fetchAuthenticatedBlob(
          apiKey,
          downloadFormat === "srt" ? res.srt_url : res.vtt_url
        );
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `${job.job_id.slice(0, 8)}.${downloadFormat}`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        window.setTimeout(() => URL.revokeObjectURL(url), 1500);
      }
    } catch (err) {
      setToast({ kind: "error", text: err instanceof Error ? err.message : "Subtitle export failed." });
    } finally {
      setExportingSubs(false);
    }
  };

  const handleDownloadMaster = async () => {
    if (!job || job.status !== "completed") return;
    try {
      const { blob, contentType } = await fetchAuthenticatedBlob(apiKey, `/jobs/${job.job_id}/download`);
      const ext = filenameExtFromMime(contentType, job.has_video ? ".mp4" : ".wav");
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `dubbed_${job.job_id.slice(0, 8)}${ext}`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1500);
    } catch (err) {
      setToast({ kind: "error", text: err instanceof Error ? err.message : "Master download failed." });
    }
  };

  const handleTablistKey = <T extends string>(
    e: React.KeyboardEvent<HTMLDivElement>,
    items: readonly T[],
    current: T,
    onChange: (next: T) => void,
    isDisabled?: (item: T) => boolean
  ) => {
    if (!["ArrowRight", "ArrowLeft", "Home", "End"].includes(e.key)) return;
    const enabled = items.filter((item) => !isDisabled?.(item));
    if (!enabled.length) return;
    e.preventDefault();
    let next: T;
    if (e.key === "Home") {
      next = enabled[0];
    } else if (e.key === "End") {
      next = enabled[enabled.length - 1];
    } else {
      const pos = enabled.indexOf(current);
      const delta = e.key === "ArrowRight" ? 1 : -1;
      next = enabled[(pos + delta + enabled.length) % enabled.length];
    }
    onChange(next);
    const nextIdx = items.indexOf(next);
    const tabs = e.currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]');
    tabs[nextIdx]?.focus();
  };

  const audioRefArtifacts = useMemo(
    () => artifacts.filter((a) => ["input", "vocals", "segment_audio", "clone_reference"].includes(a.kind)),
    [artifacts]
  );

  if (!apiKey.trim()) {
    return (
      <div className="panel view-aperture" style={{ textAlign: "center", padding: "48px 24px" }}>
        <h1 className="panel-title">Connect your workspace</h1>
        <p className="panel-desc" style={{ marginTop: 8 }}>
          Provide your API key to inspect waveforms, edit translated segments, cast speakers, and export subtitles.
        </p>
      </div>
    );
  }

  return (
    <div className="view-aperture">
      <div className="workbench-toolbar">
        <div>
          <h1 className="panel-title" style={{ fontSize: 24 }}>
            Dubbing workbench
          </h1>
          <p className="panel-desc">
            A/B stem preview, multi-track waveform, segment editing, speaker casting, and subtitle cues
          </p>
        </div>

        <div style={{ display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
          <label htmlFor="wb-job-select" className="sr-only">
            Select job
          </label>
          <select
            id="wb-job-select"
            className="select"
            style={{ minWidth: 260 }}
            value={selectedJobId ?? ""}
            onChange={(e) => onSelectJob(e.target.value)}
          >
            {jobs.length === 0 ? <option value="">No jobs yet</option> : null}
            {jobs.map((item) => (
              <option key={item.job_id} value={item.job_id}>
                {item.job_id.slice(0, 8)} · {item.source_language ?? "auto"}→{item.target_language ?? "?"} · {item.status}
              </option>
            ))}
          </select>
        </div>
      </div>

      {toast ? (
        <div
          className={`banner banner--${toast.kind}`}
          role={toast.kind === "error" ? "alert" : "status"}
          style={{ marginBottom: 16, marginTop: 0 }}
        >
          <span>{toast.text}</span>
          <button type="button" className="btn btn-ghost btn-sm" onClick={() => setToast(null)}>
            Dismiss
          </button>
        </div>
      ) : null}

      {loading ? (
        <div className="panel" style={{ textAlign: "center", padding: 36 }}>
          Loading workspace timeline...
        </div>
      ) : !job ? (
        <div className="panel" style={{ textAlign: "center", padding: 48 }}>
          <h2 className="panel-title">No job selected</h2>
          <p className="panel-desc" style={{ marginTop: 6 }}>
            Submit a media file in the Studio tab to open its multi-track dubbing timeline here.
          </p>
        </div>
      ) : (
        <>
          {/* A/B Media Preview Stage */}
          <div className="player-stage">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10, marginBottom: 12 }}>
              <div
                className="stem-pills"
                style={{ background: "rgba(255,255,255,0.1)", borderColor: "rgba(255,255,255,0.14)" }}
                role="tablist"
                aria-label="Audio stem preview switcher"
                onKeyDown={(e) => handleTablistKey(e, STEM_MODES, stemMode, setStemMode, (m) => !stemUrls[m])}
              >
                {STEM_MODES.map((mode) => (
                  <button
                    key={mode}
                    type="button"
                    role="tab"
                    tabIndex={stemMode === mode ? 0 : -1}
                    aria-selected={stemMode === mode}
                    className={`stem-pill${stemMode === mode ? " is-active" : ""}`}
                    disabled={!stemUrls[mode]}
                    style={
                      stemMode === mode
                        ? { background: "#FAF8F4", color: "#161412" }
                        : { color: "#E7E2D9" }
                    }
                    onClick={() => setStemMode(mode)}
                  >
                    {mode.charAt(0).toUpperCase() + mode.slice(1)}
                  </button>
                ))}
              </div>
              <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
                <span
                  role="note"
                  aria-label="Synthetic audio disclosure under EU AI Act Article 50 and C2PA v2.2 Content Credentials"
                  style={{
                    fontSize: "0.72rem",
                    fontWeight: 600,
                    letterSpacing: "0.02em",
                    padding: "3px 9px",
                    borderRadius: 999,
                    background: "rgba(250, 248, 244, 0.14)",
                    border: "1px solid rgba(250, 248, 244, 0.28)",
                    color: "#FAF8F4",
                  }}
                >
                  AI-Dubbed · C2PA v2.2
                </span>
                <span className="timecode" style={{ color: "#E7E2D9" }}>
                  {job.source_language ?? "auto"} → {job.target_language ?? "?"} · {job.tts_provider ?? ""}
                </span>
              </div>
            </div>

            {activeMedia ? (
              activeMedia.isVideo ? (
                <video
                  ref={(el) => {
                    mediaRef.current = el;
                  }}
                  className="media-player"
                  controls
                  playsInline
                  src={activeMedia.url}
                  onTimeUpdate={(e) => handleMediaTimeUpdate(e.currentTarget)}
                  onLoadedMetadata={(e) => handleMediaLoadedMetadata(e.currentTarget)}
                  onError={() => setToast({ kind: "error", text: `Browser could not play "${stemMode}" video stream.` })}
                />
              ) : (
                <audio
                  ref={(el) => {
                    mediaRef.current = el;
                  }}
                  className="media-player"
                  controls
                  src={activeMedia.url}
                  onTimeUpdate={(e) => handleMediaTimeUpdate(e.currentTarget)}
                  onLoadedMetadata={(e) => handleMediaLoadedMetadata(e.currentTarget)}
                  onError={() => setToast({ kind: "error", text: `Browser could not play "${stemMode}" audio stream.` })}
                />
              )
            ) : mediaLoading ? (
              <div style={{ padding: "24px 16px", textAlign: "center", color: "#D7D1C6", fontSize: 13.5 }}>
                Loading {stemMode} audio stream...
              </div>
            ) : (
              <div style={{ padding: "28px 16px", textAlign: "center", color: "#D7D1C6", fontSize: 13.5 }}>
                {stemMode === "dubbed"
                  ? "Dubbed output not ready yet. Switch to Original stem if uploaded."
                  : `No "${stemMode}" stem recorded for this job.`}
              </div>
            )}

            <div className="subtitle-overlay" aria-live="polite">
              {activeSubtitle || "Subtitles appear here during playback"}
            </div>
          </div>

          {/* Interactive Multi-Track Waveform Timeline */}
          <WaveformTimeline
            mediaBlob={activeMedia?.blob ?? null}
            segments={segments}
            currentTimeMs={currentTimeMs}
            durationMs={durationMs}
            activeSegmentIdx={activeSegmentIdx}
            onSeek={handleSeek}
            onSelectSegment={setActiveSegmentIdx}
          />

          {/* Workbench Sub-Tabs */}
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 12, marginBottom: 16 }}>
            <div
              className="stem-pills"
              role="tablist"
              aria-label="Workbench editor tabs"
              onKeyDown={(e) => handleTablistKey(e, WORKBENCH_TABS, tab, setTab)}
            >
              <button
                type="button"
                role="tab"
                tabIndex={tab === "segments" ? 0 : -1}
                aria-selected={tab === "segments"}
                className={`stem-pill${tab === "segments" ? " is-active" : ""}`}
                onClick={() => setTab("segments")}
              >
                Segments ({segments.length})
              </button>
              <button
                type="button"
                role="tab"
                tabIndex={tab === "speakers" ? 0 : -1}
                aria-selected={tab === "speakers"}
                className={`stem-pill${tab === "speakers" ? " is-active" : ""}`}
                onClick={() => setTab("speakers")}
              >
                Speaker casting ({speakers.length})
              </button>
              <button
                type="button"
                role="tab"
                tabIndex={tab === "subtitles" ? 0 : -1}
                aria-selected={tab === "subtitles"}
                className={`stem-pill${tab === "subtitles" ? " is-active" : ""}`}
                onClick={() => setTab("subtitles")}
              >
                Subtitles
              </button>
            </div>

            <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
              {job.status === "completed" ? (
                <button
                  type="button"
                  className="btn btn-teal btn-sm"
                  onClick={() => void handleDownloadMaster()}
                >
                  Download master
                </button>
              ) : null}
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={exportingSubs || segments.length === 0}
                onClick={() => void handleExportSubtitles("srt")}
              >
                Export .srt
              </button>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={exportingSubs || segments.length === 0}
                onClick={() => void handleExportSubtitles("vtt")}
              >
                Export .vtt
              </button>
            </div>
          </div>

          {tab === "segments" ? (
            segments.length === 0 ? (
              <div className="panel" style={{ textAlign: "center", padding: 32 }}>
                <p className="panel-desc">No persisted segments yet for this job. Wait for transcription to finish.</p>
              </div>
            ) : (
              <div className="segment-list">
                {segments.map((seg) => {
                  const qcClass =
                    seg.qc_status === "pass"
                      ? "qc-badge qc-badge--pass"
                      : seg.qc_status
                        ? "qc-badge qc-badge--warn"
                        : "qc-badge qc-badge--neutral";
                  const emotionBadge = formatEmotionBadge(seg.emotion);
                  const isDirty = dirtySegs.has(seg.idx);
                  return (
                    <article
                      key={seg.idx}
                      className={`segment-row${activeSegmentIdx === seg.idx ? " is-active" : ""}`}
                    >
                      <div className="segment-top">
                        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                          <span className="speaker-tag">#{seg.idx + 1}</span>
                          <select
                            aria-label={`Speaker for segment ${seg.idx + 1}`}
                            className="select"
                            style={{ minHeight: 32, padding: "4px 8px", width: "auto", fontSize: 12.5 }}
                            value={seg.speaker_id ?? ""}
                            onChange={(e) => handleSegmentChange(seg.idx, { speaker_id: e.target.value || null })}
                          >
                            <option value="">Unassigned</option>
                            {speakers.map((sp) => (
                              <option key={sp.speaker_id} value={sp.speaker_id}>
                                {sp.display_name || sp.speaker_id}
                              </option>
                            ))}
                          </select>
                          <button
                            type="button"
                            className="btn btn-ghost btn-sm timecode"
                            onClick={() => {
                              setActiveSegmentIdx(seg.idx);
                              handleSeek(seg.start_ms);
                            }}
                          >
                            {formatTimecode(seg.start_ms)} – {formatTimecode(seg.end_ms)}
                          </button>
                          <span className={qcClass}>QC: {seg.qc_status || "pending"}</span>
                          {emotionBadge ? (
                            <span className="qc-badge qc-badge--neutral">{emotionBadge}</span>
                          ) : null}
                          {isDirty ? (
                            <span className="qc-badge qc-badge--warn">Unsaved</span>
                          ) : null}
                        </div>

                        <div style={{ display: "flex", gap: 6 }}>
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            disabled={savingIdx === seg.idx}
                            onClick={() => void handleSaveSegment(seg)}
                          >
                            {savingIdx === seg.idx ? "Saving..." : "Save edit"}
                          </button>
                          <button
                            type="button"
                            className="btn btn-teal btn-sm"
                            disabled={resynthIdx === seg.idx}
                            onClick={() => void handleResynthSegment(seg)}
                          >
                            {resynthIdx === seg.idx ? "Synthesizing..." : "Re-synthesize"}
                          </button>
                        </div>
                      </div>

                      {resynthPreview?.idx === seg.idx ? (
                        <div style={{ marginBottom: 12 }}>
                          <audio
                            className="media-player"
                            controls
                            aria-label={`Re-synthesized preview for segment ${seg.idx + 1}`}
                            src={resynthPreview.url}
                            onError={() =>
                              setToast({
                                kind: "error",
                                text: `Browser could not play re-synthesized preview for segment #${seg.idx + 1}.`,
                              })
                            }
                          />
                        </div>
                      ) : null}

                      <div className="segment-cols">
                        <div className="field">
                          <label htmlFor={`seg-orig-${seg.idx}`} className="field-label">
                            Source transcript
                          </label>
                          <textarea
                            id={`seg-orig-${seg.idx}`}
                            className="textarea"
                            value={seg.original_text}
                            onChange={(e) => handleSegmentChange(seg.idx, { original_text: e.target.value })}
                          />
                        </div>
                        <div className="field">
                          <label htmlFor={`seg-trans-${seg.idx}`} className="field-label">
                            Translated dub script
                          </label>
                          <textarea
                            id={`seg-trans-${seg.idx}`}
                            className="textarea"
                            value={seg.translated_text ?? ""}
                            onChange={(e) => handleSegmentChange(seg.idx, { translated_text: e.target.value })}
                          />
                        </div>
                      </div>
                    </article>
                  );
                })}
              </div>
            )
          ) : null}

          {tab === "speakers" ? (
            speakers.length === 0 ? (
              <div className="panel" style={{ textAlign: "center", padding: 32 }}>
                <p className="panel-desc">No diarized speaker profiles recorded for this job yet.</p>
              </div>
            ) : (
              <div className="models-grid">
                {speakers.map((spk) => (
                  <div key={spk.speaker_id} className="model-card">
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <span className="speaker-tag">{spk.speaker_id}</span>
                      <span className="qc-badge qc-badge--neutral">{spk.detected_gender}</span>
                    </div>

                    <div className="field">
                      <label htmlFor={`spk-name-${spk.speaker_id}`} className="field-label">Display name</label>
                      <input
                        id={`spk-name-${spk.speaker_id}`}
                        className="input"
                        value={spk.display_name}
                        onChange={(e) =>
                          setSpeakers((prev) =>
                            prev.map((s) =>
                              s.speaker_id === spk.speaker_id ? { ...s, display_name: e.target.value } : s
                            )
                          )
                        }
                      />
                    </div>

                    <div className="field">
                      <label htmlFor={`spk-voice-${spk.speaker_id}`} className="field-label">Target voice</label>
                      <select
                        id={`spk-voice-${spk.speaker_id}`}
                        className="select"
                        value={spk.target_voice_id ?? ""}
                        onChange={(e) =>
                          setSpeakers((prev) =>
                            prev.map((s) =>
                              s.speaker_id === spk.speaker_id
                                ? { ...s, target_voice_id: e.target.value || null }
                                : s
                            )
                          )
                        }
                      >
                        <option value="">Provider default</option>
                        {voices.map((v) => (
                          <option key={v.id} value={v.id}>
                            {v.name} ({v.gender})
                          </option>
                        ))}
                      </select>
                    </div>

                    <div className="field">
                      <label htmlFor={`spk-ref-${spk.speaker_id}`} className="field-label">Clone reference clip</label>
                      <select
                        id={`spk-ref-${spk.speaker_id}`}
                        className="select"
                        value={spk.clone_reference_artifact_id ?? ""}
                        onChange={(e) =>
                          setSpeakers((prev) =>
                            prev.map((s) =>
                              s.speaker_id === spk.speaker_id
                                ? { ...s, clone_reference_artifact_id: e.target.value || null }
                                : s
                            )
                          )
                        }
                      >
                        <option value="">None (use preset voice)</option>
                        {audioRefArtifacts.map((art) => (
                          <option key={art.artifact_id} value={art.artifact_id}>
                            {art.kind} · {art.artifact_id.slice(0, 8)} ({formatBytes(art.size_bytes)})
                          </option>
                        ))}
                      </select>
                    </div>

                    <label className="checkbox-row">
                      <span>Clone consent attested</span>
                      <input
                        type="checkbox"
                        checked={spk.clone_consent_attested}
                        onChange={(e) =>
                          setSpeakers((prev) =>
                            prev.map((s) =>
                              s.speaker_id === spk.speaker_id
                                ? { ...s, clone_consent_attested: e.target.checked }
                                : s
                            )
                          )
                        }
                      />
                    </label>

                    <button
                      type="button"
                      className="btn btn-teal btn-sm"
                      onClick={() => void handleSpeakerSave(spk)}
                    >
                      Save speaker profile
                    </button>
                  </div>
                ))}
              </div>
            )
          ) : null}

          {tab === "subtitles" ? (
            <div className="panel">
              <p className="panel-desc" style={{ marginBottom: 14 }}>
                Live CPS (max 20) and line-length (max {maxCharsPerLine} chars/line) checks ensure broadcast-ready Indic subtitles. Unsaved edits are saved automatically on export.
              </p>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Cue</th>
                      <th>Start / End (s)</th>
                      <th>Text</th>
                      <th>Metrics</th>
                      <th>Save</th>
                    </tr>
                  </thead>
                  <tbody>
                    {segments.map((seg) => {
                      const text = seg.translated_text ?? seg.original_text;
                      const durSec = Math.max(0.2, (seg.end_ms - seg.start_ms) / 1000);
                      const cps = text.length / durSec;
                      const longestLine = text
                        .split("\n")
                        .reduce((m, line) => Math.max(m, line.length), 0);
                      const warnCps = cps > 20;
                      const warnLen = longestLine > maxCharsPerLine;
                      const isDirty = dirtySegs.has(seg.idx);
                      return (
                        <tr key={seg.idx}>
                          <td className="timecode">#{seg.idx + 1}</td>
                          <td>
                            <div className="cue-time-inputs">
                              <input
                                type="number"
                                step="0.1"
                                min="0"
                                aria-label={`Start time in seconds for cue ${seg.idx + 1}`}
                                className="input cue-time-input"
                                value={Number((seg.start_ms / 1000).toFixed(2))}
                                onChange={(e) => {
                                  const v = parseFloat(e.target.value);
                                  if (Number.isFinite(v) && v >= 0) {
                                    handleSegmentChange(seg.idx, { start_ms: Math.round(v * 1000) });
                                  }
                                }}
                              />
                              <span aria-hidden="true">→</span>
                              <input
                                type="number"
                                step="0.1"
                                min="0"
                                aria-label={`End time in seconds for cue ${seg.idx + 1}`}
                                className="input cue-time-input"
                                value={Number((seg.end_ms / 1000).toFixed(2))}
                                onChange={(e) => {
                                  const v = parseFloat(e.target.value);
                                  if (Number.isFinite(v) && v >= 0) {
                                    handleSegmentChange(seg.idx, { end_ms: Math.round(v * 1000) });
                                  }
                                }}
                              />
                            </div>
                          </td>
                          <td>
                            <input
                              className="input"
                              aria-label={`Subtitle cue ${seg.idx + 1}`}
                              value={text}
                              onChange={(e) =>
                                handleSegmentChange(seg.idx, { translated_text: e.target.value })
                              }
                            />
                          </td>
                          <td>
                            <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
                              <span className={warnCps ? "qc-badge qc-badge--warn" : "qc-badge qc-badge--pass"}>
                                {cps.toFixed(1)} CPS
                              </span>
                              <span className={warnLen ? "qc-badge qc-badge--warn" : "qc-badge qc-badge--neutral"}>
                                {longestLine} ch
                              </span>
                            </div>
                          </td>
                          <td>
                            <button
                              type="button"
                              className="btn btn-secondary btn-sm"
                              disabled={savingIdx === seg.idx}
                              onClick={() => void handleSaveSegment(seg)}
                            >
                              {savingIdx === seg.idx ? "Saving..." : isDirty ? "Save*" : "Saved"}
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          ) : null}
        </>
      )}
    </div>
  );
}
