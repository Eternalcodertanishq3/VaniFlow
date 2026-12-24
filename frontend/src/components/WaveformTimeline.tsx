import { useEffect, useRef, useState } from "react";
import { formatTimecode } from "../api/client";
import type { SegmentItem } from "../types/api";

const MAX_DECODE_BYTES = 40 * 1024 * 1024; // Avoid OOM decoding multi-hundred-MB videos in RAM

const SPEAKER_COLORS = [
  "rgba(45, 43, 107, 0.22)",
  "rgba(122, 53, 102, 0.22)",
  "rgba(196, 90, 40, 0.22)",
  "rgba(26, 107, 98, 0.22)",
  "rgba(212, 150, 59, 0.28)",
];

const SPEAKER_COLORS_ACTIVE = [
  "rgba(45, 43, 107, 0.36)",
  "rgba(122, 53, 102, 0.36)",
  "rgba(196, 90, 40, 0.36)",
  "rgba(26, 107, 98, 0.36)",
  "rgba(212, 150, 59, 0.44)",
];

const SPEAKER_STROKES = ["#2D2B6B", "#7A3566", "#C45A28", "#1A6B62", "#9A6719"];

interface WaveformTimelineProps {
  mediaBlob: Blob | null;
  segments: SegmentItem[];
  currentTimeMs: number;
  durationMs: number;
  activeSegmentIdx: number | null;
  onSeek: (ms: number) => void;
  onSelectSegment: (idx: number) => void;
}

/**
 * Interactive WebAudio Canvas waveform & multi-speaker turn timeline.
 * Zero external CDN dependencies — decodes the in-memory audio Blob directly
 * via AudioContext (zero fetch(blob:) so strict CSP connect-src 'self' holds!).
 */
export function WaveformTimeline({
  mediaBlob,
  segments,
  currentTimeMs,
  durationMs,
  activeSegmentIdx,
  onSeek,
  onSelectSegment,
}: WaveformTimelineProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [peaks, setPeaks] = useState<number[]>([]);
  const [resizeTick, setResizeTick] = useState(0);
  const [contourFallback, setContourFallback] = useState(false);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => setResizeTick((t) => t + 1));
    ro.observe(canvas);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    if (!mediaBlob) {
      setPeaks([]);
      setContourFallback(false);
      return;
    }
    let cancelled = false;
    const fallbackBars = () => {
      const bars = Array.from({ length: 140 }, (_, i) => {
        const x = i / 140;
        return 0.16 + 0.45 * Math.abs(Math.sin(x * 19.3) * Math.cos(x * 7.1));
      });
      if (!cancelled) {
        setContourFallback(true);
        setPeaks(bars);
      }
    };
    if (mediaBlob.size > MAX_DECODE_BYTES) {
      fallbackBars();
      return () => {
        cancelled = true;
      };
    }
    const decode = async () => {
      try {
        const buf = await mediaBlob.arrayBuffer();
        const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
        if (!AudioCtx) {
          fallbackBars();
          return;
        }
        const ctx = new AudioCtx();
        try {
          const decoded = await ctx.decodeAudioData(buf);
          const channel = decoded.getChannelData(0);
          const buckets = 180;
          const blockSize = Math.max(1, Math.floor(channel.length / buckets));
          const computed: number[] = [];
          for (let i = 0; i < buckets; i++) {
            let max = 0;
            const start = i * blockSize;
            const stride = Math.max(1, Math.floor(blockSize / 32));
            for (let j = 0; j < blockSize && start + j < channel.length; j += stride) {
              const v = Math.abs(channel[start + j]);
              if (v > max) max = v;
            }
            computed.push(max);
          }
          if (!cancelled) {
            setContourFallback(false);
            setPeaks(computed);
          }
        } finally {
          void ctx.close();
        }
      } catch {
        fallbackBars();
      }
    };
    void decode();
    return () => {
      cancelled = true;
    };
  }, [mediaBlob]);

  const effectiveDuration = Math.max(
    durationMs,
    segments.reduce((m, s) => Math.max(m, s.end_ms), 0),
    1000
  );

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(100, rect.width);
    const h = Math.max(96, rect.height);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.clearRect(0, 0, w, h);

    // Background subtle grid lines
    ctx.fillStyle = "#F2EFE9";
    ctx.fillRect(0, 0, w, h);

    const speakerIndex = new Map<string, number>();
    let nextSpeaker = 0;

    // Speaker turn regions
    for (const seg of segments) {
      const spk = seg.speaker_id || "SPEAKER_00";
      if (!speakerIndex.has(spk)) speakerIndex.set(spk, nextSpeaker++ % SPEAKER_COLORS.length);
      const ci = speakerIndex.get(spk) ?? 0;
      const x1 = (seg.start_ms / effectiveDuration) * w;
      const x2 = (seg.end_ms / effectiveDuration) * w;
      const segW = Math.max(3, x2 - x1);

      ctx.fillStyle = seg.idx === activeSegmentIdx ? SPEAKER_COLORS_ACTIVE[ci] : SPEAKER_COLORS[ci];
      ctx.fillRect(x1, 0, segW, h);

      ctx.fillStyle = SPEAKER_STROKES[ci];
      ctx.fillRect(x1, 0, segW, 4);
    }

    // Center axis
    ctx.strokeStyle = "rgba(22, 20, 18, 0.08)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();

    // Waveform bars
    const bars = peaks.length ? peaks : Array.from({ length: 120 }, () => 0.14);
    const barStep = w / bars.length;
    const progressX = (currentTimeMs / effectiveDuration) * w;

    for (let i = 0; i < bars.length; i++) {
      const x = i * barStep;
      const amp = Math.max(0.06, Math.min(1, bars[i]));
      const bh = amp * (h * 0.68);
      ctx.fillStyle = x <= progressX ? "#2D2B6B" : "rgba(74, 69, 62, 0.34)";
      ctx.fillRect(x + 1, (h - bh) / 2, Math.max(1.5, barStep - 2), bh);
    }

    // Playhead cursor
    ctx.strokeStyle = "#A4421A";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(progressX, 0);
    ctx.lineTo(progressX, h);
    ctx.stroke();
    ctx.fillStyle = "#A4421A";
    ctx.beginPath();
    ctx.arc(progressX, 6, 4.5, 0, Math.PI * 2);
    ctx.fill();
  }, [peaks, segments, currentTimeMs, effectiveDuration, activeSegmentIdx, resizeTick]);

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const targetMs = ratio * effectiveDuration;
    onSeek(targetMs);
    const hit = segments.find((s) => targetMs >= s.start_ms && targetMs <= s.end_ms);
    if (hit) onSelectSegment(hit.idx);
  };

  const handleCanvasKeyDown = (e: React.KeyboardEvent<HTMLCanvasElement>) => {
    const step = e.shiftKey ? 10000 : 2000;
    let nextMs: number | null = null;
    if (e.key === "ArrowRight") nextMs = Math.min(effectiveDuration, currentTimeMs + step);
    else if (e.key === "ArrowLeft") nextMs = Math.max(0, currentTimeMs - step);
    else if (e.key === "Home") nextMs = 0;
    else if (e.key === "End") nextMs = effectiveDuration;
    if (nextMs !== null) {
      e.preventDefault();
      onSeek(nextMs);
      const hit = segments.find((s) => nextMs! >= s.start_ms && nextMs! <= s.end_ms);
      if (hit) onSelectSegment(hit.idx);
    }
  };

  const uniqueSpeakers: Array<{ id: string; color: string }> = [];
  const seen = new Map<string, number>();
  for (const seg of segments) {
    const spk = seg.speaker_id || "SPEAKER_00";
    if (!seen.has(spk)) {
      const idx = seen.size % SPEAKER_STROKES.length;
      seen.set(spk, idx);
      uniqueSpeakers.push({ id: spk, color: SPEAKER_STROKES[idx] });
    }
  }

  return (
    <div className="timeline-shell">
      <div className="panel-header" style={{ marginBottom: 10 }}>
        <div>
          <h3 className="panel-title" style={{ fontSize: 15.5 }}>
            Multi-track acoustic timeline
          </h3>
          <p className="panel-desc">
            Click or use Left/Right arrow keys to seek across audio and speaker turns
            {contourFallback && mediaBlob && mediaBlob.size > MAX_DECODE_BYTES
              ? " (contour preview for large file)"
              : ""}
          </p>
        </div>
        <span className="timecode">
          {formatTimecode(currentTimeMs)} / {formatTimecode(effectiveDuration)}
        </span>
      </div>

      <canvas
        ref={canvasRef}
        className="waveform-canvas"
        tabIndex={0}
        onClick={handleCanvasClick}
        onKeyDown={handleCanvasKeyDown}
        role="slider"
        aria-label="Audio waveform and speaker turn timeline"
        aria-valuemin={0}
        aria-valuemax={Math.round(effectiveDuration / 1000)}
        aria-valuenow={Math.round(currentTimeMs / 1000)}
        aria-valuetext={formatTimecode(currentTimeMs)}
      />

      {uniqueSpeakers.length > 0 ? (
        <div className="speaker-legend" aria-label="Speaker track colors">
          {uniqueSpeakers.map((sp) => (
            <span key={sp.id} className="speaker-legend-item">
              <span className="speaker-legend-swatch" style={{ background: sp.color }} aria-hidden="true" />
              <span>{sp.id}</span>
            </span>
          ))}
        </div>
      ) : null}
    </div>
  );
}
