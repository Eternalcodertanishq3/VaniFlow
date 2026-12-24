import { useEffect, useRef } from "react";

interface AcousticGatewayProps {
  /** Boost harmonic amplitude/tempo when a file is dragged or a job is actively running. */
  excited?: boolean;
  /** Optional caption shown gently at the arch threshold. */
  caption?: string;
}

/**
 * Signature Sarvam AI–inspired "Acoustic Gateway" centerpiece.
 * Combines stepped architectural arches with a live Canvas weaving silky
 * harmonic ribbons in sovereign indigo, lotus plum, terracotta, and ochre.
 * Reacts softly to pointer movement using damped spring interpolation and
 * respects prefers-reduced-motion cleanly.
 */
export function AcousticGateway({
  excited = false,
  caption = "10 Indian languages + English",
}: AcousticGatewayProps) {
  const frameRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const pointerRef = useRef({ x: 0.5, y: 0.5, tx: 0.5, ty: 0.5 });
  const excitedRef = useRef(excited);
  excitedRef.current = excited;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const motionQuery =
      typeof window !== "undefined" && typeof window.matchMedia === "function"
        ? window.matchMedia("(prefers-reduced-motion: reduce)")
        : null;
    let prefersReduced = Boolean(motionQuery?.matches);

    let rafId = 0;
    let phase = 0;
    let viewW = 0;
    let viewH = 0;

    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      viewW = rect.width;
      viewH = rect.height;
      canvas.width = Math.round(viewW * dpr);
      canvas.height = Math.round(viewH * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();

    const observer = typeof ResizeObserver !== "undefined" ? new ResizeObserver(resize) : null;
    observer?.observe(canvas);

    const strands = [
      { color: "rgba(45, 43, 107, 0.34)", width: 2.2, amp: 24, freq: 1.55, speed: 0.9, offset: 0.0 },
      { color: "rgba(122, 53, 102, 0.30)", width: 1.9, amp: 32, freq: 1.25, speed: 1.15, offset: 1.4 },
      { color: "rgba(196, 90, 40, 0.28)", width: 1.8, amp: 28, freq: 1.85, speed: 0.78, offset: 2.6 },
      { color: "rgba(212, 150, 59, 0.32)", width: 1.6, amp: 20, freq: 2.1, speed: 1.05, offset: 3.9 },
      { color: "rgba(26, 107, 98, 0.22)", width: 1.4, amp: 16, freq: 2.4, speed: 0.65, offset: 5.1 },
    ];

    const drawFrame = () => {
      const w = viewW;
      const h = viewH;
      if (w <= 0 || h <= 0) return;

      const p = pointerRef.current;
      p.x += (p.tx - p.x) * 0.05;
      p.y += (p.ty - p.y) * 0.05;

      ctx.clearRect(0, 0, w, h);

      // Soft zenith dawn wash drifting gently toward cursor
      const gx = w * (0.28 + p.x * 0.44);
      const gy = h * (0.18 + p.y * 0.35);
      const glow = ctx.createRadialGradient(gx, gy, 10, gx, gy, w * 0.72);
      glow.addColorStop(0, excitedRef.current ? "rgba(196, 90, 40, 0.22)" : "rgba(45, 43, 107, 0.14)");
      glow.addColorStop(0.5, "rgba(122, 53, 102, 0.07)");
      glow.addColorStop(1, "rgba(250, 248, 244, 0)");
      ctx.fillStyle = glow;
      ctx.fillRect(0, 0, w, h);

      const centerY = h * 0.51;
      const boost = excitedRef.current ? 1.48 : 1.0;

      for (const s of strands) {
        ctx.beginPath();
        ctx.strokeStyle = s.color;
        ctx.lineWidth = s.width;
        ctx.lineCap = "round";

        const steps = 72;
        for (let i = 0; i <= steps; i++) {
          const t = i / steps;
          const x = t * w;
          // Taper gracefully at the portal walls
          const envelope = Math.sin(t * Math.PI);
          const pointerInfluence = (p.y - 0.5) * 34 * envelope;
          const wave =
            Math.sin(t * Math.PI * 2 * s.freq + phase * s.speed + s.offset) * s.amp * boost +
            Math.cos(t * Math.PI * 3.1 - phase * s.speed * 0.65 + s.offset) * (s.amp * 0.35) * boost;
          const y = centerY + (wave + pointerInfluence) * envelope;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }

      if (!prefersReduced) {
        phase += excitedRef.current ? 0.04 : 0.017;
        rafId = requestAnimationFrame(drawFrame);
      }
    };

    const handleMotionChange = (evt: MediaQueryListEvent) => {
      prefersReduced = evt.matches;
      cancelAnimationFrame(rafId);
      drawFrame();
    };
    motionQuery?.addEventListener?.("change", handleMotionChange);

    drawFrame();

    return () => {
      cancelAnimationFrame(rafId);
      observer?.disconnect();
      motionQuery?.removeEventListener?.("change", handleMotionChange);
    };
  }, []);

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const el = frameRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    pointerRef.current.tx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    pointerRef.current.ty = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
  };

  const handlePointerLeave = () => {
    pointerRef.current.tx = 0.5;
    pointerRef.current.ty = 0.5;
  };

  return (
    <div className="gateway-visual" aria-hidden="true">
      <div
        ref={frameRef}
        className={`gateway-frame${excited ? " is-excited" : ""}`}
        onPointerMove={handlePointerMove}
        onPointerLeave={handlePointerLeave}
      >
        <canvas ref={canvasRef} className="gateway-canvas" />

        <svg className="gateway-svg" viewBox="0 0 400 336" fill="none" aria-hidden="true">
          <defs>
            <linearGradient id="gw-arch-grad" x1="60" y1="30" x2="340" y2="300" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stopColor="#2D2B6B" stopOpacity="0.65" />
              <stop offset="42%" stopColor="#7A3566" stopOpacity="0.52" />
              <stop offset="78%" stopColor="#C45A28" stopOpacity="0.55" />
              <stop offset="100%" stopColor="#D4963B" stopOpacity="0.5" />
            </linearGradient>
            <linearGradient id="gw-core-grad" x1="150" y1="120" x2="250" y2="220" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stopColor="#2D2B6B" />
              <stop offset="100%" stopColor="#653362" />
            </linearGradient>
          </defs>

          {/* Stepped Architectural Gateway Arches (Indian stepwell geometry) */}
          <path
            d="M44 336V170C44 83.8 113.8 14 200 14C286.2 14 356 83.8 356 170V336"
            stroke="url(#gw-arch-grad)"
            strokeWidth="1.25"
            opacity="0.55"
          />
          <path
            d="M78 336V170C78 102.6 132.6 48 200 48C267.4 48 322 102.6 322 170V336"
            stroke="#2D2B6B"
            strokeWidth="1"
            opacity="0.2"
          />
          <path
            d="M112 336V170C112 121.4 151.4 82 200 82C248.6 82 288 121.4 288 170V336"
            stroke="#7A3566"
            strokeWidth="1"
            opacity="0.2"
          />

          {/* Orbiting Concentric Resonance Rings */}
          <g className="gw-orbit-cw">
            <circle
              cx="200"
              cy="170"
              r="116"
              stroke="url(#gw-arch-grad)"
              strokeWidth="1.6"
              strokeDasharray="4 18"
              opacity="0.65"
            />
            <circle cx="200" cy="54" r="4" fill="#2D2B6B" />
            <circle cx="200" cy="286" r="3.5" fill="#C45A28" />
          </g>

          <g className="gw-orbit-ccw">
            <circle
              cx="200"
              cy="170"
              r="84"
              stroke="#7A3566"
              strokeWidth="1.5"
              strokeDasharray="3 14"
              opacity="0.48"
            />
            <circle cx="116" cy="170" r="3.5" fill="#7A3566" />
            <circle cx="284" cy="170" r="3.5" fill="#D4963B" />
          </g>

          {/* Breathing Central Acoustic Medallion */}
          <g className="gw-breathe">
            <circle cx="200" cy="170" r="50" fill="rgba(255, 255, 255, 0.92)" stroke="url(#gw-arch-grad)" strokeWidth="1.5" />
            <circle cx="200" cy="170" r="36" fill="url(#gw-core-grad)" />
            <rect className="brand-wave-bar" x="179" y="160" width="5" height="20" rx="2.5" fill="#FAF8F4" style={{ animationDelay: "0s" }} />
            <rect className="brand-wave-bar" x="188" y="153" width="5" height="34" rx="2.5" fill="#FAF8F4" style={{ animationDelay: "0.2s" }} />
            <rect className="brand-wave-bar" x="197.5" y="147" width="5" height="46" rx="2.5" fill="#FAF8F4" style={{ animationDelay: "0.35s" }} />
            <rect className="brand-wave-bar" x="207" y="153" width="5" height="34" rx="2.5" fill="#FAF8F4" style={{ animationDelay: "0.5s" }} />
            <rect className="brand-wave-bar" x="216" y="160" width="5" height="20" rx="2.5" fill="#FAF8F4" style={{ animationDelay: "0.65s" }} />
          </g>
        </svg>

        <div className="gateway-caption">
          <span className="status-dot" style={{ color: "var(--accent-terracotta-warm)" }} />
          <span>{caption}</span>
        </div>
      </div>
    </div>
  );
}
