interface BrandMarkProps {
  size?: number;
}

/**
 * Unified VaaniFlow concentric soundwave emblem harmonized to the warm alabaster
 * & sovereign indigo/lotus/terracotta studio identity (matching assets/logo.svg motif).
 */
export function BrandMark({ size = 38 }: BrandMarkProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 64 64"
      fill="none"
      aria-hidden="true"
      style={{ flexShrink: 0 }}
    >
      <defs>
        <linearGradient id="vf-mark-ring" x1="6" y1="6" x2="58" y2="58" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#2D2B6B" />
          <stop offset="48%" stopColor="#7A3566" />
          <stop offset="82%" stopColor="#C45A28" />
          <stop offset="100%" stopColor="#D4963B" />
        </linearGradient>
        <linearGradient id="vf-mark-core" x1="16" y1="16" x2="48" y2="48" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#2D2B6B" />
          <stop offset="100%" stopColor="#434092" />
        </linearGradient>
      </defs>

      <circle
        cx="32"
        cy="32"
        r="28.5"
        stroke="url(#vf-mark-ring)"
        strokeWidth="2.4"
        strokeDasharray="6 6"
        opacity="0.72"
      />
      <circle cx="32" cy="32" r="22.5" stroke="#2D2B6B" strokeWidth="1.2" opacity="0.2" />
      <circle cx="32" cy="32" r="19" fill="url(#vf-mark-core)" />

      {/* Pulsing soundwave bars matching VaaniFlow emblem */}
      <rect className="brand-wave-bar" x="21" y="27" width="3" height="10" rx="1.5" fill="#FAF8F4" style={{ animationDelay: "0s" }} />
      <rect className="brand-wave-bar" x="26" y="23" width="3" height="18" rx="1.5" fill="#FAF8F4" style={{ animationDelay: "0.18s" }} />
      <rect className="brand-wave-bar" x="30.5" y="19" width="3" height="26" rx="1.5" fill="#FAF8F4" style={{ animationDelay: "0.32s" }} />
      <rect className="brand-wave-bar" x="35" y="23" width="3" height="18" rx="1.5" fill="#FAF8F4" style={{ animationDelay: "0.45s" }} />
      <rect className="brand-wave-bar" x="40" y="27" width="3" height="10" rx="1.5" fill="#FAF8F4" style={{ animationDelay: "0.6s" }} />
    </svg>
  );
}
