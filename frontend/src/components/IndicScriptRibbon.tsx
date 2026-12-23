import { useEffect, useState } from "react";

const SCRIPT_SHOWCASE = [
  { code: "hi", native: "हिन्दी", label: "Hindi" },
  { code: "ta", native: "தமிழ்", label: "Tamil" },
  { code: "bn", native: "বাংলা", label: "Bengali" },
  { code: "te", native: "తెలుగు", label: "Telugu" },
  { code: "mr", native: "मराठी", label: "Marathi" },
  { code: "gu", native: "ગુજરાતી", label: "Gujarati" },
  { code: "kn", native: "ಕನ್ನಡ", label: "Kannada" },
  { code: "ml", native: "മലയാളം", label: "Malayalam" },
  { code: "pa", native: "ਪੰਜਾਬੀ", label: "Punjabi" },
  { code: "or", native: "ଓଡ଼ିଆ", label: "Odia" },
  { code: "en", native: "English", label: "English" },
];

export function IndicScriptRibbon() {
  const [index, setIndex] = useState(0);

  useEffect(() => {
    const prefersReduced =
      typeof window !== "undefined" &&
      window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    if (prefersReduced) return;

    const timer = window.setInterval(() => {
      setIndex((prev) => (prev + 1) % SCRIPT_SHOWCASE.length);
    }, 2600);
    return () => window.clearInterval(timer);
  }, []);

  const active = SCRIPT_SHOWCASE[index];

  return (
    <div className="script-morph-bar" aria-live="polite">
      <span className="script-badge-dot" aria-hidden="true">
        {active.code.toUpperCase()}
      </span>
      <div className="script-window">
        <span key={active.code} className="script-morph-active">
          <span className="script-morph-native">{active.native}</span>
          <span className="script-morph-english">{active.label}</span>
        </span>
      </div>
    </div>
  );
}
