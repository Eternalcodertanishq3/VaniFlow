import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import {
  ApiError,
  fetchRuntimeConfig,
  getStoredApiKey,
  loadTauriSidecarConfig,
  setStoredApiKey,
} from "./api/client";
import type { RuntimeConfig, ViewKey } from "./types/api";
import { AuthGateModal } from "./components/AuthGateModal";
import { BrandMark } from "./components/BrandMark";
import { HistoryView } from "./components/HistoryView";
import { ModelsView } from "./components/ModelsView";
import { StudioView } from "./components/StudioView";
import { WorkbenchView } from "./components/WorkbenchView";

const NAV_ITEMS: { key: ViewKey; label: string }[] = [
  { key: "studio", label: "Studio" },
  { key: "workbench", label: "Workbench" },
  { key: "models", label: "Models & System" },
  { key: "history", label: "History & Costs" },
];

export function App() {
  const [view, setView] = useState<ViewKey>("studio");
  const [apiKey, setApiKey] = useState<string>(() => getStoredApiKey());
  const [config, setConfig] = useState<RuntimeConfig | null>(null);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [refreshTick, setRefreshTick] = useState(0);

  const [authModalOpen, setAuthModalOpen] = useState(false);
  const [authError, setAuthError] = useState<string | null>(null);
  const [desktopReady, setDesktopReady] = useState(false);

  useEffect(() => {
    let active = true;
    void loadTauriSidecarConfig().then((sidecarCfg) => {
      if (!active) return;
      if (sidecarCfg) {
        if (sidecarCfg.apiKey) {
          setApiKey(sidecarCfg.apiKey);
        }
        if (sidecarCfg.status.startsWith("error:")) {
          setAuthError(`Desktop sidecar failed to start: ${sidecarCfg.status}`);
          setAuthModalOpen(true);
        }
      }
      setDesktopReady(true);
    });
    return () => {
      active = false;
    };
  }, []);

  const railRef = useRef<HTMLDivElement>(null);
  const tabRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const [thumbStyle, setThumbStyle] = useState<{ left: number; width: number }>({
    left: 4,
    width: 72,
  });

  const measureThumb = useCallback(() => {
    const rail = railRef.current;
    const activeBtn = tabRefs.current[view];
    if (!rail || !activeBtn) return;
    setThumbStyle({
      left: activeBtn.offsetLeft,
      width: activeBtn.offsetWidth,
    });
  }, [view]);

  useLayoutEffect(() => {
    measureThumb();
    const rail = railRef.current;
    const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(measureThumb) : null;
    if (rail && ro) ro.observe(rail);
    window.addEventListener("resize", measureThumb);
    return () => {
      ro?.disconnect();
      window.removeEventListener("resize", measureThumb);
    };
  }, [measureThumb]);

  const loadConfig = useCallback(async (key: string) => {
    if (!key.trim()) {
      setConfig(null);
      return;
    }
    try {
      const cfg = await fetchRuntimeConfig(key);
      setConfig(cfg);
      setAuthError(null);
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        setAuthError("Invalid or expired API key.");
        setAuthModalOpen(true);
      }
      setConfig(null);
    }
  }, []);

  useEffect(() => {
    if (!desktopReady) return;
    void loadConfig(apiKey);
  }, [apiKey, desktopReady, loadConfig]);

  const handleAuthError = useCallback((msg: string) => {
    setAuthError(msg);
    setAuthModalOpen(true);
  }, []);

  const handleSaveApiKey = (nextKey: string) => {
    setStoredApiKey(nextKey);
    setApiKey(nextKey);
    setAuthError(null);
    setAuthModalOpen(false);
  };

  const handleOpenWorkbench = useCallback((jobId: string) => {
    setSelectedJobId(jobId);
    setView("workbench");
  }, []);

  const handleSwitchView = (nextView: ViewKey) => {
    const doc = document as Document & {
      startViewTransition?: (cb: () => void) => void;
    };
    const prefersReduced =
      typeof window !== "undefined" &&
      window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    if (!prefersReduced && typeof doc.startViewTransition === "function") {
      doc.startViewTransition(() => setView(nextView));
    } else {
      setView(nextView);
    }
  };

  return (
    <>
      <a href="#main-content" className="skip-link">
        Skip to main content
      </a>

      {/* Warm sandstone ambient caustic washes (subtle, organic, zero neon) */}
      <div className="ambient-field" aria-hidden="true">
        <div className="ambient-blob ambient-blob--indigo" />
        <div className="ambient-blob ambient-blob--terracotta" />
        <div className="ambient-blob ambient-blob--teal" />
      </div>

      <div className="app-shell">
        <header className="masthead">
          <div className="masthead-inner">
            <button
              type="button"
              className="brand-lockup"
              onClick={() => handleSwitchView("studio")}
            >
              <BrandMark size={38} />
              <span>
                <span className="brand-title" style={{ display: "block" }}>
                  vaaniflow
                </span>
                <span className="brand-subtitle" style={{ display: "block" }}>
                  Indic dubbing workstation
                </span>
              </span>
              <span className="sr-only"> — go to Studio home</span>
            </button>

            <nav className="nav-rail" ref={railRef} aria-label="Workspace navigation">
              <span
                className="nav-thumb"
                aria-hidden="true"
                style={{
                  transform: `translate3d(${thumbStyle.left}px, 0, 0)`,
                  width: `${thumbStyle.width}px`,
                }}
              />
              {NAV_ITEMS.map((item) => (
                <button
                  key={item.key}
                  ref={(el) => {
                    tabRefs.current[item.key] = el;
                  }}
                  type="button"
                  className={`nav-tab${view === item.key ? " is-active" : ""}`}
                  aria-current={view === item.key ? "page" : undefined}
                  onClick={() => handleSwitchView(item.key)}
                >
                  {item.label}
                </button>
              ))}
            </nav>

            <div className="header-actions">
              <span
                className={`status-chip${
                  config?.offline_mode ? " status-chip--offline" : " status-chip--online"
                }`}
                title="Execution posture"
              >
                <span className="status-dot" aria-hidden="true" />
                {config
                  ? `${config.offline_mode ? "Offline" : "Hybrid"} · ${config.hardware_tier}`
                  : "Not connected"}
              </span>

              <button
                type="button"
                className={`status-chip${apiKey ? "" : " status-chip--warn"}`}
                onClick={() => {
                  setAuthError(null);
                  setAuthModalOpen(true);
                }}
              >
                {apiKey ? "API key set" : "Connect key"}
              </button>
            </div>
          </div>
        </header>

        <main id="main-content" className="workspace-main">
          {view === "studio" ? (
            <StudioView
              apiKey={apiKey}
              config={config}
              onAuthError={handleAuthError}
              onOpenWorkbench={handleOpenWorkbench}
              onJobCreated={() => setRefreshTick((t) => t + 1)}
            />
          ) : null}

          {view === "workbench" ? (
            <WorkbenchView
              apiKey={apiKey}
              selectedJobId={selectedJobId}
              maxCharsPerLine={config?.subtitle_max_chars_per_line ?? 42}
              onSelectJob={setSelectedJobId}
              onAuthError={handleAuthError}
            />
          ) : null}

          {view === "models" ? (
            <ModelsView
              apiKey={apiKey}
              isAdmin={Boolean(config?.is_admin)}
              onAuthError={handleAuthError}
            />
          ) : null}

          {view === "history" ? (
            <HistoryView
              apiKey={apiKey}
              refreshTick={refreshTick}
              onOpenWorkbench={handleOpenWorkbench}
              onAuthError={handleAuthError}
            />
          ) : null}
        </main>

        <footer className="studio-footer">
          <span>VaaniFlow v{config?.version ?? "2.0.0"} — Sovereign local-first dubbing studio</span>
          <span>
            {config?.indic_language_count ?? 10} Indian languages + English · Zero external CDN assets
          </span>
        </footer>
      </div>

      <AuthGateModal
        open={authModalOpen}
        initialKey={apiKey}
        errorMessage={authError}
        onSave={handleSaveApiKey}
        onClose={() => setAuthModalOpen(false)}
      />
    </>
  );
}
export default App;
