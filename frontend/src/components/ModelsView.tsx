import { useCallback, useEffect, useRef, useState } from "react";
import {
  fetchModelPullStatus,
  fetchModelsStatus,
  fetchReadiness,
  formatBytes,
  startModelPull,
} from "../api/client";
import type { ModelsStatusResponse, PullTaskRecord, ReadinessResponse } from "../types/api";

interface ModelsViewProps {
  apiKey: string;
  isAdmin: boolean;
  onAuthError: (msg: string) => void;
}

export function ModelsView({ apiKey, isAdmin, onAuthError }: ModelsViewProps) {
  const [modelsStatus, setModelsStatus] = useState<ModelsStatusResponse | null>(null);
  const [readiness, setReadiness] = useState<ReadinessResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [pullingId, setPullingId] = useState<string | null>(null);
  const [activePull, setActivePull] = useState<PullTaskRecord | null>(null);
  const pollTimerRef = useRef<number | null>(null);

  const [modelsLoading, setModelsLoading] = useState(false);

  useEffect(() => {
    return () => {
      if (pollTimerRef.current !== null) window.clearInterval(pollTimerRef.current);
    };
  }, []);

  const load = useCallback(async () => {
    if (!apiKey.trim()) return;
    setModelsLoading(true);
    setError(null);
    // Fetch independently so fast /models/status renders immediately without waiting on /health/ready
    fetchModelsStatus(apiKey)
      .then((m) => {
        setModelsStatus(m);
      })
      .catch((err) => {
        if ((err as { status?: number })?.status === 401) {
          onAuthError("API key required to inspect hardware and models.");
        }
        setError(err instanceof Error ? err.message : "Could not load models status.");
      })
      .finally(() => {
        setModelsLoading(false);
      });

    fetchReadiness(apiKey)
      .then((r) => {
        setReadiness(r);
      })
      .catch(() => {
        // Readiness probe failure should not block model manifest display
      });
  }, [apiKey, onAuthError]);

  useEffect(() => {
    void load();
  }, [load]);

  const handlePull = async (modelId?: string) => {
    setPullingId(modelId ?? "__tier__");
    setError(null);
    setMessage(null);
    try {
      const record = await startModelPull(
        apiKey,
        modelId ? { model_ids: [modelId] } : { tier: modelsStatus?.hardware.tier }
      );
      setActivePull(record);
      setMessage(`Queued model pull (${record.pull_id.slice(0, 8)}): ${record.status}.`);
      if (pollTimerRef.current !== null) window.clearInterval(pollTimerRef.current);
      pollTimerRef.current = window.setInterval(() => {
        fetchModelPullStatus(apiKey, record.pull_id)
          .then((latest) => {
            setActivePull(latest);
            if (latest.status === "completed") {
              if (pollTimerRef.current !== null) window.clearInterval(pollTimerRef.current);
              pollTimerRef.current = null;
              setMessage(`Model pull ${latest.pull_id.slice(0, 8)} completed (${latest.pulled_count} pack(s)).`);
              void load();
            } else if (latest.status === "failed") {
              if (pollTimerRef.current !== null) window.clearInterval(pollTimerRef.current);
              pollTimerRef.current = null;
              setError(`Model pull failed: ${latest.error ?? "unknown error"}`);
              void load();
            } else {
              setMessage(`Model pull ${latest.pull_id.slice(0, 8)}: ${latest.status}...`);
            }
          })
          .catch(() => {
            if (pollTimerRef.current !== null) window.clearInterval(pollTimerRef.current);
            pollTimerRef.current = null;
          });
      }, 2000);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Model pull failed.");
    } finally {
      setPullingId(null);
    }
  };

  if (!apiKey.trim()) {
    return (
      <div className="panel view-aperture" style={{ textAlign: "center", padding: "48px 24px" }}>
        <h1 className="panel-title">Connect your workspace</h1>
        <p className="panel-desc" style={{ marginTop: 8 }}>
          Provide your API key to inspect hardware tiering, readiness checks, and pinned offline models.
        </p>
      </div>
    );
  }

  const hw = modelsStatus?.hardware;

  return (
    <div className="view-aperture">
      <div className="workbench-toolbar">
        <div>
          <h1 className="panel-title" style={{ fontSize: 24 }}>
            Models &amp; hardware runtime
          </h1>
          <p className="panel-desc">
            Pinned commercial-safe local AI manifest, SHA-256 verification lock, and readiness checks
          </p>
        </div>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <button type="button" className="btn btn-secondary btn-sm" onClick={() => void load()}>
            Refresh
          </button>
          <button
            type="button"
            className="btn btn-teal btn-sm"
            disabled={Boolean(modelsStatus?.offline_mode || !isAdmin || pullingId)}
            title={
              modelsStatus?.offline_mode
                ? "Disabled while OFFLINE_MODE=true"
                : !isAdmin
                  ? "Admin privileges required to pull models"
                  : "Pull recommended pack for detected tier"
            }
            onClick={() => void handlePull()}
          >
            Pull tier pack
          </button>
        </div>
      </div>

      {error ? (
        <div className="banner banner--error" role="alert" style={{ marginBottom: 16, marginTop: 0 }}>
          <span>{error}</span>
        </div>
      ) : null}
      {message ? (
        <div className="banner banner--success" role="status" style={{ marginBottom: 16, marginTop: 0 }}>
          <span>{message}</span>
        </div>
      ) : null}

      {modelsLoading && !modelsStatus ? (
        <div className="panel" role="status" aria-live="polite" style={{ textAlign: "center", padding: 36, marginBottom: 16 }}>
          Inspecting hardware profile and offline model manifest...
        </div>
      ) : null}

      {hw ? (
        <section className="metrics-grid" aria-label="Hardware profile">
          <div className="metric-card">
            <div className="metric-label">Detected tier</div>
            <div className="metric-value" style={{ textTransform: "uppercase" }}>
              {hw.tier}
            </div>
            <div className="metric-sub">
              {hw.gpu_backend.toUpperCase()} · {hw.cpu_count} CPU cores
            </div>
          </div>
          <div className="metric-card">
            <div className="metric-label">System RAM</div>
            <div className="metric-value">{hw.ram_gb.toFixed(1)} GB</div>
            <div className="metric-sub">Host memory available</div>
          </div>
          <div className="metric-card">
            <div className="metric-label">GPU VRAM budget</div>
            <div className="metric-value">{hw.effective_vram_budget_gb.toFixed(1)} GB</div>
            <div className="metric-sub">Detected: {hw.vram_gb.toFixed(1)} GB</div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Local models ready</div>
            <div className="metric-value">
              {modelsStatus?.installed_count ?? 0}/{modelsStatus?.total_models ?? 0}
            </div>
            <div className="metric-sub">Free disk: {hw.free_disk_gb.toFixed(1)} GB</div>
          </div>
        </section>
      ) : null}

      {/* Readiness Checks */}
      {readiness ? (
        <section className="panel" style={{ marginBottom: 22 }}>
          <div className="panel-header" style={{ marginBottom: 14 }}>
            <div>
              <h2 className="panel-title">System readiness</h2>
              <p className="panel-desc">Live probe from /health/ready</p>
            </div>
            <span className={readiness.status === "ready" ? "qc-badge qc-badge--pass" : "qc-badge qc-badge--warn"}>
              {readiness.status.toUpperCase()}
            </span>
          </div>
          <div className="models-grid">
            {Object.entries(readiness.checks).map(([key, item]) => (
              <div key={key} style={{ padding: 14, borderRadius: "var(--radius-sm)", background: "var(--bg-subtle)" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
                  <strong style={{ fontSize: 13.5, textTransform: "capitalize" }}>{key.replace("_", " ")}</strong>
                  <span className={item.available ? "qc-badge qc-badge--pass" : "qc-badge qc-badge--warn"}>
                    {item.available ? "Ready" : "Missing"}
                  </span>
                </div>
                <p style={{ margin: 0, fontSize: 12.5, color: "var(--ink-muted)" }}>{item.note}</p>
              </div>
            ))}
          </div>
        </section>
      ) : null}

      {/* Manifest Models Grid */}
      <section aria-label="Pinned model manifest">
        <h2 className="sr-only">Pinned model manifest</h2>
        <div className="models-grid">
          {(modelsStatus?.models ?? []).map((m) => (
            <article key={m.id} className="model-card">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 8 }}>
                <div>
                  <h3 className="panel-title" style={{ fontSize: 15.5 }}>{m.id}</h3>
                  <p className="panel-desc" style={{ fontSize: 12 }}>{m.role.toUpperCase()} · {m.format} · {formatBytes(m.total_bytes)}</p>
                </div>
                <span className={m.installed ? "qc-badge qc-badge--pass" : "qc-badge qc-badge--neutral"}>
                  {m.installed ? (m.verified_in_lock ? "Verified" : "Present") : "Not cached"}
                </span>
              </div>

              <div className="model-badges">
                <span className="qc-badge qc-badge--neutral">{m.license_spdx}</span>
                {m.commercial_safe ? <span className="qc-badge qc-badge--pass">Commercial-safe</span> : null}
                {m.recommended_for_tier ? <span className="speaker-tag">Tier match</span> : null}
                {m.gated ? <span className="qc-badge qc-badge--warn">HF gated</span> : null}
              </div>

              <p style={{ margin: 0, fontSize: 12, color: "var(--ink-muted)" }}>
                Languages: {m.languages.join(", ")} · Revision: <span className="timecode">{m.revision.slice(0, 10)}</span>
              </p>

              <div className="gauge-track" aria-hidden="true">
                <div
                  className="gauge-fill"
                  style={{ width: `${m.file_count ? Math.round((m.installed_files / m.file_count) * 100) : 0}%` }}
                />
              </div>

              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span style={{ fontSize: 12, color: "var(--ink-muted)" }}>
                  {m.installed_files}/{m.file_count} files cached
                </span>
                {!m.installed ? (
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    disabled={Boolean(modelsStatus?.offline_mode || !isAdmin || pullingId)}
                    onClick={() => void handlePull(m.id)}
                  >
                    {pullingId === m.id ? "Queuing..." : "Pull model"}
                  </button>
                ) : null}
              </div>
            </article>
          ))}
        </div>
      </section>

      {(activePull || (modelsStatus?.recent_pulls && modelsStatus.recent_pulls.length > 0)) ? (
        <section className="panel" style={{ marginTop: 22 }}>
          <h2 className="panel-title" style={{ marginBottom: 12 }}>Recent model pull tasks</h2>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Task</th>
                  <th>Target</th>
                  <th>Status</th>
                  <th>Packs</th>
                  <th>Note</th>
                </tr>
              </thead>
              <tbody>
                {[
                  ...(activePull ? [activePull] : []),
                  ...((modelsStatus?.recent_pulls ?? []).filter((r) => r.pull_id !== activePull?.pull_id)),
                ].map((r) => (
                  <tr key={r.pull_id}>
                    <td className="timecode">{r.pull_id.slice(0, 8)}</td>
                    <td>{r.model_ids?.length ? r.model_ids.join(", ") : r.tier}</td>
                    <td>
                      <span
                        className={
                          r.status === "completed"
                            ? "qc-badge qc-badge--pass"
                            : r.status === "failed"
                              ? "qc-badge qc-badge--warn"
                              : "speaker-tag"
                        }
                      >
                        {r.status}
                      </span>
                    </td>
                    <td className="timecode">{r.pulled_count}</td>
                    <td style={{ fontSize: 12.5, color: "var(--ink-muted)" }}>{r.error || "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      ) : null}
    </div>
  );
}
