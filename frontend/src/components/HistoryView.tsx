import { useCallback, useEffect, useState } from "react";
import { cancelJob, fetchJobs, fetchStats } from "../api/client";
import type { JobResponse, JobStatus, StatsResponse } from "../types/api";

interface HistoryViewProps {
  apiKey: string;
  refreshTick: number;
  onOpenWorkbench: (jobId: string) => void;
  onAuthError: (msg: string) => void;
}

const PAGE_SIZE = 20;

type FilterKey = "" | "queued" | "active" | "completed" | "failed" | "cancelled";

const FILTER_STATUSES: Array<{ value: FilterKey; label: string }> = [
  { value: "", label: "All" },
  { value: "queued", label: "Queued" },
  { value: "active", label: "Running" },
  { value: "completed", label: "Completed" },
  { value: "failed", label: "Failed" },
  { value: "cancelled", label: "Cancelled" },
];

export function HistoryView({
  apiKey,
  refreshTick,
  onOpenWorkbench,
  onAuthError,
}: HistoryViewProps) {
  const [jobs, setJobs] = useState<JobResponse[]>([]);
  const [stats, setStats] = useState<StatsResponse | null>(null);
  const [statusFilter, setStatusFilter] = useState<FilterKey>("");
  const [pageIndex, setPageIndex] = useState(0);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    if (!apiKey.trim()) return;
    try {
      const [list, snap] = await Promise.all([
        fetchJobs(apiKey, {
          limit: PAGE_SIZE,
          offset: pageIndex * PAGE_SIZE,
          active_only: statusFilter === "active",
          status: statusFilter && statusFilter !== "active" ? (statusFilter as JobStatus) : "",
        }),
        fetchStats(apiKey),
      ]);
      setJobs(list);
      setStats(snap);
      setError(null);
    } catch (err) {
      if ((err as { status?: number })?.status === 401) {
        onAuthError("API key required to view job history and cost metrics.");
      }
      setError(err instanceof Error ? err.message : "Could not load history.");
    }
  }, [apiKey, statusFilter, pageIndex, onAuthError]);

  useEffect(() => {
    void load();
  }, [load, refreshTick]);

  const handleCancel = async (jobId: string) => {
    try {
      await cancelJob(apiKey, jobId);
      void load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Cancel failed.");
    }
  };

  if (!apiKey.trim()) {
    return (
      <div className="panel view-aperture" style={{ textAlign: "center", padding: "48px 24px" }}>
        <h1 className="panel-title">Connect your workspace</h1>
        <p className="panel-desc" style={{ marginTop: 8 }}>
          Provide your API key to view durable job history and persisted cache/cost savings.
        </p>
      </div>
    );
  }

  const hitRate = stats?.cost_optimization.cache_hit_rate_pct ?? 0;
  const ringCircumference = 2 * Math.PI * 30;
  const ringOffset = ringCircumference * (1 - Math.max(0, Math.min(100, hitRate)) / 100);

  return (
    <div className="view-aperture">
      <div className="workbench-toolbar">
        <div>
          <h1 className="panel-title" style={{ fontSize: 24 }}>
            History &amp; cost dashboard
          </h1>
          <p className="panel-desc">
            Durable job queue backed by SQLite WAL / PostgreSQL and persisted cost events
          </p>
        </div>
        <button type="button" className="btn btn-secondary btn-sm" onClick={() => void load()}>
          Refresh
        </button>
      </div>

      {error ? (
        <div className="banner banner--error" role="alert" style={{ marginTop: 0, marginBottom: 16 }}>
          <span>{error}</span>
        </div>
      ) : null}

      {/* Cost & Cache Metrics */}
      {stats ? (
        <section className="metrics-grid" aria-label="Cost optimization metrics">
          <div className="metric-card" style={{ display: "flex", alignItems: "center", gap: 16 }}>
            <svg width="74" height="74" viewBox="0 0 74 74" aria-hidden="true" style={{ flexShrink: 0 }}>
              <circle cx="37" cy="37" r="30" fill="none" stroke="var(--bg-tint)" strokeWidth="7" />
              <circle
                cx="37"
                cy="37"
                r="30"
                fill="none"
                stroke="var(--accent-teal)"
                strokeWidth="7"
                strokeLinecap="round"
                strokeDasharray={ringCircumference}
                strokeDashoffset={ringOffset}
                transform="rotate(-90 37 37)"
                style={{ transition: "stroke-dashoffset 0.7s var(--ease-silk)" }}
              />
              <text x="37" y="42" textAnchor="middle" fontSize="14" fontWeight="700" fill="var(--ink-primary)">
                {Math.round(hitRate)}%
              </text>
            </svg>
            <div>
              <div className="metric-label">Cache hit rate</div>
              <div className="sr-only">{Math.round(hitRate)}%</div>
              <div className="metric-sub">
                {stats.cost_optimization.translation_api_calls_avoided_via_cache} calls saved
              </div>
            </div>
          </div>

          <div className="metric-card">
            <div className="metric-label">Estimated savings</div>
            <div className="metric-value" style={{ color: "var(--accent-teal)" }}>
              ${stats.cost_optimization.estimated_translation_savings_usd.toFixed(4)}
            </div>
            <div className="metric-sub">Translation cache reuse</div>
          </div>

          <div className="metric-card">
            <div className="metric-label">Completed jobs</div>
            <div className="metric-value">{stats.operations.total_jobs_completed}</div>
            <div className="metric-sub">
              {stats.operations.total_segments_processed} segments processed
            </div>
          </div>

          <div className="metric-card">
            <div className="metric-label">Translation spend</div>
            <div className="metric-value">
              ${stats.cost_optimization.estimated_translation_spent_usd.toFixed(4)}
            </div>
            <div className="metric-sub">
              {stats.cost_optimization.translation_api_calls_made} billed API calls
            </div>
          </div>
        </section>
      ) : null}

      <section className="panel">
        <div className="panel-header" style={{ marginBottom: 14 }}>
          <h2 className="panel-title">Recent jobs</h2>
          <div className="stem-pills" role="group" aria-label="Filter jobs by status">
            {FILTER_STATUSES.map((opt) => (
              <button
                key={opt.label}
                type="button"
                aria-pressed={statusFilter === opt.value}
                className={`stem-pill${statusFilter === opt.value ? " is-active" : ""}`}
                onClick={() => {
                  setStatusFilter(opt.value);
                  setPageIndex(0);
                }}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        {jobs.length === 0 ? (
          <p className="panel-desc" style={{ textAlign: "center", padding: "28px 0" }}>
            No matching dubbing jobs found.
          </p>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Job</th>
                  <th>Languages</th>
                  <th>Engine</th>
                  <th>Status</th>
                  <th>Progress</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {jobs.map((job) => {
                  const isActive = !["completed", "failed", "cancelled"].includes(job.status);
                  const badgeClass =
                    job.status === "completed"
                      ? "qc-badge qc-badge--pass"
                      : job.status === "failed" || job.status === "cancelled"
                        ? "qc-badge qc-badge--warn"
                        : "speaker-tag";
                  return (
                    <tr key={job.job_id}>
                      <td className="timecode">{job.job_id.slice(0, 8)}</td>
                      <td>
                        {job.source_language ?? "auto"} → {job.target_language ?? "?"}
                      </td>
                      <td>{job.tts_provider ?? "—"}</td>
                      <td>
                        <span className={badgeClass} title={job.error || job.current_stage || undefined}>
                          {job.status}
                        </span>
                        {job.current_stage && job.current_stage !== job.status ? (
                          <div style={{ fontSize: 11.5, color: "var(--ink-muted)", marginTop: 2 }}>
                            {job.current_stage}
                          </div>
                        ) : null}
                      </td>
                      <td className="timecode">{Math.round(job.progress_pct)}%</td>
                      <td>
                        <div style={{ display: "flex", gap: 6 }}>
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            onClick={() => onOpenWorkbench(job.job_id)}
                          >
                            Workbench
                          </button>
                          {isActive ? (
                            <button
                              type="button"
                              className="btn btn-danger btn-sm"
                              disabled={job.status === "cancelling"}
                              onClick={() => void handleCancel(job.job_id)}
                            >
                              {job.status === "cancelling" ? "Cancelling..." : "Cancel"}
                            </button>
                          ) : null}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}

        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 14, gap: 10 }}>
          <span className="timecode">Page {pageIndex + 1}</span>
          <div style={{ display: "flex", gap: 8 }}>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={pageIndex === 0}
              onClick={() => setPageIndex((p) => Math.max(0, p - 1))}
            >
              Previous
            </button>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={jobs.length < PAGE_SIZE}
              onClick={() => setPageIndex((p) => p + 1)}
            >
              Next
            </button>
          </div>
        </div>
      </section>
    </div>
  );
}
