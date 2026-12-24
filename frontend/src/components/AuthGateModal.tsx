import { useEffect, useRef, useState } from "react";

interface AuthGateModalProps {
  open: boolean;
  initialKey: string;
  errorMessage?: string | null;
  onSave: (key: string) => void;
  onClose: () => void;
}

export function AuthGateModal({
  open,
  initialKey,
  errorMessage,
  onSave,
  onClose,
}: AuthGateModalProps) {
  const [draft, setDraft] = useState(initialKey);
  const dialogRef = useRef<HTMLDivElement>(null);
  const prevFocusRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (open) {
      setDraft(initialKey);
      prevFocusRef.current = document.activeElement as HTMLElement | null;
    } else if (prevFocusRef.current) {
      prevFocusRef.current.focus();
      prevFocusRef.current = null;
    }
  }, [open, initialKey]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
        return;
      }
      if (e.key !== "Tab") return;
      const root = dialogRef.current;
      if (!root) return;
      const focusables = Array.from(
        root.querySelectorAll<HTMLElement>(
          'button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'
        )
      );
      if (!focusables.length) return;
      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      const active = document.activeElement as HTMLElement | null;
      if (e.shiftKey) {
        if (active === first || !root.contains(active)) {
          e.preventDefault();
          last.focus();
        }
      } else if (active === last || !root.contains(active)) {
        e.preventDefault();
        first.focus();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="auth-modal-title"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="modal-card" ref={dialogRef}>
        <h2 id="auth-modal-title" className="panel-title" style={{ marginBottom: 6 }}>
          Connect workspace key
        </h2>
        <p className="panel-desc" style={{ marginBottom: 18 }}>
          Enter your VaaniFlow API key (<span style={{ fontFamily: "var(--font-mono)" }}>X-API-Key</span>) to access jobs, voices, models, and live stream updates. Stored only in this browser.
        </p>

        {errorMessage ? (
          <div className="banner banner--error" role="alert" style={{ marginTop: 0, marginBottom: 14 }}>
            <span>{errorMessage}</span>
          </div>
        ) : null}

        <form
          onSubmit={(e) => {
            e.preventDefault();
            onSave(draft.trim());
          }}
        >
          <div className="field" style={{ marginBottom: 18 }}>
            <label htmlFor="workspaceApiKey" className="field-label">
              API key
            </label>
            <input
              id="workspaceApiKey"
              type="password"
              className="input"
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              placeholder="Paste X-API-Key token"
              autoComplete="new-password"
              autoFocus
            />
          </div>

          <div style={{ display: "flex", gap: 10, justifyContent: "flex-end" }}>
            <button type="button" className="btn btn-secondary" onClick={onClose}>
              Cancel
            </button>
            <button type="submit" className="btn btn-teal">
              Save and connect
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
