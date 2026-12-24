"""
Build helper for freezing the VaaniFlow Python sidecar (`vaaniflow/sidecar.py`)
into a platform-tagged binary suitable for Tauri v2 bundling (`externalBin`).

Usage:
    python scripts/build_sidecar.py [--dry-run]
"""

from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN_DIR = ROOT / "desktop-tauri" / "src-tauri" / "binaries"


def detect_rust_target_triple() -> str:
    """Detect the host target triple via `rustc -vV`, with sensible OS/arch fallback."""
    rustc = shutil.which("rustc")
    if rustc:
        proc = subprocess.run([rustc, "-vV"], capture_output=True, text=True, check=False)
        for line in proc.stdout.splitlines():
            if line.startswith("host:"):
                return line.split(":", 1)[1].strip()
    machine = platform.machine().lower()
    if sys.platform == "win32":
        arch = "aarch64" if "arm" in machine else "x86_64"
        return f"{arch}-pc-windows-msvc"
    if sys.platform == "darwin":
        arch = "aarch64" if "arm" in machine else "x86_64"
        return f"{arch}-apple-darwin"
    arch = "aarch64" if "arm" in machine or "aarch64" in machine else "x86_64"
    return f"{arch}-unknown-linux-gnu"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Tauri sidecar binary via PyInstaller.")
    parser.add_argument("--dry-run", action="store_true", help="Print build command without executing.")
    args = parser.parse_args(argv)

    triple = detect_rust_target_triple()
    ext = ".exe" if sys.platform == "win32" else ""
    out_name = f"vaaniflow-sidecar-{triple}{ext}"
    BIN_DIR.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--onefile",
        "--name",
        f"vaaniflow-sidecar-{triple}",
        "--distpath",
        str(BIN_DIR),
        "--workpath",
        str(ROOT / "build" / "sidecar-work"),
        "--specpath",
        str(ROOT / "build" / "sidecar-spec"),
        "--add-data",
        f"{ROOT / 'models' / 'manifest.json'}{';' if sys.platform == 'win32' else ':'}models",
        str(ROOT / "vaaniflow" / "sidecar.py"),
    ]

    if args.dry_run:
        print("DRY_RUN target:", triple)
        print("DRY_RUN output:", BIN_DIR / out_name)
        print("DRY_RUN cmd:", " ".join(cmd))
        return 0

    if shutil.which("pyinstaller") is None:
        try:
            import PyInstaller  # noqa: F401
        except ImportError:
            print(
                "PyInstaller is not installed. Install with: pip install pyinstaller",
                file=sys.stderr,
            )
            return 2

    result = subprocess.run(cmd, cwd=str(ROOT), check=False)
    if result.returncode == 0:
        print(f"Built sidecar binary: {BIN_DIR / out_name}")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
