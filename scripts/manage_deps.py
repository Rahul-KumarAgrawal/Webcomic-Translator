#!/usr/bin/env python3
"""
Modular dependency manager for the CBZ Translator / Webcomic #7 project.

Keeps CUDA-sensitive packages (PyTorch cu126, PaddlePaddle cu118, onnxruntime-gpu,
numpy 1.26.x, protobuf 3.20.x) isolated and ABI-pinned while letting translators,
VLM OCR, PP-OCRv5, extra OCRs, or core UI packages be checked and upgraded cleanly.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


ROOT_DIR = Path(__file__).resolve().parent.parent
REQ_DIR = ROOT_DIR / "requirements"
CONSTRAINTS_FILE = REQ_DIR / "constraints.txt"

MODULES: Dict[str, str] = {
    "core": "Core Web UI, CBZ archive, rendering, and CV utilities",
    "ml-cuda": "PyTorch CUDA 12.6, detection, and inpainting engines",
    "ocr-ppocr": "PP-OCRv5 (RapidOCR PyTorch GPU) & PaddleOCR 2.8.1 CUDA 11.8",
    "ocr-vlm": "Qwen3-VL local 4-bit VLM OCR stack",
    "ocr-extra": "MangaOCR, EasyOCR, PororoOCR, ONNX Runtime GPU, MIT Rust",
    "translators": "LLM & MT APIs, NMT (CTranslate2), and language detection",
}

# Critical ABI-coupled packages kept locked during modular upgrades unless --unlock-abi is passed.
ABI_PROTECTED_PACKAGES = {
    "numpy",
    "protobuf",
    "torch",
    "torchvision",
    "paddlepaddle-gpu",
    "paddleocr",
    "onnxruntime-gpu",
    "nvidia-cudnn-cu11",
}

_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


def normalize_name(name: str) -> str:
    """PEP 503 package name normalization."""
    return re.sub(r"[-_.]+", "-", name).strip().lower()


def get_installed_packages() -> Dict[str, str]:
    """Return {normalized_name: version} from the active Python interpreter."""
    proc = subprocess.run(
        [sys.executable, "-m", "pip", "list", "--format=json"],
        capture_output=True,
        text=True,
        check=True,
    )
    items = json.loads(proc.stdout)
    return {normalize_name(item["name"]): item["version"] for item in items}


def parse_requirement_file(path: Path) -> Tuple[List[str], List[Tuple[str, str]]]:
    """
    Parse a requirements file into:
      - pip_flags (e.g. --extra-index-url ...)
      - specs: list of (normalized_pkg_name, raw_requirement_line)
    """
    flags: List[str] = []
    specs: List[Tuple[str, str]] = []
    if not path.exists():
        return flags, specs

    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("--extra-index-url") or line.startswith("--index-url") or line.startswith("-i "):
            flags.extend(line.split())
            continue
        if line.startswith("-r ") or line.startswith("-c "):
            continue
        # Handle VCS URLs like: segment-anything @ git+... or git+https://.../segment-anything.git
        if line.startswith("git+"):
            repo_name = line.rstrip("/").split("/")[-1]
            if repo_name.endswith(".git"):
                repo_name = repo_name[:-4]
            specs.append((normalize_name(repo_name), line))
            continue
        # Strip inline comment
        clean = line.split(" #", 1)[0].strip()
        m = _NAME_RE.match(clean)
        if m:
            specs.append((normalize_name(m.group(1)), clean))
    return flags, specs


def parse_constraints() -> Dict[str, str]:
    """Return {normalized_pkg_name: pinned_spec} from requirements/constraints.txt."""
    _, specs = parse_requirement_file(CONSTRAINTS_FILE)
    pins: Dict[str, str] = {}
    for norm_name, raw in specs:
        if "==" in raw:
            pins[norm_name] = raw.split("==", 1)[1].strip()
    return pins


def cmd_status(_args: argparse.Namespace) -> int:
    """Show installed status & constraint drift per module."""
    installed = get_installed_packages()
    pins = parse_constraints()

    print(f"Python: {sys.executable} ({sys.version.split()[0]})")
    print(f"Constraints file: {CONSTRAINTS_FILE.relative_to(ROOT_DIR)}\n")

    total_missing = 0
    total_drifted = 0

    for mod, desc in MODULES.items():
        req_path = REQ_DIR / f"{mod}.txt"
        _, specs = parse_requirement_file(req_path)
        missing: List[str] = []
        drifted: List[str] = []
        ok_count = 0

        for norm_name, _raw in specs:
            inst_ver = installed.get(norm_name)
            pin_ver = pins.get(norm_name)
            if not inst_ver:
                missing.append(norm_name)
            elif pin_ver and inst_ver != pin_ver:
                drifted.append(f"{norm_name} (installed={inst_ver}, lock={pin_ver})")
            else:
                ok_count += 1

        total_missing += len(missing)
        total_drifted += len(drifted)
        state = "OK" if not missing and not drifted else ("MISSING" if missing else "DRIFT")
        print(f"[{state:7s}] {mod:12s} ({ok_count}/{len(specs)} aligned) - {desc}")
        if missing:
            print(f"          Missing: {', '.join(missing)}")
        if drifted:
            print(f"          Drift:   {', '.join(drifted)}")

    if "onnxruntime" in installed:
        print("\n[WARNING] CPU 'onnxruntime' is installed alongside 'onnxruntime-gpu'!")
    print(f"\nSummary: {total_missing} missing, {total_drifted} drifted from lockfile.")
    return 0


def _ensure_windows_cuda_dlls() -> None:
    """Apply the project's Windows CUDA/cuDNN DLL path setup when available."""
    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))
    try:
        import web.app as web_app  # noqa: F401
        if hasattr(web_app, "_link_dlls"):
            web_app._link_dlls()
    except Exception:
        pass


def cmd_doctor(_args: argparse.Namespace) -> int:
    """Verify critical runtime ABIs, CUDA stacks, DLL conflicts, and models."""
    installed = get_installed_packages()
    issues = 0

    print("=== Dependency & CUDA Doctor ===")
    print(f"Python: {sys.executable} ({sys.version.split()[0]})")

    # 1. Core ABI pins
    np_ver = installed.get("numpy", "MISSING")
    pb_ver = installed.get("protobuf", "MISSING")
    print(f"numpy:    {np_ver}")
    if np_ver == "MISSING" or not np_ver.startswith("1."):
        print("  [FAIL] numpy must stay < 2.0 (1.26.4) for PaddlePaddle 2.6.1 / OpenCV ABI.")
        issues += 1

    print(f"protobuf: {pb_ver}")
    if pb_ver == "MISSING" or pb_ver.startswith("6."):
        print("  [FAIL] protobuf must stay < 6.0 (3.20.2) for PaddlePaddle 2.6.1.")
        issues += 1

    # 2. ONNX Runtime CPU vs GPU collision
    ort_cpu = installed.get("onnxruntime")
    ort_gpu = installed.get("onnxruntime-gpu")
    print(f"onnxruntime-gpu: {ort_gpu or 'MISSING'} | onnxruntime (CPU): {ort_cpu or 'absent (good)'}")
    if ort_cpu:
        print("  [FAIL] CPU 'onnxruntime' conflicts with 'onnxruntime-gpu'. Run: pip uninstall -y onnxruntime")
        issues += 1

    # 3. PyTorch CUDA 12.6
    _ensure_windows_cuda_dlls()
    try:
        import torch  # type: ignore

        cuda_ok = bool(torch.cuda.is_available())
        dev = torch.cuda.get_device_name(0) if cuda_ok else "none"
        print(f"PyTorch:  {torch.__version__} | cuda={cuda_ok} ({dev})")
        if not cuda_ok:
            print("  [WARN] torch.cuda.is_available() is False.")
            issues += 1
    except Exception as exc:
        print(f"PyTorch:  [FAIL] import failed: {exc}")
        issues += 1

    # 4. PaddlePaddle CUDA 11.8 + RapidOCR PP-OCRv5
    try:
        import paddle  # type: ignore

        p_cuda = bool(paddle.device.is_compiled_with_cuda())
        print(f"Paddle:   {paddle.__version__} | compiled_with_cuda={p_cuda}")
        if not p_cuda:
            print("  [WARN] PaddlePaddle is not compiled with CUDA.")
            issues += 1
    except Exception as exc:
        print(f"Paddle:   [FAIL] import failed: {exc}")
        issues += 1

    try:
        from rapidocr import EngineType, OCRVersion, RapidOCR  # type: ignore

        print(
            f"RapidOCR: {installed.get('rapidocr', 'unknown')} "
            f"(Torch={EngineType.TORCH.value}, v5={OCRVersion.PPOCRV5.value})"
        )
    except Exception as exc:
        print(f"RapidOCR: [FAIL] v3 Torch PP-OCRv5 symbols unavailable: {exc}")
        issues += 1

    # 5. Model assets check
    qwen_dir = ROOT_DIR / "models" / "ocr" / "qwen3-vl-2b-4bit"
    ppocr_dir = ROOT_DIR / "models" / "ocr" / "ppocr-v5-torch"
    print(f"Models:   qwen3-vl-2b-4bit={'present' if qwen_dir.exists() else 'missing'}, "
          f"ppocr-v5-torch={'present' if ppocr_dir.exists() else 'missing'}")

    print(f"\nDoctor finished with {issues} issue(s).")
    return 1 if issues else 0


def cmd_freeze_lock(args: argparse.Namespace) -> int:
    """Regenerate requirements/constraints.txt from currently installed tracked packages."""
    installed = get_installed_packages()
    tracked_names = set(ABI_PROTECTED_PACKAGES)
    for mod in MODULES:
        _, specs = parse_requirement_file(REQ_DIR / f"{mod}.txt")
        for norm_name, _ in specs:
            tracked_names.add(norm_name)

    lines = [
        "# Verified dependency lockfile / ABI constraints for Webcomic #7 (Python 3.10 + CUDA 12.6 + CUDA 11.8).",
        "# Generated by scripts/manage_deps.py freeze-lock",
        "",
    ]
    missing: List[str] = []
    for name in sorted(tracked_names):
        if name == "segment-anything":
            continue
        ver = installed.get(name)
        if ver:
            lines.append(f"{name}=={ver}")
        else:
            missing.append(name)

    if args.dry_run:
        print(f"[DRY-RUN] Would write {len(lines) - 3} pins to {CONSTRAINTS_FILE}.")
        if missing:
            print(f"[DRY-RUN] Not installed (skipped): {', '.join(missing)}")
        return 0

    CONSTRAINTS_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Updated {CONSTRAINTS_FILE.relative_to(ROOT_DIR)} with {len(lines) - 3} package pins.")
    if missing:
        print(f"Skipped uninstalled packages: {', '.join(missing)}")
    return 0


def _build_abi_override_file(unlock_abi: bool) -> Optional[Path]:
    """Return a temporary constraints path containing only ABI-protected pins for safe upgrades."""
    if unlock_abi or not CONSTRAINTS_FILE.exists():
        return None
    installed = get_installed_packages()
    pins: List[str] = []
    _, c_specs = parse_requirement_file(CONSTRAINTS_FILE)
    c_map = {n: raw for n, raw in c_specs}
    for pkg in sorted(ABI_PROTECTED_PACKAGES):
        if pkg in c_map:
            pins.append(c_map[pkg])
        elif pkg in installed:
            pins.append(f"{pkg}=={installed[pkg]}")
    if not pins:
        return None
    abi_file = REQ_DIR / ".abi_guard_constraints.txt"
    abi_file.write_text("\n".join(pins) + "\n", encoding="utf-8")
    return abi_file


def _run_pip(cmd: List[str], dry_run: bool) -> int:
    if dry_run and "--dry-run" not in cmd:
        cmd.append("--dry-run")
    print(f"> {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(ROOT_DIR))
    return proc.returncode


def _collect_targets(target: str) -> List[Path]:
    if target == "all":
        return [REQ_DIR / f"{m}.txt" for m in MODULES]
    if target not in MODULES:
        raise ValueError(f"Unknown module '{target}'. Choose from: {', '.join(MODULES)}, all")
    return [REQ_DIR / f"{target}.txt"]


def cmd_install(args: argparse.Namespace) -> int:
    """Install one module (or all) respecting requirements/constraints.txt."""
    req_files = _collect_targets(args.module)
    for req in req_files:
        cmd = [sys.executable, "-m", "pip", "install", "-r", str(req)]
        if not args.no_constraints and CONSTRAINTS_FILE.exists():
            cmd.extend(["-c", str(CONSTRAINTS_FILE)])
        rc = _run_pip(cmd, args.dry_run)
        if rc != 0:
            return rc

    if not args.dry_run:
        installed = get_installed_packages()
        if "onnxruntime" in installed:
            print("[FIXUP] Removing conflicting CPU 'onnxruntime'...")
            _run_pip([sys.executable, "-m", "pip", "uninstall", "-y", "onnxruntime"], False)
    return 0


def cmd_upgrade(args: argparse.Namespace) -> int:
    """
    Upgrade packages in one module without breaking pinned CUDA/ABI dependencies.
    By default guards ABI_PROTECTED_PACKAGES unless --unlock-abi is specified.
    """
    req_files = _collect_targets(args.module)
    abi_guard: Optional[Path] = None
    try:
        if not args.no_constraints:
            abi_guard = _build_abi_override_file(args.unlock_abi)

        for req in req_files:
            flags, specs = parse_requirement_file(req)
            pkgs = [
                raw for norm, raw in specs
                if (args.unlock_abi or norm not in ABI_PROTECTED_PACKAGES) and not raw.startswith("git+")
            ]
            if not pkgs:
                print(f"[SKIP] {req.name}: all packages are ABI-protected (pass --unlock-abi to force).")
                continue
            cmd = [sys.executable, "-m", "pip", "install", "--upgrade"]
            cmd.extend(flags)
            if abi_guard is not None:
                cmd.extend(["-c", str(abi_guard)])
            cmd.extend(pkgs)
            rc = _run_pip(cmd, args.dry_run)
            if rc != 0:
                return rc
    finally:
        if abi_guard is not None and abi_guard.exists():
            try:
                abi_guard.unlink()
            except OSError:
                pass
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Modular dependency manager for Webcomic #7",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="Show per-module installed/missing/drift summary")
    p_status.set_defaults(func=cmd_status)

    p_doctor = sub.add_parser("doctor", help="Check CUDA, Paddle GPU, RapidOCR, and ABI conflicts")
    p_doctor.set_defaults(func=cmd_doctor)

    p_freeze = sub.add_parser("freeze-lock", help="Refresh requirements/constraints.txt from current env")
    p_freeze.add_argument("--dry-run", action="store_true", help="Preview count without writing")
    p_freeze.set_defaults(func=cmd_freeze_lock)

    p_install = sub.add_parser("install", help="Install a specific module or 'all' using constraints")
    p_install.add_argument("module", help=f"Module name ({', '.join(MODULES)}, all)")
    p_install.add_argument("--dry-run", action="store_true", help="Pass --dry-run to pip")
    p_install.add_argument("--no-constraints", action="store_true", help="Ignore constraints.txt")
    p_install.set_defaults(func=cmd_install)

    p_upgrade = sub.add_parser("upgrade", help="Safely upgrade a module while keeping CUDA/ABI locked")
    p_upgrade.add_argument("module", help=f"Module name ({', '.join(MODULES)}, all)")
    p_upgrade.add_argument("--dry-run", action="store_true", help="Pass --dry-run to pip")
    p_upgrade.add_argument("--no-constraints", action="store_true", help="Skip ABI guard constraints")
    p_upgrade.add_argument("--unlock-abi", action="store_true", help="Allow upgrading CUDA/ABI packages")
    p_upgrade.set_defaults(func=cmd_upgrade)

    return parser


def main() -> int:
    os.chdir(ROOT_DIR)
    parser = build_parser()
    args = parser.parse_args()
    try:
        return args.func(args)
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
