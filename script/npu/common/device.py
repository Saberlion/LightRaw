"""Cross-platform helpers for standalone OHOS NPU execution (no HAP).

Only the Python standard library is used. hdc is found through NPU_HDC or PATH.
WSL work files are addressed through \\wsl.localhost on Windows and directly on
Linux. Environment overrides: NPU_HDC, NPU_WSL_DIST, NPU_WSL_PYTHON, NPU_WORK_ROOT.
"""
from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
from pathlib import Path, PurePosixPath

REPO_ROOT = Path(__file__).resolve().parents[3]
DEVBIN = REPO_ROOT / "tmp-npu" / "devbin"
MODELS = REPO_ROOT / "src-tauri" / "libs" / "ohos" / "models"
ORT_LIB = REPO_ROOT / "src-tauri" / "libs" / "ohos" / "arm64-v8a" / "libonnxruntime.so"
HDC = os.environ.get("NPU_HDC", "hdc")
WSL_DIST = os.environ.get("NPU_WSL_DIST", "Ubuntu-24.04")
WSL_PYTHON = os.environ.get("NPU_WSL_PYTHON", "/home/w/cann92/venv310/bin/python")
WORK_ROOT = PurePosixPath(os.environ.get("NPU_WORK_ROOT", "/home/w/cann92/work"))
IS_WINDOWS = os.name == "nt"
SYSTEM_LIBS = "/system/lib64/platformsdk:/system/lib64/ndk:/system/lib64:/vendor/lib64"


def run(args: list[str], *, check: bool = False, capture: bool = True) -> subprocess.CompletedProcess:
    """Run a host command without invoking a platform shell."""
    result = subprocess.run(
        [str(a) for a in args],
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and result.returncode != 0:
        output = result.stdout or ""
        raise RuntimeError(f"command failed ({result.returncode}): {args!r}\n{output[-4000:]}")
    return result


def hdc(target: str, *args: str, check: bool = False) -> subprocess.CompletedProcess:
    return run([HDC, "-t", target, *args], check=check)


def shell(target: str, command: str, *, check: bool = False) -> str:
    result = hdc(target, "shell", command, check=check)
    return result.stdout or ""


def push(target: str, local: str | Path, remote: str) -> None:
    path = Path(local)
    if not path.is_file():
        raise FileNotFoundError(path)
    result = hdc(target, "file", "send", str(path), remote)
    if result.returncode != 0:
        raise RuntimeError(f"hdc push failed: {path} -> {remote}\n{result.stdout or ''}")


def pull(target: str, remote: str, local: str | Path) -> None:
    path = Path(local)
    path.parent.mkdir(parents=True, exist_ok=True)
    result = hdc(target, "file", "recv", remote, str(path))
    if result.returncode != 0:
        raise RuntimeError(f"hdc pull failed: {remote} -> {path}\n{result.stdout or ''}")


def q(value: str | Path) -> str:
    return shlex.quote(str(value))


def mkdir(target: str, remote: str) -> None:
    shell(target, f"mkdir -p {q(remote)}")


def zero_file(target: str, remote: str, size: int) -> None:
    shell(target, f"dd if=/dev/zero of={q(remote)} bs={size} count=1 2>/dev/null")


def filter_print(output: str, pattern: str) -> None:
    rx = re.compile(pattern)
    for line in output.splitlines():
        if rx.search(line):
            print(line)


def host_work_path(*parts: str) -> Path:
    """Return a host-accessible path inside the WSL work root."""
    posix = WORK_ROOT.joinpath(*parts)
    if not IS_WINDOWS:
        return Path(str(posix))
    return Path(f"\\\\wsl.localhost\\{WSL_DIST}\\" + str(posix).replace("/", "\\"))


def to_wsl_path(path: str | Path) -> str:
    """Convert a host path to a WSL path, preserving already-POSIX paths."""
    text = str(path)
    if not IS_WINDOWS or text.startswith("/"):
        return text
    p = Path(text).resolve()
    drive = p.drive.rstrip(":").lower()
    rest = str(p).split(":", 1)[-1].replace("\\", "/").lstrip("/")
    return f"/mnt/{drive}/{rest}"


def wsl(args: list[str], *, check: bool = False) -> subprocess.CompletedProcess:
    """Run a command in the configured WSL distribution, or natively on Linux."""
    if IS_WINDOWS:
        return run(["wsl", "-d", WSL_DIST, "--", *args], check=check)
    return run(args, check=check)


def wsl_python(script: str | Path, args: list[str], *, check: bool = False) -> subprocess.CompletedProcess:
    return wsl([WSL_PYTHON, to_wsl_path(script), *[str(a) for a in args]], check=check)


def standalone(
    model: str | Path,
    target: str,
    *,
    inputs: list[str] | None = None,
    runs: int = 2,
    pull_out: bool = False,
    dev: str = "/data/local/tmp/lightraw-npu",
) -> float | None:
    """Deploy and run one .om/.omc with real or zero inputs; return last run ms."""
    model = Path(model)
    name = model.name
    stem = model.stem
    mkdir(target, dev)
    for file in (model, DEVBIN / "om_run_perf", DEVBIN / "om_contract"):
        push(target, file, f"{dev}/{file.name}")
    shell(target, f"cd {q(dev)} && chmod 755 om_run_perf om_contract")
    contract = shell(target, f"cd {q(dev)} && ./om_contract {q(name)} 2>&1")
    sizes = [int(x) for x in re.findall(r"^\s*IN\[\d+\].*bytes=(\d+)", contract, re.M)]
    if not sizes:
        print(f"no contract inputs read for {name} (restore failed?)")
        return None
    files: list[str] = []
    if inputs:
        if len(inputs) != len(sizes):
            raise ValueError(f"need {len(sizes)} inputs, got {len(inputs)}")
        for i, input_path in enumerate(inputs):
            leaf = f"in{i}.bin"
            push(target, input_path, f"{dev}/{leaf}")
            files.append(leaf)
    else:
        for i, size in enumerate(sizes):
            leaf = f"in{i}.bin"
            zero_file(target, f"{dev}/{leaf}", size)
            files.append(leaf)
    print(f"=== {name} on {target} ({len(sizes)} inputs, {runs} runs):")
    # Never let a failed run pull outputs left by an earlier model.
    shell(target, f"cd {q(dev)} && rm -f out.*.bin")
    lib = f"export LD_LIBRARY_PATH={SYSTEM_LIBS}:{dev}"
    last_ms = None
    for run_index in range(1, runs + 1):
        command = (f"cd {q(dev)}; {lib}; ./om_run_perf {q(name)} out "
                   f"{shlex.join(files)} 2>&1 | grep -E 'Run =|failed|init'")
        output = shell(target, command)
        print(f"run {run_index}: {output.strip()}")
        match = re.search(r"Run = 0,\s*([0-9.]+)\s*ms", output)
        if match:
            last_ms = float(match.group(1))
    if pull_out:
        local = REPO_ROOT / "tmp-npu" / "standalone_out"
        local.mkdir(parents=True, exist_ok=True)
        listing = shell(target, f"cd {q(dev)} && ls out.*.bin 2>/dev/null")
        for out in listing.split():
            pull(target, f"{dev}/{out}", local / f"{stem}.{out}")
            print(f"pulled {out} -> {local / f'{stem}.{out}'}")
    return last_ms
