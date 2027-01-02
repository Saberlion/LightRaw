#!/usr/bin/env python3
"""Build the standalone OHOS device runners without PowerShell.

Usage: python script/npu/common/build_runners.py [only]

On Windows, the NDK defaults to
%USERPROFILE%\\ohos-devstudio\\sdk\\default\\openharmony\\native. On Linux/macOS,
set OHOS_NDK_HOME to that native SDK directory (the override works on Windows too).
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

# Make "common" importable when this file is executed directly by path.
NPU_ROOT = Path(__file__).resolve().parents[1]
if str(NPU_ROOT) not in sys.path:
    sys.path.insert(0, str(NPU_ROOT))

from common.device import REPO_ROOT, run

SOURCE_DIR = REPO_ROOT / "scripts" / "npu" / "device"
OUTPUT_DIR = REPO_ROOT / "tmp-npu" / "devbin"
ORT_INCLUDE = (
    REPO_ROOT
    / "src-tauri"
    / "vendor"
    / "onnxruntime"
    / "include"
    / "onnxruntime"
    / "core"
    / "session"
)
ORT_LIB_DIR = REPO_ROOT / "src-tauri" / "libs" / "ohos" / "arm64-v8a"


class BuildError(RuntimeError):
    """A runner could not be configured, compiled, or copied."""


@dataclass(frozen=True)
class Runner:
    name: str
    sources: tuple[str, ...]
    libraries: tuple[str, ...]
    includes: tuple[Path, ...] = ()


RUNNERS = (
    Runner("om_run_perf", ("om_run_perf.c",), ("-ldl",)),
    Runner("om_contract", ("om_contract.c",), ("-ldl",)),
    Runner("om_run_optout", ("om_run_optout.c",), ("-ldl",)),
    Runner("om_fm_probe", ("om_fm_probe.c",), ("-ldl",)),
    Runner("om_buildopt_probe", ("om_buildopt_probe.c",), ("-ldl",)),
    Runner("om_run_sam_chain", ("om_run_sam_chain.c",), ("-ldl",)),
    Runner("om_run_birefnet_chain", ("om_run_birefnet_chain.c",), ("-ldl",)),
    Runner(
        "om_run_esam3_staged",
        ("om_run_esam3_staged.c",),
        ("-lonnxruntime", "-ldl"),
        (ORT_INCLUDE,),
    ),
    Runner(
        "om_run_birefnet_hybrid",
        ("om_run_birefnet_hybrid.c", "deform_sample.c"),
        ("-lonnxruntime", "-lm", "-ldl", "-lpthread"),
        (ORT_INCLUDE,),
    ),
    Runner("ort_bench", ("ort_bench.c",), ("-lonnxruntime",), (ORT_INCLUDE,)),
    Runner("ort_bench_mem", ("ort_bench_mem.c",), ("-lonnxruntime",), (ORT_INCLUDE,)),
    Runner(
        "nnrt_offline",
        ("nnrt_offline.c",),
        ("-lneural_network_core", "-lneural_network_runtime"),
    ),
    Runner(
        "nnrt_online_add",
        ("nnrt_online_add.c",),
        ("-lneural_network_core", "-lneural_network_runtime"),
    ),
    Runner(
        "nnrt_matmul",
        ("nnrt_matmul.c",),
        ("-lneural_network_core", "-lneural_network_runtime", "-lm"),
    ),
)


def find_ndk() -> Path:
    override = os.environ.get("OHOS_NDK_HOME")
    if override:
        return Path(override).expanduser()
    if os.name == "nt":
        profile = os.environ.get("USERPROFILE")
        if not profile:
            raise BuildError(
                "USERPROFILE is not set; set OHOS_NDK_HOME to the OHOS NDK native directory"
            )
        return (
            Path(profile)
            / "ohos-devstudio"
            / "sdk"
            / "default"
            / "openharmony"
            / "native"
        )
    raise BuildError(
        "OHOS_NDK_HOME is not set; point it to the OHOS NDK native directory "
        "on Linux/macOS"
    )


def build_one(runner: Runner, clang: Path, ndk: Path, nnrt_lib_dir: Path) -> None:
    output = OUTPUT_DIR / runner.name
    command = [
        str(clang),
        "--target=aarch64-linux-ohos",
        f"--sysroot={ndk / 'sysroot'}",
        "-O2",
        "-Wno-unused-result",
        "-o",
        str(output),
        *[f"-I{include}" for include in runner.includes],
        *[str(SOURCE_DIR / source) for source in runner.sources],
        f"-L{ORT_LIB_DIR}",
        f"-L{nnrt_lib_dir}",
        *runner.libraries,
    ]
    try:
        result = run(command, capture=False)
    except OSError as exc:
        raise BuildError(f"failed to execute clang for {runner.name}: {clang}: {exc}") from exc
    if result.returncode != 0:
        raise BuildError(f"failed to build {runner.name} (exit code {result.returncode})")
    print(f"built {runner.name}", flush=True)


def build_runners(only: str | None = None) -> None:
    ndk = find_ndk()
    clang = ndk / "llvm" / "bin" / ("clang.exe" if os.name == "nt" else "clang")
    if not clang.is_file():
        raise BuildError(f"OHOS NDK clang not found: {clang}")

    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise BuildError(f"failed to create output directory {OUTPUT_DIR}: {exc}") from exc

    nnrt_lib_dir = ndk / "sysroot" / "usr" / "lib" / "aarch64-linux-ohos"
    for runner in RUNNERS:
        if only and runner.name != only:
            continue
        build_one(runner, clang, ndk, nnrt_lib_dir)

    if not only or only == "om_run_perf":
        source = OUTPUT_DIR / "om_run_perf"
        destination = OUTPUT_DIR / "om_run_perf_prof"
        try:
            shutil.copy2(source, destination)
        except OSError as exc:
            raise BuildError(f"failed to copy {source} to {destination}: {exc}") from exc
    print(f"runner cache: {OUTPUT_DIR}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "only",
        nargs="?",
        choices=[runner.name for runner in RUNNERS],
        help="build only this runner",
    )
    args = parser.parse_args(argv)
    try:
        build_runners(args.only)
    except BuildError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
