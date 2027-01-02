"""Mate 80 standalone NPU chains, implemented with the common Python device layer."""
from __future__ import annotations

import hashlib
import os
import re
import sys
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.device import (  # noqa: E402
    DEVBIN, MODELS, ORT_LIB, REPO_ROOT, WORK_ROOT, filter_print, host_work_path,
    mkdir, pull, push, shell, standalone, wsl_python, zero_file,
)


def _push_all(target: str, files, dev: str) -> None:
    for file in files:
        file = Path(file)
        push(target, file, f"{dev}/{file.name}")


def _run(target: str, dev: str, command: str, pattern: str) -> str:
    output = shell(target, f"cd {dev}; export LD_LIBRARY_PATH={dev}:/system/lib64/platformsdk:/system/lib64/ndk:/system/lib64:/vendor/lib64; {command}")
    filter_print(output, pattern)
    if not re.search(pattern, output):
        raise RuntimeError(f"no expected output from {command}\n{output[-3000:]}")
    return output


def _verify_md5(target: str, local: Path, remote: str) -> None:
    local_md5 = hashlib.md5(local.read_bytes()).hexdigest()
    remote_out = shell(target, f"md5sum {remote}").strip()
    if not remote_out.startswith(local_md5):
        raise RuntimeError(f"input MD5 mismatch: local={local_md5}, remote={remote_out}")


def run_sam(target: str, *, input_file: str = "", iters: int = 1, pull_out: bool = False) -> None:
    dev = "/data/local/tmp/samchain"
    mkdir(target, dev)
    push(target, DEVBIN / "om_run_sam_chain", f"{dev}/om_run_sam_chain")
    segments = sorted(MODELS.glob("sam_vit_b_chain_*.om"))
    if not segments:
        raise FileNotFoundError("no SAM chain segments")
    chunk_mode = os.environ.get("NPU_SAM_CHUNKS", "fold")
    if chunk_mode not in ("original", "fold"):
        raise ValueError("NPU_SAM_CHUNKS must be 'original' or 'fold'")
    for file in segments:
        source = file
        if chunk_mode == "fold" and re.fullmatch(r"sam_vit_b_chain_blk\d+_chunk\d+_om\.om", file.name):
            source = host_work_path("samxe", "mate80_chunks", file.name)
        push(target, source, f"{dev}/{file.name}")
    print(f"pushed {len(segments)} segments (chunks={chunk_mode})")
    if input_file:
        push(target, input_file, f"{dev}/sam_in.bin")
        _verify_md5(target, Path(input_file), f"{dev}/sam_in.bin")
    else:
        zero_file(target, f"{dev}/sam_in.bin", 3145728)
    _run(target, dev, f"chmod 755 om_run_sam_chain; ./om_run_sam_chain sam_out sam_in.bin {iters} {dev} 2>&1",
         r"iter|wrote|failed|loaded")
    if pull_out:
        pull(target, f"{dev}/sam_out.0.bin", REPO_ROOT / "tmp-npu" / "standalone_out" / "sam_embed.bin")


def run_esam3(target: str, *, iters: int = 1) -> None:
    dev = "/data/local/tmp/esam3staged"
    mkdir(target, dev)
    push(target, DEVBIN / "om_run_esam3_staged", f"{dev}/om_run_esam3_staged")
    push(target, ORT_LIB, f"{dev}/libonnxruntime.so")
    stage0_name = os.environ.get("NPU_ESAM3_STAGE0", "stage0_head4d.om")
    stage0 = host_work_path("esam3dec", "stages", stage0_name)
    stage5_name = os.environ.get("NPU_ESAM3_STAGE5", "stage5_ln_layout.om")
    stage5 = host_work_path("esam3dec", "stages", stage5_name)
    push(target, stage0, f"{dev}/efficientsam3_ev_m_decoder_stage0.om")
    for i in range(1, 5):
        push(target, MODELS / f"efficientsam3_ev_m_decoder_stage{i}.om",
             f"{dev}/efficientsam3_ev_m_decoder_stage{i}.om")
    push(target, stage5, f"{dev}/efficientsam3_ev_m_decoder_stage5.om")
    push(target, MODELS / "efficientsam3_ev_m_decoder_geo.onnx", f"{dev}/efficientsam3_ev_m_decoder_geo.onnx")
    for i in range(1, 6):
        push(target, MODELS / f"efficientsam3_ev_m_decoder_glue{i}.onnx",
             f"{dev}/efficientsam3_ev_m_decoder_glue{i}.onnx")
    _run(target, dev,
         f"ln -sf libonnxruntime.so libonnxruntime.so.1; chmod 755 om_run_esam3_staged; ./om_run_esam3_staged esam3_out {iters} {dev} 2>&1",
         r"loaded|stage\d|iter|wrote|failed|Invalid|exit")


def run_birefnet(target: str, *, iters: int = 1) -> None:
    dev = "/data/local/tmp/birefnet_m80"
    work = host_work_path("birefnet")
    mkdir(target, dev)
    push(target, DEVBIN / "om_run_birefnet_hybrid", f"{dev}/om_run_birefnet_hybrid")
    push(target, ORT_LIB, f"{dev}/libonnxruntime.so")
    push(target, REPO_ROOT / "tmp-npu" / "birefnet" / "natural1024.f32", f"{dev}/input.bin")
    for i in range(6):
        push(target, work / "chain_xe90" / f"phase_{i}.om", f"{dev}/phase_{i}.om")
    push(target, work / "chain" / "chain_plan_m80_deform.txt", f"{dev}/chain_plan_m80_deform.txt")
    _run(target, dev,
         f"ln -sf libonnxruntime.so libonnxruntime.so.1; chmod 755 om_run_birefnet_hybrid; ZERO_COPY_NPU_OUT=1 ./om_run_birefnet_hybrid chain_plan_m80_deform.txt input.bin biref_out.bin {iters} 2>&1",
         r"LOADED|RUN|step|failed|missing|DEFORM|exit")


def run_decoder(target: str, *, iters: int = 1, cpu_seg3: bool = False) -> None:
    dev = "/data/local/tmp/osor_dec"
    work = host_work_path("osor", "dec_segs")
    mkdir(target, dev)
    push(target, DEVBIN / "om_run_birefnet_hybrid", f"{dev}/om_run_birefnet_hybrid")
    push(target, ORT_LIB, f"{dev}/libonnxruntime.so")
    for i in range(3):
        push(target, work / f"osor_dec_seg{i}.om", f"{dev}/osor_dec_seg{i}.om")
    zero_file(target, f"{dev}/dec_in.bin", 147456)

    def attempt(seg3: str) -> str:
        push(target, work / seg3, f"{dev}/{seg3}")
        plan = (f"osor_dec_seg0.om in s0\nosor_dec_seg1.om s0 s1\n"
                f"osor_dec_seg2.om s1 s2\n{seg3} s2 final\n")
        plan_path = REPO_ROOT / "tmp-npu" / "dec_plan.txt"
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        with open(plan_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(plan)
        push(target, plan_path, f"{dev}/dec_plan.txt")
        return _run(target, dev,
                    f"ln -sf libonnxruntime.so libonnxruntime.so.1; chmod 755 om_run_birefnet_hybrid; ./om_run_birefnet_hybrid dec_plan.txt dec_in.bin dec_out.bin {iters} 2>&1",
                    r"LOADED|RUN|step|failed|missing")

    if cpu_seg3:
        attempt("osor_dec_seg3.onnx")
    else:
        # Try progressively safer seg3 variants. seg3_1d (avgpool1d) can fail NPUCL
        # compile on memory (~1.2GB subgraph); seg3_ap (AveragePool, ~6.7MB) restores
        # and runs ~13s (CPUCL); CPU ORT seg3 (~23s) is the final reliable fallback.
        for seg3 in ("osor_dec_seg3_1d.om", "osor_dec_seg3_ap.om", "osor_dec_seg3.onnx"):
            out = attempt(seg3)
            if "restore failed" not in out:
                break
            print(f"decoder {seg3} restore failed; trying next seg3 variant")


def run_shake(target: str, *, iters: int = 1, optimized: bool = False, input_file: str = "",
              seg5_lnu: bool = True) -> None:
    dev = "/data/local/tmp/shake_npu"
    work_posix = WORK_ROOT / "shake" / "shake_segs"
    work = host_work_path("shake", "shake_segs")
    prefix = "shake_opt" if optimized else "shake_seg"
    plan_name = "shake_mix_plan.txt" if optimized else "shake_plan.txt"
    generated = "shake_opt_plan.txt" if optimized else "shake_plan.txt"
    wsl_python(REPO_ROOT / "scripts" / "npu" / "object_removal" / "make_unet_plan.py",
               [work_posix, work_posix / generated, prefix], check=True)
    if optimized:
        # seg4 failed numeric validation after the LN rewrite; keep its original model.
        lines = (work / "shake_opt_plan.txt").read_text(encoding="utf-8").splitlines()
        mixed = [re.sub(r"^shake_opt4\.om ", "shake_seg4.om ", line) for line in lines]
        with open(work / "shake_mix_plan.txt", "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(mixed) + "\n")
    elif seg5_lnu:
        # Default fast chain: seg5 -> LN-unshared (device-correct, ~1.8s vs ~7.7s) and
        # seg3 -> gain-Mul rewrite (broadcast Mul -> Tile+same-shape Mul removes CPU
        # islands, NPU ~0.7s vs CPUCL ~6.6s). seg4 gain rewrite is NOT used: its ~1GB
        # model restore outweighs the NPU gain. Chain stays faithful (cos ~0.995 vs CPU
        # golden); ~44s -> ~31s. --shake-original restores the pure original chain.
        lines = (work / "shake_plan.txt").read_text(encoding="utf-8").splitlines()
        swapped = [re.sub(r"^shake_seg5\.om ", "shake_seg5_lnu.om ", line) for line in lines]
        swapped = [re.sub(r"^shake_seg3\.om ", "shake_seg3_gain.om ", line) for line in swapped]
        plan_name = "shake_fast_plan.txt"
        with open(work / plan_name, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(swapped) + "\n")
    mkdir(target, dev)
    push(target, DEVBIN / "om_run_birefnet_hybrid", f"{dev}/om_run_birefnet_hybrid")
    push(target, ORT_LIB, f"{dev}/libonnxruntime.so")
    _push_all(target, sorted(work.glob(f"{prefix}*.om")), dev)
    if optimized:
        push(target, work / "shake_seg4.om", f"{dev}/shake_seg4.om")
    elif seg5_lnu:
        push(target, work / "shake_seg5_lnu.om", f"{dev}/shake_seg5_lnu.om")
        push(target, work / "shake_seg3_gain.om", f"{dev}/shake_seg3_gain.om")
    push(target, work / plan_name, f"{dev}/{plan_name}")
    sync = ""
    if input_file:
        push(target, input_file, f"{dev}/shake_in.bin")
        _verify_md5(target, Path(input_file), f"{dev}/shake_in.bin")
        sync = "SYNC_INPUTS=1"
    else:
        zero_file(target, f"{dev}/shake_in.bin", 1769472)
    _run(target, dev,
         f"ln -sf libonnxruntime.so libonnxruntime.so.1; chmod 755 om_run_birefnet_hybrid; STREAM_MODELS=1 {sync} ./om_run_birefnet_hybrid {plan_name} shake_in.bin shake_npu_out.bin {iters} 2>&1",
         r"LOADED|RUN|step|failed|missing|wrote")


def run_unet(target: str, *, iters: int = 1) -> None:
    dev = "/data/local/tmp/osor_unet_npu"
    seg_dir = os.environ.get("NPU_UNET_SEG_DIR", "unet_npu_segs")
    work_posix = WORK_ROOT / "osor" / seg_dir
    work = host_work_path("osor", seg_dir)
    wsl_python(REPO_ROOT / "scripts" / "npu" / "object_removal" / "make_unet_plan.py",
               [work_posix, work_posix / "unet_plan.txt"], check=True)
    mkdir(target, dev)
    push(target, DEVBIN / "om_run_birefnet_hybrid", f"{dev}/om_run_birefnet_hybrid")
    push(target, ORT_LIB, f"{dev}/libonnxruntime.so")
    _push_all(target, sorted(work.glob("unet_seg*.om")), dev)
    push(target, work / "unet_plan.txt", f"{dev}/unet_plan.txt")
    zero_file(target, f"{dev}/unet_in.bin", 331776)
    _run(target, dev,
         f"ln -sf libonnxruntime.so libonnxruntime.so.1; chmod 755 om_run_birefnet_hybrid; ZERO_ROOT_INPUTS=1 STREAM_MODELS=1 ./om_run_birefnet_hybrid unet_plan.txt unet_in.bin unet_npu_out.bin {iters} 2>&1",
         r"LOADED|RUN|step|failed|missing|zero root|wrote")


__all__ = ["standalone", "run_sam", "run_esam3", "run_birefnet", "run_decoder", "run_shake", "run_unet"]
