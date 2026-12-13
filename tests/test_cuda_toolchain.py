"""CUDA toolchain (Phase 3, PR 1): the program builds, finds the GPU, runs a kernel.

Skipped without the CUDA Toolkit or a GPU (fixture cfbsim_cuda_exe)."""

import json

import pytest

from cfbsim import cpp


def run_json(*args):
    r = cpp.run_cuda(list(args))
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_build_info_flags(cfbsim_cuda_exe):
    info = run_json("--build-info")
    assert info["nvcc_version"].split(".")[0] == "13"
    assert info["cuda_architectures"] == "89"
    flags = info["cuda_flags"]
    # Bit-exact doubles need no FMA contraction and no fast math (docs/cuda.md).
    assert "--fmad=false" in flags
    assert "fast_math" not in flags
    assert "/fp:precise" in flags
    assert info["host_compiler_id"] == "MSVC"


def test_device_info(cfbsim_cuda_exe):
    d = run_json("--device-info")
    assert d["name"]
    assert d["warp_size"] == 32
    assert d["multiprocessors"] > 0
    assert d["max_threads_per_block"] >= 1024
    assert (d["compute_capability_major"], d["compute_capability_minor"]) >= (8, 9)  # built for sm_89
    assert d["runtime_cuda_version"] <= d["driver_cuda_version"]  # the driver supports our runtime
    assert d["kernel_timeout"] in (0, 1)


def test_cuda_info_helper(cfbsim_cuda_exe):
    info = cpp.cuda_info()
    assert set(info) == {"build", "device"}


@pytest.mark.parametrize("n, block", [
    (1, 256),         # a single thread: 255 idle threads in the block
    (31, 32),         # one partial warp
    (33, 32),         # two blocks, the second with one thread
    (1000, 96),       # 3 warps per block, last block partial
    (100_000, 256),   # many blocks: should spread over all SMs
    (4096, 1024),     # largest block size
])
def test_hello_kernel(cfbsim_cuda_exe, n, block):
    """Every thread ran exactly once with the right index, block, warp and lane
    (the program checks each record and fails otherwise)."""
    h = run_json("--hello", str(n), "--block", str(block))
    assert h["ok"] is True
    assert h["threads"] == n
    assert h["blocks"] == -(-n // block)
    assert h["warps_per_block"] == -(-block // 32)


def test_hello_uses_all_sms(cfbsim_cuda_exe):
    sms = run_json("--device-info")["multiprocessors"]
    assert run_json("--hello", "100000")["sms_used"] == sms


def test_bad_launch_is_reported(cfbsim_cuda_exe):
    """2048 threads per block exceeds the hardware limit: the launch fails, and
    the error is caught right after the launch, not silently ignored."""
    r = cpp.run_cuda(["--hello", "10", "--block", "2048"])
    assert r.returncode == 1
    assert "kernel launch" in r.stderr and "cudaErrorInvalidValue" in r.stderr


@pytest.mark.parametrize("args", [[], ["--bogus"], ["--hello", "--block"], ["--hello", "x"],
                                  ["--device-info", "--device", "99"]])
def test_bad_arguments(cfbsim_cuda_exe, args):
    assert cpp.run_cuda(args).returncode == 2
