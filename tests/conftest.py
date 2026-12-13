"""Shared pytest fixtures."""

import pytest

from cfbsim import cpp


@pytest.fixture(scope="session")
def cfbsim_exe():
    """Build the C++ program once per session (Ninja recompiles only changes).

    C++ tests are skipped, not failed, on machines without a C++ toolchain."""
    try:
        return cpp.build()
    except cpp.ToolchainError as e:
        pytest.skip(f"C++ toolchain not available: {e}")


@pytest.fixture(scope="session")
def cfbsim_cuda_exe(cfbsim_exe):
    """The CUDA program, built with the C++ one (same CMake project).

    Skipped, not failed, without the CUDA Toolkit (not built) or without a GPU."""
    path = cpp.cuda_exe()
    if path is None:
        pytest.skip("CUDA program not built (CUDA Toolkit / nvcc not found)")
    r = cpp.run_cuda(["--device-info"])
    if r.returncode == cpp.NO_CUDA_DEVICE:
        pytest.skip("no CUDA device")
    return path
