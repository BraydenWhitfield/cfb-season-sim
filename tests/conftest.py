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
