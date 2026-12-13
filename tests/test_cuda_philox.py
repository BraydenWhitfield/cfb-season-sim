"""Philox on the GPU (cpp/src/philox.hpp compiled for the device) vs the
Random123 known answers, the NumPy version (cfbsim.philox), the C++ program,
and cuRAND.

Skipped without the CUDA Toolkit or a GPU."""

import json

import numpy as np
import pytest

from cfbsim import cpp, philox
from test_cpp_fast import KAT


def numbers(stdout):
    return np.array([int(x) for x in stdout.split()], dtype=np.uint32)


@pytest.mark.parametrize("ctr,key,want", KAT)
def test_known_answers_on_gpu(cfbsim_cuda_exe, ctr, key, want):
    r = cpp.run_cuda(["--philox-block", ",".join(f"{x:x}" for x in ctr + key)], check=True)
    assert r.stdout.split() == [f"{x:08x}" for x in want]


SEEDS_SEASONS = [(1, 0), (7, 123_456), (2**40 + 5, 2**33 + 9), (2**64 - 1, 2**64 - 1)]


@pytest.mark.parametrize("seed,season", SEEDS_SEASONS)
def test_gpu_stream_matches_numpy_and_cpp(cfbsim_cuda_exe, seed, season):
    got = numbers(cpp.run_cuda(["--philox-stream", f"{seed},{season},103"], check=True).stdout)
    np.testing.assert_array_equal(got, philox.stream(seed, season, 103))
    cpu = numbers(cpp.run(["--philox-stream", f"{seed},{season},103"], check=True).stdout)
    np.testing.assert_array_equal(got, cpu)


@pytest.mark.parametrize("first", [1, 37, 4 * 1000 + 3, 878 * 73 + 5])
def test_gpu_stream_window(cfbsim_cuda_exe, first):
    """Any window of the stream, starting anywhere (not only at a block of 4)."""
    got = numbers(cpp.run_cuda(["--philox-stream", f"7,123456,50,{first}"], check=True).stdout)
    np.testing.assert_array_equal(got, philox.stream(7, 123_456, 50, first=first))


@pytest.mark.parametrize("seed,season", SEEDS_SEASONS)
@pytest.mark.parametrize("first", [0, 37, 878 * 73 + 5])
def test_curand_produces_the_same_streams(cfbsim_cuda_exe, seed, season, first):
    """cuRAND's curand_init(seed, subsequence = season, offset = first) walks
    exactly our stream (seed, season) from number `first`: the layout chosen in
    Phase 2 (docs/cpp.md) is cuRAND's."""
    got = numbers(cpp.run_cuda(["--curand-stream", f"{seed},{season},103,{first}"], check=True).stdout)
    np.testing.assert_array_equal(got, philox.stream(seed, season, 103, first=first))


@pytest.mark.parametrize("seed,first_season,seasons,n", [
    (1, 0, 4096, 1024),                   # 4M numbers
    (2**40 + 5, 2**32 - 100, 1000, 701),  # seasons cross 2^32 (the counter's upper word changes)
    (2**64 - 1, 0, 300, 878 * 73 // 4),   # largest seed; a season's worth of game numbers
])
def test_selftest_bulk(cfbsim_cuda_exe, seed, first_season, seasons, n):
    """Millions of numbers computed on the GPU three ways (one thread per
    number, PhiloxStream::fill, cuRAND) all equal the host PhiloxStream."""
    r = json.loads(cpp.run_cuda(["--philox-selftest", f"{seed},{first_season},{seasons},{n}"], check=True).stdout)
    assert r == {"numbers": seasons * n, "gpu_each_mismatches": 0, "gpu_fill_mismatches": 0,
                 "curand_mismatches": 0}


@pytest.mark.parametrize("args", [
    ["--philox-block", "1,2,3"],
    ["--philox-block", "1,2,3,4,5,100000000"],  # not a 32-bit word
    ["--philox-stream", "1,2"],
    ["--philox-stream", "1,2,-3"],
    ["--curand-stream", "1,2,3,4,5"],
    ["--philox-selftest", "1,0,0,10"],
    ["--philox-selftest", "1,0,100000,100000"],  # too many numbers
    ["--verify-games", "x.bin"],                 # no --out
    ["--philox-stream", "1,2,3", "--hello"],     # two modes
])
def test_bad_arguments(cfbsim_cuda_exe, args):
    assert cpp.run_cuda(args).returncode == 2
