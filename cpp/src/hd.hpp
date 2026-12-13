// CFB_HD marks functions that run on both the CPU and the GPU.
//
// nvcc compiles a function for the GPU only if it is marked __device__, and
// for the CPU only if it is __host__ (the default). __host__ __device__ means
// both: one source, two compiled versions. The ordinary C++ compiler (cl) does
// not know these keywords, so outside nvcc the macro is empty and the headers
// stay plain C++.
//
// Shared code (Philox, the game model) is what makes the GPU verifiable: the
// same expressions, compiled twice, with no FMA contraction on either side.
#pragma once

#if defined(__CUDACC__)
#define CFB_HD __host__ __device__
#else
#define CFB_HD
#endif
