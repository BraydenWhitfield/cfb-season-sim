// The few operating-system calls the benchmark needs (Windows; no-ops elsewhere).
#pragma once

namespace cfb {

// Restricts this process to one logical CPU (benchmark pinning). Returns false on failure.
bool pin_to_cpu(int cpu);

// Peak working set of this process so far, in MiB (0 if unknown). The same
// measure the Python benchmark worker records (psutil's peak_wset).
double peak_memory_mib();

}  // namespace cfb
