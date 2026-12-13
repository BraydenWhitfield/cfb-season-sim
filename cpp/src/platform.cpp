#include "platform.hpp"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#endif

namespace cfb {

bool pin_to_cpu(int cpu) {
#ifdef _WIN32
    if (cpu < 0 || cpu >= 64) return false;
    return SetProcessAffinityMask(GetCurrentProcess(), DWORD_PTR{1} << cpu) != 0;
#else
    (void)cpu;
    return false;
#endif
}

double peak_memory_mib() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) {
        return static_cast<double>(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0);
    }
#endif
    return 0.0;
}

}  // namespace cfb
