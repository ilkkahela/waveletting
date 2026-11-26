#pragma once

// Pulled out of wav_main.cpp's kMaxParallelConvolutions: how many kernel
// convolutions the 'O' search and the heatmap build are allowed to run at
// once, given how many hardware threads are actually available. Pure
// function of its inputs so the edge cases (hardware_concurrency() returning
// 0, or a huge core count) are unit-testable directly instead of only
// showing up as a stutter or an OOM on some particular machine.
//
// Reserves at least one core for the main/render thread (see the call
// site's own comment in wav_main.cpp for why) and never exceeds `hardCap`
// regardless of how many cores are available, so peak memory (each worker
// owns its own thread_local FFT scratch sized to the whole recording) stays
// bounded on a big machine too. Falls back to 1 (never 0 or negative) when
// hardwareConcurrency is 0, the "indeterminate" value std::thread::
// hardware_concurrency() itself uses -- a TBB task_arena rejects a
// non-positive max concurrency.
#include <algorithm>

inline int maxParallelConvolutions(unsigned hardwareConcurrency, int hardCap = 10) {
    return std::max(1, std::min(hardCap, (int)hardwareConcurrency - 1));
}
