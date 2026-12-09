
#include <cstdlib>

// Fills n floats with pseudo-random values in [lo, hi]. Uses libc rand(),
// so call srand() once at program start for reproducibility within a run.
// Exact bit-for-bit reproducibility across machines/compilers is NOT
// guaranteed and isn't needed here as the tests compare against
// dumped values, not against a re-generated sequence,
// so the two sides never need to agree on how the random numbers were
// produced -- only on what the correct output is for whatever numbers
// were dumped.
void fill_random(float* a, const int n, const float lo, const float hi) {
    for (int i = 0; i < n; i++) {
        const float u = static_cast<float>(std::rand()) / static_cast<float>(RAND_MAX);
        a[i] = lo + u * (hi - lo);
    }
}

