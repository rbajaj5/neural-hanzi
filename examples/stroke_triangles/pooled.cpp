// O(n^2 + reported boundary cases). Input from pooled.py, sorted by lower bound.
// Each integer is a lower bound in ticks, with error at most width ticks.
#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

using Int = std::int64_t;

int main() {
    int n;
    Int width;
    if (!(std::cin >> n >> width) || n < 3 || n > 2000000 ||
        width < 0 || width > 1000000) return 1;
    std::vector<Int> x(n);
    std::vector<long double> prefix(n + 1);
    for (int i = 0; i < n; ++i) {
        if (!(std::cin >> x[i]) || x[i] <= 2*width || x[i] > (Int{1} << 61) ||
            (i && x[i] < x[i-1])) return 1;
        prefix[i+1] = prefix[i] + x[i];
    }
    Int failures = 0;
    long double units = 0, fractions = 0;
    for (int k = 2; k < n; ++k) {
        const Int c = x[k];
        int m = 0;
        long double excess = 0;
        for (int j = k-1; j >= 1; --j) {
            // If even the largest remaining pair fails strictly, add the lot.
            if (x[j] + x[j-1] < c - 2*width) {
                Int count = Int(j)*(j+1)/2;
                failures += count;
                excess += count * static_cast<long double>(c) - j*prefix[j+1];
                break;
            }
            // Candidate failures form a prefix, increasing as j decreases.
            m = std::min(m, j);
            while (m < j && x[m] + x[j] <= c + width) ++m;
            failures += m;
            excess += m * static_cast<long double>(c-x[j]) - prefix[m];
            // Each of these must be checked symbolically by the caller.
            for (int i = m-1; i >= 0 && x[i] + x[j] >= c - 2*width; --i)
                std::cout << i << ' ' << j << ' ' << k << '\n';
        }
        units += excess;
        fractions += excess / c;
    }
    std::cout << std::setprecision(19) << failures << ' ' << units << ' ' << fractions << '\n';
}
