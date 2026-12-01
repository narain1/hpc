// Thrust host_vector / device_vector basics (from the old scratch/thust_test.cu),
// extended with a checked reduce and inclusive_scan.
#include <thrust/host_vector.h>
#include <thrust/device_vector.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <iostream>

int main() {
    thrust::host_vector<int> H(4);
    H[0] = 14; H[1] = 20; H[2] = 38; H[3] = 46;
    std::cout << "H has size " << H.size() << std::endl;
    for (size_t i = 0; i < H.size(); i++) std::cout << "H[" << i << "] = " << H[i] << std::endl;

    H.resize(2);
    std::cout << "H now has size " << H.size() << std::endl;

    // Copy host_vector to device_vector; elements can be modified from the host
    // (each access is a small device transfer).
    thrust::device_vector<int> D = H;
    D[0] = 99;
    D[1] = 88;
    for (size_t i = 0; i < D.size(); i++) std::cout << "D[" << i << "] = " << D[i] << std::endl;

    int sum = thrust::reduce(D.begin(), D.end(), 0);
    thrust::device_vector<int> scan(D.size());
    thrust::inclusive_scan(D.begin(), D.end(), scan.begin());
    bool ok = (sum == 187) && (scan[0] == 99) && (scan[1] == 187);
    std::cout << "reduce = " << sum << ", scan = {" << scan[0] << ", " << scan[1] << "}" << std::endl;
    std::cout << "thrust_basics: " << (ok ? "PASS" : "FAIL") << std::endl;
    return ok ? 0 : 1;
}
