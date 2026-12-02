#include "greedy_scan.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using Clock = std::chrono::steady_clock;
// Original pure greedy sampler creates a separate float vector before scanning.
[[gnu::noinline]] int original(const float* data, int count) {
    const std::vector<float> copy(data, data+count);
    return edgedoc::greedy_scalar(copy.data(), count);
}
[[gnu::noinline]] int direct(const float* data, int count) { return edgedoc::greedy_scalar(data, count); }
[[gnu::noinline]] int neon(const float* data, int count) { return edgedoc::greedy_scan(data, count); }

void verify(const std::vector<float>& a) {
    if (original(a.data(), a.size()) != neon(a.data(), a.size())) throw std::runtime_error("greedy mismatch");
}

int main(int argc, char** argv) {
    if (argc != 2) { std::cerr << "usage: greedy_bench ACTUAL_LOGITS_F32\n"; return 2; }
    try {
        const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
        for (const auto& a : std::vector<std::vector<float>>{{-5}, {nan,inf,3}, {-inf, nan,-inf}, {0,-0.0f,0}, {1,inf,inf}, {-3,-2,-2,-10}}) verify(a);
        std::mt19937 rng(42);
        for (int n = 1; n <= 1024; ++n) {
            std::vector<float> a(n);
            for (float& x : a) x = float(int(rng()%37)-18); // deliberately many ties
            verify(a); a[n/2] = nan; verify(a);
            a[0] = nan; verify(a);
        }
        std::ifstream in(argv[1], std::ios::binary|std::ios::ate);
        if (in.tellg() != std::streamoff(248320*4)) throw std::runtime_error("invalid actual head logits size");
        std::vector<float> x(248320); in.seekg(0);
        if (!in.read(reinterpret_cast<char*>(x.data()), x.size()*sizeof(float))) throw std::runtime_error("read logits");
        verify(x);
        const int expected = original(x.data(), x.size());
        using F = int(*)(const float*,int);
        const F functions[] = {original,direct,neon};
        std::cout << "iteration,variant,wall_us,token_id\n";
        for (int r = -10; r < 100; ++r) for (int j = 0; j < 3; ++j) {
            const int k = (r+10+j)%3;
            const auto start = Clock::now(); const int id = functions[k](x.data(), x.size());
            const double us = std::chrono::duration<double,std::micro>(Clock::now()-start).count();
            if (id != expected) throw std::runtime_error("timed greedy mismatch");
            if (r >= 0) std::cout<<r+1<<','<< (k==0?"copy":k==1?"direct":"neon") <<','<<us<<','<<id<<'\n';
        }
        std::cerr << "PASS edge cases and actual logits, token=" << expected << '\n';
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
