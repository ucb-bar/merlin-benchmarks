// Use the generated VTA network and its event scheduler. At a launch boundary
// the three pipelines must drain, but dependency tokens can survive FINISH.
#include "setup.hh"
#include <iterator>
#include <sstream>

int main(int argc, char** argv) {
    Place<>* deps[] = {&pload2compute, &pcompute2load, &pcompute2store, &pstore2compute};
    if (argc != 2 && argc != 3) return 2;
    setup(argc, argv);
    if (argc == 3) {
        std::istringstream state(argv[2]);
        for (auto* place : deps) {
            int count;
            if (!(state >> count) || count < 0 || count > 255) return 2;
            create_empty_queue(&place->tokens, count);
        }
    }
    const auto issued = pnumInsn.tokens.size();
    // Same firing order as the translator's sim.cc.
    Transition* network[] = {&t12, &t9, &t13, &t14, &t15, &t16,
                             &compute_launch, &store_launch, &tload_launch,
                             &compute_done, &store_done, &load_done};
    uint64_t ticks = 0;
    for (;;) {
        for (auto* t : network) trigger(t);
        auto next = min_time_g(network, std::size(network));
        if (next == lpn::LARGE) break;
        ticks = next;
        for (auto* t : network) sync(t, ticks);
    }
    const auto loads = pload_done.tokens.size();
    const auto computes = pcompute_done.tokens.size();
    const auto stores = pstore_done.tokens.size();
    if (!issued || loads + computes + stores != issued) return 3;
    std::cout << ticks << ' ' << loads << ' ' << computes << ' ' << stores;
    for (auto* place : deps) std::cout << ' ' << place->tokens.size();
    std::cout << '\n';
}
