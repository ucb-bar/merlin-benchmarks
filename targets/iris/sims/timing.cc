// Drive one pinned Compute128 scheduler with an always-ready command stream.
#include <overlap_completion_command_queues_tk.hpp>
#include <rvv_fadd_eg_source_v1.hpp>
#include <rvv_integer_eg_source_v1.hpp>

#include <charconv>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

unsigned number(const std::string &s) {
    unsigned v;
    const auto end = s.data() + s.size();
    auto result = std::from_chars(s.data(), end, v);
    if (result.ec != std::errc{} || result.ptr != end)
        throw std::invalid_argument("expected unsigned decimal, got " + s);
    return v;
}

struct Count {
    uint64_t issues = 0, last_issue = 0, last_write = 0, macs = 0;
};

// One offer per cycle. Retry the same command when the input queue is full.
template <class Unit, class Command, class Observe>
Count measure(const std::vector<Command> &commands, Observe observe) {
    Unit unit;
    Count result;
    size_t next = 0;
    for (uint64_t cycle = 0; next < commands.size() || !unit.empty(); ++cycle) {
        std::optional<Command> offer;
        if (next < commands.size()) offer = commands[next];
        const auto edge = unit.step(cycle, offer);
        if (edge.input_fire) ++next;
        if (edge.issue) {
            ++result.issues;
            result.last_issue = cycle;
        }
        observe(result, edge, cycle);
    }
    return result;
}

template <class Unit, class Command>
Count vector_add(unsigned sew, unsigned lmul, const std::vector<std::string> &lines) {
    std::vector<Command> commands;
    for (const auto &line : lines) {
        std::istringstream row(line);
        std::string vd, vs2, vs1, extra;
        if (!(row >> vd >> vs2 >> vs1) || row >> extra)
            throw std::invalid_argument("expected vd vs2 vs1 as register numbers");
        const auto n = commands.size();
        commands.push_back(
            {n + 1, unsigned(n % 32), number(vd), number(vs1), number(vs2), sew, lmul});
    }
    return measure<Unit>(commands, [](Count &count, const auto &edge, uint64_t cycle) {
        if (edge.write) count.last_write = cycle;
    });
}

Count outer_product(bool fp8, unsigned tm, unsigned tn, unsigned tk,
                    const std::vector<std::string> &lines) {
    using namespace iris::opu_entry;
    std::vector<CommandTK> commands;
    for (const auto &line : lines)
        commands.push_back({commands.size() + 1, number(line), tm, tn, fp8, tk});
    return measure<CommandQueuesTK>(commands, [](Count &count, const auto &edge, uint64_t cycle) {
        if (!edge.issue) return;
        count.macs += edge.issue->macs;
        // riscv/iris_opu_entry_overlap.inc at 036a9d835d, opu write callback.
        count.last_write = cycle + (edge.issue->command.fp8 ? 3 : 1);
    });
}

int main(int argc, char **argv) try {
    const std::string op = argc > 1 ? argv[1] : "";
    const bool rvv = op == "vadd.vv" || op == "vfadd.vv";
    if (!(rvv && argc == 4) && !((op == "opu.fp8" || op == "opu.i8") && argc == 5))
        throw std::invalid_argument(
            "usage: timing {vadd.vv|vfadd.vv} SEW LMUL or timing {opu.fp8|opu.i8} TM TN TK");
    std::vector<std::string> lines;
    for (std::string line; std::getline(std::cin, line);)
        lines.push_back(line);
    if (lines.empty() || !std::cin.eof()) throw std::invalid_argument("expected commands on stdin");

    Count result;
    const unsigned a = number(argv[2]), b = number(argv[3]);
    if (op == "vadd.vv") {
        using namespace iris::rvv_integer_source;
        result = vector_add<Scheduler, Command>(a, b, lines);
    } else if (op == "vfadd.vv") {
        using namespace iris::rvv_fadd_source;
        result = vector_add<Scheduler, Command>(a, b, lines);
    } else {
        result = outer_product(op == "opu.fp8", a, b, number(argv[4]), lines);
    }
    std::cout << "{\"model\":\"iris-compute128\",\"op\":\"" << op << "\""
              << ",\"commands\":" << lines.size() << ",\"issues\":" << result.issues
              << ",\"last_issue_edge\":" << result.last_issue
              << ",\"last_write_edge\":" << result.last_write
              << ",\"cycles_through_write\":" << result.last_write + 1;
    if (rvv)
        std::cout << ",\"sew\":" << a << ",\"lmul\":" << b;
    else
        std::cout << ",\"tm\":" << a << ",\"tn\":" << b << ",\"tk\":" << number(argv[4])
                  << ",\"macs\":" << result.macs;
    std::cout << "}\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
