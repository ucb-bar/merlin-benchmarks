// Project TVM's actual VTA launches onto the fields consumed by EPFL's LPN.
// Use the same headers, bit widths and virtual memory as the linked simulator.
#include <vta/driver.h>
#include <vta/hw_spec.h>
#include "vmem/virtual_memory.h"

#include <fstream>
#include <stdexcept>

namespace {
void instruction(std::ostream& out, VTAInsn op, bool last) {
    const auto& m = op.mem;
    if (last != (m.opcode == VTA_OPCODE_FINISH))
        throw std::runtime_error("expected exactly one final VTA finish");
    const char *stage = "compute", *action = "sync", *tensor = "empty";
    unsigned x = 0, y = 0, begin = 0, end = 0, inner = 0, outer = 0, imm = 0;
    switch (m.opcode) {
    case VTA_OPCODE_LOAD:
    case VTA_OPCODE_STORE:
        x = m.x_size;
        y = m.y_size;
        if (m.opcode == VTA_OPCODE_STORE) {
            stage = "store";
            if (x) action = "store";
        } else if (m.memory_type == VTA_MEM_ID_INP || m.memory_type == VTA_MEM_ID_WGT) {
            stage = "load";
            if (x) {
                action = "load";
                tensor = m.memory_type == VTA_MEM_ID_INP ? "inp" : "wgt";
            }
        } else if (m.memory_type == VTA_MEM_ID_UOP) {
            if (x) action = "loadUop";
            if (x && m.sram_base + x * y > 2048)
                throw std::runtime_error("uop load exceeds Chisel CoreConfig");
        } else if (m.memory_type == VTA_MEM_ID_ACC) {
            if (x) action = "loadAcc";
        } else {
            throw std::runtime_error("unmodeled VTA transfer");
        }
        break;
    case VTA_OPCODE_GEMM:
    case VTA_OPCODE_ALU:
        action = m.opcode == VTA_OPCODE_ALU ? "alu" : "gemm";
        begin = op.gemm.uop_bgn;
        end = op.gemm.uop_end;
        inner = op.gemm.iter_in;
        outer = op.gemm.iter_out;
        if (m.opcode == VTA_OPCODE_ALU) imm = op.alu.use_imm;
        if (end <= begin || end > 2048 || !outer || !inner)
            throw std::runtime_error("invalid Chisel uop loop");
        break;
    case VTA_OPCODE_FINISH:
        // LPN reference.insns encodes the terminal marker as a load-stage sync.
        stage = "load";
        tensor = "finish";
        break;
    default:
        throw std::runtime_error("unmodeled VTA opcode");
    }
    out << "insn," << stage << ',' << action << ',' << tensor << ',' << x << ',' << y
        << ',' << begin << ',' << end << ',' << inner << ',' << outer << ',' << imm
        << ',' << m.pop_prev_dep << ',' << m.pop_next_dep
        << ',' << m.push_prev_dep << ',' << m.push_next_dep << '\n';
}
}  // namespace

extern "C" int __real_VTADeviceRun(VTADeviceHandle, vta_phy_addr_t, uint32_t, uint32_t);

extern "C" int __wrap_VTADeviceRun(VTADeviceHandle device, vta_phy_addr_t address,
                                   uint32_t count, uint32_t timeout) {
    if (const char* path = std::getenv("VTA_TIMING_TRACE")) {
        std::ofstream out;
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.open(path, std::ios::app);
        auto* memory = vta::vmem::VirtualMemoryManager::Global();
        auto* commands = static_cast<const VTAGenericInsn*>(memory->GetAddr(address));
        for (uint32_t i = 0; i < count; ++i) {
            VTAInsn op;
            op.generic = commands[i];
            instruction(out, op, i + 1 == count);
        }
        out << '\n';
        out.close();
    }
    return __real_VTADeviceRun(device, address, count, timeout);
}
