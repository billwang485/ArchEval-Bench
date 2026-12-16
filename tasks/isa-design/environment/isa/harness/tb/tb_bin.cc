// Copyright 2020 ETH Zurich and University of Bologna.
// Solderpad Hardware License, Version 0.51, see LICENSE for details.
// SPDX-License-Identifier: SHL-0.51

#include <stdio.h>

#include "Vtestharness__Dpi.h"
#include "sim.hh"
#include "tb_lib.hh"
#include "verilated.h"

extern std::unique_ptr<sim::Sim> s;
namespace sim {
extern vluint64_t TIME;
}

// task: the testbench's request (testharness.sv) for the memory's action on the harness's
// control word (tb_lib.hh).
extern "C" void mx_tb_control(int value) {
    std::lock_guard<std::mutex> guard(sim::MEM.lock);
    sim::MEM.mx_control((uint32_t)value);
}

// task: whether an instruction fetch's address is in the program's code (testharness.sv).
extern "C" int mx_tb_code(long long addr) {
    std::lock_guard<std::mutex> guard(sim::MEM.lock);
    return sim::MEM.mx_code((uint64_t)addr) ? 1 : 0;
}

int main(int argc, char **argv, char **env) {
    // Write binary path to .rtlbinary for the `make annotate` target
    FILE *fd;
    fd = fopen(".rtlbinary", "w");
    if (fd != NULL && argc >= 2) {
        fprintf(fd, "%s\n", argv[1]);
        fclose(fd);
    } else {
        fprintf(stderr, "Warning: Failed to write binary name to .rtlbinary\n");
    }

    s = std::make_unique<sim::Sim>(argc, argv);
    int rc = s->run();
    // task: the simulation's length (testbench evaluation steps, a fixed number per clock
    // cycle) into a file of the simulation's directory, for the regression list's comparison.
    FILE *len = fopen("sim_steps.txt", "w");
    if (len != NULL) {
        fprintf(len, "%llu\n", (unsigned long long)sim::TIME);
        fclose(len);
    }
    return rc;
}
