// Setup and closing steps of the complete-invocation protocol (+TB_RUNTIME_CONTRACT).
// Include after AXI driver definitions. Failures go through the observer so the event
// trace is flushed before $fatal aborts.
// Bounds (cycles): +TB_KERNEL_MAX_WAIT=<n> for each G2F/F2G interrupt wait (default
// MAX_WAIT), +TB_DRAIN_MAX=<n> for the post-closure drain and the reset (default 4096).
int Tb_kernel_max_wait = 0;
int Tb_drain_max = 4096;
task Tb_read_limits();
    if (!$value$plusargs("TB_KERNEL_MAX_WAIT=%d", Tb_kernel_max_wait))
        Tb_kernel_max_wait = MAX_WAIT;
    if (!$value$plusargs("TB_DRAIN_MAX=%d", Tb_drain_max))
        Tb_drain_max = 4096;
    if (Tb_kernel_max_wait <= 0 || Tb_drain_max <= 0)
        $root.top.dut.tb_observer.fail("Invalid TB_KERNEL_MAX_WAIT or TB_DRAIN_MAX");
    $display("TB_LIMITS kernel_max_wait=%0d drain_max=%0d", Tb_kernel_max_wait,
             Tb_drain_max);
endtask

task Tb_hold_setup();
    longint unsigned start_cycle;
    // Stall all CGRA columns before any configuration is written (the stall register
    // resets to zero).
    addr = `GLC_CGRA_STALL_R;
    data = 32'hffffffff;
    AxilDriver_write();
    addr = `GLC_CGRA_STALL_R;
    AxilDriver_read();
    if (data !== 32'hffffffff)
        $root.top.dut.tb_observer.fail("Setup stall register did not take effect");
    start_cycle = Env_cycle_count;
    forever begin
        @(negedge p_ifc.clk);
        #1ps;
        if ($root.top.dut.tb_observer.cgra_stall === 32'hffffffff) break;
        if (Env_cycle_count - start_cycle >= MAX_WAIT)
            $root.top.dut.tb_observer.fail("Actual CGRA stall did not propagate before setup");
    end
    $root.top.dut.tb_observer.arm_setup();
endtask

task Tb_finish_runtime_call();
    bit [CGRA_AXI_DATA_WIDTH-1:0] saved_ctrl, closed_ctrl;
    bit [CGRA_AXI_ADDR_WIDTH-1:0] ctrl_addr;
    longint unsigned begin_cycle;

    // Force the GLB tile clocks on while issued work drains.
    addr = `GLC_GLB_CLK_EN_MASTER_R;
    data = 32'h0000ffff;
    AxilDriver_write();
    addr = `GLC_GLB_CLK_EN_MASTER_R;
    AxilDriver_read();
    if (data[15:0] !== 16'hffff)
        $root.top.dut.tb_observer.fail("GLB drain clocks not enabled");

    for (int tile_id = 0; tile_id < 16; tile_id++) begin
        // Store-DMA control register of tile tile_id (12-bit AXI address, 4-bit tile select).
        ctrl_addr = 13'h1010 + (tile_id << 8);
        addr = ctrl_addr;
        AxilDriver_read();
        saved_ctrl = data;
        // Accepted settings: mode 0 or 1, valid_mode 0 or 2 (the two cases the closure
        // predicate in tb_drain_observer.sv covers). Clearing bits 5:4 closes the ingress.
        if (saved_ctrl[1:0] > 2'd1 ||
            (saved_ctrl[3:2] != 2'd0 && saved_ctrl[3:2] != 2'd2))
            $root.top.dut.tb_observer.fail("Unsupported store DMA mode at invocation end");
        closed_ctrl = saved_ctrl & ~32'h00000030;
        addr = ctrl_addr;
        data = closed_ctrl;
        AxilDriver_write();
        addr = ctrl_addr;
        AxilDriver_read();
        if (data[6:0] !== closed_ctrl[6:0])
            $root.top.dut.tb_observer.fail("Store ingress configuration did not take effect");
    end

    addr = `GLC_CGRA_STALL_R;
    data = 32'hffffffff;
    AxilDriver_write();
    addr = `GLC_CGRA_STALL_R;
    AxilDriver_read();
    if (data !== 32'hffffffff)
        $root.top.dut.tb_observer.fail("CGRA stall did not take effect");

    begin_cycle = Env_cycle_count;
    forever begin
        @(negedge p_ifc.clk);
        #1ps;
        if ($root.top.dut.tb_observer.transport_drained()) break;
        // Accepted words left in a closed coalescing line are never written: fail now
        // instead of waiting for the drain bound.
        if ($root.top.dut.tb_observer.any_stranded()) begin
            $root.top.dut.tb_observer.report_stranded();
            $root.top.dut.tb_observer.fail("Accepted store words stranded in a closed DMA coalescing line");
        end
        if (Env_cycle_count - begin_cycle >= Tb_drain_max) begin
            $display("Drain states: closed=%h clocks=%h dma=%h ring=%h proc=%h bank=%h",
                $root.top.dut.tb_observer.closed_tiles,
                $root.top.dut.tb_observer.clocked_tiles,
                $root.top.dut.tb_observer.dma_pending_tiles,
                $root.top.dut.tb_observer.ring_pending_tiles,
                $root.top.dut.tb_observer.processor_pending_tiles,
                $root.top.dut.tb_observer.bank_pending_tiles);
            $root.top.dut.tb_observer.fail("Write transport did not drain within TB_DRAIN_MAX cycles");
        end
    end
    // This task does not read expected output values. Output words are checked later by the
    // readback compare in kernel.sv and by completion_reducer.py over the event trace.
endtask

// Record the store-DMA control word that the configuration writes to each tile and write it
// with bits 5:4 cleared, so no store DMA accepts data during configuration and preload;
// Tb_open_store_ingress writes the recorded words at the start of the timed invocation.
// Config transactions are serialized.
bit [31:0] Tb_store_control[16];
bit [15:0] Tb_store_present;
task Tb_begin_setup();
    Tb_store_present = 0;
    for (int i = 0; i < 16; i++) Tb_store_control[i] = 0;
endtask

task Tb_write_setup_configs(input Config configs[]);
    int tile_id;
    foreach (configs[i]) begin
        addr = configs[i].addr;
        data = configs[i].data;
        if (addr == `GLC_GLOBAL_RESET_R || addr == `GLC_STREAM_START_PULSE_R)
            $root.top.dut.tb_observer.fail("Reset/start command in static setup configuration");
        if (addr >= 13'h1000 && (addr & 13'h00ff) == 13'h0010) begin
            tile_id = (addr >> 8) & 15;
            if (data[1:0] > 2'd1 || (data[3:2] != 0 && data[3:2] != 2))
                $root.top.dut.tb_observer.fail("Unsupported store DMA mode in configuration");
            Tb_store_control[tile_id] = data;
            Tb_store_present[tile_id] = 1;
            data = data & ~32'h00000030;
        end
        AxilDriver_write();
    end
endtask

task Tb_wait_preload();
    longint unsigned begin_cycle;
    begin_cycle = Env_cycle_count;
    forever begin
        @(negedge p_ifc.clk);
        #1ps;
        if ($root.top.dut.tb_observer.write_transport_empty() &&
            $root.top.dut.tb_observer.closed_tiles === 16'hffff) break;
        if (Env_cycle_count - begin_cycle >= MAX_WAIT)
            $root.top.dut.tb_observer.fail("Setup write transport or ingress did not settle before invocation");
    end
endtask

task Tb_open_store_ingress();
    for (int i = 0; i < 16; i++) begin
        if (Tb_store_present[i]) begin
            addr = 13'h1010 + (i << 8);
            data = Tb_store_control[i];
            AxilDriver_write();
            addr = 13'h1010 + (i << 8);
            AxilDriver_read();
            if (data[6:0] !== Tb_store_control[i][6:0])
                $root.top.dut.tb_observer.fail("Timed store ingress reopen did not take effect");
        end
    end
endtask

task Tb_reset_after_drain();
    longint unsigned begin_cycle;
    // Global-controller reset command after all accepted writes are in SRAM. The GLB SRAM
    // has no reset, so the output readback that follows still reads the written words;
    // the GC stall and clock controls keep their values.
    $root.top.dut.tb_observer.arm_runtime_reset();
    addr = `GLC_GLOBAL_RESET_R;
    data = 32'd8;
    AxilDriver_write();
    begin_cycle = Env_cycle_count;
    forever begin
        @(negedge p_ifc.clk);
        #1ps;
        if ($root.top.dut.tb_observer.reset_seen &&
            $root.top.dut.tb_observer.reset_released &&
            $root.top.dut.tb_observer.transport_drained()) break;
        if (Env_cycle_count - begin_cycle >= Tb_drain_max)
            $root.top.dut.tb_observer.fail("Actual reset or post-reset transport did not complete");
    end
    $root.top.dut.tb_observer.finish_runtime_reset();
endtask
