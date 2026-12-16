// Per-tile write-transport state, sampled at each falling edge for tb_runtime_finish.sv,
// which inspects it at falling edge + 1ps so all 16 samples belong to one snapshot.
// Stranded-line predicate: a closed store DMA whose 64-bit coalescing line holds
// accepted words that no later event can write to a bank. bank_wr_en needs a new accept
// (impossible once ingress is closed: VALID steps need data_mux != 0, STATIC steps need
// valid_gate == 0, and no start pulse is pending) or is_last (set only by a loop step).
// Such words are never written, and dma_pending would otherwise hold the drain wait until
// its bound (+TB_DRAIN_MAX).
module tb_tile_drain_observer (
    input logic clk,
    input logic reset,
    input logic [3:0] tile,
    input logic ingress_closed,
    input logic clocks_forced,
    input logic dma_pending,
    input logic ring_pending,
    input logic processor_pending,
    input logic bank_pending,
    input logic dma_accept,
    input logic dma_is_last,
    input logic dma_bank_wr_en,
    input logic [7:0] dma_cache_strb,
    input logic [21:0] dma_last_addr
);
    timeunit 1ps;
    timeprecision 1ps;
    logic stranded;
    assign stranded = ingress_closed && !dma_accept && !dma_is_last && !dma_bank_wr_en &&
                      (dma_cache_strb != 8'h0);
    always @(negedge clk) begin
        if (!reset)
            $root.top.dut.tb_observer.sample_tile(
                tile, ingress_closed, clocks_forced, dma_pending,
                ring_pending, processor_pending, bank_pending,
                stranded, dma_cache_strb, dma_last_addr, $time);
    end
endmodule

bind glb_tile tb_tile_drain_observer tb_drain_observer (
    .clk(clk), .reset(reset), .tile(glb_tile_id),
    .clocks_forced(clk_en_master),
    .ingress_closed(
        (cfg_st_dma_ctrl.mode == 2'd0 || cfg_st_dma_ctrl.mode == 2'd1) &&
        (cfg_st_dma_ctrl.data_mux == 2'd0) &&
        ((cfg_st_dma_ctrl.valid_mode == 2'd0) ||
         ((cfg_st_dma_ctrl.valid_mode == 2'd2) &&
          glb_store_dma.cycle_stride_sched_gen.valid_gate)) &&
        !strm_f2g_start_pulse &&
        !glb_store_dma.st_dma_start_pulse_next &&
        !glb_store_dma.st_dma_start_pulse_r),
    .dma_pending(
        glb_store_dma.strm_wr_en_w || glb_store_dma.is_last ||
        glb_store_dma.bank_wr_en || (|glb_store_dma.bank_wr_strb_cache_r) ||
        wr_packet_dma2bank.wr_en || wr_packet_dma2ring.wr_en),
    .ring_pending(
        strm_wr_en_w2e_wsti || strm_wr_en_e2w_esti ||
        strm_wr_en_w2e_esto || strm_wr_en_e2w_wsto ||
        wr_packet_ring2bank.wr_en),
    .processor_pending(
        if_proc_wst_s_wr_en || if_proc_est_m_wr_en ||
        wr_packet_procsw2bank.wr_en),
    .bank_pending(
        wr_packet_sw2bankarr[0].wr_en || wr_packet_sw2bankarr[1].wr_en ||
        glb_bank_0.mem_wr_en || glb_bank_1.mem_wr_en ||
        glb_bank_0.glb_bank_memory.sram_wen_d ||
        glb_bank_1.glb_bank_memory.sram_wen_d),
    .dma_accept(glb_store_dma.strm_wr_en_w),
    .dma_is_last(glb_store_dma.is_last),
    .dma_bank_wr_en(glb_store_dma.bank_wr_en),
    .dma_cache_strb(glb_store_dma.bank_wr_strb_cache_r),
    .dma_last_addr(glb_store_dma.last_strm_wr_addr_r)
);

// Two outer registered ingress stages can inject writes after tile-local
// state was momentarily empty; account for both external and delayed enables.
module tb_global_drain_observer (
    input logic clk,
    input logic reset,
    input logic pending
);
    timeunit 1ps;
    timeprecision 1ps;
    always @(negedge clk) begin
        if (!reset)
            $root.top.dut.tb_observer.sample_global(pending, $time);
    end
endmodule

bind global_buffer tb_global_drain_observer tb_global_pending (
    .clk(clk), .reset(reset),
    .pending(proc_wr_en || proc_wr_en_d || if_sram_cfg_wr_en || sram_cfg_wr_en_d)
);
