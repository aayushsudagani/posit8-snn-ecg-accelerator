// ==============================================================================
// File   : rtl/fcsnn_posit/tb_fcsnn_posit8_accel.v
// Purpose: Runs N_BEATS real DS2 test beats through fcsnn_posit8_accel and
//          compares spike counts + predicted class with the golden reference
//          produced by hw_model.py (export_hardware.py).
// Files  : (in the run directory, written by export_hardware.py)
//          params.vh, w1_posit8.hex, w2_posit8.hex, w3_posit8.hex,
//          stim_u.hex   (N_BEATS * N_IN lines, one 8-bit code each)
//          golden.txt   ("<c0> <c1> <c2> <c3> <c4> <pred> <label>" per beat)
// ==============================================================================
`timescale 1ns / 1ps
module tb_fcsnn_posit8_accel;
    `include "params.vh"      // ES, BETA, N_IN, N_H1, N_H2, N_OUT, T, N_BEATS

    reg clk = 0, rst_n = 0, start = 0, u_we = 0;
    reg [8:0] u_addr = 0;
    reg [7:0] u_data = 0;
    wire busy, done;
    wire [2:0] pred_class;
    wire [5*N_OUT-1:0] spike_counts;

    always #5 clk = ~clk;   // 100 MHz

    fcsnn_posit8_accel #(
        .ES(ES), .T(T), .N_IN(N_IN), .N_H1(N_H1), .N_H2(N_H2), .N_OUT(N_OUT), .BETA(BETA),
        .W1_FILE("w1_posit8.hex"), .W2_FILE("w2_posit8.hex"), .W3_FILE("w3_posit8.hex")
    ) dut (
        .clk(clk), .rst_n(rst_n), .u_we(u_we), .u_addr(u_addr), .u_data(u_data),
        .start(start), .busy(busy), .done(done), .pred_class(pred_class), .spike_counts(spike_counts)
    );

    reg [7:0] stim [0:N_BEATS*N_IN-1];
    integer fd, r, b, k, errors, pred_ok, label_ok, cycles, total_cycles, nb;
    integer g[0:6];

    initial begin
        $readmemh("stim_u.hex", stim);
        nb = N_BEATS;                                   // +beats=N runs only the first N beats
        if ($value$plusargs("beats=%d", nb)) if (nb > N_BEATS) nb = N_BEATS;
        fd = $fopen("golden.txt", "r");
        errors = 0; pred_ok = 0; label_ok = 0; total_cycles = 0;
        repeat (3) @(posedge clk);
        rst_n = 1;
        for (b = 0; b < nb; b = b + 1) begin
            r = $fscanf(fd, "%d %d %d %d %d %d %d\n", g[0], g[1], g[2], g[3], g[4], g[5], g[6]);
            // load the N_IN input codes of this beat
            for (k = 0; k < N_IN; k = k + 1) begin
                @(negedge clk); u_we = 1; u_addr = k; u_data = stim[b*N_IN + k];
            end
            @(negedge clk); u_we = 0;
            start = 1; cycles = 0;
            @(negedge clk); start = 0;
            while (!done) begin @(posedge clk); cycles = cycles + 1; end
            total_cycles = total_cycles + cycles;
            if (spike_counts[4:0] == g[0] && spike_counts[9:5] == g[1] && spike_counts[14:10] == g[2] &&
                spike_counts[19:15] == g[3] && spike_counts[24:20] == g[4] && pred_class == g[5]) begin
                pred_ok = pred_ok + 1;
            end else begin
                errors = errors + 1;
                $display("MISMATCH beat %0d: RTL counts %0d %0d %0d %0d %0d pred %0d | golden %0d %0d %0d %0d %0d pred %0d",
                         b, spike_counts[4:0], spike_counts[9:5], spike_counts[14:10], spike_counts[19:15], spike_counts[24:20],
                         pred_class, g[0], g[1], g[2], g[3], g[4], g[5]);
            end
            if (pred_class == g[6]) label_ok = label_ok + 1;
            $display("beat %0d: label %0d pred %0d counts [%0d %0d %0d %0d %0d] %0d cycles",
                     b, g[6], pred_class, spike_counts[4:0], spike_counts[9:5], spike_counts[14:10],
                     spike_counts[19:15], spike_counts[24:20], cycles);
        end
        $display("==================================================");
        $display("RTL vs golden: %0d / %0d beats bit-exact (%0d mismatches)", pred_ok, nb, errors);
        $display("RTL vs true label: %0d / %0d correct", label_ok, nb);
        $display("Average cycles per beat: %0d", total_cycles / nb);
        if (errors == 0) $display("PASS"); else $display("FAIL");
        $finish;
    end
endmodule
