// ==============================================================================
// File   : rtl/fcsnn_posit/tb_posit8_units.v
// Purpose: Checks p8_decode (all 256 codes) and p8_round_f / p8_round_2f
//          (random values + every exact tie) against vectors from hw_model.py.
// Run    : iverilog -g2012 -DES_VAL=1 -I . -o tbu tb_posit8_units.v && vvp tbu
// Files  : unit_decode_es<ES>.txt  -> "<code> <value*2^F>"
//          unit_round_es<ES>.txt   -> "<sel> <x> <expected code>"   sel 0: x*2^F, 1: x*2^2F
// ==============================================================================
`timescale 1ns / 1ps
`ifndef ES_VAL
`define ES_VAL 1
`endif
module tb_posit8_units;
    localparam ES = `ES_VAL;
    localparam F  = 6 * (1 << ES);
    localparam VW = 2*F + 2;
    `include "posit8_pkg.vh"

    integer fd, code, sel, r, errors, checks;
    reg signed [127:0] val, x;
    reg [7:0] exp_code, got;
    reg [8*64-1:0] fname;

    initial begin
        errors = 0; checks = 0;
        $sformat(fname, "unit_decode_es%0d.txt", ES);
        fd = $fopen(fname, "r");
        if (fd == 0) begin $display("cannot open %0s", fname); $finish; end
        while (!$feof(fd)) begin
            r = $fscanf(fd, "%d %d\n", code, val);
            if (r == 2) begin
                checks = checks + 1;
                if ($signed(p8_decode(code[7:0])) != val) begin
                    if (errors < 10) $display("DECODE MISMATCH code=%02h got=%0d exp=%0d", code[7:0], $signed(p8_decode(code[7:0])), val);
                    errors = errors + 1;
                end
            end
        end
        $fclose(fd);

        $sformat(fname, "unit_round_es%0d.txt", ES);
        fd = $fopen(fname, "r");
        if (fd == 0) begin $display("cannot open %0s", fname); $finish; end
        while (!$feof(fd)) begin
            r = $fscanf(fd, "%d %d %d\n", sel, x, code);
            if (r == 3) begin
                checks = checks + 1;
                exp_code = code[7:0];
                got = (sel == 0) ? p8_round_f(x[2*VW+1:0]) : p8_round_2f(x[2*VW+1:0]);
                if (got !== exp_code) begin
                    if (errors < 10) $display("ROUND MISMATCH sel=%0d x=%0d got=%02h exp=%02h", sel, x, got, exp_code);
                    errors = errors + 1;
                end
            end
        end
        $fclose(fd);
        if (errors == 0) $display("PASS: posit8 es=%0d units, %0d checks", ES, checks);
        else             $display("FAIL: %0d / %0d checks wrong", errors, checks);
        $finish;
    end
endmodule
