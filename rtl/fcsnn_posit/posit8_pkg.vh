// ==============================================================================
// File   : rtl/fcsnn_posit/posit8_pkg.vh
// Purpose: Posit(8, ES) helper functions shared by the FC-SNN accelerator.
//
// Coding rule: assign a function result to an explicitly sized wire/reg before
// using it in a wider expression (some simulators/synthesizers mis-size
// function calls that appear inside wide arithmetic expressions).
//
// Include INSIDE a module that defines:
//     localparam ES = <0|1|2>;
//     localparam F  = 6 * (1 << ES);   // minpos = 2^-F, every posit8 value = k * 2^-F
//     localparam VW = 2*F + 2;         // width of a decoded value (signed, scale 2^F)
//
// p8_decode(p)          : posit byte -> signed integer value * 2^F (exact)
// p8_round_f(x)         : signed value * 2^F   -> nearest posit byte
// p8_round_2f(x)        : signed value * 2^2F  -> nearest posit byte
//
// Rounding = nearest value; an exact tie goes to the LOWER value (towards -inf);
// values beyond +-maxpos saturate. This matches torch.bucketize in
// quantization.py and hw_model.py bit for bit. (It is NOT the posit-standard
// round-to-nearest-even on the bit string, which can differ at regime edges.)
//
// Encoding is done with a 7-step binary search over the 128 non-negative posit
// codes (posit codes are monotonic), comparing 2|x| with the sum of two adjacent
// decoded values, so no rounding table is needed.
// ==============================================================================

// ---------------------------------------------------------------------------
// Decode: byte -> signed fixed-point value scaled by 2^F
// ---------------------------------------------------------------------------
function automatic signed [VW-1:0] p8_decode;
    input [7:0] p;
    reg   [7:0] mag;
    reg         sgn, r0, run;
    reg   [3:0] m, nrem, nexp, nf;
    reg   [6:0] fmask, emask, frac, ebits;
    reg   [3:0] e;
    integer     i, k, sh;
    reg   [VW-1:0] v;
    begin
        if (p == 8'h00 || p == 8'h80) begin
            p8_decode = {VW{1'b0}};               // 0 (NaR is never produced)
        end else begin
            sgn = p[7];
            mag = sgn ? (~p + 8'd1) : p;          // two's complement magnitude
            r0  = mag[6];
            // regime run length m: number of leading bits (from bit 6) equal to r0
            m = 4'd0; run = 1'b1;
            for (i = 6; i >= 0; i = i - 1) begin
                if (run && (mag[i] == r0)) m = m + 4'd1;
                else run = 1'b0;
            end
            k    = r0 ? (m - 1) : -m;
            nrem = (m >= 4'd6) ? 4'd0 : (4'd6 - m);   // bits left after regime + terminator
            nexp = (nrem < ES) ? nrem : ES;
            nf   = nrem - nexp;
            // fraction = low nf bits, exponent = next nexp bits (left aligned to ES bits)
            fmask = (7'd1 << nf) - 7'd1;
            emask = (7'd1 << nexp) - 7'd1;
            frac  = mag[6:0] & fmask;
            ebits = (mag[6:0] >> nf) & emask;
            e     = ebits[3:0] << (ES - nexp);
            // value = 2^(k*2^ES + e) * (1 + frac/2^nf)  ->  ((2^nf + frac) << sh) * 2^-F
            sh = F + k * (1 << ES) + e - nf;      // always >= 0 because minpos = 2^-F
            v  = {{(VW-8){1'b0}}, 1'b1, 7'd0} >> (7 - nf);   // 2^nf
            v  = (v + frac) << sh;
            p8_decode = sgn ? -$signed(v) : $signed(v);
        end
    end
endfunction

// ---------------------------------------------------------------------------
// Core rounding of a non-negative magnitude a (scale 2^(F+SH)) to a code 0..127.
// tie_up = 0: ties go to the smaller magnitude; tie_up = 1: to the larger one.
// ---------------------------------------------------------------------------
function automatic [6:0] p8_round_mag;
    input [2*VW+1:0] a;        // magnitude, scale 2^(F+sh_in)
    input integer    sh_in;    // 0 for scale 2^F, F for scale 2^2F
    input            tie_up;
    reg   [6:0]      c, cand;
    reg   [2*VW+2:0] lhs, rhs;
    reg   [VW-1:0]   d_lo, d_hi;           // decoded values held in explicitly sized regs
    integer          b;
    begin
        c = 7'd0;
        for (b = 6; b >= 0; b = b - 1) begin
            cand = c | (7'd1 << b);
            // midpoint between codes cand-1 and cand, times 2, at scale 2^(F+sh_in)
            d_lo = p8_decode({1'b0, cand - 7'd1});
            d_hi = p8_decode({1'b0, cand});
            rhs  = {{(VW+3){1'b0}}, d_lo};
            rhs  = (rhs + {{(VW+3){1'b0}}, d_hi}) << sh_in;
            lhs = {a, 1'b0};
            if (tie_up ? (lhs >= rhs) : (lhs > rhs)) c = cand;
        end
        p8_round_mag = c;
    end
endfunction

// signed value * 2^F (width QW_IN) -> posit byte
function automatic [7:0] p8_round_f;
    input signed [2*VW+1:0] x;
    reg   [2*VW+1:0] a;
    reg   [6:0]      c;
    begin
        if (x < 0) begin
            a = -x;
            c = p8_round_mag(a, 0, 1'b1);        // negative: tie -> more negative
            p8_round_f = (c == 0) ? 8'h00 : (~{1'b0, c} + 8'd1);
        end else begin
            a = x;
            c = p8_round_mag(a, 0, 1'b0);        // positive: tie -> smaller
            p8_round_f = {1'b0, c};
        end
    end
endfunction

// signed value * 2^(2F) -> posit byte
function automatic [7:0] p8_round_2f;
    input signed [2*VW+1:0] x;
    reg   [2*VW+1:0] a;
    reg   [6:0]      c;
    begin
        if (x < 0) begin
            a = -x;
            c = p8_round_mag(a, F, 1'b1);
            p8_round_2f = (c == 0) ? 8'h00 : (~{1'b0, c} + 8'd1);
        end else begin
            a = x;
            c = p8_round_mag(a, F, 1'b0);
            p8_round_2f = {1'b0, c};
        end
    end
endfunction
