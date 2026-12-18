// ==============================================================================
// File   : rtl/fcsnn_posit/fcsnn_posit8_accel.v
// Module : fcsnn_posit8_accel
// Purpose: Posit(8,ES) FC-SNN ECG beat classifier  (N_IN -> N_H1 -> N_H2 -> N_OUT)
//
// Bit-exact implementation of hw_model.py (the contract with the trained model):
//   1. Integer rate encoder : acc += 4u ; spike if acc >= 255*T ; acc -= 255*T
//   2. Synaptic current     : EXACT sum of posit8 weights of active inputs in a
//                             wide fixed-point accumulator (quire), scale 2^F
//   3. LIF                  : v_int   = round(v_prev + I)
//                             v_decay = round(v_int * beta)
//                             spike   = v_decay >= 1.0 ; v_next = spike ? 0 : v_decay
//   4. Layer l+1 uses layer-l spikes of the SAME timestep
//   5. Output spike counts over T steps, argmax (lowest index wins ties)
//
// Architecture: one synapse per clock (sequential, BRAM-friendly 1-cycle read
// latency). Cycles per beat ~= T * (N_IN + sum_l N_l*(N_pre_l + 3)) ~ 2.7 M for
// 290-256-128-5 -> 27 ms at 100 MHz (a heartbeat lasts ~800 ms).
//
// Host interface: write the N_IN 8-bit input codes (250 ECG samples + 40 RR
// thermometer bits as 0/255) through u_we/u_addr/u_data, pulse start, wait for done.
// ==============================================================================
`timescale 1ns / 1ps

module fcsnn_posit8_accel #(
    parameter ES        = 1,
    parameter T         = 25,
    parameter N_IN      = 290,
    parameter N_H1      = 256,
    parameter N_H2      = 128,
    parameter N_OUT     = 5,
    parameter [7:0] BETA = 8'h3D,          // posit8(es) code of beta=0.9 (0x3A es0, 0x3D es1, 0x3E es2; set from params.vh)
    parameter W1_FILE   = "w1_posit8.hex",
    parameter W2_FILE   = "w2_posit8.hex",
    parameter W3_FILE   = "w3_posit8.hex"
)(
    input  wire                 clk,
    input  wire                 rst_n,
    // input-code loading
    input  wire                 u_we,
    input  wire [8:0]           u_addr,
    input  wire [7:0]           u_data,
    // control / result
    input  wire                 start,
    output reg                  busy,
    output reg                  done,
    output reg  [2:0]           pred_class,
    output reg  [5*N_OUT-1:0]   spike_counts      // 5 bits per class, class 0 in [4:0]
);
    // ---------------- posit helpers ----------------
    localparam F  = 6 * (1 << ES);
    localparam VW = 2*F + 2;
    `include "posit8_pkg.vh"

    localparam QW      = 2*F + 14;                 // quire: exact sum of up to 4096 weights
    localparam ENC_THR = 255 * T;
    localparam [7:0] P_ONE = 8'h40;               // posit 1.0 (any es)

    // ---------------- memories ----------------
    reg [7:0]  u_mem   [0:N_IN-1];
    reg [12:0] enc_acc [0:N_IN-1];
    reg [7:0]  w1 [0:N_H1*N_IN-1];
    reg [7:0]  w2 [0:N_H2*N_H1-1];
    reg [7:0]  w3 [0:N_OUT*N_H2-1];
    reg [7:0]  v1 [0:N_H1-1];
    reg [7:0]  v2 [0:N_H2-1];
    reg [7:0]  v3 [0:N_OUT-1];
    reg [4:0]  cnt[0:N_OUT-1];

    reg [N_IN-1:0] s_in;
    reg [N_H1-1:0] s1;
    reg [N_H2-1:0] s2;
    reg [N_OUT-1:0] s3;

    initial begin
        $readmemh(W1_FILE, w1);
        $readmemh(W2_FILE, w2);
        $readmemh(W3_FILE, w3);
    end

    always @(posedge clk) if (u_we && u_addr < N_IN) u_mem[u_addr] <= u_data;

    // ---------------- FSM ----------------
    localparam S_IDLE = 4'd0, S_CLR = 4'd1, S_ENC = 4'd2, S_ACC = 4'd3,
               S_UPD1 = 4'd4, S_UPD2 = 4'd5, S_CNT = 4'd6, S_ARG = 4'd7, S_DONE = 4'd8;

    reg [3:0]  state;
    reg [4:0]  t;                 // timestep
    reg [1:0]  layer;             // 0: in->h1, 1: h1->h2, 2: h2->out
    reg [8:0]  n;                 // post-synaptic neuron index
    reg [9:0]  j;                 // pre-synaptic index (also clear / encode index)
    reg [16:0] wbase;             // n * n_pre

    reg [7:0]  w_rd;              // registered weight read (BRAM latency 1)
    reg        spk_rd, rd_valid;
    reg signed [QW-1:0] quire;
    reg [7:0]  v_int_r;
    reg [7:0]  v_cur;             // current membrane (posit byte)

    // layer geometry
    wire [9:0] n_pre  = (layer == 2'd0) ? N_IN : (layer == 2'd1) ? N_H1 : N_H2;
    wire [8:0] n_post = (layer == 2'd0) ? N_H1 : (layer == 2'd1) ? N_H2 : N_OUT;

    // pre-synaptic spike of index j for the current layer
    wire pre_spk = (layer == 2'd0) ? s_in[j] : (layer == 2'd1) ? s1[j] : s2[j];

    // ---- decoders (function results go into sized wires first) ----
    wire signed [VW-1:0]     w_dec     = p8_decode(w_rd);
    wire signed [VW-1:0]     vcur_dec  = p8_decode(v_cur);
    wire signed [VW-1:0]     vint_dec  = p8_decode(v_int_r);
    wire signed [VW-1:0]     beta_val  = p8_decode(BETA);
    wire signed [2*VW+1:0]   w_dec_x   = w_dec;              // sign-extended
    wire signed [2*VW+1:0]   vcur_x    = vcur_dec;
    wire signed [2*VW+1:0]   quire_x   = quire;

    // ---- LIF datapath (evaluated in S_UPD1 / S_UPD2, see below) ----
    reg  signed [2*VW+1:0]   v_sum, v_prod;
    reg  [7:0]               v_decay, v_next;
    reg                      spike;

    wire [12:0] enc_sum  = enc_acc[j] + {u_mem[j], 2'b00};
    wire        enc_fire = (enc_sum >= ENC_THR);

    integer i;
    reg [2:0] best;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE; busy <= 1'b0; done <= 1'b0;
            pred_class <= 3'd0; spike_counts <= 0;
            t <= 0; layer <= 0; n <= 0; j <= 0; wbase <= 0;
            rd_valid <= 1'b0; spk_rd <= 1'b0; w_rd <= 8'h00; quire <= 0;
        end else begin
            case (state)
            // ------------------------------------------------------------
            S_IDLE: begin
                if (start) begin
                    busy <= 1'b1; done <= 1'b0; j <= 0; state <= S_CLR;
                end
            end
            // clear encoder accumulators, membranes and counters
            S_CLR: begin
                enc_acc[j] <= 13'd0;
                if (j < N_H1)  v1[j] <= 8'h00;
                if (j < N_H2)  v2[j] <= 8'h00;
                if (j < N_OUT) begin v3[j] <= 8'h00; cnt[j] <= 5'd0; end
                if (j == N_IN - 1) begin j <= 0; t <= 0; state <= S_ENC; end
                else j <= j + 1;
            end
            // integer rate encoder for timestep t
            S_ENC: begin
                s_in[j]    <= enc_fire;
                enc_acc[j] <= enc_fire ? (enc_sum - ENC_THR) : enc_sum;
                if (j == N_IN - 1) begin
                    j <= 0; layer <= 2'd0; n <= 0; wbase <= 0; quire <= 0; rd_valid <= 1'b0;
                    state <= S_ACC;
                end else j <= j + 1;
            end
            // accumulate synaptic current of neuron n (1 synapse / clock, 1-cycle read latency)
            S_ACC: begin
                if (j < n_pre) begin
                    case (layer)
                        2'd0: w_rd <= w1[wbase + j];
                        2'd1: w_rd <= w2[wbase + j];
                        default: w_rd <= w3[wbase + j];
                    endcase
                    spk_rd   <= pre_spk;
                    rd_valid <= 1'b1;
                    j <= j + 1;
                end else begin
                    rd_valid <= 1'b0;
                end
                if (rd_valid && spk_rd) quire <= quire + w_dec_x[QW-1:0];
                if (j == n_pre && rd_valid) begin
                    // last read is being accumulated this cycle; LIF next
                    case (layer)
                        2'd0: v_cur <= v1[n];
                        2'd1: v_cur <= v2[n];
                        default: v_cur <= v3[n];
                    endcase
                    state <= S_UPD1;
                end
            end
            S_UPD1: begin
                v_sum   = vcur_x + quire_x;                            // exact, scale 2^F
                v_int_r <= p8_round_f(v_sum);                         // v_int = round(v_prev + I)
                state   <= S_UPD2;
            end
            S_UPD2: begin
                v_prod  = vint_dec * beta_val;                         // exact, scale 2^2F
                v_decay = p8_round_2f(v_prod);                        // round(v_int * beta)
                spike   = ($signed(v_decay) >= $signed(P_ONE));       // fire if v >= 1.0
                v_next  = spike ? 8'h00 : v_decay;                    // hard reset
                case (layer)
                    2'd0: begin v1[n] <= v_next; s1[n] <= spike; end
                    2'd1: begin v2[n] <= v_next; s2[n] <= spike; end
                    default: begin v3[n] <= v_next; s3[n] <= spike; end
                endcase
                quire <= 0; j <= 0;
                if (n == n_post - 1) begin
                    n <= 0; wbase <= 0;
                    if (layer == 2'd2) state <= S_CNT;
                    else begin layer <= layer + 2'd1; state <= S_ACC; end
                end else begin
                    n <= n + 1; wbase <= wbase + n_pre; state <= S_ACC;
                end
            end
            // accumulate output spikes, next timestep
            S_CNT: begin
                for (i = 0; i < N_OUT; i = i + 1) cnt[i] <= cnt[i] + s3[i];
                if (t == T - 1) state <= S_ARG;
                else begin t <= t + 1; j <= 0; state <= S_ENC; end
            end
            S_ARG: begin
                best = 3'd0;
                for (i = 1; i < N_OUT; i = i + 1) if (cnt[i] > cnt[best]) best = i;
                pred_class <= best;
                for (i = 0; i < N_OUT; i = i + 1) spike_counts[5*i +: 5] <= cnt[i];
                state <= S_DONE;
            end
            S_DONE: begin
                busy <= 1'b0; done <= 1'b1;
                if (!start) state <= S_IDLE;
            end
            default: state <= S_IDLE;
            endcase
        end
    end
endmodule
