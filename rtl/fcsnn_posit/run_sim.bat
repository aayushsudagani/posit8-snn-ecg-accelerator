@echo off
REM Simulate the posit8 FC-SNN accelerator against the golden reference (Windows, Icarus Verilog).
REM Usage (from the repository root):  rtl\fcsnn_posit\run_sim.bat
set RTL=%~dp0
set DATA=%1
if "%DATA%"=="" set DATA=hardware\fcsnn_posit8
pushd %DATA%
for %%e in (0 1 2) do (
  iverilog -g2012 -DES_VAL=%%e -I "%RTL%" -o tb_units_%%e "%RTL%tb_posit8_units.v"
  vvp -n tb_units_%%e
)
iverilog -g2012 -I . -I "%RTL%" -o tb_accel "%RTL%tb_fcsnn_posit8_accel.v" "%RTL%fcsnn_posit8_accel.v"
REM Icarus needs ~45 s per beat; add +beats=3 for a quick check
vvp -n tb_accel > sim_accel.log
type sim_accel.log
popd
