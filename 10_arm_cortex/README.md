# 10. ARM Cortex-M4F

The 12 KB GraphSAGE from stage 5 in plain C, for the Tiva C LaunchPad (**TM4C123GH6PM**: ARM Cortex-M4F, 80 MHz, 256 KB flash, 32 KB RAM).

**Comes from:** [5. Model optimization](../05_model_optimization/) (the 8-bit model) and [9. Live monitoring](../09_live_monitoring/) (it keeps up on a laptop).
**Leads to:** the end of the chain, from raw traffic to a detector on a microcontroller. Its board timing is still to be measured.

## The question

Can a GNN run on a chip with 32 KB of RAM, with exactly the same decisions as the PyTorch model?

## What we did and why

- **Plain C99, no libraries** except `expf`, and no `malloc`. Every buffer is a fixed array, so all memory use is known at compile time; a microcontroller has no room for surprises.
- **8-bit weights:**
  - Stored exactly as in stage 5: an integer per weight and one scale per matrix.
  - 12 KB of weights. The 32-bit floats would need 47 KB, more than the RAM.
- **4 real windows** from the zero-day test period (82 devices) are built into the program.
  - Why: the board has no network port (no Ethernet on the TM4C123G), so it cannot read traffic.
  - The windows let it check itself: it computes every device and compares with the PyTorch result stored next to it.
- **Timing with the DWT cycle counter:** the processor's own clock-cycle counter, exact to one cycle.
- **Report over USB serial**, and LEDs: green when every decision matches PyTorch, red otherwise.
- **First on a PC** (`host_test.c`): the same C code, compiled for Windows, so the maths is verified before the board.

## Results (on a PC)

```bash
python 10_arm_cortex/export_model_c.py
cd 10_arm_cortex/firmware
zig cc -O2 -o host_test.exe host_test.c gnn_infer.c      # or: gcc -O2 -o host_test host_test.c gnn_infer.c -lm
./host_test.exe
```
```
window 351: 17 devices, 20 links | attackers found 3 of 3, false alarms 0 | same decision as PyTorch on 17 of 17 devices
window 366: 23 devices, 23 links | attackers found 3 of 3, false alarms 0 | same decision as PyTorch on 23 of 23 devices
window 373: 21 devices, 24 links | attackers found 3 of 3, false alarms 0 | same decision as PyTorch on 21 of 21 devices
window 527: 21 devices, 19 links | attackers found 0 of 1, false alarms 0 | same decision as PyTorch on 21 of 21 devices
largest difference to PyTorch: 5.96e-08
PASS
```

- **Same decisions as PyTorch on all 82 devices**, with a largest difference of 6e-8. The missed attacker in window 527 is missed by PyTorch too: it is the model's mistake, not the C code's.
- **It compiles for Cortex-M4F** with hard float (`-mcpu=cortex_m4 -mfloat-abi=hard -Os`) without warnings. For our own code:
  - Flash: 23.3 KB (12 KB weights, 9 KB test windows, 2.4 KB code).
  - RAM: 18.2 KB (16 KB of it is layer 1 for up to 64 devices).
- Keil adds its startup code and `expf`, and the total stays under the 32 KB limit of the free MDK-Lite edition.
- **Not yet measured: the speed on the board.** The board prints the cycles of every window when it runs. Nothing here claims a board timing before that run.

## Conclusion

- The model fits a microcontroller with room to spare, and the C code makes the same decisions as PyTorch.
- What is left is the run on the LaunchPad itself, which measures the time per window.

## Running it on the board with Keil µVision

1. Install **Keil MDK** (µVision 5). The free MDK-Lite edition (32 KB code limit) is enough.
2. Open **Pack Installer** and install `Keil::TM4C_DFP` (Texas Instruments, Tiva C).
3. **Project → New µVision Project**, then choose the device **TM4C123GH6PM**.
4. In *Manage Run-Time Environment*, tick **CMSIS → CORE** and **Device → Startup**. This adds `startup_TM4C123.s` and `system_TM4C123.c`.
5. Add `firmware/main_tm4c.c` and `firmware/gnn_infer.c` to the project. Under *Options → C/C++ → Include Paths*, add the `firmware` folder.
6. **Options for Target:**
   - *Target* tab: Floating Point Hardware = **Use Single Precision**, and tick **Use MicroLIB**.
   - *C/C++* tab: Optimization **Level 2 (-O2)**, and tick **C99 mode**.
   - *Debug* and *Utilities* tabs: use the **Stellaris ICDI** driver. The LaunchPad's USB debugger needs TI's ICDI driver if Windows does not install it.
7. **Build** (F7), then **Download** (F8).
8. Read the result, either with any serial terminal (the *Stellaris Virtual Serial Port*, 115200 8N1) or with:
   ```bash
   pip install pyserial
   python 10_arm_cortex/check_board_output.py --port COM5      # your COM port; then press RESET
   ```
   This saves the measured times to `results/arm_board_timing.csv`.

## Limits

- **Window size:** at most 64 devices and 512 links per window, because of the 32 KB RAM (`GNN_MAX_DEVICES`, `GNN_MAX_LINKS` in `gnn_infer.h`). Larger windows need a bigger chip or shorter time windows.
- **Graph building:** the board receives an already-built device graph. Building it from raw flows is the gateway's job (stage 5), not the microcontroller's.
- **Input precision:** inputs are stored as 8-bit to save flash. The PyTorch reference is computed from exactly these inputs, so the comparison is fair.

## Files

| File | What it does |
|---|---|
| `export_model_c.py` | Writes the 8-bit weights and 4 real test windows as C headers, plus the PyTorch reference (`results/arm_reference.csv`) |
| `firmware/gnn_infer.c/.h` | GraphSAGE inference in C99 (`gnn_forward`) |
| `firmware/model_weights.h` | 8-bit weights with one scale per matrix (12 KB) |
| `firmware/test_windows.h` | 4 real windows from the zero-day test period (82 devices), features stored as 8-bit |
| `firmware/main_tm4c.c` | Board program: 80 MHz clock, UART0 at 115200, DWT timing, LED result (bare metal, no TivaWare) |
| `firmware/host_test.c` | The same check on a PC |
| `check_board_output.py` | Reads the board's serial output and compares it with PyTorch |
