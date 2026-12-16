# Step 10: GNN on an ARM Cortex-M4F microcontroller (Tiva C LaunchPad)

The compressed GraphSAGE from step 5 runs in plain C on the **TM4C123GH6PM** (ARM Cortex-M4F, 80 MHz, 256 KB flash, 32 KB RAM). The board scores every device of real zero-day test windows, times each window with the DWT cycle counter, checks its answers against PyTorch, and prints a report on the USB serial port.

| File | What it does |
|---|---|
| `export_model_c.py` | Writes the 8-bit weights and 4 real test windows as C headers, plus the PyTorch reference (`results/arm_reference.csv`) |
| `firmware/gnn_infer.c/.h` | GraphSAGE inference in C99: no malloc, no libraries except `expf` |
| `firmware/model_weights.h` | int8 weights with one scale per matrix (12 KB) |
| `firmware/test_windows.h` | 4 real windows from the zero-day test period (82 devices), features stored as int8 |
| `firmware/main_tm4c.c` | Board program: 80 MHz clock, UART0 at 115200, DWT timing, LED result (bare metal, no TivaWare) |
| `firmware/host_test.c` | The same check on a PC |
| `keil/gnn_tm4c.uvprojx` | Ready Keil µVision project (device, FPU, MicroLIB, -O2, C99, ICDI flash driver) |
| `check_board_output.py` | Reads the board's serial output and compares it with PyTorch |

## What is already verified (on a PC)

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
The firmware also compiles for Cortex-M4F with hard float (`-mcpu=cortex_m4 -mfloat-abi=hard -Os`) without warnings. These figures are for our own code only:
- **Flash:** 23.3 KB (12 KB weights, 9 KB test windows, 2.4 KB code).
- **RAM:** 18.2 KB (16 KB of it is layer 1 for up to 64 devices).

Keil adds its startup code and `expf`, so the total stays under the 32 KB limit of the free MDK-Lite edition.

**Not yet measured:** speed on the board. The board prints the cycles of every window when it runs; nothing here claims a board timing before that has been done.

## Running it on the board with Keil µVision

The LaunchPad's chip is the **TM4C123GH6PMI**. In Keil it is listed as **TM4C123GH6PM**; the final `I` only marks the industrial temperature range.

**Quick way: the ready project** [`keil/gnn_tm4c.uvprojx`](keil/gnn_tm4c.uvprojx)
1. Install **Keil MDK** (µVision 5). Use a free edition: our program is about 23 KB, so even the 32 KB limit of MDK-Lite is enough.
2. Install the Tiva C device pack.
   - Double-click `Keil.TM4C_DFP.1.1.0.pack`, from https://www.keil.com/pack/Keil.TM4C_DFP.1.1.0.pack (SHA-256 `127DCAF6…5E8E`).
   - Or in Keil: **Pack Installer → Keil::TM4C_DFP**.
   - Also install **ARM::CMSIS** if Pack Installer does not have it yet.
3. Open `10_arm_cortex/keil/gnn_tm4c.uvprojx`. The project is already set up:
   - Device TM4C123GH6PM, single-precision FPU, MicroLIB, Arm Compiler 6 at -O2, C99.
   - The firmware files and their include path.
   - The Stellaris ICDI flash driver.
   - Keil copies the startup files into `keil/RTE/` by itself.
4. **Build** (F7), then **Download** (F8), then press RESET on the board and read the serial output (step 8 below).

This project file was written without Keil on our machine, so it has not been opened in µVision yet. If µVision reports a problem with it, build the project by hand with the steps below (a few minutes).

**By hand:**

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

When every decision matches PyTorch, the board turns the green LED on; otherwise the red LED.

## Limits

- **Window size:** at most 64 devices and 512 links per window, because of the 32 KB RAM (`GNN_MAX_DEVICES`, `GNN_MAX_LINKS` in `gnn_infer.h`). Larger windows need a bigger chip or smaller time windows.
- **Graph building:** the board receives an already-built device graph. Building it from raw flows (the gateway's job in step 5) is not done on the microcontroller; the TM4C123G has no Ethernet.
- **Input precision:** inputs are stored as int8 to save flash. The PyTorch reference is computed from exactly these inputs, so the comparison is fair.
