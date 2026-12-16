# Step 10: GNN on an ARM Cortex-M4F microcontroller (Tiva C LaunchPad)

The compressed GraphSAGE from step 5 runs in plain C on the **TM4C123GH6PM** (ARM Cortex-M4F, 80 MHz, 256 KB flash, 32 KB RAM). The board scores every device of real zero-day test windows, times each window with the DWT cycle counter, checks its answers against PyTorch, and prints a report on the USB serial port.

| File | What it does |
|---|---|
| `export_model_c.py` | Writes the 8-bit weights and 4 real test windows as C headers, plus the PyTorch reference (`results/arm_reference.csv`) |
| `firmware/gnn_infer.c/.h` | GraphSAGE inference in C99: no malloc, no libraries except `expf` |
| `firmware/model_weights.h` | int8 weights with one scale per matrix (12 KB) |
| `firmware/test_windows.h` | 4 real windows from the zero-day test period (82 devices), features stored as int8 |
| `firmware/main_tm4c.c` | Board program: 80 MHz clock, UART0 at 115200, DWT timing, LED result (bare metal, no TivaWare) |
| `firmware/edubase_lcd.c/.h` | 16x2 LCD driver for the EduBase-V2 board (serial 74HCT595 or 4-bit parallel) |
| `firmware/host_test.c` | The same check on a PC |
| `keil/gnn_tm4c.uvprojx` | Ready Keil µVision project (device, FPU, MicroLIB, -Os, C99) |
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
The firmware also compiles for Cortex-M4F with hard float (`-mcpu=cortex_m4 -mfloat-abi=hard -Os`) without warnings. The flash is mostly data: 12 KB of weights and 9 KB of test windows. Most of the RAM (16 KB) holds layer 1 for up to 64 devices.

## Measured on the board

Tiva C LaunchPad (TM4C123GH6PMI, 80 MHz), built with Keil MDK 5.43 (Arm Compiler 6.24, `-Os`), read from the USB serial port with `check_board_output.py` (full output: [`results/arm_board_output.txt`](../results/arm_board_output.txt)):

```
window 351: 17 devices, 20 links | 3196749 cycles = 39.959 ms | found 3 of 3 attackers, 0 false alarms | same as PyTorch: 17/17
window 366: 23 devices, 23 links | 4302837 cycles = 53.785 ms | found 3 of 3 attackers, 0 false alarms | same as PyTorch: 23/23
window 373: 21 devices, 24 links | 3945033 cycles = 49.313 ms | found 3 of 3 attackers, 0 false alarms | same as PyTorch: 21/21
window 527: 21 devices, 19 links | 3917803 cycles = 48.973 ms | found 0 of 1 attackers, 0 false alarms | same as PyTorch: 21/21
RESULT: PASS (same decisions as PyTorch)
```

- **Same decision as PyTorch on all 82 devices**; the largest difference in probability is below 1e-7. The green LED turned on.
- **40 to 54 ms per window** (about 2.3 ms per device). A window covers about 16 minutes of traffic, so the board is far faster than real time.
- **Keil program size** (Keil build output, `Program Size: Code=5500 RO-data=22044 RW-data=4 ZI-data=20388`): **26.9 KB of flash**, 19.9 KB of RAM with the stack. Before the LCD driver was added it was 25.7 KB. It fits the 32 KB limit of the free MDK-Lite edition only with `-Os`: with `-O2` the compiler unrolls loops and the image grows above 32 KB (37.7 KB without the LCD driver).
- These are the times of the GNN only; the graph is built beforehand (see Limits). Timing file: [`results/arm_board_timing.csv`](../results/arm_board_timing.csv).

## Showing the results on the EduBase-V2 LCD

If the LaunchPad sits on an EduBase-V2 board, after the serial report the program cycles through the results on the 16x2 LCD, forever:

```
GNN IDS on ARM      ->  W351 17dev 40ms   ->  ... 4 windows ...  ->  RESULT: PASS
GraphSAGE 12 KB         Found 3/3 FA 0                               82/82 =PyTorch
```

Every window screen runs the model again on the chip ("Analysing..." is shown while it runs), so the time on the screen is measured live. `Found 3/3` = attackers detected / attackers in the window, `FA` = false alarms (normal devices flagged).

- Pins (EduBase-V2 Trainer User's Guide v1.13, section 4.8). By default the driver uses the **serial** LCD interface, the factory setting (jumper J23 on its 2 right-hand pins): a 74HCT595 fed by SSI2 (PB4 clock, PB7 data) and latched by PC6. With J23 on the 2 left-hand pins (parallel: RS = PE0, EN = PC6, D4..D7 = PA2..PA5), add `LCD_PARALLEL=1` to the C defines in Keil.
- Run on our EduBase-V2 on 2026-12-16: the text shows as above. Our board came with no cap on J23; we moved a spare one (the light-sensor enable, L) onto its 2 right-hand pins.
- The EduBase board needs its own 5 V: plug a USB cable into its USB POWER connector (J26); the 3.3V and 5V LEDs must be on. Turn the blue contrast potentiometer (VR1) next to the LCD if the text is too faint or you see only blocks.
- If Keil cannot connect to the chip (Stellaris ICDI "Could not initialize target device") while the EduBase has its own power, unplug J26 to flash, then plug it back and press RESET.
- Without the EduBase board the LCD code does nothing visible; the serial report and LEDs are unchanged.

## Running it on the board with Keil µVision

The LaunchPad's chip is the **TM4C123GH6PMI**. In Keil it is listed as **TM4C123GH6PM**; the final `I` only marks the industrial temperature range.

**Quick way: the ready project** [`keil/gnn_tm4c.uvprojx`](keil/gnn_tm4c.uvprojx)
1. Install **Keil MDK** (µVision 5). Use a free edition: our program is 26.9 KB, so even the 32 KB limit of MDK-Lite is enough.
2. Install the Tiva C device pack.
   - Double-click `Keil.TM4C_DFP.1.1.0.pack`, from https://www.keil.com/pack/Keil.TM4C_DFP.1.1.0.pack (SHA-256 `127DCAF6…5E8E`).
   - Or in Keil: **Pack Installer → Keil::TM4C_DFP**.
   - Also install **ARM::CMSIS** if Pack Installer does not have it yet.
3. Open `10_arm_cortex/keil/gnn_tm4c.uvprojx`. The project is already set up:
   - Device TM4C123GH6PM, single-precision FPU, MicroLIB, Arm Compiler 6 at -Os (smallest code; -O2 does not fit 32 KB), C99.
   - The firmware files and their include path.
   - Keil copies the startup files into `keil/RTE/` by itself.
4. **Build** (F7), then **Download** (F8), then press RESET on the board and read the serial output (step 8 below).

In **Options for Target → Debug**, choose **Stellaris ICDI** (this choice is stored in Keil's local settings, not in the project file).

**The debugger driver.** Keil removed the Stellaris ICDI driver in MDK 5.29. Install Keil's add-on `MDK_Stellaris_ICDI_AddOn.exe` (Keil support article 4196) **into the folder where MDK is installed**. For a per-user install this is `C:\Users\<you>\AppData\Local\Keil_v5`, not `C:\Keil_v5`. If it went to the wrong folder, copy `ARM\BIN\lmidk-agdi.dll` into the MDK folder, and add `TDRV19=BIN\lmidk-agdi.dll("Stellaris ICDI")` (plus `TDRV19` in the Cortex-M `CPUDLL1` list) to its `TOOLS.INI`. Windows installs the board's USB driver itself (Device Manager shows *Stellaris ICDI JTAG/SWD Interface* and a COM port).

If µVision reports a problem with the project file, build the project by hand with the steps below (a few minutes).

**By hand:**

1. Install **Keil MDK** (µVision 5). The free MDK-Lite edition (32 KB code limit) is enough.
2. Open **Pack Installer** and install `Keil::TM4C_DFP` (Texas Instruments, Tiva C).
3. **Project → New µVision Project**, then choose the device **TM4C123GH6PM**.
4. In *Manage Run-Time Environment*, tick **CMSIS → CORE** and **Device → Startup**. This adds `startup_TM4C123.s` and `system_TM4C123.c`.
5. Add `firmware/main_tm4c.c`, `firmware/gnn_infer.c` and `firmware/edubase_lcd.c` to the project. Under *Options → C/C++ → Include Paths*, add the `firmware` folder.
6. **Options for Target:**
   - *Target* tab: Floating Point Hardware = **Use Single Precision**, and tick **Use MicroLIB**.
   - *C/C++ (AC6)* tab: Optimization **-Os balanced** (with -O2 the image is 37.7 KB, above the 32 KB limit of MDK-Lite), and language **c99**.
   - *Debug* and *Utilities* tabs: use the **Stellaris ICDI** driver. The LaunchPad's USB debugger needs TI's ICDI driver if Windows does not install it.
7. **Build** (F7), then **Download** (F8).
8. Read the result, either with any serial terminal (the *Stellaris Virtual Serial Port*, 115200 8N1) or with:
   ```bash
   pip install pyserial
   python 10_arm_cortex/check_board_output.py --port COM5      # your COM port; then press RESET
   ```
   This saves the measured times to `results/arm_board_timing.csv`.

When every decision matches PyTorch, the board turns the green LED on; otherwise the red LED.

## Troubleshooting

Problems we met on our setup, and what solved them.

| Symptom | Cause | Fix |
|---|---|---|
| Keil: `L6047U: The size of this image (37752 bytes) exceeds the maximum allowed` | `-O2` unrolls loops; MDK-Lite allows 32 KB | *Options → C/C++ (AC6) → Optimization*: `-Os balanced` |
| No *Stellaris ICDI* in the Debug list | driver removed from MDK 5.29 on | install `MDK_Stellaris_ICDI_AddOn.exe` into the MDK folder (see above) |
| `Stellaris ICDI: Could not initialize target device` | board not connected, or the chip not answering | check Device Manager shows the ICDI and COM port; unplug and replug; if it persists, *LM Flash Programmer → Other Utilities → Debug Port Unlock* (erases the flash), then flash again |
| `TM4C123.h: 'TM4C123GH6PM.h' file not found`, or *Error loading software packs* | the Keil device pack was left half-installed: Pack Installer was still running and had moved the pack into a `1.1.0_tmp` folder | close Keil and every Pack Installer; reinstall `Keil.TM4C_DFP.1.1.0.pack`, and make sure only `Packs/Keil/TM4C_DFP/1.1.0` remains |
| LCD shows a row of white blocks | the LCD has power but was never initialised | J23 needs a jumper cap (2 right-hand pins for serial); the EduBase needs its own 5 V (J26) before RESET |
| Serial port shows only `0xFF` bytes, no report | the chip is not running | same as *Could not initialize target device* |

## Limits

- **Window size:** at most 64 devices and 512 links per window, because of the 32 KB RAM (`GNN_MAX_DEVICES`, `GNN_MAX_LINKS` in `gnn_infer.h`). Larger windows need a bigger chip or smaller time windows.
- **Graph building:** the board receives an already-built device graph. Building it from raw flows (the gateway's job in step 5) is not done on the microcontroller; the TM4C123G has no Ethernet.
- **Input precision:** inputs are stored as int8 to save flash. The PyTorch reference is computed from exactly these inputs, so the comparison is fair.

## Research workflow

**Question.** Can the compressed device model run on the TM4C123GH6PM microcontroller while matching the software reference?

**Pipeline.** Export quantized model weights and test windows → compile the C inference implementation → flash/run on the board → collect serial output and cycle counts → compare decisions against the PyTorch reference.

**Evaluation.** Report decision agreement, probability difference, execution time, flash/RAM footprint, and hardware limits. The current test uses pre-built device graphs; raw-flow graph construction is not performed on the microcontroller.

**Artifacts.** Firmware, Keil project, and board-verification utilities remain in this stage. Recorded board logs and timing tables retain their current paths under the shared `results/` folder so the executable code remains untouched.


## Methodology hand-off

- **Input:** the selected compressed GraphSAGE model and the exported parameters/reference decisions.
- **Processing:** export model parameters → verify C inference on a host → flash/run the firmware on the TM4C123G → compare embedded outputs with the PyTorch reference.
- **Evidence:** check decision agreement, probability differences, memory/program size, and inference time; deployment claims should be based on the recorded checks in this directory.
- **Interpretation:** matching predictions on the tested windows validates implementation consistency for those windows, not unrestricted real-time detection on arbitrary live traffic.
- **Next:** [Live monitoring](../09_live_monitoring/README.md) for the monitoring/replay workflow.

Existing firmware, scripts, and output paths are unchanged.