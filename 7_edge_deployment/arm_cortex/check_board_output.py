"""
Read the report the Tiva C board prints on its USB serial port (or a saved text file of it) and check
every printed attack probability against PyTorch (7_edge_deployment/results/arm_reference.csv, from export_model_c.py).

  python 7_edge_deployment/arm_cortex/check_board_output.py --port COM5          # live from the board (pip install pyserial)
  python 7_edge_deployment/arm_cortex/check_board_output.py --file board_log.txt # a saved log

Writes 7_edge_deployment/results/arm_board_timing.csv (cycles and ms per window) when the log contains timing lines.
"""

import argparse
import os
import re
import pandas as pd

LINE_P = re.compile(r"^\s*P (\d+) (\d+) ([0-9.]+)\s*$")
LINE_T = re.compile(r"window (\d+): (\d+) devices, (\d+) links \| (\d+) cycles = ([0-9.]+) ms")


def read_lines(args):
    if args.file:
        return open(args.file, encoding="utf-8", errors="replace").read().splitlines()
    import serial  # pyserial
    lines = []
    with serial.Serial(args.port, 115200, timeout=args.timeout) as s:
        print(f"Listening on {args.port}; press the RESET button on the board...")
        while True:
            raw = s.readline()
            if not raw:
                break
            line = raw.decode(errors="replace").rstrip()
            print(line)
            lines.append(line)
            if line.startswith("RESULT"):
                break
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--file")
    ap.add_argument("--timeout", type=float, default=20)
    args = ap.parse_args()
    if not (args.port or args.file):
        ap.error("give --port COMx or --file log.txt")
    lines = read_lines(args)

    ref = pd.read_csv(os.path.join("7_edge_deployment/results", "arm_reference.csv")).set_index(["window", "device"])
    rows = [dict(window=int(m[1]), device=int(m[2]), p_board=float(m[3]))
            for m in (LINE_P.match(l) for l in lines) if m]
    if not rows:
        raise SystemExit("no 'P window device probability' lines found")
    got = pd.DataFrame(rows).set_index(["window", "device"]).join(ref, how="left")
    got["diff"] = (got.p_board - got.p_attack_pytorch).abs()
    same = ((got.p_board >= 0.5) == (got.p_attack_pytorch >= 0.5)).mean()
    print(f"\nchecked {len(got)} printed devices: same decision as PyTorch {same:.0%}, "
          f"largest difference {got['diff'].max():.1e} (6 printed decimals)")

    timing = [dict(window=int(m[1]), devices=int(m[2]), links=int(m[3]), cycles=int(m[4]), ms=float(m[5]))
              for m in (LINE_T.search(l) for l in lines) if m]
    if timing:
        t = pd.DataFrame(timing)          # only the board prints timing lines; the PC test does not
        t.to_csv(os.path.join("7_edge_deployment/results", "arm_board_timing.csv"), index=False)
        print(t.to_string(index=False))
        print("saved 7_edge_deployment/results/arm_board_timing.csv")
    ok = same == 1.0 and got["diff"].max() < 1e-4
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
