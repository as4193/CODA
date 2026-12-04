"""Helpers for firmware/run_esp32s3_real.sh (the real ESP32-S3-DevKitC-1 board). See docs/esp32s3_real.md.

  esp32s3_real.py port [PORT]      print the serial port to use (auto-detected if PORT is not given)
  esp32s3_real.py whoami PORT [BAUD]  reset the board, print "<board name> <backend>" of the CODA firmware on it
  esp32s3_real.py done FILE M NAME exit 0 if FILE is a finished result for target NAME with at least M probes
  esp32s3_real.py models EMU_DIR SEED MACHINE...   check models/ without changing it; prints the machines
                                   whose TFLite models are missing on stdout (status lines on stderr)

The DevKitC-1 has two USB-C sockets. This firmware talks on UART0, which is wired to the USB-to-UART
bridge chip (socket labelled UART or COM; CH343/CH340/CP2102N on clones). The other socket (labelled
USB) is the chip's own USB port: it can flash, but our firmware does not listen there.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

BRIDGE_VIDS = {0x1A86: "WCH CH340/CH343", 0x10C4: "Silicon Labs CP210x", 0x0403: "FTDI", 0x067B: "Prolific"}
NATIVE = (0x303A, 0x1001)   # Espressif USB-Serial-JTAG = the chip's own USB port
PICO_VID = 0x2E8A           # Raspberry Pi (the Pico 2 W may be plugged in too)
PATTERNS = ("/dev/cu.usbserial", "/dev/cu.wchusbserial", "/dev/cu.usbmodem", "/dev/cu.SLAB_USBtoUART")

HELP = """\
Plug the board in with a USB-C DATA cable, into the socket labelled UART (or COM), not the one labelled USB.
Then run again, or give the port:  firmware/run_esp32s3_real.sh /dev/cu.XXXX   (list ports: ls /dev/cu.*)
macOS has built-in drivers for CH340/CH343, CP210x and FTDI bridges; no driver download is needed.
If no new /dev/cu.* name appears: try another cable (many USB-C cables only charge) and another Mac port."""


def classify(p):
    if p.vid is None:
        return "unknown"
    if (p.vid, p.pid) == NATIVE:
        return "native"
    if p.vid == PICO_VID:
        return "pico"
    if p.vid in BRIDGE_VIDS:
        return "bridge"
    return "unknown"


def candidates():
    from serial.tools import list_ports
    out, seen = [], set()
    for p in sorted(list_ports.comports(), key=lambda p: p.device):
        if not p.device.startswith(PATTERNS):
            continue
        key = (p.vid, p.pid, p.serial_number, p.location)
        if p.vid is not None and key in seen:   # one CH34x can show up under two names (Apple + WCH driver)
            continue
        seen.add(key)
        out.append((p, classify(p)))
    return out


def describe(p, kind):
    ids = f"{p.vid:04X}:{p.pid:04X}" if p.vid is not None else "no USB id"
    what = {"bridge": BRIDGE_VIDS.get(p.vid, "USB-to-UART bridge"), "native": "ESP32-S3 own USB port (socket USB)",
            "pico": "Raspberry Pi Pico", "unknown": p.description or "unknown device"}[kind]
    return f"{p.device}  [{ids}] {what}"


def cmd_port(argv):
    if argv:   # given by the user: accept it, but warn if it is clearly the wrong socket
        port = argv[0]
        if "://" not in port and not Path(port).exists():
            sys.exit(f"ERROR: serial port {port} does not exist.\n{HELP}")
        for p, kind in ([] if "://" in port else candidates()):
            if p.device == port and kind == "native":
                sys.exit(f"ERROR: {port} is the ESP32-S3's own USB port (socket labelled USB). The CODA firmware "
                         "talks on the other socket (UART / COM): move the cable there and run again.")
            if p.device == port and kind == "pico":
                sys.exit(f"ERROR: {port} is a Raspberry Pi Pico, not the ESP32-S3 board.")
        print(port)
        return
    cands = candidates()
    for p, kind in cands:
        print("found: " + describe(p, kind), file=sys.stderr)
    bridges = [p for p, k in cands if k == "bridge"]
    unknown = [p for p, k in cands if k == "unknown"]
    native = [p for p, k in cands if k == "native"]
    pick = bridges if bridges else unknown
    if len(pick) == 1:
        print(pick[0].device)
    elif len(pick) > 1:
        sys.exit("ERROR: more than one possible board. Unplug the others, or give the port:\n  " +
                 "\n  ".join(p.device for p in pick))
    elif native:
        sys.exit(f"ERROR: the cable is in the ESP32-S3's own USB socket (labelled USB; {native[0].device}).\n"
                 "Move it to the other USB-C socket (labelled UART or COM) and run again.")
    else:
        sys.exit("ERROR: no ESP32-S3 board found on USB.\n" + HELP)


def cmd_whoami(argv):
    from coda_serial import Board, BoardError
    try:
        b = Board(argv[0], int(argv[1]) if len(argv) > 1 else 921600, esp_reset=True)
    except (BoardError, OSError) as e:
        sys.exit(f"no CODA firmware answered on {argv[0]}: {e}")
    print(b.info["board"], b.info["backend"])
    b.close()


def cmd_done(argv):
    path, m, name = Path(argv[0]), int(argv[1]), argv[2]
    try:
        j = json.loads(path.read_text())
        ok = j["board"] == name and j["m"] >= m and len(j["scores_device"]) == j["m"] and not j.get("emulated")
    except (OSError, ValueError, KeyError):
        ok = False
    sys.exit(0 if ok else 1)


def cmd_models(argv):
    """The board must run the SAME models as the emulated runs it is compared with. scripts/coda_models.py
    (called by firmware/emu/run_*.sh) rebuilds a model when it no longer matches results/scores_blocks,
    which would silently change the model under existing board results. So: only look, never rebuild."""
    import zlib
    import numpy as np
    root = Path(__file__).resolve().parents[1]
    emu_dir, seed = Path(argv[0]), argv[1]
    for m in argv[2:]:
        tag = f"{m}_seed{seed}_blocks_b128"
        tfl, meta = root / "models" / f"{tag}_int8-pc.tflite", root / "models" / f"{tag}_meta.npz"
        if not (tfl.exists() and meta.exists()):
            print(m)
            print(f"   {m}: no model in models/ yet, will be built", file=sys.stderr)
            continue
        notes = []
        q = emu_dir / f"qemu-esp32s3_{m}_seed{seed}_int8-pc.json"
        if q.exists():
            same = json.loads(q.read_text())["board_info"]["model_crc32"] == zlib.crc32(tfl.read_bytes())
            notes.append("same model as the QEMU run" if same else
                         "WARNING: NOT the model of the QEMU run in results/boards (real-vs-QEMU will not match)")
        cache = root / "results" / "scores_blocks" / f"{m}_seed{seed}.npz"
        if cache.exists():
            same = np.array_equal(np.load(cache)["fp32/cal"], np.load(meta)["cal_fp32"])
            notes.append("matches the score cache" if same else
                         "note: differs from results/scores_blocks (see docs/esp32s3_real.md, Models)")
        print(f"   {m}: " + "; ".join(notes or ["model found"]), file=sys.stderr)


if __name__ == "__main__":
    cmds = {"port": cmd_port, "whoami": cmd_whoami, "done": cmd_done, "models": cmd_models}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        sys.exit(__doc__)
    cmds[sys.argv[1]](sys.argv[2:])
