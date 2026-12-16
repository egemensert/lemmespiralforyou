"""Heart rate from the COOSPO HW807 (or any Bluetooth LE heart-rate strap), a simulation, or a replay.

    .venv/bin/python hr.py --scan                          # what's nearby, and which devices send heart rate
    .venv/bin/python hr.py                                 # connect to the armband, print bpm, RR and HRV
    .venv/bin/python hr.py --seconds 600 --save data/hr/desk.jsonl   # record 10 minutes for replay
    .venv/bin/python hr.py --source sim:120                # simulated: resting, then a rise after 120 s
    .venv/bin/python hr.py --source replay:data/hr/desk.jsonl

The armband speaks the standard Bluetooth LE Heart Rate Service (0x180D). Each Heart Rate
Measurement (0x2A37) notification is one byte of flags, the rate, and maybe RR intervals: the time
between beats, which HRV is computed from (hrv.py). Close the COOSPO phone app first: most straps
take one connection at a time. macOS asks once to allow Bluetooth for whatever runs Python.
"""
import argparse
import asyncio
import json
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import hrv

HR_SERVICE = "0000180d-0000-1000-8000-00805f9b34fb"
HR_MEASUREMENT = "00002a37-0000-1000-8000-00805f9b34fb"


@dataclass
class Sample:
    ts: float                                         # time.time()
    bpm: int
    rr_ms: list[float] = field(default_factory=list)  # beat-to-beat intervals; empty if none were sent
    source: str = "armband"                           # armband | sim | replay


def parse(data) -> tuple[int, list[float]]:
    """One Heart Rate Measurement packet → (bpm, RR intervals in ms)."""
    data = bytes(data)
    flags = data[0]
    if flags & 0x01:                                  # bit 0: the rate is a uint16
        bpm, i = int.from_bytes(data[1:3], "little"), 3
    else:
        bpm, i = data[1], 2
    if flags & 0x08:                                  # bit 3: energy expended follows; skip it
        i += 2
    rr = []
    if flags & 0x10:                                  # bit 4: RR intervals follow, in 1/1024 s
        while i + 1 < len(data):
            rr.append(round(int.from_bytes(data[i:i + 2], "little") * 1000 / 1024, 1))
            i += 2
    return bpm, rr


# --- sources: each is a coroutine that puts Samples on a queue, forever ---

async def find(name=None, timeout=15.0):
    """The first device whose name contains `name`, or else the first that advertises heart rate."""
    from bleak import BleakScanner

    def match(d, ad):
        if name:
            return name.lower() in (d.name or ad.local_name or "").lower()
        return HR_SERVICE in [u.lower() for u in ad.service_uuids]
    return await BleakScanner.find_device_by_filter(match, timeout=timeout)


async def armband(out: asyncio.Queue, name=None, on_status=None):
    """Connect, subscribe, and reconnect whenever the link drops. `on_status` hears
    "searching", "connected:<name>" and "disconnected"."""
    from bleak import BleakClient
    say = on_status or (lambda s: None)

    while True:
        say("searching")
        dev = await find(name)
        if dev is None:
            print("hr: no armband found yet. Is it on, and the COOSPO phone app closed?")
            continue
        gone = asyncio.Event()

        def on_data(_, data):
            bpm, rr = parse(data)
            out.put_nowait(Sample(time.time(), bpm, rr, "armband"))
        try:
            async with BleakClient(dev, disconnected_callback=lambda _: gone.set()) as client:
                print(f"hr: connected to {dev.name or dev.address}")
                say(f"connected:{dev.name or dev.address}")
                await client.start_notify(HR_MEASUREMENT, on_data)
                await gone.wait()
            print("hr: disconnected, looking again")
        except Exception as e:                       # BleakError, timeouts, the strap going to sleep
            print(f"hr: {e!r}, looking again")
        say("disconnected")
        await asyncio.sleep(2)


async def simulated(out: asyncio.Queue, rise_at=None, rise=25, base=68, on_status=None):
    """Resting near `base`, then (if `rise_at` seconds is given) a climb of `rise` bpm. Beat-to-beat
    variability shrinks during the rise, as it does under stress."""
    rng, t0, bpm = random.Random(), time.time(), float(base)
    if on_status:
        on_status("connected:simulated")
    while True:
        up = rise_at is not None and time.time() - t0 >= rise_at
        bpm += (base + (rise if up else 0) - bpm) * 0.08 + rng.gauss(0, 0.6)
        beat = 60000 / bpm
        rr = [round(beat * (1 + rng.gauss(0, 0.015 if up else 0.045)), 1) for _ in range(max(1, round(bpm / 60)))]
        out.put_nowait(Sample(time.time(), round(bpm), rr, "sim"))
        await asyncio.sleep(1)


async def replay(out: asyncio.Queue, path, speed=1.0, on_status=None):
    """Play back a recording made with --save, in real time (or faster)."""
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r.get("kind", "hr") == "hr"]      # inputs.py files also hold reminders
    if not rows:
        raise SystemExit(f"hr: {path} is empty")
    if on_status:
        on_status(f"connected:replay {Path(path).name}")
    t0, start = rows[0]["ts"], time.time()
    for r in rows:
        await asyncio.sleep(max(0.0, (r["ts"] - t0) / speed - (time.time() - start)))
        out.put_nowait(Sample(time.time(), r["bpm"], r.get("rr_ms", []), "replay"))


def source(spec=None):
    """HR_SOURCE (or --source): armband[:name] | sim[:rise-after-seconds] | replay:<file>."""
    spec = spec or os.environ.get("HR_SOURCE", "armband")
    kind, _, arg = spec.partition(":")
    if kind == "armband":
        return lambda out, on_status=None: armband(out, arg or os.environ.get("HR_NAME") or None, on_status)
    if kind == "sim":
        return lambda out, on_status=None: simulated(out, rise_at=float(arg) if arg else None, on_status=on_status)
    if kind == "replay":
        return lambda out, on_status=None: replay(out, arg, on_status=on_status)
    raise ValueError(f"HR_SOURCE: unknown source {spec!r}")


# --- command line ---

async def scan(seconds=10):
    from bleak import BleakScanner
    found = await BleakScanner.discover(timeout=seconds, return_adv=True)
    rows = sorted(found.values(), key=lambda da: -(da[1].rssi or -999))
    for dev, ad in rows:
        hr = HR_SERVICE in [u.lower() for u in ad.service_uuids]
        name = dev.name or ad.local_name
        if hr or name:
            print(f"{'♥' if hr else ' '} {name or '(no name)':28} {ad.rssi:>4} dBm  {dev.address}")
    print("♥ = advertises heart rate. Put the name (or part of it) in .env as HR_NAME if there's more than one.")


async def watch(spec, seconds=None, save=None):
    q = asyncio.Queue()
    task = asyncio.create_task(source(spec)(q))
    window, samples = hrv.Window(), []
    out = None
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        out = open(save, "a")
    end = time.time() + seconds if seconds else None
    try:
        while end is None or time.time() < end:
            try:
                s = await asyncio.wait_for(q.get(), timeout=1)
            except asyncio.TimeoutError:
                if task.done():
                    task.result()
                    break
                continue
            samples.append(s)
            window.add(s.ts, s.rr_ms)
            if out:
                out.write(json.dumps(asdict(s)) + "\n")
                out.flush()
            r = window.rmssd()
            rr = " ".join(f"{x:.0f}" for x in s.rr_ms) or "—"
            print(f"{time.strftime('%H:%M:%S', time.localtime(s.ts))}  {s.bpm:>3} bpm   rr {rr:<14} "
                  f"hrv {f'{r:.0f} ms' if r is not None else '…'}")
    except KeyboardInterrupt:
        pass
    finally:
        task.cancel()
        if out:
            out.close()
    report(samples)


def report(samples):
    """The day-1 answers: does the armband send RR intervals, and do they look like real beats?"""
    if not samples:
        print("\nNo samples.")
        return
    bpms = [s.bpm for s in samples]
    with_rr = [s for s in samples if s.rr_ms]
    print(f"\n{len(samples)} samples over {samples[-1].ts - samples[0].ts:.0f} s, "
          f"{min(bpms)}–{max(bpms)} bpm (mean {sum(bpms) / len(bpms):.0f}).")
    if not with_rr:
        print("RR intervals: none. HRV isn't available from this armband; the detector will use heart rate alone.")
        return
    rr = [x for s in with_rr for x in s.rr_ms]
    # Some optical sensors don't time real beats: they send 60000/bpm back as the "interval".
    derived = sum(abs(x - 60000 / s.bpm) < 5 for s in with_rr for x in s.rr_ms) / len(rr)
    print(f"RR intervals: in {len(with_rr) / len(samples):.0%} of samples, {len(rr)} beats. "
          f"HRV (RMSSD) over the whole recording: {hrv.rmssd([(s.ts, s.rr_ms) for s in samples]) or 0:.0f} ms.")
    print(f"Intervals that are just 60000/bpm: {derived:.0%}. "
          + ("Looks like real beat timing." if derived < 0.5 else
             "Mostly computed from the rate, not measured: treat this HRV with suspicion."))


if __name__ == "__main__":
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scan", action="store_true", help="list nearby Bluetooth devices and stop")
    p.add_argument("--source", help="armband[:name] | sim[:seconds] | replay:<file> (default: HR_SOURCE or armband)")
    p.add_argument("--seconds", type=float, help="stop after this long (default: until Ctrl-C)")
    p.add_argument("--save", help="append samples to this .jsonl file, for replay")
    a = p.parse_args()
    try:
        asyncio.run(scan() if a.scan else watch(a.source, a.seconds, a.save))
    except KeyboardInterrupt:
        pass
