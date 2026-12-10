#!/usr/bin/env python3
"""Watch a running study and flag problems. Standard library only.

Every minute it reads $WORK/logs (the per-model nnU-Net logs and run_all.log) plus nvidia-smi and
disk usage, and appends one line per finding to $WORK/logs/watchdog.log:

  ALERT      something is wrong or needs a decision (crash, NaN loss, stall, SNN not learning,
             GPU idle while training, disk nearly full, study process gone)
  MILESTONE  a result worth checking (model finished + validation Dice, SNN 10-epoch check, study done)
  INFO       progress (every 25 epochs, robustness progress, hourly heartbeat)

Run it inside tmux:  python3 scripts/watchdog.py
"""
import os
import re
import shutil
import subprocess
import time
from datetime import datetime
from statistics import median

WORK = os.environ.get("WORK", "/workspace/nnunet-vs-snn-work")
LOGS = os.path.join(WORK, "logs")
OUT = os.path.join(LOGS, "watchdog.log")
RUN_LOG = os.path.join(LOGS, "run_all.log")
INTERVAL = 60
EPOCHS = 100

ERR_RE = re.compile(r"Traceback|\b\w*Error\b|OutOfMemory|out of memory|Killed|core dumped|FAILED")
IGNORE_RE = re.compile(r"FutureWarning|UserWarning|DeprecationWarning|warnings\.warn|"
                       r"Error\(s\) in loading|errors='ignore'")
NUM = r"(-?[\d.]+(?:e-?\d+)?|nan|inf|-inf)"


def emit(level, msg):
    line = f"{datetime.now():%Y-%m-%d %H:%M} {level:9s} {msg}"
    with open(OUT, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def parse_model_log(path):
    """Return per-epoch records and phase flags from an nnU-Net log."""
    eps, cur = [], {}
    done = val_done = False
    val_dice = None
    with open(path, errors="replace") as f:
        for line in f:
            if re.search(r": Epoch \d+$", line):
                if cur:
                    eps.append(cur)
                cur = {"epoch": int(line.rsplit(" ", 1)[1])}
            elif "train_loss" in line and (m := re.search(r"train_loss " + NUM, line)):
                cur["loss"] = float(m.group(1))
            elif "Pseudo dice" in line:
                vals = re.findall(r"\(([-\d.e]+|nan)\)", line)
                cur["dice"] = [float(v) for v in vals]
            elif "Epoch time:" in line and (m := re.search(r"Epoch time: ([\d.]+) s", line)):
                cur["time"] = float(m.group(1))
            elif "Training done." in line:
                done = True
            elif "Mean Validation Dice" in line and (m := re.search(r"Mean Validation Dice:\s+" + NUM, line)):
                val_done, val_dice = True, float(m.group(1))
    if cur:
        eps.append(cur)
    return [e for e in eps if "time" in e], done, val_done, val_dice


def mean_dice(e):
    d = [x for x in e.get("dice", []) if x == x]  # drop nan (class absent in the val batches)
    return sum(d) / len(d) if d else 0.0


def gpu_util():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        u, m = out.strip().splitlines()[0].split(",")
        return int(u), int(m)
    except Exception:
        return None, None


def study_running():
    r = subprocess.run(["pgrep", "-f", "scripts/run_all.sh"], capture_output=True, text=True)
    return bool(r.stdout.strip())


def main():
    os.makedirs(LOGS, exist_ok=True)
    seen = {}          # model -> dict of flags already reported
    err_pos = os.path.getsize(RUN_LOG) if os.path.exists(RUN_LOG) else 0
    run_pos = err_pos
    low_gpu = 0
    last_beat = 0.0
    disk_alerted = False
    emit("INFO", f"watchdog started, watching {LOGS}")

    while True:
        now = time.time()
        training_now = None

        # ---- errors and stage output in run_all.log (only new lines) ----
        if os.path.exists(RUN_LOG):
            with open(RUN_LOG, errors="replace") as f:
                f.seek(run_pos)
                new = f.read()
                run_pos = f.tell()
            errs = [ln for ln in new.splitlines() if ERR_RE.search(ln) and not IGNORE_RE.search(ln)]
            if errs:
                emit("ALERT", f"error lines in run_all.log ({len(errs)}): " + " | ".join(e.strip()[:160] for e in errs[:4]))
            for ln in new.splitlines():
                if re.match(r"\[\w+\] n=\d+\s+dice_WT", ln):
                    emit("MILESTONE", "evaluate: " + ln.strip())
                elif re.match(r"\[\w+\] params=", ln):
                    emit("INFO", "cost: " + ln.strip())
                elif m := re.match(r"\s+(\d+)/(\d+) BRATS_\d+", ln):
                    if int(m.group(1)) % 20 == 0 or m.group(1) == m.group(2):
                        emit("INFO", f"robustness: {m.group(1)}/{m.group(2)} patients")
                elif "Report:" in ln or "Wrote" in ln and "report.md" in ln:
                    emit("MILESTONE", "report written: " + ln.strip())
                elif ln.startswith("STUDY_EXIT="):
                    code = ln.split("=", 1)[1].strip()
                    emit("MILESTONE" if code == "0" else "ALERT", f"study finished, exit code {code}")
                    if code == "0":
                        return

        # ---- per-model training health ----
        for path in sorted(os.listdir(LOGS)):
            if not path.endswith(".log") or path in ("run_all.log", "watchdog.log", "prepare_data.log"):
                continue
            model = path[:-4]
            full = os.path.join(LOGS, path)
            eps, done, val_done, val_dice = parse_model_log(full)
            s = seen.setdefault(model, {"started": False, "progress": 0})
            age = now - os.path.getmtime(full)
            if eps and not s["started"]:
                s["started"] = True
                emit("INFO", f"{model}: training started ({eps[-1]['time']:.0f} s/epoch)")
            if not eps:
                if not done and age < 1800:
                    training_now = model  # log exists, first epoch not finished yet
                continue
            last = eps[-1]
            n = len(eps)
            times = [e["time"] for e in eps]
            med = median(times[-20:])
            spiking = model.startswith("snn")

            if not done:
                training_now = model
            if any(e.get("loss") is not None and e["loss"] != e["loss"] for e in eps[-3:]) and not s.get("nan"):
                s["nan"] = True
                emit("ALERT", f"{model}: training loss is NaN at epoch {last['epoch']}")
            if n >= 5 and last["time"] > 3 * median(times[:-1]) and not s.get("slow"):
                s["slow"] = True
                emit("ALERT", f"{model}: epoch {last['epoch']} took {last['time']:.0f} s vs usual {median(times[:-1]):.0f} s")
            if n // 25 > s["progress"] and not done:
                s["progress"] = n // 25
                d = last.get("dice", [])
                eta = (EPOCHS - n) * med / 3600
                emit("INFO", f"{model}: epoch {n}/{EPOCHS} loss {last.get('loss', float('nan')):.3f} "
                             f"pseudo-Dice {'/'.join(f'{x:.2f}' for x in d)} {med:.0f} s/epoch, ~{eta:.1f} h left")
            if spiking and n >= 10 and not s.get("check10"):
                s["check10"] = True
                md = sum(mean_dice(e) for e in eps[-3:]) / 3
                emit("MILESTONE" if md >= 0.05 else "ALERT",
                     f"{model}: 10-epoch learning check, mean pseudo-Dice {md:.3f} "
                     f"({'learning' if md >= 0.05 else 'NOT learning - consider the AdamW trainer'})")
            if spiking and n >= 30 and not s.get("check30"):
                s["check30"] = True
                md = sum(mean_dice(e) for e in eps[-3:]) / 3
                if md < 0.3:
                    emit("ALERT", f"{model}: only {md:.3f} mean pseudo-Dice after 30 epochs")
            # stalls: no log activity for much longer than an epoch, or validation taking > 90 min
            if not done and age > max(600, 6 * med):
                if not s.get("stall"):
                    s["stall"] = True
                    emit("ALERT", f"{model}: no progress for {age / 60:.0f} min (epoch {last['epoch']}, usual {med:.0f} s/epoch)")
            elif done and not val_done and age > 5400 and not s.get("valstall"):
                s["valstall"] = True
                emit("ALERT", f"{model}: final validation running for {age / 60:.0f} min without output")
            else:
                s["stall"] = False if not done else s.get("stall", False)
            if done and not s.get("done"):
                s["done"] = True
                emit("INFO", f"{model}: training done ({n} epochs, median {med:.0f} s/epoch), final validation running")
            if val_done and not s.get("val"):
                s["val"] = True
                emit("MILESTONE", f"{model}: final validation done, nnU-Net mean Dice (labels) {val_dice:.4f}")

        # ---- GPU, disk, process ----
        util, mem = gpu_util()
        if training_now and util is not None:
            low_gpu = low_gpu + 1 if util < 15 else 0
            if low_gpu == 10:
                emit("ALERT", f"GPU below 15% for 10 min while {training_now} is training (util {util}%, {mem} MiB)")
        du = shutil.disk_usage(WORK)
        if du.used / du.total > 0.9 and not disk_alerted:
            disk_alerted = True
            emit("ALERT", f"disk {du.used / du.total:.0%} full ({du.free / 1e9:.0f} GB free)")
        if not study_running():
            finished = os.path.exists(RUN_LOG) and "STUDY_EXIT=" in open(RUN_LOG, errors="replace").read()
            if not finished:
                emit("ALERT", "run_all.sh is not running and the study has not finished (stopped or crashed)")
                return
        if now - last_beat > 3600:
            last_beat = now
            emit("INFO", f"heartbeat: training {training_now or '-'}; GPU {util}% {mem} MiB; "
                         f"disk {du.free / 1e9:.0f} GB free")
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
