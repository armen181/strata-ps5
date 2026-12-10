#!/usr/bin/env python3
"""Drive PS5LM (PPSA99575) on the console from the PC, without a controller, through its request files in
/data/PS5LM (etaHEN FTP on 1337) and its llama-server on 8081. Same mechanism as PS5LM's scripts/bench-ubatch.py.

  ps5lm_ctl.py load MODEL            load MODEL with PS5LM's own planner (removes app-args.txt first)
  ps5lm_ctl.py args ARG [ARG ...]    restart PS5LM with exactly these llama-server arguments (app-args.txt)
  ps5lm_ctl.py planner               print the planner's arguments from the latest run in app.log
  ps5lm_ctl.py status                /health, /props (context, ubatch) and the latest memory lines
  ps5lm_ctl.py restore MODEL         remove app-args.txt and load MODEL with the planner again
"""
import ftplib
import io
import json
import re
import sys
import time
import urllib.error
import urllib.request

HOST, FTP_PORT = "<ps5-ip>", 1337
API = f"http://{HOST}:8081"
DATA = "/data/PS5LM"


def ftp():
    f = ftplib.FTP()
    f.connect(HOST, FTP_PORT, timeout=30)
    f.login()
    return f


def put(name, text):
    with ftp() as f:
        f.storbinary(f"STOR {DATA}/{name}", io.BytesIO(text.encode()))


def get(name):
    out = io.BytesIO()
    try:
        with ftp() as f:
            f.retrbinary(f"RETR {DATA}/{name}", out.write)
    except ftplib.error_perm:
        return ""
    return out.getvalue().decode("utf-8", "replace")


def remove(name):
    try:
        with ftp() as f:
            f.sendcmd(f"DELE {DATA}/{name}")
    except ftplib.error_perm:
        pass


def this_run(log):
    at = log.rfind("ps5lm-app: version")
    return log[at:] if at >= 0 else log


def health():
    try:
        with urllib.request.urlopen(API + "/health", timeout=5) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError):
        return False


def wait_ready(before, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(5)
        log = get("app.log")
        if "ps5lm-app: version" not in log:
            continue
        run = this_run(log)
        if before and run.startswith(before[:2000]):
            continue
        if "llama_server returned" in run:
            return False, run, time.time() - t0
        if health():
            return True, run, time.time() - t0
    return False, this_run(get("app.log")), time.time() - t0


def planner_args(run):
    args = [l.split("ps5lm-app: arg ", 1)[1].rstrip() for l in run.splitlines() if "ps5lm-app: arg " in l]
    out, skip = [], False
    for a in args:
        if skip:
            skip = False
        elif a in ("--log-file", "--tools"):
            skip = True
        elif a != "--metrics":
            out.append(a)
    return out


def interesting(run):
    keep = re.compile(r"memory|plan|context|ctx|cache|error|fail|vulkan|device|pool|ready|load", re.I)
    return "\n".join(l for l in run.splitlines() if keep.search(l) and "ps5lm-app: arg " not in l)[-4000:]


def props():
    try:
        with urllib.request.urlopen(API + "/props", timeout=10) as r:
            p = json.loads(r.read())
        g = p.get("default_generation_settings", {})
        return {"n_ctx": g.get("n_ctx") or p.get("n_ctx"), "model_path": p.get("model_path"),
                "total_slots": p.get("total_slots"), "build_info": p.get("build_info"),
                "samplers": (g.get("params") or {}).get("samplers")}
    except Exception as e:
        return {"error": str(e)}


def report(ok, run, dt):
    print(json.dumps({"ready": ok, "seconds": round(dt, 1)}))
    print("args:", " ".join(planner_args(run)))
    print(interesting(run))
    if ok:
        print("props:", json.dumps(props()))


def main():
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd in ("load", "restore"):
        before = this_run(get("app.log"))
        remove("app-args.txt")
        put("load", rest[0] + "\n")
        report(*wait_ready(before))
    elif cmd == "args":
        before = this_run(get("app.log"))
        put("app-args.txt", "\n".join(rest) + "\n")
        put("unload", "-\n")
        report(*wait_ready(before))
    elif cmd == "planner":
        print(" ".join(planner_args(this_run(get("app.log")))))
    elif cmd == "status":
        print(json.dumps({"health": health(), "props": props()}))
        print(interesting(this_run(get("app.log")))[-2000:])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
