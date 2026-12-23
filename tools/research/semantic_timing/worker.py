from lab import *
import glob, traceback, contextlib
model(); print("ready", flush=True)
while True:
    for f in sorted(glob.glob("jobs/*.py")):
        name = os.path.basename(f)[:-3]; t = time.time()
        with open(f"out/{name}.log", "a", buffering=1) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try: exec(compile(open(f).read(), f, "exec"), {**globals(), "__name__": name})
            except BaseException: traceback.print_exc()
            print("JOB END", round(time.time() - t, 1))
        os.rename(f, "jobs/done/" + os.path.basename(f))
    if os.path.exists("jobs/STOP"): break
    time.sleep(1)
