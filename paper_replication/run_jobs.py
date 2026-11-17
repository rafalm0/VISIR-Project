"""Run VISIR-2 MAIN_* jobs in parallel from a TSV job list.

    python paper_replication/run_jobs.py <jobs.tsv> <n_workers> [first_worker_id]

TSV columns: module (Grafi|Campi|Tracce) <TAB> namelist name <TAB> extra CLI args
             [<TAB> ';'-separated output files: if all exist, the job is skipped]

Why worker folders: VISIR-2 takes the current working directory as the repo root
and every MAIN_* run writes <root>/_tmp_console_log.txt, deleting it at start
and moving it into the product folder at the end. Parallel runs from one
directory therefore overwrite each other's console logs (results are not
affected, but logs are). Each worker runs from its own "shadow root":
paper_replication/work/workers/w<i>/, a folder of symlinks to the real repo
entries, so outputs still land in the real __product/ while the temp log is
private. Worker folders are created on first use.

Logs: paper_replication/work/runlogs/<module>_<job>.log (with peak RSS), and one
JSON line per job in runlogs/_summary_<jobs file>.jsonl.
"""
import json, os, queue, subprocess, sys, threading, time
from common import REPO, WORK

SCRIPT = {"Grafi": "_a_Grafi/MAIN_Grafi.py", "Campi": "_b_Campi/MAIN_Campi.py", "Tracce": "_d_Tracce/MAIN_Tracce.py"}
SKIP_ENTRIES = {"_tmp_console_log.txt", ".git", "data", "paper_replication"}

def shadow_root(i):
    root = f"{WORK}workers/w{i}"
    os.makedirs(root, exist_ok=True)
    for e in os.listdir(REPO):
        if e not in SKIP_ENTRIES and not os.path.lexists(f"{root}/{e}"):
            os.symlink(REPO + e, f"{root}/{e}")
    return root

def main():
    jobs_file, nw = sys.argv[1], int(sys.argv[2])
    w0 = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    jobs = [l.rstrip("\n").split("\t") for l in open(jobs_file) if l.strip() and not l.startswith("#")]
    logdir = WORK + "runlogs/"; os.makedirs(logdir, exist_ok=True)
    summary = f"{logdir}_summary_{os.path.basename(jobs_file)}.jsonl"
    q = queue.Queue(); [q.put(j) for j in jobs]
    lock = threading.Lock(); results = []

    def worker(i):
        root = shadow_root(i)
        env = dict(os.environ, PYTHONPATH=root, MPLBACKEND="Agg")
        while True:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            mod, job = j[0], j[1]
            extra = j[2].split() if len(j) > 2 and j[2] else []
            if len(j) > 3 and j[3] and all(os.path.exists(p) for p in j[3].split(";")):
                rec = dict(module=mod, job=job, worker=i, rc="skipped", seconds=0)
            else:
                t = time.time()
                with open(f"{logdir}{mod}_{job}.log", "w") as fh:
                    rc = subprocess.call(["/usr/bin/time", "-f", "MAXRSS_KB %M", sys.executable, SCRIPT[mod], "--job", job] + extra,
                                         cwd=root, env=env, stdout=fh, stderr=subprocess.STDOUT)
                rec = dict(module=mod, job=job, worker=i, rc=rc, seconds=round(time.time() - t, 1))
            with lock:
                results.append(rec); print(json.dumps(rec), flush=True)
                with open(summary, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(w0, w0 + nw)]
    [t.start() for t in threads]; [t.join() for t in threads]
    bad = [r for r in results if r["rc"] not in (0, "skipped")]
    print(f"DONE {len(results)} jobs; {len(bad)} nonzero exit")
    # NB: VISIR-2 MAIN_* scripts can exit 0 after swallowing a failure; verify outputs
    # (Solutions.csv with finite durations), which 12_compare_reruns.py does.
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
