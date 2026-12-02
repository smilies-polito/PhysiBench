#!/usr/bin/env python3
"""
selection_resimulation_test.py
------------------------------
Test 3 della selezione (change interface-mutation-selection, design D8): 42 simulazioni registrate
sull'HPC, rifatte in locale con lo stesso container, devono dare gli stessi conteggi frame per frame
(e gli stessi conteggi per settore, per i mutanti).

Prima di simulare controlla, in sola lettura sull'HPC e sempre con l'account rsmeriglio:
  - che il .sif locale abbia lo stesso sha256 di container.sif sull'HPC;
  - se sull'HPC c'e' container_sandbox/ (lo script dei job la usa al posto del .sif), che i file
    sotto /opt e /usr della sandbox e del .sif locale abbiano la stessa impronta;
  - config_template/ dell'HPC, copiato nella cartella di prova e controllato con sha256: e' il
    template da cui il worker costruisce ogni job dir (PHYSIBENCH_CONFIG_TEMPLATE).
Se qualcosa differisce si ferma senza simulare.

Campione, senza generatori casuali: per ogni modello di base la prima interfaccia tenuta
(parents.json, posizione 0) e il primo mutante tenuto di quell'interfaccia (kept.json); protocolli
0, 16 e 32; prima ripetizione (r = 1), con il seed del suo record. 7 x 2 x 3 = 42 simulazioni.
Ogni simulazione usa il payload registrato del suo chunk (chunk.json con sim_params e seed dei
protocolli, protocols.json, modello) e il simulate() del worker (make_container_simulator).

Cartella di lavoro: output/tests/selection_resimulation/, con TMPDIR e MPLCONFIGDIR dentro; si
cancella solo se tutto coincide e senza --keep.

  cd src/tasks && python workflow/scripts/selection_resimulation_test.py --config config/config.yaml
"""

import argparse
import concurrent.futures
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import yaml

SCRIPT_DIR = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, SCRIPT_DIR)

REPO = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "..", ".."))
TESTS_DIR = os.path.join(REPO, "output", "tests", "selection_resimulation")
PROTOCOLS = (0, 16, 32)
REPLICATE = 1
ALLOWED_USER = "rsmeriglio"           # unico account HPC da usare (regole dell'utente)
TREE_HASH = ('{ find opt usr -xdev -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum; '
             'find opt usr -xdev -type l -printf "%p -> %l\\n" | LC_ALL=C sort; } | sha256sum')


def ssh(remote_url, cmd, timeout=1800):
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", remote_url, cmd],
                       capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise SystemExit(f"[resim] ssh failed ({r.returncode}): {r.stderr.strip()}")
    return "\n".join(ln for ln in r.stdout.splitlines() if not ln.startswith("No Slurm jobs"))


def sha256_file(path):
    return subprocess.run(["sha256sum", path], capture_output=True, text=True, check=True).stdout.split()[0]


def check_image_and_template(remote_url, base, sif, work):
    """Controlli in sola lettura sull'HPC; ritorna il percorso locale del config_template verificato."""
    if not remote_url.startswith(ALLOWED_USER + "@"):
        raise SystemExit(f"[resim] remote_url {remote_url!r}: only the {ALLOWED_USER} account may be used")
    remote_sif = ssh(remote_url, f"sha256sum {base}/container.sif").split()[0]
    local_sif = sha256_file(sif)
    print(f"[resim] container.sif: HPC {remote_sif[:12]}..., local {local_sif[:12]}...")
    if remote_sif != local_sif:
        raise SystemExit("[resim] STOP: the local image differs from the HPC container.sif")
    has_sandbox = ssh(remote_url, f"test -d {base}/container_sandbox && echo yes || echo no").strip() == "yes"
    if has_sandbox:
        remote_tree = ssh(remote_url, f"cd {base}/container_sandbox && {TREE_HASH}").split()[0]
        r = subprocess.run(["singularity", "exec", "--cleanenv", sif, "sh", "-c", f"cd / && {TREE_HASH}"],
                           capture_output=True, text=True, check=True)
        local_tree = r.stdout.split()[0]
        print(f"[resim] /opt and /usr: HPC container_sandbox {remote_tree[:12]}..., local image {local_tree[:12]}...")
        if remote_tree != local_tree:
            raise SystemExit("[resim] STOP: the HPC container_sandbox differs from the local image")
    tpl = os.path.join(work, "config_template")
    r = subprocess.run(["scp", "-o", "BatchMode=yes", "-r", "-p", f"{remote_url}:{base}/config_template", tpl],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"[resim] scp of config_template failed: {r.stderr.strip()}")
    listing = "find config_template -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum"
    remote_list = ssh(remote_url, f"cd {base} && {listing}").strip()
    local_list = subprocess.run(["sh", "-c", listing], cwd=work, capture_output=True, text=True, check=True).stdout.strip()
    if remote_list != local_list or not local_list:
        raise SystemExit("[resim] STOP: the copied config_template differs from the HPC one")
    print(f"[resim] config_template: {len(local_list.splitlines())} files identical to the HPC copy")
    return tpl


def _records(path):
    out = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out.setdefault((r["r"], r["p"]), r)
    return out


def _payload_of(sim, cid):
    for path in sorted(glob.glob(os.path.join(sim, "chunks", "*", "payload", "chunk.json"))):
        with open(path) as f:
            c = json.load(f)
        for cand in c["candidates"]:
            if cand["id"] == cid:
                return os.path.dirname(path), c, cand
    raise SystemExit(f"[resim] no chunk payload in {sim} holds {cid}")


def sample(interface_root, mutation_root, parents_path):
    """[(fase, famiglia, id, cartella sim)] nell'ordine di parents.json, senza generatori casuali."""
    with open(parents_path) as f:
        parents = json.load(f)["parents"]
    out = []
    for fam in dict.fromkeys(p["family"] for p in parents):
        itf = next(p["interface"] for p in parents if p["family"] == fam and p["position"] == 0)
        out.append(("interface", fam, itf, os.path.join(interface_root, fam, "sim")))
        with open(os.path.join(mutation_root, itf, "kept.json")) as f:
            mid = json.load(f)["kept"][0]
        out.append(("mutation", fam, mid, os.path.join(mutation_root, itf, "sim")))
    return out


def build_chunk(work, sim, cid):
    """Chunk di un solo candidato dal payload registrato (chunk.json, protocols.json, modello)."""
    payload, c, cand = _payload_of(sim, cid)
    d = os.path.join(work, "chunks", cid)
    os.makedirs(os.path.join(d, "model_pool", cand["family"]))
    c = dict(c, candidates=[cand])
    with open(os.path.join(d, "chunk.json"), "w") as f:
        json.dump(c, f)
    shutil.copy2(os.path.join(payload, "protocols.json"), os.path.join(d, "protocols.json"))
    for ext in (".bnd", ".cfg"):
        shutil.copy2(os.path.join(payload, "model_pool", cand["family"], cand["model"] + ext),
                     os.path.join(d, "model_pool", cand["family"], cand["model"] + ext))
    return d, cand


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--interface-root", default=None, help="default: interface_output_dir")
    ap.add_argument("--mutation-root", default=None, help="default: mutation_output_dir")
    ap.add_argument("--parents", default=None, help="default: <interface-root>/parents.json")
    ap.add_argument("--container", default=None, help="default: <repo>/remote_container.sif")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    tasks = os.path.dirname(os.path.dirname(os.path.abspath(args.config)))
    rel = lambda p: os.path.normpath(os.path.join(tasks, p))
    iroot = os.path.abspath(args.interface_root) if args.interface_root else rel(cfg["interface_output_dir"])
    mroot = os.path.abspath(args.mutation_root) if args.mutation_root else rel(cfg["mutation_output_dir"])
    parents = os.path.abspath(args.parents) if args.parents else os.path.join(iroot, "parents.json")
    sif = os.path.abspath(args.container or os.path.join(REPO, "remote_container.sif"))
    os.makedirs(TESTS_DIR, exist_ok=True)
    work = tempfile.mkdtemp(prefix=time.strftime("%Y%m%d_%H%M%S_"), dir=TESTS_DIR)
    os.environ["TMPDIR"] = os.environ["MPLCONFIGDIR"] = os.path.join(work, "tmp")
    os.makedirs(os.environ["TMPDIR"])
    tempfile.tempdir = None
    print(f"[resim] work folder {work}")
    tpl = check_image_and_template(cfg["remote_url"], cfg["selection_remote_base"], sif, work)
    # Prima di importare physiboss: il worker sull'HPC costruisce le job dir da questo template.
    os.environ["PHYSIBENCH_CONFIG_TEMPLATE"] = tpl
    import selection_chunk_worker as w

    items = sample(iroot, mroot, parents)
    jobs = []
    for phase, fam, cid, sim in items:
        recs = _records(os.path.join(sim, "counts", cid + ".jsonl"))
        d, cand = build_chunk(work, sim, cid)
        simulate = w.make_container_simulator(d, sif)
        for p in PROTOCOLS:
            rec = recs.get((REPLICATE, p))
            if rec is None:
                raise SystemExit(f"[resim] {cid}: no record for r={REPLICATE}, p={p}")
            jobs.append((phase, fam, cid, p, rec, simulate, cand, os.path.join(work, "jobs", f"{cid}__p{p}")))
    print(f"[resim] {len(jobs)} simulations ({len(items)} models x {len(PROTOCOLS)} protocols), "
          f"{args.workers} at a time")

    def run(job):
        phase, fam, cid, p, rec, simulate, cand, job_dir = job
        os.makedirs(job_dir)
        outcome, reason, res = simulate(cand, p, rec["seed"], job_dir)
        if outcome != "ok":
            return job, f"{outcome} ({reason})"
        counts = res["counts"] if isinstance(res, dict) else res
        problems = []
        if counts != rec["counts"]:
            first = next((i for i, (a, b) in enumerate(zip(counts, rec["counts"])) if a != b), None)
            problems.append(f"counts differ (first frame {first})")
        if "sectors" in rec:
            if not isinstance(res, dict) or res["sectors"] != rec["sectors"]:
                problems.append("sectors differ")
        return job, "; ".join(problems) or None

    t0, bad, n_sectors = time.time(), [], 0
    with concurrent.futures.ThreadPoolExecutor(args.workers) as ex:
        for job, problem in ex.map(run, jobs):
            phase, fam, cid, p, rec = job[:5]
            n_sectors += "sectors" in rec
            status = "identical" if problem is None else f"DIFFERENT: {problem}"
            print(f"    {phase:9s} {cid:28s} p={p:2d} seed={rec['seed']:>10d}  "
                  f"{'counts+sectors' if 'sectors' in rec else 'counts'}  {status}", flush=True)
            if problem:
                bad.append((cid, p, problem))
    ok = not bad and len(jobs) == len(items) * len(PROTOCOLS)
    print(f"[resim] {len(jobs) - len(bad)}/{len(jobs)} identical ({n_sectors} with sectors), "
          f"{time.time() - t0:.0f} s -> {'PASS' if ok else 'FAIL'}")
    if ok and not args.keep:
        shutil.rmtree(work)                 # cartella creata da questo test
    else:
        print(f"[resim] work folder kept: {work}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
