"""Download ROI time series from XNAT."""
import argparse
import csv
import getpass
import html
import json
import netrc
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse

from pyxnat import Interface

HOST = "https://xnat.vanderbilt.edu/xnat"
PROJECT, PROCTYPE, RESOURCE, ATLAS = "AccTMS", "conncalc-S400_v1", "ROIDATA", "S400"
ROOT = Path(__file__).resolve().parents[1]
BASE = "/REST/experiments?xsiType=xnat:imagesessiondata&project={}&columns=subject_label,session_label,xnat:imagesessiondata/date,"
SCANS = BASE + "xnat:imagescandata/id,xnat:imagescandata/type,xnat:imagescandata/quality,xnat:imagescandata/series_description"
ASSESSORS = BASE + ("proc:genprocdata/label,proc:genprocdata/proctype,proc:genprocdata/procstatus,"
                    "proc:genprocdata/validation/status,proc:genprocdata/inputs")


def connect(host):
    hostname = urlparse(host).hostname
    auth = netrc.netrc(Path.home() / ".netrc").authenticators(hostname) if (Path.home() / ".netrc").exists() else None
    if auth:
        user, password = auth[0], auth[2]
    else:
        user = os.environ.get("XNAT_USER") or input(f"XNAT username for {hostname}: ")
        password = getpass.getpass(f"XNAT password for {user}@{hostname}: ")
    xnat = Interface(server=host, user=user, password=password)
    r = xnat.get(f"/data/projects/{PROJECT}?format=json")
    if r.status_code == 401:
        sys.exit("Login failed (401)")
    if r.status_code in (403, 404):
        sys.exit(f"No access to project {PROJECT} ({r.status_code})")
    r.raise_for_status()
    return xnat


def query(xnat, uri):
    r = xnat.get(uri + "&format=json")
    r.raise_for_status()
    return r.json()["ResultSet"]["Result"]


def paths(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from paths(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from paths(v)


def find_scan(label, inputs, depth=0):
    if depth > 5:
        return None
    for path in paths(inputs.get(label, {})):
        m = re.search(r"/scans/([^/]+)", path)
        if m and "/assessors/" not in path:
            return m.group(1)
    for path in paths(inputs.get(label, {})):
        m = re.search(r"/assessors/([^/]+)", path)
        if m and (scan := find_scan(m.group(1), inputs, depth + 1)):
            return scan
    return None


def clean(text):
    return re.sub(r"[^A-Za-z0-9]+", "", text or "")


def write_csv(path, rows):
    if rows:
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def download(xnat, uri, dest, size):
    if dest.exists() and (size is None or dest.stat().st_size == size):
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    with xnat.get(uri, stream=True) as r:
        r.raise_for_status()
        tmp.write_bytes(b"".join(r.iter_content(chunk_size=1 << 20)))
    tmp.replace(dest)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=os.environ.get("XNAT_HOST", HOST))
    ap.add_argument("--out", type=Path, default=ROOT / "data")
    ap.add_argument("--reports-only", action="store_true")
    ap.add_argument("--limit", type=int, help="only the first N subjects")
    ap.add_argument("--check", action="store_true", help="test the login and exit")
    args = ap.parse_args()

    xnat = connect(args.host)
    if args.check:
        print("Login OK:", len(query(xnat, f"/REST/projects/{PROJECT}/experiments?xsiType=xnat:imagesessiondata")), "sessions")
        return
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    scans = [{"subject_label": r["subject_label"], "session_label": r["session_label"],
              "date": r.get("xnat:imagesessiondata/date"), "scan_id": r.get("xnat:imagescandata/id"),
              "type": r.get("xnat:imagescandata/type"), "quality": r.get("xnat:imagescandata/quality"),
              "series_description": r.get("xnat:imagescandata/series_description")}
             for r in query(xnat, SCANS.format(PROJECT))]
    assessors = [{"subject_label": r["subject_label"], "session_label": r["session_label"],
                  "date": r.get("xnat:imagesessiondata/date"), "assessor_label": r.get("proc:genprocdata/label"),
                  "proctype": r.get("proc:genprocdata/proctype"), "procstatus": r.get("proc:genprocdata/procstatus"),
                  "qcstatus": r.get("proc:genprocdata/validation/status"),
                  "inputs": r.get("proc:genprocdata/inputs", "")}
                 for r in query(xnat, ASSESSORS.format(PROJECT)) if r.get("proc:genprocdata/label")]
    write_csv(out / f"{PROJECT}-scanlist.csv", scans)
    write_csv(out / f"{PROJECT}-assessors.csv", [{k: v for k, v in a.items() if k != "inputs"} for a in assessors])
    if args.reports_only:
        return

    def parse(raw):
        try:
            return json.loads(html.unescape(raw)) if raw else {}
        except (ValueError, TypeError):
            return {}

    inputs = {a["assessor_label"]: parse(a["inputs"]) for a in assessors}
    scan_type = {(s["session_label"], s["scan_id"]): s["type"] for s in scans}
    targets = sorted((a for a in assessors if a["proctype"] == PROCTYPE),
                     key=lambda a: (a["subject_label"], a["session_label"], a["assessor_label"]))
    if args.limit:
        keep = sorted({a["subject_label"] for a in targets})[:args.limit]
        targets = [a for a in targets if a["subject_label"] in keep]

    sessions = defaultdict(set)
    for s in scans:
        sessions[s["subject_label"]].add(s["session_label"])

    def session_name(subject, session):
        short = session.split("_")[0]
        clash = sum(x.split("_")[0] == short for x in sessions[subject]) > 1
        return clean(session if clash else short)

    manifest = []
    for i, a in enumerate(targets, 1):
        subject, session, label = a["subject_label"], a["session_label"], a["assessor_label"]
        sub, ses = f"sub-{clean(subject)}", f"ses-{session_name(subject, session)}"
        scan_id = find_scan(label, inputs)
        if scan_id:
            run = f"scan-{clean(scan_id)}"
            if stype := clean(scan_type.get((session, scan_id), "")):
                run += f"-{stype}"
        else:
            run = f"assr-{label.split('-x-')[-1]}"
        print(f"[{i}/{len(targets)}] {sub} {ses} {run}")
        r = xnat.get(f"/data/projects/{PROJECT}/subjects/{subject}/experiments/{session}"
                     f"/assessors/{label}/out/resources/{RESOURCE}/files?format=json")
        if r.status_code == 404:
            continue
        r.raise_for_status()
        for f in r.json()["ResultSet"]["Result"]:
            dest = out / sub / f"{sub}_{ses}_{run}_atlas-{ATLAS}_{f['Name']}"
            download(xnat, f["URI"], dest, int(f["Size"]) if f.get("Size") else None)
            manifest.append({"file": dest.relative_to(out).as_posix(), "subject": subject, "session": session,
                             "session_date": a["date"], "scan_id": scan_id or "",
                             "scan_type": scan_type.get((session, scan_id), ""), "assessor_label": label,
                             "procstatus": a["procstatus"], "qcstatus": a["qcstatus"], "xnat_file": f["Name"]})
    write_csv(out / "manifest.csv", manifest)


if __name__ == "__main__":
    main()
