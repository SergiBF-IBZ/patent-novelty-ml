"""Run PatentSBERTa project stages with a live, localhost-only dashboard."""

import argparse
import csv
import json
import re
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[1]
STAGES = {
    "encode": ("Encode titles and abstracts", None, None),
    "logistic": ("Logistic regression", "results_patentsberta_logistic.csv", 8),
    "neural": ("Two-output neural network", "results_patentsberta_mlp.csv", 12),
    "joint": ("Four-outcome neural network", "results_patentsberta_joint.csv", 4),
    "tune": ("Neural-network tuning", "results_patentsberta_tuned.csv", 4),
}


def arguments(stage, device, batch_size, run):
    _, result, _ = STAGES[stage]
    if stage == "encode":
        return ["build_text_vectors.py", "--method", "patentsberta", "--device", device,
                "--batch-size", str(batch_size)]
    if stage == "tune":
        return ["tune_patentsberta_mlp.py", "--device", device, "--results-dir", str(run / "results"),
                "--model-root", str(run / "models")]
    output = ["--output", str(run / "results" / result)]
    if stage == "logistic":
        return ["evaluate_patentsberta.py", *output,
                "--model-dir", str(run / "models" / "patentsberta_logistic")]
    return ["evaluate_patentsberta_mlp.py", "--device", device, *output,
            "--model-dir", str(run / "models" / "patentsberta_mlp"),
            *(["--joint-only"] if stage == "joint" else [])]


def describe(stage, phase, run):
    name, result, total = STAGES[stage]
    log = run / f"{stage}.log"
    detail = ""
    scores = []
    done = 0
    units = "test scores"
    if log.is_file():
        with log.open("rb") as handle:
            handle.seek(max(0, log.stat().st_size - 8192))
            lines = handle.read().decode("utf-8", errors="replace").splitlines()
        detail = "Loading inputs" if phase == "Running" else ""
        if lines:
            detail = lines[-1].strip()
        if stage == "encode":
            for line in reversed(lines):
                match = re.match(r"Encoded ([\d,]+) / ([\d,]+)", line)
                if match:
                    done, total = (int(value.replace(",", "")) for value in match.groups())
                    units = "applications"
                    break
    result_path = run / "results" / result if result else None
    if result_path and result_path.is_file():
        with result_path.open(newline="") as handle:
            scores = list(csv.DictReader(handle))
        done = len(scores)
    if stage == "tune":
        validation = run / "results" / "results_patentsberta_tuning_validation.csv"
        paired = run / "results" / "results_patentsberta_paired_auc.csv"
        if validation.is_file():
            with validation.open(newline="") as handle:
                done += sum(1 for _ in csv.DictReader(handle))
        if paired.is_file():
            with paired.open(newline="") as handle:
                done += len({(row["block"], row["target"]) for row in csv.DictReader(handle)})
        units = "checks"
        total = 16
    if phase == "Complete" and total is not None:
        done = total
    return dict(name=name, phase=phase, done=done, total=total, units=units, detail=detail, scores=scores)


def create_server(port, run, phases):
    html = Path(__file__).with_name("patentsberta_dashboard.html").read_bytes()

    class Dashboard(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                body = html
                content_type = "text/html; charset=utf-8"
            elif self.path == "/status":
                stages = [describe(stage, phase, run) for stage, phase in phases.copy().items()]
                body = json.dumps({"run": str(run.relative_to(ROOT)), "stages": stages}).encode()
                content_type = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Dashboard)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=["logistic", "neural", "joint"])
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32, help="encoder batch size")
    parser.add_argument("--port", type=int, default=8765, help="use 0 to choose a free port")
    parser.add_argument("--open", action="store_true", help="open the dashboard in the default browser")
    parser.add_argument("--exit-when-done", action="store_true", help="close the dashboard when the run ends")
    args = parser.parse_args()
    selected = [stage for stage in STAGES if stage in args.stages]
    if "tune" in selected and not {"logistic", "neural", "joint"}.issubset(selected):
        parser.error("The tune stage requires logistic, neural and joint in the same run.")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    runs = ROOT / "data" / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="patentsberta-", dir=runs))
    phases = dict.fromkeys(selected, "Waiting")
    with create_server(args.port, run, phases) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(f"Dashboard: {url}\nLogs and results: {run}", flush=True)
        if args.open:
            webbrowser.open_new_tab(url)
        exit_code = 0
        try:
            for index, stage in enumerate(selected):
                phases[stage] = "Running"
                script, *flags = arguments(stage, args.device, args.batch_size, run)
                command = [sys.executable, "-u", str(ROOT / "src" / script), *flags]
                with (run / f"{stage}.log").open("w") as log:
                    exit_code = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
                phases[stage] = "Failed" if exit_code else "Complete"
                if exit_code:
                    for later in selected[index + 1:]:
                        phases[later] = "Skipped"
                    print(f"{STAGES[stage][0]} failed. See {run / (stage + '.log')}", flush=True)
                    break
            if not exit_code:
                print("Requested stages complete.", flush=True)
            if not args.exit_when_done:
                print("Dashboard remains available. Press Ctrl-C to close.", flush=True)
                while True:
                    time.sleep(1)
        except KeyboardInterrupt:
            if "Running" in phases.values():
                exit_code = 130
        finally:
            server.shutdown()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
