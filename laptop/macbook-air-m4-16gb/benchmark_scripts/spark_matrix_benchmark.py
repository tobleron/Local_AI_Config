#!/usr/bin/env python3
"""Reproducible benchmark matrix for every Spark GGUF / MLX context variant.

Drives the exact launcher scripts referenced by master.sh, then measures:
  * factuality  - 10 known-answer questions (greedy decode, substring score)
  * quality     - 4 reasoning questions (greedy decode, keyword score)
  * stability   - 3 questions repeated 3x (identical answer => stable)
  * speed       - streaming TTFT / decode tok/s / end-to-end tok/s
                  for a short prompt and a ~1k-token prompt
  * memory      - peak RSS of the launcher process tree at rest + under load
  * load_time   - seconds from launch to healthy /v1/models

Results are written as JSON to results/spark_matrix_<timestamp>.json and a
human-readable summary to stdout. No API keys or secrets are touched.

Usage:
  python3 spark_matrix_benchmark.py --variants gguf64 gguf128 gguf256 mlx64 mlx128 mlx256
  python3 spark_matrix_benchmark.py --variants mlx64 --phase quality
"""

import argparse
import json
import os
import re
import signal
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("${HOME}/Local_AI")
SCRIPTS = ROOT / "scripts"
RESULTS = ROOT / "benchmark_scripts" / "results"
LOGS = ROOT / "benchmark_scripts" / "logs"
BASE = "http://127.0.0.1:8080"
MODEL_ID = "default_model"  # set to the served id after each server loads
API_TEMP = 0.0  # request-level temperature (overrides server default for tests)

VARIANTS = {
    "gguf64":  ("Spark-X2.6-4B-64K-Q8",  "run_spark_x26_4b_64k_q8.sh",        "gguf",  65536),
    "gguf128": ("Spark-X2.6-4B-128K-Q8", "run_spark_x26_4b_128k_q8.sh",       "gguf",  131072),
    "gguf256": ("Spark-X2.6-4B-256K-Q4", "run_spark_x26_4b_256k.sh",          "gguf",  262144),
    "mlx64":   ("Spark-MLX-CTX-64K",     "run_spark_x26_4b_mlx_ctx64k.sh",    "mlx",   65536),
    "mlx128":  ("Spark-MLX-CTX-128K",    "run_spark_x26_4b_mlx_ctx128k.sh",   "mlx",   131072),
    "mlx256":  ("Spark-MLX-CTX-256K",    "run_spark_x26_4b_mlx_ctx256k.sh",   "mlx",   262144),
}

FACTUAL = [
    ("What is the capital of France? Answer with one word.", "paris"),
    ("What is 17 * 23? Answer with only the number.", "391"),
    ("Who wrote the novel 'Pride and Prejudice'? Answer with the name only.", "austen"),
    ("What is the chemical symbol for gold? Answer with the symbol only.", "au"),
    ("Which planet is known as the Red Planet? Answer with one word.", "mars"),
    ("In what year did World War II end? Answer with only the year.", "1945"),
    ("What is the largest ocean on Earth? Answer with one word.", "pacific"),
    ("How many bones are in the adult human body? Answer with only the number.", "206"),
    ("What is the square root of 144? Answer with only the number.", "12"),
    ("Which element has atomic number 1? Answer with one word.", "hydrogen"),
]

REASONING = [
    ("A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? Answer with the amount only.", "0.05"),
    ("What is the next number in the sequence 2, 6, 12, 20, 30, ? Answer with only the number.", "42"),
    ("If it takes 5 machines 5 minutes to make 5 widgets, how long does it take 100 machines to make 100 widgets? Answer with only the number followed by 'minutes'.", "5"),
    ("All roses are flowers. Some flowers fade quickly. Can we validly conclude that some roses fade quickly? Answer with only 'yes' or 'no'.", "no"),
]


def http_json(path, timeout=10):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read().decode())


def healthy():
    try:
        with urllib.request.urlopen(BASE + "/health", timeout=2) as r:
            if r.status != 200:
                return False
        models = http_json("/v1/models", timeout=2)
        return bool(models.get("data"))
    except Exception:
        return False


def stop_all():
    out = subprocess.run(
        ["pgrep", "-f", "llama.cpp/build/bin/llama-(cli|server)|spark-mlx-server"],
        capture_output=True, text=True,
    ).stdout.split()
    for p in out:
        try:
            os.kill(int(p), signal.SIGTERM)
        except (ProcessLookupError, ValueError):
            pass
    for _ in range(60):
        if not subprocess.run(
            ["pgrep", "-f", "llama.cpp/build/bin/llama-(cli|server)|spark-mlx-server"],
            capture_output=True,
        ).stdout.strip():
            break
        time.sleep(0.2)
    out = subprocess.run(
        ["pgrep", "-f", "llama.cpp/build/bin/llama-(cli|server)|spark-mlx-server"],
        capture_output=True, text=True,
    ).stdout.split()
    for p in out:
        try:
            os.kill(int(p), signal.SIGKILL)
        except (ProcessLookupError, ValueError):
            pass
    for _ in range(30):
        if not healthy():
            # port may still be held; check directly
            sock = subprocess.run(["lsof", "-nP", "-iTCP:8080", "-sTCP:LISTEN"],
                                  capture_output=True)
            if not sock.stdout.strip():
                break
        time.sleep(0.2)


def proc_tree_rss(root_pid):
    """Sum RSS (KB) of a process and all descendants."""
    try:
        ps = subprocess.run(
            ["ps", "-Ao", "pid=,ppid=,rss="], capture_output=True, text=True
        ).stdout.splitlines()
    except Exception:
        return 0
    children = {}
    for line in ps:
        parts = line.split()
        if len(parts) < 3:
            continue
        pid, ppid, rss = int(parts[0]), int(parts[1]), int(parts[2])
        children.setdefault(ppid, []).append((pid, rss))
    total, stack = 0, [root_pid]
    seen = set()
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        for pid, rss in children.get(cur, []):
            total += rss
            stack.append(pid)
    # include root itself
    for line in ps:
        parts = line.split()
        if len(parts) >= 3 and int(parts[0]) == root_pid:
            total += int(parts[2])
    return total


def chat(messages, max_tokens=256, temperature=0.0, stream=False, extra=None):
    payload = {
        "model": MODEL_ID,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": API_TEMP if temperature == 0.0 else temperature,
    }
    if stream:
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}
    if extra:
        payload.update(extra)
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=900)


def ask(question, max_tokens=1024):
    with chat([{"role": "user", "content": question}], max_tokens=max_tokens) as r:
        obj = json.loads(r.read().decode())
    content = obj["choices"][0]["message"].get("content") or ""
    usage = obj.get("usage", {}) or {}
    # strip any thinking block for scoring
    cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
    return cleaned, usage


def score(answer, expected):
    a = answer.lower().replace(",", "").replace("$", "")
    e = expected.lower().replace(",", "").replace("$", "")
    return e in a


def stream_speed(prompt, max_tokens=128):
    t0 = time.perf_counter()
    first = None
    times = []
    chunks = 0
    usage = {}
    # Fair speed comparison: no thinking on either engine (llama.cpp honours
    # reasoning_effort="none"; MLX scripts already launch with --no-thinking).
    with chat([{"role": "user", "content": prompt}], max_tokens=max_tokens,
              stream=True, extra={"reasoning_effort": "none"}) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            d = (obj.get("choices") or [{}])[0].get("delta", {})
            # llama.cpp emits thinking as reasoning_content; MLX emits it inline.
            delta = (d.get("content") or "") + (d.get("reasoning_content") or "")
            if delta:
                now = time.perf_counter()
                if first is None:
                    first = now
                times.append(now)
                chunks += 1
    end = time.perf_counter()
    ntok = usage.get("completion_tokens") or chunks
    ttft = (first - t0) if first else None
    decode = (times[-1] - first) if len(times) > 1 else None
    e2e = end - t0
    return {
        "prompt_chars": len(prompt),
        "prompt_tokens": usage.get("prompt_tokens"),
        "output_tokens": ntok,
        "ttft_s": round(ttft, 3) if ttft is not None else None,
        "decode_s": round(decode, 3) if decode is not None else None,
        "e2e_s": round(e2e, 3),
        "decode_tps": round(ntok / decode, 2) if decode and decode > 0 else None,
        "e2e_tps": round(ntok / e2e, 2) if e2e > 0 else None,
    }


def run_variant(key, phases, extra_args=None):
    name, script, kind, ctx = VARIANTS[key]
    path = SCRIPTS / script
    print(f"\n{'=' * 78}\n### {key}  ({name}, {kind}, ctx={ctx})\n{'=' * 78}", flush=True)
    stop_all()
    log_path = LOGS / f"matrix_{key}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    LOGS.mkdir(parents=True, exist_ok=True)
    lf = open(log_path, "w")
    t0 = time.perf_counter()
    cmd = ["bash", str(path)] + list(extra_args or [])
    proc = subprocess.Popen(
        cmd, stdout=lf, stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    model_id = None
    deadline = t0 + 240
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            break
        if healthy():
            try:
                model_id = http_json("/v1/models")["data"][0]["id"]
            except Exception:
                model_id = None
            if model_id:
                break
        time.sleep(0.5)
    load_time = round(time.perf_counter() - t0, 2)
    global MODEL_ID
    MODEL_ID = model_id or "default_model"
    result = {
        "key": key, "name": name, "kind": kind, "ctx": ctx,
        "script": script, "load_time_s": load_time, "model_id": model_id,
        "log": str(log_path), "ok": bool(model_id),
    }
    if not model_id:
        print(f"  FAILED to load in {load_time}s (exit={proc.poll()}). See {log_path}")
        lf.close()
        stop_all()
        return result

    result["rss_idle_mb"] = round(proc_tree_rss(proc.pid) / 1024, 1)
    print(f"  loaded in {load_time}s | id={os.path.basename(model_id)} | "
          f"idle RSS {result['rss_idle_mb']} MB", flush=True)

    if "quality" in phases:
        fact = []
        for q, exp in FACTUAL:
            ans, usage = ask(q)
            fact.append({"q": q, "expected": exp, "answer": ans[:200],
                         "correct": score(ans, exp),
                         "completion_tokens": usage.get("completion_tokens")})
        fcorrect = sum(x["correct"] for x in fact)
        result["factuality"] = {"correct": fcorrect, "total": len(fact),
                                "detail": fact}
        print(f"  factuality: {fcorrect}/{len(fact)}", flush=True)

        reason = []
        for q, exp in REASONING:
            ans, usage = ask(q)
            reason.append({"q": q, "expected": exp, "answer": ans[:200],
                           "correct": score(ans, exp)})
        rcorrect = sum(x["correct"] for x in reason)
        result["reasoning"] = {"correct": rcorrect, "total": len(reason),
                               "detail": reason}
        print(f"  reasoning:  {rcorrect}/{len(reason)}", flush=True)

        stab = []
        for q, exp in FACTUAL[:3]:
            answers = [ask(q)[0] for _ in range(3)]
            answers_norm = [re.sub(r"[^a-z0-9]", "", a.lower()) for a in answers]
            stab.append({"q": q, "answers": [a[:80] for a in answers],
                         "stable": len(set(answers_norm)) == 1})
        result["stability"] = {"stable": sum(x["stable"] for x in stab),
                               "total": len(stab), "detail": stab}
        print(f"  stability:  {sum(x['stable'] for x in stab)}/{len(stab)} "
              f"identical across 3 runs", flush=True)

    if "speed" in phases:
        # Long, deterministic output so decode tok/s is measured over ~150+
        # tokens instead of a 4-token early EOS (which is mostly prefill noise).
        short = "Count from 1 to 160, one number per line. Output only the numbers."
        long_prompt = (
            "The following is neutral background context for a benchmark. " * 120
            + "\n\nNow count from 1 to 160, one number per line. "
              "Output only the numbers."
        )
        result["speed_short"] = stream_speed(short, max_tokens=220)
        print(f"  short:  {result['speed_short']}", flush=True)
        result["speed_long"] = stream_speed(long_prompt, max_tokens=220)
        print(f"  long:   {result['speed_long']}", flush=True)
        result["rss_load_mb"] = round(proc_tree_rss(proc.pid) / 1024, 1)
        print(f"  peak RSS under load: {result['rss_load_mb']} MB", flush=True)

    stop_all()
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass
    lf.close()
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--phase", default="all", choices=["all", "quality", "speed"])
    ap.add_argument("--thinking", action="store_true",
                    help="Override MLX --no-thinking with --thinking --reasoning-effort high")
    ap.add_argument("--tag", default="", help="Tag appended to result filename")
    ap.add_argument("--api-temp", type=float, default=0.0,
                    help="Temperature used for quality/stability API calls")
    args = ap.parse_args()
    global API_TEMP
    API_TEMP = args.api_temp
    extra = ["--thinking", "--reasoning-effort", "high"] if args.thinking else None
    phases = ["quality", "speed"] if args.phase == "all" else [args.phase]
    RESULTS.mkdir(parents=True, exist_ok=True)
    all_results = []
    try:
        for key in args.variants:
            all_results.append(run_variant(key, phases, extra if key.startswith("mlx") else None))
    finally:
        stop_all()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out = RESULTS / f"spark_matrix_{stamp}{('_' + args.tag) if args.tag else ''}.json"
    out.write_text(json.dumps(all_results, indent=2))
    print(f"\nResults: {out}", flush=True)


if __name__ == "__main__":
    main()
