"""run-python-tests.py -- test suite for the PyTorch twin (python/).

Runs without pytest:

    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install numpy
    python3 tests/run-python-tests.py

Covers: tokenizer roundtrip + pinned ids, from_q8 preset loading and mismatch
errors, legacy Spark persona fallback, JS<->Python tokenizer + greedy
full-model parity (via node tests/parity-check.mjs; skipped if node is
missing), shipped-model benchmark regression vs docs/BENCHMARKS.md,
estimate_loss window averaging, train.py --init-from architecture adoption,
conflicting-flag errors and the tiny-corpus guard.
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import torch  # noqa: E402

from model import ChintanLM, assistant_name_for, preset_config  # noqa: E402
from tokenizer import ByteBPE  # noqa: E402
from train import estimate_loss, get_batch  # noqa: E402

FAILS = 0


def check(name: str, cond: bool, extra: str = "") -> None:
    global FAILS
    print(f"{'PASS' if cond else 'FAIL'}  {name} {extra}".rstrip())
    if not cond:
        FAILS += 1


def run_py(script: str, *args: str, timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "python" / script), *args],
        cwd=str(ROOT), capture_output=True, text=True, timeout=timeout,
    )


SAMPLE_TEXT = "You: What is gravity?\nChintan: Gravity pulls things down. नमस्ते दुनिया! 🚀 123+45=168."
PINNED_IDS = [282, 58, 350, 467, 111, 10, 67, 104, 572, 301, 58, 350, 105]

tmp = Path(tempfile.mkdtemp(prefix="chintan-py-tests-"))
try:
    # --- tokenizer -------------------------------------------------------
    tok = ByteBPE.load(str(ROOT / "model" / "tokenizer.json"))
    check("tokenizer roundtrip (multilingual)", tok.decode(tok.encode(SAMPLE_TEXT)) == SAMPLE_TEXT)
    check("tokenizer vocab = 768", tok.vocab_size == 768, f"({tok.vocab_size})")
    ids = tok.encode("You: Hello\nChintan: Hi")
    check("tokenizer pinned token ids", ids == PINNED_IDS, f"({ids})")

    # --- weights loading: any preset, clear errors, legacy persona -------
    shipped, payload = ChintanLM.from_q8(str(ROOT / "model" / "weights.q8.json"))
    check("from_q8 loads shipped starter",
          shipped.num_params() == 1710560 and payload["config"]["d_model"] == 160
          and payload["assistant_name"] == "Chintan",
          f"({shipped.num_params():,} params)")

    check("assistant persona helper matches JS fallback",
          assistant_name_for({"format": "sparklm-q8-v1"}) == "Spark"
          and assistant_name_for({"assistant_name": "Chintan"}) == "Chintan"
          and assistant_name_for(None) == "Chintan")

    check("preset ladder param counts match JS",
          ChintanLM(preset_config("mini")).num_params() == 1710560
          and ChintanLM(preset_config("small")).num_params() == 2866176
          and ChintanLM(preset_config("medium")).num_params() == 6646272)

    small_path = tmp / "small.q8.json"
    ChintanLM(preset_config("small")).export_q8(tok, str(small_path))
    small, small_payload = ChintanLM.from_q8(str(small_path))
    check("from_q8 loads non-mini preset (small)",
          small.num_params() == 2866176 and small.config["d_model"] == 192
          and small.config["n_layer"] == 6 and small.config["n_head"] == 6
          and small_payload["assistant_name"] == "Chintan",
          f"({small.num_params():,} params)")

    mismatch = None
    try:
        ChintanLM().load_q8(str(small_path))
    except ValueError as e:
        mismatch = str(e)
    check("config mismatch rejected with clear error",
          mismatch is not None and "d_model" in mismatch and "from_q8" in mismatch,
          f"({mismatch.split(';')[0] if mismatch else 'no error'})")

    # --- JS <-> Python parity (same machine) -----------------------------
    node = shutil.which("node")
    if node:
        res = subprocess.run(
            [node, str(ROOT / "tests" / "parity-check.mjs")],
            cwd=str(ROOT), capture_output=True, text=True, timeout=300,
        )
        if res.returncode != 0:
            check("parity fixture runs", False, res.stderr.strip()[-300:])
        else:
            fx = json.loads(res.stdout)
            py_ids = tok.encode(fx["encode"]["text"])
            check("JS/Python tokenizer encode parity", fx["encode"]["ids"] == py_ids,
                  f"({len(py_ids)} ids)")

            shipped.eval()
            ok = True
            for item in fx["greedy"]:
                ctx_ids = tok.encode(item["prompt"])
                got = []
                with torch.no_grad():
                    for _ in range(len(item["ids"])):
                        x = torch.tensor([ctx_ids[-shipped.config["context_len"]:]], dtype=torch.long)
                        nxt = int(torch.argmax(shipped(x)[0, -1]))
                        got.append(nxt)
                        ctx_ids.append(nxt)
                if got != item["ids"]:
                    ok = False
                    print("   mismatch:", item["prompt"].replace("\n", "\\n"), got, "!=", item["ids"])
            check("JS/Python greedy full-model parity (2 prompts x 16 tokens)", ok)
    else:
        print("SKIP  JS/Python parity (node not found)")

    # --- benchmark regression vs docs/BENCHMARKS.md ----------------------
    bench_json = tmp / "bench.json"
    res = run_py("benchmark.py", "--json", str(bench_json))
    if res.returncode != 0:
        check("python/benchmark.py runs", False, res.stderr.strip()[-400:])
    else:
        b = json.loads(bench_json.read_text(encoding="utf-8"))
        check("benchmark QA 16/16 (docs/BENCHMARKS.md)",
              b["qa"]["pass"] == 16 and b["qa"]["total"] == 16,
              f"({b['qa']['pass']}/{b['qa']['total']})")
        check("benchmark arithmetic 5/20 (docs/BENCHMARKS.md)",
              b["arith"]["pass"] == 5 and b["arith"]["total"] == 20,
              f"({b['arith']['pass']}/{b['arith']['total']})")
        expected_ppl = {"science": 174.65, "code": 1484.12, "hinglish": 610.04}
        for name, want in expected_ppl.items():
            got = b["perplexity"][name]
            check(f"benchmark perplexity {name} ~ {want:.2f}",
                  math.isclose(got, want, rel_tol=0.01), f"(got {got:.2f})")

    # --- estimate_loss averages 12 distinct windows ----------------------
    tiny_cfg = {"vocab_size": 32, "d_model": 16, "n_layer": 2, "n_head": 2,
                "context_len": 16, "mlp_ratio": 2}
    torch.manual_seed(1)
    tiny = ChintanLM(tiny_cfg)
    data = torch.randint(0, 32, (400,)).to(torch.int32).numpy()
    got_loss = estimate_loss(tiny, {"val": data}, batch=2, seq=8, device="cpu")["val"]
    tiny.eval()
    gen = torch.Generator().manual_seed(1234)
    losses = []
    with torch.no_grad():
        for _ in range(12):
            xb, yb = get_batch(data, 2, 8, gen)
            logits = tiny(xb)
            losses.append(torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), yb.view(-1)).item())
    manual = sum(losses) / len(losses)
    x1, y1 = get_batch(data, 2, 8, torch.Generator().manual_seed(1234))
    with torch.no_grad():
        single = torch.nn.functional.cross_entropy(
            tiny(x1).view(-1, 32), y1.view(-1)).item()
    check("estimate_loss averages 12 distinct windows",
          math.isclose(got_loss, manual, rel_tol=1e-6)
          and not math.isclose(got_loss, single, rel_tol=1e-4),
          f"(avg={got_loss:.4f}, single-window={single:.4f})")

    # --- train.py --init-from small preset, conflicting flags, tiny data -
    notes = tmp / "notes.txt"
    notes.write_text(
        "You: What is 2+2?\nChintan: 4\n"
        "You: What is gravity?\nChintan: Gravity pulls objects toward each other.\n",
        encoding="utf-8",
    )
    tok_before = (ROOT / "model" / "tokenizer.json").read_bytes()
    out_weights = tmp / "out.q8.json"
    res = run_py("train.py", "--init-from", str(small_path), "--data", str(notes),
                 "--steps", "2", "--seq", "16", "--batch", "2", "--out", str(out_weights))
    ok = (res.returncode == 0 and "architecture from" in res.stdout
          and "d_model=192" in res.stdout and out_weights.exists())
    check("train.py --init-from adopts non-mini architecture", ok,
          f"(exit={res.returncode})" + ("" if ok else " " + res.stderr.strip()[-300:]))
    if ok:
        ft, ft_payload = ChintanLM.from_q8(str(out_weights))
        check("fine-tuned weights reload with file config",
              ft.num_params() == 2866176 and ft.config["d_model"] == 192
              and ft.config["n_head"] == 6 and ft_payload["assistant_name"] == "Chintan")
        check("train.py writes tokenizer beside --out", (tmp / "tokenizer.json").exists())
    check("shipped model/tokenizer.json untouched by custom --out",
          (ROOT / "model" / "tokenizer.json").read_bytes() == tok_before)

    res = run_py("train.py", "--init-from", str(small_path), "--preset", "mini",
                 "--data", str(notes), "--steps", "1", "--seq", "16", "--batch", "2",
                 "--out", str(tmp / "conflict.q8.json"))
    check("train.py rejects conflicting --preset cleanly",
          res.returncode != 0 and "does not match model" in res.stderr
          and "Traceback" not in res.stderr,
          f"(exit={res.returncode})")

    tiny_data = tmp / "tiny.txt"
    tiny_data.write_text("hi", encoding="utf-8")
    res = run_py("train.py", "--data", str(tiny_data), "--steps", "1", "--seq", "64",
                 "--out", str(tmp / "tiny-out.q8.json"))
    check("train.py tiny corpus exits cleanly",
          res.returncode != 0 and "corpus too short" in res.stderr
          and "Traceback" not in res.stderr,
          f"(exit={res.returncode})")

    # --- generate.py CLI with non-mini weights ---------------------------
    res = run_py("generate.py", "--weights", str(small_path),
                 "--prompt", "You: Hi\nChintan:", "--max-tokens", "4",
                 "--temperature", "0.05")
    check("generate.py CLI loads non-mini weights",
          res.returncode == 0 and "2,866,176 params" in res.stdout,
          f"(exit={res.returncode})" + ("" if res.returncode == 0 else " " + res.stderr.strip()[-200:]))
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("\nPYTHON TESTS PASSED" if FAILS == 0 else f"\n{FAILS} FAILURE(S)")
sys.exit(0 if FAILS == 0 else 1)
