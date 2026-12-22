"""run-python-tests.py -- test suite for the PyTorch twin (python/).

Runs without pytest:

    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install numpy
    python3 tests/run-python-tests.py

Covers: tokenizer roundtrip + pinned ids, from_q8 preset loading and mismatch
errors, legacy Spark persona fallback, JS<->Python tokenizer + greedy
full-model and KV-cache parity (via node tests/parity-check.mjs; skipped if
node is missing), cached-vs-forward logits and context-slide parity,
shipped-model benchmark regression vs docs/BENCHMARKS.md, corpus
reproducibility against data/sources/ + pinned SHA-256s, estimate_loss window
averaging, train.py --init-from architecture adoption, conflicting-flag
errors and the tiny-corpus guard.
"""
from __future__ import annotations

import hashlib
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

from make_corpus import (  # noqa: E402
    BOOKS, CACHE_DIR, CORPUS_SHA256, CorpusError, build_corpus, cache_path, fetch,
)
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

            # The JS fixture runs the KV-cache path; Python's cached generator
            # must pick token-identical ids.
            ok_cached = True
            for item in fx["greedy"]:
                got = shipped.generate_cached(tok.encode(item["prompt"]), len(item["ids"]),
                                              temperature=0.0)
                if got != item["ids"]:
                    ok_cached = False
                    print("   cached mismatch:", item["prompt"].replace("\n", "\\n"), got, "!=", item["ids"])
            check("JS/Python greedy KV-cache parity (2 prompts x 16 tokens)", ok_cached)
    else:
        print("SKIP  JS/Python parity (node not found)")

    # --- Python KV cache: logits parity + greedy parity across a slide ---
    probe_ids = tok.encode("You: What is gravity?\nChintan:")
    cache_len = shipped.config["context_len"]
    with torch.no_grad():
        full_logits = shipped(torch.tensor([probe_ids], dtype=torch.long))[0]
        cache = shipped.create_kv_cache(cache_len)
        max_diff = 0.0
        for pos, tid in enumerate(probe_ids):
            row = shipped.forward_step(tid, cache)
            max_diff = max(max_diff, (row - full_logits[pos]).abs().max().item())
    check("KV cache forward_step logits match forward()",
          max_diff < 1e-4 and cache["len"] == len(probe_ids),
          f"(maxDiff={max_diff:.2e}, {cache['len']} positions)")

    cache2 = shipped.create_kv_cache(cache_len)
    with torch.no_grad():
        prefill_logits = shipped.prefill_cache(probe_ids, cache2)
        prefill_diff = (prefill_logits - full_logits[-1]).abs().max().item()
    check("KV cache prefill_cache matches forward() last row",
          prefill_diff < 1e-4 and cache2["len"] == len(probe_ids),
          f"(maxDiff={prefill_diff:.2e})")

    torch.manual_seed(7)
    slide = ChintanLM({"vocab_size": 48, "d_model": 24, "n_layer": 2, "n_head": 3,
                       "context_len": 16, "mlp_ratio": 2, "ln_eps": 1e-5})
    slide.eval()
    prompt = [1, 5, 9, 3, 7, 2, 8, 4, 6, 0, 11, 13]   # 12 tokens into ctx 16 → slides
    full_ids = list(prompt)
    full_out = []
    with torch.no_grad():
        for _ in range(24):
            x = torch.tensor([full_ids[-16:]], dtype=torch.long)
            nxt = int(torch.argmax(slide(x)[0, -1]))
            full_out.append(nxt)
            full_ids.append(nxt)
    cached_out = slide.generate_cached(prompt, 24, temperature=0.0)
    check("generate_cached greedy parity across context-window slide (24 tokens)",
          cached_out == full_out, f"({len(cached_out)} tokens)")

    full_cache = slide.create_kv_cache(4)
    full_err = None
    try:
        with torch.no_grad():
            for _ in range(5):
                slide.forward_step(1, full_cache)
    except ValueError as e:
        full_err = str(e)
    check("forward_step rejects a full cache with a clear error",
          full_err is not None and "re-prefill" in full_err, f"({full_err})")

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

    # --- corpus reproducibility (data/sources/ cache + pinned checksums) --
    sources_ok = True
    for url, _max_chars, title, expected in BOOKS:
        p = cache_path(url)
        raw = p.read_bytes() if p.exists() else b""
        if hashlib.sha256(raw).hexdigest() != expected:
            sources_ok = False
            print("   source mismatch:", title)
    check("cached Gutenberg sources match pinned SHA-256", sources_ok)

    corpus_text = build_corpus(download=False, repeats=8, offline=True)
    corpus_bytes = corpus_text.encode("utf-8")
    on_disk = (ROOT / "data" / "corpus.txt").read_bytes()
    corpus_digest = hashlib.sha256(corpus_bytes).hexdigest()
    check("offline rebuild from cached sources is byte-identical to data/corpus.txt",
          corpus_bytes == on_disk and corpus_digest == CORPUS_SHA256,
          f"(sha256 {corpus_digest[:12]}…, {len(corpus_bytes):,} bytes)")

    res = run_py("make_corpus.py", "--offline", "--check")
    check("make_corpus.py --offline --check verifies data/corpus.txt",
          res.returncode == 0 and "matches rebuild" in res.stdout,
          f"(exit={res.returncode})" + ("" if res.returncode == 0 else " " + res.stderr.strip()[-200:]))

    mismatch_err = None
    try:
        fetch(BOOKS[0][0], title=BOOKS[0][2], expected_sha256="0" * 64,
              cache_dir=CACHE_DIR, offline=True)
    except CorpusError as e:
        mismatch_err = str(e)
    check("checksum mismatch raises a clear CorpusError",
          mismatch_err is not None and "SHA-256 mismatch" in mismatch_err
          and "expected" in mismatch_err)

    missing_err = None
    try:
        fetch(BOOKS[0][0], title=BOOKS[0][2], expected_sha256=BOOKS[0][3],
              cache_dir=tmp / "no-cache", offline=True)
    except CorpusError as e:
        missing_err = str(e)
    check("offline build with missing cache raises a clear CorpusError",
          missing_err is not None and "missing" in missing_err and "offline" in missing_err)

    code = (
        f"import sys; sys.path.insert(0, {str(ROOT / 'python')!r});"
        "import make_corpus as mc;"
        "mc.BOOKS = [(mc.BOOKS[0][0], None, mc.BOOKS[0][2], '0' * 64)];"
        "sys.argv = ['make_corpus.py', '--offline'];"
        "mc.main()"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                         capture_output=True, text=True, timeout=120)
    check("make_corpus.py checksum mismatch exits cleanly (no traceback)",
          res.returncode == 1 and "Traceback" not in res.stderr
          and "error: SHA-256 mismatch" in res.stderr,
          f"(exit={res.returncode})")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("\nPYTHON TESTS PASSED" if FAILS == 0 else f"\n{FAILS} FAILURE(S)")
sys.exit(0 if FAILS == 0 else 1)
