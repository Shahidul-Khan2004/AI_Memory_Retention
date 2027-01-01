"""Experiment 25C. Compare two reuse decisions with and without other copies.

Keep this file beside 25_reuse_labels.py. Pass the unmodified 25B conditional.csv.
Only the frozen 25A solver is used. No new controller, fitting or speed estimates.
"""
import argparse
import csv
import hashlib
from pathlib import Path
import runpy

import torch
from torch import nn

base = runpy.run_path(str(Path(__file__).with_name("25_reuse_labels.py")))
W, H = base["W"], base["H"]
encode, dense, decode = base["encode"], base["dense"], base["decode"]
replay, measured = base["replay"], base["measured"]
A, B = (10, 2), (10, 8)
CASES = {name: (old, new) for name, old, new in base["CASES"]}


def read_prefix(path):
    """Reconstruct exactly the accepted copies *before* 25B tried R10 C08."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        records = [row for row in csv.DictReader(f) if row["case"] == "overflow"]
    order = [(r, j) for r in range(1, W+1) for j in range(r)]
    if [(int(d["round"]), int(d["column"])) for d in records] != order:
        raise ValueError("Expected the complete, ordered 25B overflow trace.")
    truth = sum(CASES["overflow"][1])
    prior = set()
    for key, row in zip(order, records):
        trial = int(row["trial_answer"])
        safe = int(row["safe_given_previous"])
        if (int(row["truth"]) != truth or int(row["previous_copies"]) != len(prior)
                or safe != int(trial == truth)):
            raise ValueError(f"Inconsistent 25B row at {key}")
        if key == B:
            if A not in prior or safe or len(prior) != 30 or int(row["safe_alone"]) != 1:
                raise ValueError("This run does not match the reported 25B interaction.")
            return prior - {A}, trial
        if safe:
            prior.add(key)


def reachable(key):
    r, j = key
    return set(range(j, min(W, j + W-r + 1)))


def overlap(prior, key):
    """Same-round earlier copies that could affect one of the same output columns."""
    return sum(1 for k in prior if k[0] == key[0] and k[1] < key[1]
               and reachable(k) & reachable(key))


def cache_agreement(old_output):
    """Illustrative, unvalidated feature using only cached OUTPUT classes."""
    cached = [(old_output // 10**j) % 10 for j in range(W)]
    return sum(cached[j] == cached[1] for j in range(2, W))


def compare(model, x, cache, truth, fixed):
    """All four action pairs use exactly the same fixed background."""
    results = {}
    print("C02        C08        overlap@C08   rows     answer               wrong columns")
    for copy_a, copy_b in ((0,0), (1,0), (0,1), (1,1)):
        before_b = fixed | ({A} if copy_a else set())
        count = overlap(before_b, B)     # available before deciding B
        copies = before_b | ({B} if copy_b else set())
        trace, rows = measured(model, replay, x, cache, copies)
        if rows != W*(W+1)//2 - len(copies):
            raise RuntimeError("Unexpected GRU row count.")
        answer = decode(model, trace[-1])
        wrong = [j for j in range(W+1) if (answer//10**j)%10 != (truth//10**j)%10]
        action = ["recompute", "copy"]
        print(f"{action[copy_a]:10} {action[copy_b]:10} {count:11} {rows:6} "
              f"{answer:22,}    {wrong or 'none'}")
        results[copy_a, copy_b] = answer
    return results


def diagnose(model, device, background, logged):
    old, new = CASES["overflow"]
    x = encode(new, device)
    cache = dense(model, encode(old, device))
    truth = sum(new)
    old_output = decode(model, cache[-1])
    if old_output != sum(old) or decode(model, dense(model, x)[-1]) != truth:
        raise RuntimeError("Base solver check failed.")
    print(f"Truth {truth:,} | C00 is units, C16 denotes overflow")
    print(f"Common reachable final columns: {sorted(reachable(A) & reachable(B))}")
    print(f"\n25B background: {len(background)} other accepted copies held fixed")
    prefix = compare(model, x, cache, truth, background)
    if prefix[1,1] != logged or prefix[1,0] != truth or prefix[0,1] != truth:
        print("WARNING: the reported 25B interaction was not reproduced. Check device and files.")
    print("\nClean background: no extra copies beyond deterministic replay")
    clean = compare(model, x, cache, truth, set())
    if any(clean[k] != truth for k in [(0,0),(1,0),(0,1)]):
        print("WARNING: a clean control failed. Review controls before attributing an interaction.")
    elif clean[1,1] == truth:
        print("The pair succeeds in isolation. Compare with the 25B background.")
    else:
        print("The pair fails in isolation despite both single-copy controls passing.")

    print("\nR02 tens | higher cached digits matching the cached tens digit")
    small = CASES["cascade"][0]
    short_output = decode(model, dense(model, encode(small, device))[-1])
    if short_output != sum(small):
        raise RuntimeError("Old cascade solve failed.")
    for name, output in [("cascade", short_output), ("overflow", old_output)]:
        print(f"  {name}: {cache_agreement(output)}/{W-2}")
    print("Example features only. These probes do not measure classifier performance.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--conditional", type=Path, required=True)
    p.add_argument("--device", choices=("cuda","cpu"), default="cuda")
    args = p.parse_args()
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != base["SHA"]:
        p.error("Use the unmodified gru_long_carry.pt from 25A.")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable. Choose --device cpu for an explicit CPU run.")
    background, logged = read_prefix(args.conditional)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    model = nn.Module()
    model.cell = nn.GRUCell(20+H, H)
    model.digit_head = nn.Linear(H, 10)
    model.overflow_head = nn.Linear(H, 2)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(args.device).eval().requires_grad_(False)
    print(f"25C | torch {torch.__version__} | {args.device} | frozen GRU")
    with torch.inference_mode():
        diagnose(model, args.device, background, logged)


if __name__ == "__main__":
    main()
