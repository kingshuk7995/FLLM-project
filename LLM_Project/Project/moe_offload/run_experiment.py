"""Expert-offloading cache experiment: Gemma-4 26B-A4B-it (QAT Q4_0) on LiveCodeBench with thinking on.

Example
-------
  python run_experiment.py --n-items 3 --stratified                  # fast: 1 live pass per item
  python run_experiment.py --n-items 3 --policies lru,fifo,belady    # + live replays (3x slower)

For each data item:
  1. generate with the first non-Belady policy in --policies (live: real GPU slots, real H2D copies)
  2. replay the *same* tokens (teacher forcing) live with every other policy in --policies.
     Belady uses the routing trace recorded in step 1 as its oracle of the future.
  3. simulate FIFO / LRU / Belady offline on the recorded trace for every k in --k-grid
     (and check that live == simulated at the live k)
  4. save everything to <out>/<run>/item_XXX.npz + item_XXX.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

LCB_SYSTEM = (
    "You are an expert Python programmer. You will be given a question (problem specification) and will "
    "generate a correct Python program that matches the specification and passes all tests."
)
FMT_STARTER = (
    "### Format: You will use the following starter code to write the solution to the problem and enclose "
    "your code within delimiters.\n```python\n{starter}\n```\n\n"
)
FMT_STDIN = (
    "### Format: Read the inputs from stdin solve the problem and write the answer to stdout (do not directly "
    "test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python "
    "program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.\n"
    "```python\n# YOUR CODE HERE\n```\n\n"
)


def lcb_messages(row):
    q = f"### Question:\n{row['question_content']}\n\n"
    starter = (row.get("starter_code") or "").strip()
    q += FMT_STARTER.format(starter=starter) if starter else FMT_STDIN
    q += "### Answer: (use the provided format with backticks)\n\n"
    return [{"role": "system", "content": LCB_SYSTEM}, {"role": "user", "content": q}]


def pick_items(ds, args):
    idx = list(range(len(ds)))
    if args.ids:
        want = set(args.ids.split(","))
        return [i for i in idx if ds[i]["question_id"] in want]
    if args.difficulty:
        idx = [i for i in idx if ds[i]["difficulty"] == args.difficulty]
    if args.stratified:
        rng = np.random.default_rng(args.seed)
        by = {}
        for i in idx:
            by.setdefault(ds[i]["difficulty"], []).append(i)
        out, levels = [], [d for d in ("easy", "medium", "hard") if d in by]
        pools = {d: list(rng.permutation(by[d])) for d in levels}
        while len(out) < args.n_items and any(pools.values()):
            for d in levels:
                if pools[d] and len(out) < args.n_items:
                    out.append(int(pools[d].pop()))
        return out
    return idx[args.start : args.start + args.n_items]


def phases_for(tokens, tok):
    """'T' = thinking channel (incl. its delimiters), 'A' = answer."""
    open_id = tok.convert_tokens_to_ids("<|channel>")
    close_id = tok.convert_tokens_to_ids("<channel|>")
    ph, state = [], "A"
    for t in tokens:
        if t == open_id:
            state = "T"
        ph.append(state)
        if t == close_id:
            state = "A"
    return "".join(ph)


def split_text(tokens, tok):
    close_id = tok.convert_tokens_to_ids("<channel|>")
    if close_id in tokens:
        j = tokens.index(close_id)
        return tok.decode(tokens[: j + 1]), tok.decode(tokens[j + 1 :], skip_special_tokens=True)
    return tok.decode(tokens), ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-items", type=int, default=3)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--ids", default="", help="comma separated question_ids")
    ap.add_argument("--difficulty", default="", choices=["", "easy", "medium", "hard"])
    ap.add_argument("--stratified", action="store_true", help="round-robin easy/medium/hard (random, --seed)")
    ap.add_argument(
        "--max-new-tokens", type=int, default=4608, help="hard cap on generated tokens (thinking + wrap-up + answer)"
    )
    ap.add_argument(
        "--thinking-budget",
        type=int,
        default=3072,
        help="max tokens inside the thinking channel; then a wrap-up line and the end-of-thought token "
        "are injected so the model writes its answer (0 = no budget)",
    )
    ap.add_argument("--policies", default="lru", help="live policies; first non-belady one generates, others replay")
    ap.add_argument("--k", default="auto", help="slots per layer ('auto' = what fits in --vram-budget-gb)")
    ap.add_argument("--vram-budget-gb", type=float, default=8.0)
    ap.add_argument("--reserve-gb", type=float, default=1.6, help="VRAM kept free for KV cache / activations")
    ap.add_argument("--pin-gb", default="auto")
    ap.add_argument("--embed-format", default="bf16", choices=["bf16", "int8"])
    ap.add_argument("--k-grid", default="8,12,16,20,24,32,40,48,64,96,128")
    ap.add_argument("--sim-policies", default="fifo,lru,belady")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    ap.add_argument("--run", default=time.strftime("run_%Y%m%d_%H%M%S"))
    ap.add_argument("--sim-procs", type=int, default=4)
    ap.add_argument("--no-grade", action="store_true", help="skip running the generated code on the test cases")
    ap.add_argument("--grade-timeout", type=float, default=6.0, help="seconds per test case")
    args = ap.parse_args()

    import torch
    from datasets import load_dataset

    from engine import run_sequence
    from loader import OffloadedGemma4
    from simulate import sweep

    out_dir = os.path.join(args.out, args.run)
    os.makedirs(out_dir, exist_ok=True)
    ds = load_dataset("drproduck/livecodebench-v6", split="train")
    items = pick_items(ds, args)
    print(f"[exp] {len(items)} items -> {out_dir}")

    om = OffloadedGemma4(
        k=args.k,
        policy="lru",
        vram_budget_gb=args.vram_budget_gb,
        reserve_gb=args.reserve_gb,
        pin_gb=args.pin_gb,
        embed_format=args.embed_format,
    )
    tok = om.tokenizer
    think_open = tok.convert_tokens_to_ids("<|channel>")
    think_close = tok.convert_tokens_to_ids("<channel|>")
    close_ids = tok.encode(
        "\n\nI have reached my thinking budget, so I will stop here and write the final solution "
        "with the best approach found so far.",
        add_special_tokens=False,
    ) + [think_close]
    budget = args.thinking_budget or None
    if budget and args.max_new_tokens < budget + 512:
        print(f"[exp] warning: --max-new-tokens {args.max_new_tokens} leaves < 512 tokens for the answer")
    live_pols = [p.strip() for p in args.policies.split(",") if p.strip()]
    gen_pol = next((p for p in live_pols if p != "belady"), "lru")
    if gen_pol not in live_pols:
        live_pols.insert(0, gen_pol)
    live_pols = [gen_pol] + [p for p in live_pols if p != gen_pol]
    ks = sorted({int(x) for x in args.k_grid.split(",")} | {om.k})
    sim_pols = [p.strip() for p in args.sim_policies.split(",") if p.strip()]

    meta = dict(
        model="google/gemma-4-26B-A4B-it-qat-q4_0 (GGUF Q4_0)",
        dataset="drproduck/livecodebench-v6",
        k=om.k,
        k_fit=om.k_fit,
        n_layers=om.n_layers,
        n_experts=om.n_experts,
        top_k=om.top_k,
        expert_bytes=om.expert_bytes,
        dense_gpu_gb=om.dense_bytes / 2**30,
        pinned_layers=om.n_pinned,
        vram_budget_gb=args.vram_budget_gb,
        live_policies=live_pols,
        sim_policies=sim_pols,
        k_grid=ks,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        sample_top_k=args.top_k,
        sample_top_p=args.top_p,
        seed=args.seed,
        thinking_budget=budget,
        items=[],
    )
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=1)

    for n, i in enumerate(items):
        row = ds[i]
        qid = row["question_id"]
        tag = f"item_{n:03d}"
        if os.path.exists(os.path.join(out_dir, tag + ".json")):
            print(f"[exp] {tag} exists, skipping")
            meta["items"].append(tag)
            continue
        ids = tok.apply_chat_template(
            lcb_messages(row), add_generation_prompt=True, enable_thinking=True, tokenize=True
        )
        if hasattr(ids, "keys"):
            ids = ids["input_ids"]
        ids = list(ids)
        print(
            f"\n[exp] ({n + 1}/{len(items)}) {qid} '{row['question_title']}' [{row['difficulty']}] "
            f"prompt={len(ids)} tok"
        )
        live = {}
        last_print = [time.time()]

        def prog(j, t, last_print=last_print):
            if time.time() - last_print[0] > 30:
                last_print[0] = time.time()
                m = np.array(om.recorder.decode_misses, dtype=np.int32)
                print(f"   step {j + 1}: {m.sum(1).mean():.1f} misses/token so far", flush=True)

        # 1) generation
        om.set_policy(gen_pol)
        om.set_oracle(None)
        r = run_sequence(
            om,
            ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            seed=args.seed + n,
            progress=prog,
            thinking_budget=budget,
            think_open=think_open,
            think_close=think_close,
            budget_close_ids=close_ids,
        )
        tokens, steps = r["tokens"], r["steps"]
        n_pre = [int(x) for x in r["prefill_accesses"]]
        live[gen_pol] = r
        T = r["decode_misses"].shape[0]
        print(
            f"   [{gen_pol}] generated {len(tokens)} tok, {T / max(r['step_times'].sum(), 1e-9):.2f} tok/s, "
            f"decode misses {int(r['decode_misses'].sum())} ({r['decode_misses'].sum() / max(T, 1):.1f}/tok), "
            f"prefill {int(r['prefill_misses'].sum())}"
        )

        # 2) live replays with the other policies on the same tokens
        for pol in live_pols[1:]:
            om.set_policy(pol, oracle_steps=steps if pol == "belady" else None)
            om.set_oracle(steps)
            rr = run_sequence(om, ids, forced_tokens=tokens)
            live[pol] = rr
            print(
                f"   [{pol}] replay: decode misses {int(rr['decode_misses'].sum())}, prefill "
                f"{int(rr['prefill_misses'].sum())}, routing mismatches vs trace: {rr['oracle_mismatch']}, "
                f"{rr['decode_misses'].shape[0] / max(rr['step_times'].sum(), 1e-9):.2f} tok/s"
            )
        om.set_oracle(None)

        # 3) offline simulation sweep
        t0 = time.time()
        sim = sweep(steps, n_pre, ks, sim_pols, processes=args.sim_procs)
        print(f"   simulated {len(sim)} (k, policy) configs in {time.time() - t0:.0f}s")
        checks = {}
        for pol, rr in live.items():
            if (om.k, pol) in sim:
                s = sim[(om.k, pol)]
                ok = np.array_equal(s["decode_misses"], rr["decode_misses"]) and np.array_equal(
                    s["prefill_misses"], rr["prefill_misses"]
                )
                checks[pol] = bool(ok)
                print(f"   live == simulated for {pol} @k={om.k}: {ok}")

        # 4) save
        thinking, answer = split_text(tokens, tok)
        arrays = dict(
            tokens=np.array(tokens, dtype=np.int32),
            prompt=np.array(ids, dtype=np.int32),
            decode_topk=r["decode_topk"],
            phases=np.frombuffer(phases_for(tokens, tok).encode(), np.uint8),
        )
        for pol, rr in live.items():
            arrays[f"live_{pol}_decode"] = rr["decode_misses"]
            arrays[f"live_{pol}_prefill"] = rr["prefill_misses"]
            arrays[f"live_{pol}_steptime"] = rr["step_times"]
        for (k, pol), s in sim.items():
            arrays[f"sim_{pol}_k{k}_decode_layer"] = s["decode_misses"].sum(0).astype(np.int32)
            arrays[f"sim_{pol}_k{k}_prefill"] = s["prefill_misses"]
            if k == om.k:
                arrays[f"sim_{pol}_k{k}_decode"] = s["decode_misses"]
        arrays["prefill_steps"] = np.array([n for n in n_pre], dtype=np.int32)
        pre_mask = np.zeros((om.n_layers, om.n_experts), dtype=bool)
        for l in range(om.n_layers):
            for s in steps[l][: n_pre[l]]:
                pre_mask[l, s[0]] = True
        arrays["prefill_experts"] = pre_mask
        np.savez_compressed(os.path.join(out_dir, tag + ".npz"), **arrays)
        info = dict(
            tag=tag,
            question_id=qid,
            title=row["question_title"],
            difficulty=row["difficulty"],
            platform=row["platform"],
            contest_date=str(row["contest_date"]),
            prompt_tokens=len(ids),
            generated_tokens=len(tokens),
            decode_steps=T,
            stopped=tokens[-1] in (1, 106, 50),
            thinking_tokens=int(np.sum(arrays["phases"] == ord("T"))),
            thinking_budget=budget,
            budget_hit_at=r["budget_hit_at"],
            t_generate=r["t_total"],
            live={
                p: dict(
                    decode_misses=int(rr["decode_misses"].sum()),
                    prefill_misses=int(rr["prefill_misses"].sum()),
                    prefill_accesses=int(rr["prefill_accesses"].sum()),
                    t_prefill=rr["t_prefill"],
                    t_total=rr["t_total"],
                    tok_per_s=float(rr["decode_misses"].shape[0] / max(rr["step_times"].sum(), 1e-9)),
                    copy_gb=rr["copy_bytes"] / 2**30,
                    oracle_mismatch=rr["oracle_mismatch"],
                )
                for p, rr in live.items()
            },
            live_matches_sim=checks,
            thinking_text=thinking,
            answer_text=answer,
        )
        json.dump(info, open(os.path.join(out_dir, tag + ".json"), "w"), indent=1)
        if not args.no_grade:  # run the extracted code on the LCB test cases (CPU only)
            from grade import grade_answer

            g = grade_answer(answer, row, timeout=args.grade_timeout)
            json.dump(g, open(os.path.join(out_dir, tag + ".grade.json"), "w", encoding="utf-8"), indent=1)
            print(
                f"   score: {g['verdict']}  all tests {g['all']['passed']}/{g['all']['total']}, "
                f"private {g['private']['passed']}/{g['private']['total']}"
            )
        meta["items"].append(tag)
        json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
        torch.cuda.empty_cache()
    print(f"\n[exp] done -> {out_dir}\n      python report.py {out_dir}")


if __name__ == "__main__":
    main()