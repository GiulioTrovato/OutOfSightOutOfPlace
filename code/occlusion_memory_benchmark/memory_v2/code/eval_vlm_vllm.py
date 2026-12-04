#!/usr/bin/env python3
"""Two-video VLM scoring with vLLM (for the bigger models): same prompts, questions and output as eval_vlm_k2.py --pairs.

Prompts, questions, video decoding and the answer candidates ("Video 1" / "Video 2") come from eval_vlm_k2.py, so the
two scripts ask exactly the same thing; pairs.jsonl has the same rows, so analyze_vlm_pairs.py and the .scratch
diagnostics read it unchanged. The score of a candidate is the sum (and mean) of its token log-probabilities after
prompt + question, read from vLLM's prompt log-probabilities.

Precision: weights and activations bf16; the output layer runs in fp32 (hf_overrides head_dtype=float32), as
eval_vlm_k2.py --dtype bfloat16 does with FP32Head: a bf16 output layer rounds the logits to steps of 0.125.

Speed: the two videos (~35k tokens) are read once per prompt. The first candidate request computes the whole prompt
and fills vLLM's prefix cache; the other question/candidate requests reuse the cached videos and only compute their
last few tokens (skip_reading_prefix_cache=False: by default vLLM recomputes the whole prompt of any request that asks
for prompt log-probabilities, because cached tokens get none; only the candidate tokens at the end are needed here).

Run in .local/vllm-env on a GPU node from the repo root (eval_vlm_vllm.slurm). Resumable and shardable like
eval_vlm_k2.py. --check-against <pairs.jsonl of an eval_vlm_k2.py run>: after each prompt, print the largest difference
of the candidate scores from that run's scores for the same prompt (validation on the 2B models).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_vlm_k2 as base  # noqa: E402


def render(proc, text, frames, n_videos):
    """Chat text of eval_vlm_k2.Scorer.render (one image placeholder per frame)."""
    content = []
    for m in range(n_videos):
        if n_videos > 1:
            content.append({'type': 'text', 'text': f'Video {m + 1}:\n'})
        for j in range(frames // n_videos):
            content += [{'type': 'text', 'text': f'Observation {j + 1}, time {j / base.FPS:.3f} seconds:\n'}, {'type': 'image'}]
    content.append({'type': 'text', 'text': text})
    return proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=base.MODELS, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--dataset', choices=base.DATASETS, default='sizes')
    ap.add_argument('--timing', help='only this timing')
    ap.add_argument('--start', type=int, default=0, help='skip the first prompts of the shard (tests)')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--shards', type=int, default=1)
    ap.add_argument('--k1-places', action='store_true', help='as in eval_vlm_k2.py')
    ap.add_argument('--tp', type=int, default=1, help='tensor parallel size (GPUs per model)')
    ap.add_argument('--max-model-len', type=int, default=40960)
    ap.add_argument('--gpu-memory-utilization', type=float, default=0.92)
    ap.add_argument('--moe-backend', default='triton', help="mixture-of-experts kernels (Qwen3-VL-30B-A3B): 'triton' compiles "
                    "without nvcc; vLLM's default FlashInfer CUTLASS kernel needs a newer nvcc than the system one (job 25670)")
    ap.add_argument('--compile', action='store_true', help='let vLLM compile the model and capture CUDA graphs (slower start)')
    ap.add_argument('--check-against', type=Path, help='pairs.jsonl of an eval_vlm_k2.py run to compare the scores with')
    a = ap.parse_args()

    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    path = base.MODELS[a.model]
    proc = AutoProcessor.from_pretrained(path, local_files_only=True)
    llm = LLM(model=path, dtype='bfloat16', hf_overrides={'head_dtype': 'float32'}, tensor_parallel_size=a.tp,
              max_model_len=a.max_model_len, limit_mm_per_prompt={'image': 2 * base.N}, enable_prefix_caching=True,
              gpu_memory_utilization=a.gpu_memory_utilization, enforce_eager=not a.compile, seed=0,
              moe_backend=a.moe_backend)
    tok = llm.get_tokenizer()

    prompts = base.pair_prompts(a.timing, a.dataset)
    if a.k1_places:
        prompts = [p for p in prompts if p['layout'].startswith('s1_') and p['property'] == 'places']
    prompts = prompts[a.shard::a.shards][a.start:]
    if a.limit:
        prompts = prompts[:a.limit]
    a.output.mkdir(parents=True, exist_ok=True)
    # one file per shard, so parallel jobs never write the same file (merge: cat pairs.s*of<n>.jsonl > pairs.jsonl)
    out_path = a.output / ('pairs.jsonl' if a.shards == 1 else f'pairs.s{a.shard}of{a.shards}.jsonl')
    key = lambda p: (p['layout'], p['timing'], p['path'], p['occluders'], p['history'], p['property'], *p['endings'])
    good = []
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            try:
                good.append(json.loads(line))
            except json.JSONDecodeError:
                print(f'dropping an incomplete line of {len(line)} characters from {out_path}', flush=True)
        out_path.write_text(''.join(json.dumps(r) + '\n' for r in good))
    done = {key(r) for r in good}
    ref = {}
    if a.check_against:
        for line in a.check_against.read_text().splitlines():
            r = json.loads(line); ref[key(r)] = {x['q']: x['scores'] for x in r['answers']}
    print(f'{a.model}: vLLM pairs, {len(done)} of {len(prompts)} prompts already done', flush=True)

    pre_text, post = render(proc, base.MARK, 2 * base.N, 2).split(base.MARK)
    out = out_path.open('a'); t0 = time.monotonic(); n_new = 0; worst = 0.0
    for k, p in enumerate(prompts):
        if key(p) in done:
            continue
        images = base.decode(p['videos'][0]) + base.decode(p['videos'][1])
        assert len(images) == 2 * base.N, len(images)
        qs = base.pair_questions(p) + (base.k1_place_questions(p) if a.k1_places else [])
        # One request per question, ending with the tokens both candidates share ("Video"). The candidate score is
        # log P(shared tokens) + log P(last token), the last token ("1" or "2") read from the next-token log-probabilities
        # (logprob_token_ids). Two requests per question ("... Video 1", "... Video 2") would share all but the last
        # token, and vLLM returns no prompt log-probabilities for tokens read from its prefix cache (16-token blocks):
        # when a block boundary fell inside the candidate the second request lacked them (jobs 25676-25685 crashed).
        jobs = []  # (question index, shared token ids, last token id per candidate, request)
        for i, q in enumerate(qs):
            text = q['text'].format(*base.VIDEO_CANDIDATES)
            q_ids = tok(text + post, add_special_tokens=False)['input_ids']
            c_ids = []
            for c in base.VIDEO_CANDIDATES:
                ids = tok(text + post + c, add_special_tokens=False)['input_ids']
                assert ids[:len(q_ids)] == q_ids, f'candidate {c!r} changes the tokens of the question'
                c_ids.append(ids[len(q_ids):])
            shared = c_ids[0][:-1]
            assert all(len(x) == len(c_ids[0]) and x[:-1] == shared for x in c_ids), f'candidates differ before their last token: {c_ids}'
            shared_text = tok.decode(shared)
            assert tok(text + post + shared_text, add_special_tokens=False)['input_ids'] == q_ids + shared
            jobs.append((i, shared, [x[-1] for x in c_ids],
                         {'prompt': pre_text + text + post + shared_text, 'multi_modal_data': {'image': images}}))
        def request_params(job, full=False):
            return SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0 if job[1] else None,
                                  logprob_token_ids=job[2], skip_reading_prefix_cache=full)
        def shared_lp(r, n):
            """Log-probabilities of the last n prompt tokens, or None if vLLM read them from its prefix cache."""
            if n == 0:
                return []
            ids, lps = r.prompt_token_ids, r.prompt_logprobs or []
            if len(lps) < n or any(lps[len(lps) - n + t] is None or ids[len(ids) - n + t] not in lps[len(lps) - n + t] for t in range(n)):
                return None
            return [lps[len(lps) - n + t][ids[len(ids) - n + t]].logprob for t in range(n)]
        # first request fills the prefix cache with the two videos; the rest reuse it
        res = (llm.generate([jobs[0][3]], [request_params(jobs[0])], use_tqdm=False)
               + llm.generate([j[3] for j in jobs[1:]], [request_params(j) for j in jobs[1:]], use_tqdm=False))
        lps_all = [shared_lp(r, len(j[1])) for j, r in zip(jobs, res)]
        redo = [kr for kr, lp in enumerate(lps_all) if lp is None]
        if redo:  # questions sharing text up to the candidate (none so far): compute again without reading the cache
            again = llm.generate([jobs[kr][3] for kr in redo], [request_params(jobs[kr], True) for kr in redo], use_tqdm=False)
            for kr, r in zip(redo, again):
                lps_all[kr] = shared_lp(r, len(jobs[kr][1])); res[kr] = r
                assert lps_all[kr] is not None, f'no prompt log-probabilities even without the cache: {p["videos"]}'
            print(f'{a.model}: {len(redo)} of {len(jobs)} requests had candidate tokens in the prefix cache; '
                  f'computed again without it', flush=True)
        row = {**p, 'model': a.model, 'engine': 'vllm', 'scoring': 'next-token', 'prefix_tokens': None, 'answers': []}
        scores = {}
        for (i, shared, last, _), r, lp in zip(jobs, res, lps_all):
            nxt = r.outputs[0].logprobs[0]
            for t in last:
                total = sum(lp) + nxt[t].logprob; n_c = len(shared) + 1
                scores.setdefault(i, []).append({'sum': float(total), 'mean': float(total / n_c), 'tokens': n_c})
            row['prefix_tokens'] = len(r.prompt_token_ids) - len(shared)   # prompt incl. question; eval_vlm_k2 stores the videos-only prefix
        for i, q in enumerate(qs):
            row['answers'].append({'q': q['q'], 'truth': q['truth'], 'candidates': base.VIDEO_CANDIDATES, 'scores': scores[i]})
        out.write(json.dumps(row) + '\n'); out.flush(); n_new += 1
        msg = ''
        if key(p) in ref:
            d = [abs(s['sum'] - t['sum']) for x in row['answers'] if x['q'] in ref[key(p)]
                 for s, t in zip(x['scores'], ref[key(p)][x['q']])]
            worst = max(worst, max(d)); msg = f', |score - reference| max {max(d):.3f} (all prompts so far {worst:.3f})'
        print(f'{a.model}: {k + 1}/{len(prompts)} pair prompts ({n_new} new, {row["prefix_tokens"]} tokens) in '
              f'{time.monotonic() - t0:.0f}s{msg}', flush=True)
    import torch
    print(f'{a.model}: finished vLLM pairs shard {a.shard}/{a.shards}, {n_new} new prompts in {time.monotonic() - t0:.0f}s '
          f'(gpu={torch.cuda.get_device_name()} x{a.tp}, slurm job {os.environ.get("SLURM_JOB_ID")})', flush=True)


if __name__ == '__main__':
    main()
