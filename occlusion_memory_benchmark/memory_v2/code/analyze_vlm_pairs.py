#!/usr/bin/env python3
"""VLM scores that do not depend on the model's preference for an answer (run through Slurm, CPU only).

Inputs: responses.jsonl of eval_vlm_k2.py runs, and (optional) null.jsonl of the matching --null runs. A candidate's
score on a video is its summed token log-probability, averaged over the two candidate orders. "Calibrated" subtracts the
same candidate's score for the same question with no video (null.jsonl): contextual calibration (Zhao et al. 2021) /
PMI scoring (OLMES).
Condition = (k, timing, path, occluders); in each layout the 16 videos are history h x ending f, same hidden frames.
Metrics per condition:
  change, paired (main): for each history, the still video (h, h) against each changed video (h, f != h): success when
    the margin score(yes) - score(no) is larger on the changed video. Same comparison as the V-JEPA pairwise table; a
    preference for "yes" or "no" adds the same amount to both videos and cancels. Chance 50%.
  change, AUROC: how well the calibrated margin separates changed from still videos over the whole condition (0.5 = chance).
  change, answers: balanced accuracy of the calibrated yes/no answer (raw in brackets).
  what, video score (main): for each history and each of the 4 options, the ending on which that option scores highest
    must be the ending the option describes (Vinoground "video score"); chance 25%. A fixed preference for an option
    cancels, because the option is compared with itself across videos.
  what, text score: per video, the highest-scoring option is right; calibrated (raw in brackets); chance 25%.
  what, group: histories in which all 4 videos and all 4 options are right (both scores; chance about 0.4%).
  colours: start/end colour answers right, calibrated (raw in brackets).
Two-video prompts (eval_vlm_k2.py --pairs, pairs.jsonl; --pairs-run <tag>): "In which video do the two objects swap
colors / places / both their colors and their places?", the still video against the video with that change; on the same
prompts "... in which video did either object change its color or its place?" (change). kind: the colour-swap video
against the place-swap video, asked "swap colors?" and "swap places?" (which change, not only whether). The model's answer is its
higher-scoring candidate, "Video 1" or "Video 2" (no calibration, no comparison made by us). Per condition and property:
right answers over all prompts (chance 50%), and pairs answered right in both orders (chance 25%; a model that always
names the same position gets 0%); "Video 1" share = how often the model names the first video (0.50 = no preference).
Usage: python analyze_vlm_pairs.py --dataset k2 --run full-qwen3_vl_2b:null-qwen3_vl_2b --run full-internvl35_2b:null-internvl35_2b
Writes <dataset folder>/VLM_PAIRED_TABLES.md.
"""
import argparse
import collections
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path('occlusion_memory_benchmark/memory_v2')
DATASETS = {'k2': 'dataset_k2', 'sizes': 'dataset_sizes'}
WORLDS = ['W0', 'W1', 'W2', 'W3']


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def scores(answers, null=None):
    """{question: {candidate: mean over orders of summed log-prob}} (minus the no-video score if null is given)."""
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    for a in answers:
        for c, s in zip(a['candidates'], a['scores']):
            acc[a['q']][c].append(s['sum'] - (null[(a['q'], a['order'], c)] if null else 0.0))
    return {q: {c: float(np.mean(v)) for c, v in d.items()} for q, d in acc.items()}


def auroc(pos, neg):
    """Probability that a random positive scores above a random negative (ties count half)."""
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float((pos > neg).mean() + 0.5 * (pos == neg).mean())


def table(rows, null_rows, name):
    null = collections.defaultdict(dict)
    for r in null_rows or []:
        for c, s in zip(r['candidates'], r['scores']):
            null[r['layout']][(r['q'], r['order'], c)] = s['sum']
    by = collections.defaultdict(dict)   # condition -> layout -> (h, f) -> (raw, calibrated, truth per question)
    for r in rows:
        k = int(r['layout'][1]) if r['layout'].startswith('s') else 2
        cond = (k, r['timing'], r['path'], r['occluders'])
        truth = {a['q']: a['truth'] for a in r['answers']}
        by[cond].setdefault(r['layout'], {})[(r['history'], r['ending'])] = (
            scores(r['answers']), scores(r['answers'], null[r['layout']]) if null_rows else None, truth)
    cal = bool(null_rows)
    lines = [f'## {name}', '', ('Calibrated = minus the no-video score. ' if cal else 'No no-video run given: calibrated columns repeat the raw scores. ')
             + 'Chance: paired 50%, AUROC 0.50, video and text score 25%.', '',
             '| k | timing | path | occluders | change: paired | change: AUROC | change: balanced acc. cal. (raw) '
             '| what: video score | what: text score cal. (raw) | what: group | colours cal. (raw) |',
             '|---|---|---|---|---|---|---|---|---|---|---|']
    for cond in sorted(by):
        pair = [0, 0]; pos, neg = [], []; ba = {'cal': [[0, 0], [0, 0]], 'raw': [[0, 0], [0, 0]]}
        vid = [0, 0]; txt = {'cal': [0, 0], 'raw': [0, 0]}; grp = [0, 0]; col = {'cal': [0, 0], 'raw': [0, 0]}
        for lay, vids in by[cond].items():
            for h in WORLDS:
                still = vids[(h, h)]
                for f in WORLDS:
                    raw, c, truth = vids[(h, f)]
                    cc = c or raw
                    m = lambda s: s['change']['yes'] - s['change']['no']
                    if f != h:
                        pair[0] += m(raw) > m(still[0]); pair[1] += 1
                        pos.append(m(cc))
                    else:
                        neg.append(m(cc))
                    for key, s in (('cal', cc), ('raw', raw)):
                        changed = truth['change'] == 'yes'
                        ba[key][changed][0] += (max(s['change'], key=s['change'].get) == truth['change']); ba[key][changed][1] += 1
                        txt[key][0] += max(s['what'], key=s['what'].get) == truth['what']; txt[key][1] += 1
                        for q in s:
                            if q.startswith(('start_', 'end_')):
                                col[key][0] += max(s[q], key=s[q].get) == truth[q]; col[key][1] += 1
                # what, video score: option -> the ending where it scores highest (raw scores: a constant per option cancels)
                opts = list(vids[(h, h)][0]['what'])
                right_opt = {vids[(h, f)][2]['what']: f for f in WORLDS}
                ok_v = [max(WORLDS, key=lambda f: vids[(h, f)][0]['what'][o]) == right_opt[o] for o in opts]
                vid[0] += sum(ok_v); vid[1] += len(ok_v)
                ok_t = [max(vids[(h, f)][1 if cal else 0]['what'], key=vids[(h, f)][1 if cal else 0]['what'].get) == vids[(h, f)][2]['what'] for f in WORLDS]
                grp[0] += all(ok_v) and all(ok_t); grp[1] += 1
        bal = lambda b: 0.5 * (b[1][0] / max(b[1][1], 1) + b[0][0] / max(b[0][1], 1))
        pct = lambda x: f'{100 * x[0] / max(x[1], 1):.0f}%'
        lines.append(f'| {cond[0]} | {cond[1]} | {cond[2]} | {cond[3]} | {pair[0]}/{pair[1]} ({pct(pair)}) | {auroc(pos, neg):.2f} | '
                     f"{bal(ba['cal']):.2f} ({bal(ba['raw']):.2f}) | {vid[0]}/{vid[1]} ({pct(vid)}) | "
                     f"{pct(txt['cal'])} ({pct(txt['raw'])}) | {grp[0]}/{grp[1]} | {pct(col['cal'])} ({pct(col['raw'])}) |")
    return lines + ['']


def pair_table(rows, name):
    by = collections.defaultdict(list)
    for r in rows:
        k = int(r['layout'][1]) if r['layout'].startswith('s') else 2
        by[(r['occluders'], r['path'], r['timing'], k)].append(r)
    lines = [f'## {name}', '', 'The model picks "Video 1" or "Video 2". Chance: per prompt 50%, both orders 25%. '
             'Each question: the still video against the video with that change.', '',
             '| objects | timing | path | occluders | change: per prompt | change: both orders | colours: per prompt | colours: both orders | places: per prompt | places: both orders '
             '| both: per prompt | both: both orders | which change, colours: per prompt | colours: both orders | which change, places: per prompt | places: both orders | "Video 1" share |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    f = lambda x: f'{sum(x)}/{len(x)} ({100 * np.mean(x):.0f}%)' if x else '-'
    for cond in sorted(by):
        right = collections.defaultdict(list); both = collections.defaultdict(dict); first = []
        for r in by[cond]:
            for a in r['answers']:
                pick = a['candidates'][int(np.argmax([x['sum'] for x in a['scores']]))]
                ok = pick == a['truth']; first.append(pick == 'Video 1')
                right[a['q']].append(ok)
                both[a['q']].setdefault((r['layout'], r['history'], frozenset(r['endings'])), []).append(ok)
        b = lambda d: [all(v) for v in d.values() if len(v) == 2]
        lines.append(f'| {cond[3]} | {cond[2]} | {cond[1]} | {cond[0]} | ' + ' | '.join(f'{f(right[p])} | {f(b(both[p]))}' for p in ('change', 'colors', 'places', 'both', 'kind_colors', 'kind_places'))
                     + f' | {np.mean(first):.2f} |')
    return lines + ['']


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dataset', choices=DATASETS, default='k2')
    ap.add_argument('--run', action='append', default=[], help='<responses tag>[:<null tag>] under <dataset>/vlm_runs/')
    ap.add_argument('--pairs-run', action='append', default=[], help='<tag> of an eval_vlm_k2.py --pairs run (pairs.jsonl)')
    a = ap.parse_args()
    folder = ROOT / DATASETS[a.dataset]
    lines = ['# VLM scores independent of answer preference', '', 'Generated by `memory_v2/code/analyze_vlm_pairs.py` (definitions in its docstring).', '']
    for spec in a.run:
        tag, _, ntag = spec.partition(':')
        rows = load(folder / 'vlm_runs' / tag / 'responses.jsonl')
        null_rows = load(folder / 'vlm_runs' / ntag / 'null.jsonl') if ntag else None
        lines += table(rows, null_rows, f'{tag} ({len(rows)} videos{", no-video run " + ntag if ntag else ""})')
    for tag in a.pairs_run:
        rows = load(folder / 'vlm_runs' / tag / 'pairs.jsonl')
        lines += pair_table(rows, f'Two-video prompts: {tag} ({len(rows)} prompts)')
    out = folder / 'VLM_PAIRED_TABLES.md'; out.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)
    print(f'wrote {out}', flush=True)


if __name__ == '__main__':
    main()
