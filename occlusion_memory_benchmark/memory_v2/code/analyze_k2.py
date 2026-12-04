#!/usr/bin/env python3
"""Tables for the k = 2 dataset: V-JEPA surprise and VLM answer-likelihood accuracy (run through Slurm, CPU only).

Conditions: timing (normal, pause16) x camera path (orbit, translation) x occluders (on = hidden, off = visible control).
V-JEPA (dataset_k2/vjepa_runs/<tag>/groups.json): per group a 4 x 4 surprise matrix E[h, f]; counts of histories h whose
  still continuation is the least surprising in its row, in its column, and in both (pass criterion); out of 16 per
  condition (4 layouts x 4 histories). Main readout: event-aligned (first 4 future tubelets in which the objects are
  visible after the change); secondary: all 16 future tubelets (see vjepa_table).
VLMs (dataset_k2/vlm_runs/<tag>/responses.jsonl): per question, the candidate with the highest summed answer-text
  log-probability, averaged over the two candidate orders. Accuracy per condition (64 videos = 4 layouts x 16):
  colour at start / at end (both shapes; 128 answers), change detection (hit rate on the 48 changed videos, correct
  rejections on the 16 unchanged, balanced accuracy), 'what changed' 4-way (chance 25%), and the change answer's
  accuracy on the videos where all four colour answers (both shapes, start and end) are right: a model that reads the
  colours but still misses the change fails to compare, not to see.
Humans (dataset_k2/human_eval/results/*.json downloaded from the offline page, and results_web/sessions/*.json pulled from
  the online page's database; answer key
  dataset_k2/human_eval_key.json): same columns as the VLMs. Humans answer 'what changed' and the four colours once per
  video; the change answer is 'yes' unless they chose 'Nothing changed'.
Writes dataset_k2/RESULTS_TABLES.md.
--dataset sizes (set-size series, dataset_sizes/vjepa_runs/<tag>/groups.json; 1-5 objects x 3 layout types, normal timing):
  V-JEPA only, per number of objects x camera path x occluders, event-aligned readout. Row / col / both out of 12
  histories (3 layouts x 4), and paired: for each history, each changed video against the still video with the same
  history (success when the changed one is more surprising; chance 50%), overall (36) and per change (12 each: colours,
  places, both; with 1 object: its colour, its place, both). Writes dataset_sizes/RESULTS_TABLES.md.
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

ROOT = Path('occlusion_memory_benchmark/memory_v2/dataset_k2')
CONDS = [(t, p, o) for o in ('on', 'off') for t in ('normal', 'pause16') for p in ('orbit', 'translation')]


EVENT_TUBELETS = 4  # main readout: the first 4 future tubelets (8 frames) in which the objects can be seen after the change


def event_tubelets(g):
    """Visible control: tubelets 0-3 (frames 32-39). Hidden: the first 4 tubelets entirely after the shared hidden window."""
    return list(range(EVENT_TUBELETS)) if g['occluders'] == 'off' else g['visible_tubelets'][:EVENT_TUBELETS]


def passes(E):
    row = E.argmin(1) == np.arange(4); col = E.argmin(0) == np.arange(4)
    return {'row': int(row.sum()), 'col': int(col.sum()), 'both': int((row & col).sum())}


def vjepa_table(run):
    groups = json.loads((run / 'groups.json').read_text())['groups']
    by = collections.defaultdict(list)
    for g in groups:
        by[g['timing'], g['path'], g['occluders']].append(g)
    lines = [f'## V-JEPA 2-L surprise ({run.name}, {len(groups)} groups)', '',
             'Histories (of 16) whose still continuation is least surprising in its row / column / both (pass = both).',
             f'**Main readout (event-aligned):** surprise over the first {EVENT_TUBELETS} future tubelets in which the objects can be seen after the',
             'change (visible control: frames 32-39; hidden: the first 4 tubelets after the shared hidden window). Chosen on 13 Nov 2026',
             'after seeing that the change signal fades over the future and that the pause timing\'s camera restart adds unrelated',
             'surprise to later tubelets; the protocol\'s original readout (all 16 future tubelets) is kept as the secondary column.', '',
             '| timing | path | occluders | main (event-aligned): row / col / both | event frames | secondary (all 16 tubelets): row / col / both |',
             '|---|---|---|---|---|---|']
    for c in CONDS:
        gs = by.get(c, [])
        if not gs:
            continue
        n = 4 * len(gs)
        ev = [passes(np.array(g['surprise_per_tubelet'])[:, :, event_tubelets(g)].mean(-1)) for g in gs]
        al = [passes(np.array(g['surprise_per_tubelet']).mean(-1)) for g in gs]
        s = {k: {m: sum(x[m] for x in v) for m in ('row', 'col', 'both')} for k, v in (('ev', ev), ('all', al))}
        frames = sorted({(32 + 2 * event_tubelets(g)[0], 33 + 2 * event_tubelets(g)[-1]) for g in gs})
        lines.append(f"| {c[0]} | {c[1]} | {c[2]} | {s['ev']['row']}/{n} / {s['ev']['col']}/{n} / **{s['ev']['both']}/{n}** | "
                     f"{', '.join(f'{a}-{b}' for a, b in frames)} | {s['all']['row']}/{n} / {s['all']['col']}/{n} / {s['all']['both']}/{n} |")
    return lines


def vjepa_sizes_table(run):
    groups = json.loads((run / 'groups.json').read_text())['groups']
    by = collections.defaultdict(list)
    for g in groups:
        by[int(g['layout'][1]), g['path'], g['occluders']].append(g)
    lines = [f'## V-JEPA 2-L surprise, set-size series ({run.name}, {len(groups)} groups)', '',
             f'Event-aligned readout (first {EVENT_TUBELETS} future tubelets in which the objects can be seen after the change).',
             'Row / col / both: histories (of 12) whose still continuation is least surprising. Paired: changed video more surprising',
             'than the still video with the same history (chance 50%). Layout types per row: ' + ', '.join(sorted({g['layout'][3:] for g in groups})) + '.', '',
             '| objects | path | occluders | row / col / both | paired: all | paired: colours | paired: places | paired: both |',
             '|---|---|---|---|---|---|---|---|']
    pct = lambda a, b: f'{a}/{b} ({100 * a / max(b, 1):.0f}%)'
    for c in sorted(by, key=lambda c: (c[2] == 'off', c[1], c[0])):
        gs = by[c]; n = 4 * len(gs); tot = {'row': 0, 'col': 0, 'both': 0}; pair = collections.defaultdict(lambda: [0, 0])
        for g in gs:
            E = np.array(g['surprise_per_tubelet'])[:, :, event_tubelets(g)].mean(-1)
            for m, v in passes(E).items():
                tot[m] += v
            for h in range(4):
                for f in range(4):
                    if f != h:
                        r = h ^ f  # 1 colours, 2 places, 3 both (world index: bit 0 = colours swapped, bit 1 = places swapped)
                        for key in ('all', r):
                            pair[key][0] += E[h, f] > E[h, h]; pair[key][1] += 1
        lines.append(f"| {c[0]} | {c[1]} | {c[2]} | {tot['row']}/{n} / {tot['col']}/{n} / **{tot['both']}/{n}** | "
                     + ' | '.join(pct(*pair[k]) for k in ('all', 1, 2, 3)) + ' |')
    return lines


def choice(answers, q):
    """Per question id: (chosen candidate, truth), averaging summed log-probs over the two candidate orders."""
    rows = [a for a in answers if a['q'] == q]
    score = collections.defaultdict(list)
    for a in rows:
        for c, s in zip(a['candidates'], a['scores']):
            score[c].append(s['sum'])
    best = max(score, key=lambda c: np.mean(score[c]))
    return best, rows[0]['truth']


def vlm_table(run):
    rows = [json.loads(l) for l in (run / 'responses.jsonl').read_text().splitlines() if l.strip()]
    model = rows[0]['model'] if rows else run.name
    by = collections.defaultdict(list)
    for r in rows:
        by[r['timing'], r['path'], r['occluders']].append(r)
    lines = [f'## {model} ({run.name}, {len(rows)} videos)', '',
             '| timing | path | occluders | colour at start | colour at end | change: hits | change: correct rejections | change: balanced acc. | what changed (4-way) | change correct when all 4 colour answers are right |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for c in CONDS:
        vs = by.get(c, [])
        if not vs:
            continue
        st = en = n_col = hit = n_ch = cr = n_no = what = imp = imp_n = 0
        for v in vs:
            qs = sorted({a['q'] for a in v['answers']})
            sq = [q for q in qs if q.startswith('start_')]; eq = [q for q in qs if q.startswith('end_')]
            s_ok = [choice(v['answers'], q)[0] == choice(v['answers'], q)[1] for q in sq]
            e_ok = [choice(v['answers'], q)[0] == choice(v['answers'], q)[1] for q in eq]
            st += sum(s_ok); en += sum(e_ok); n_col += len(sq)
            ch, truth = choice(v['answers'], 'change')
            if truth == 'yes':
                n_ch += 1; hit += ch == 'yes'
            else:
                n_no += 1; cr += ch == 'no'
            w, wt = choice(v['answers'], 'what'); what += w == wt
            if all(s_ok) and all(e_ok):  # the model reads every colour right: is its explicit change answer right too?
                imp_n += 1; imp += ch == truth
        bal = (hit / max(n_ch, 1) + cr / max(n_no, 1)) / 2
        lines.append(f"| {c[0]} | {c[1]} | {c[2]} | {st}/{n_col} | {en}/{n_col} | {hit}/{n_ch} | {cr}/{n_no} | {bal:.2f} | {what}/{len(vs)} | "
                     f"{imp}/{imp_n} |")
    return lines


def human_sessions(folder):
    """Downloaded session files (results/*.json) and the online page's database documents, pulled with the ArtifactData
    tool into results_web/sessions/<participant id>.json (one document per person, holding each set they did)."""
    sessions = [json.loads(f.read_text()) for f in sorted((folder / 'results').glob('*.json'))]
    for f in sorted((folder / 'results_web' / 'sessions').glob('*.json')):
        doc = json.loads(f.read_text()); doc = doc.get('data', doc)
        sessions += [{**s, 'account': f.stem} for s in doc.get('sets', {}).values()]
    return sessions


def human_table(folder, key_path):
    key = json.loads(key_path.read_text())['videos']
    sessions = human_sessions(folder)
    by = collections.defaultdict(list)
    for ses in sessions:
        for t in ses['trials']:
            k = key[t['id']]; by[k['timing'], k['path'], k['occluders']].append((t, k))
    n = sum(len(v) for v in by.values())
    lines = [f'## Humans ({len(sessions)} sessions, {len({s["participant"] for s in sessions})} participants, {n} videos answered)', '',
             'Each video played once (unless the session allowed replays; see the plays column), then hidden before the questions.', '',
             '| timing | path | occluders | videos | colour at start | colour at end | change: hits | change: correct rejections | '
             'change: balanced acc. | what changed (4-way) | change correct when all 4 colour answers are right | videos played > 1 time |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for c in CONDS:
        vs = by.get(c, [])
        if not vs:
            continue
        st = en = n_col = hit = n_ch = cr = n_no = what = imp = imp_n = replays = 0
        for t, k in vs:
            a, tr = t['answers'], k['truth']
            s_ok = [a[q] == tr[q] for q in tr if q.startswith('start_')]; e_ok = [a[q] == tr[q] for q in tr if q.startswith('end_')]
            st += sum(s_ok); en += sum(e_ok); n_col += len(s_ok)
            ch = 'no' if a['what'] == 'Nothing changed' else 'yes'
            if tr['change'] == 'yes':
                n_ch += 1; hit += ch == 'yes'
            else:
                n_no += 1; cr += ch == 'no'
            what += a['what'] == tr['what']
            if all(s_ok) and all(e_ok):
                imp_n += 1; imp += ch == tr['change']
            replays += t['plays'] > 1
        bal = (hit / max(n_ch, 1) + cr / max(n_no, 1)) / 2
        lines.append(f"| {c[0]} | {c[1]} | {c[2]} | {len(vs)} | {st}/{n_col} | {en}/{n_col} | {hit}/{n_ch} | {cr}/{n_no} | {bal:.2f} | "
                     f"{what}/{len(vs)} | {imp}/{imp_n} | {replays} |")
    return lines


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--vjepa', default='full'); ap.add_argument('--vlm', nargs='*', default=['full-qwen3_vl_2b', 'full-internvl35_2b'])
    ap.add_argument('--dataset', choices=('k2', 'sizes'), default='k2')
    a = ap.parse_args()
    if a.dataset == 'sizes':
        folder = ROOT.parent / 'dataset_sizes'
        lines = ['# Set-size series: results tables', '', 'Generated by `memory_v2/code/analyze_k2.py --dataset sizes` (see its docstring).', '']
        lines += vjepa_sizes_table(folder / 'vjepa_runs' / a.vjepa) + ['']
        (folder / 'RESULTS_TABLES.md').write_text('\n'.join(lines) + '\n'); print('\n'.join(lines))
        return
    lines = ['# k = 2 dataset: results tables', '', 'Generated by `memory_v2/code/analyze_k2.py` (see its docstring for definitions).', '']
    run = ROOT / 'vjepa_runs' / a.vjepa
    if (run / 'groups.json').exists():
        lines += vjepa_table(run) + ['']
    for tag in a.vlm:
        run = ROOT / 'vlm_runs' / tag
        if (run / 'responses.jsonl').exists():
            lines += vlm_table(run) + ['']
    if human_sessions(ROOT / 'human_eval'):
        lines += human_table(ROOT / 'human_eval', ROOT / 'human_eval_key.json') + ['']
    (ROOT / 'RESULTS_TABLES.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
