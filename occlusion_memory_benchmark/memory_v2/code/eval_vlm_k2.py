#!/usr/bin/env python3
"""VLM evaluation of the k = 2 occlusion-memory videos, scored by answer-text likelihood (no option letters).

Input per video: all 64 frames (decoded losslessly from the MP4) as images, each preceded by
"Observation j, time t seconds:" as in the first VLM pilot (vlm_eval_v1), then one question.
Questions (identical wording for videos with and without occluders):
  start_<shape>  "At the start of the video, what color is the <shape>?"   candidates: the two colours
  end_<shape>    "At the end of the video, what color is the <shape>?"     candidates: the two colours
  change         "... did either object change its color or its place during the video?"   candidates: yes, no
  what           "... Which describes what happened?"  candidates: Nothing changed / They swapped colors /
                 They swapped places / They swapped places and colors
Every question is asked with its candidate list in two orders (as listed, and reversed). For each prompt the score of
a candidate is the sum (and mean) of its token log-probabilities after the prompt; analysis averages the two orders.
Answers: history world h (frames 0-31), ending world f (32-63); W-index bits are (position swap, colour swap), so the
'what' answer is h XOR f: 0 nothing, 1 colours, 2 places, 3 places and colours.
Speed: the 64-frame prefix is run once per video and kept in the key/value cache; each question + candidate is run on
top of it and the cache is cropped back. --check compares this against a full forward pass on the first video.
Memory: in fp32, PyTorch's attention falls back to the kernel that builds the whole score matrix, ~18 GB for the
~17k-token prefix (peak ~65 GB). With --chunk C (default 2048) the language model reads the prefix in blocks of C tokens,
each block attending to the cached earlier ones (the image encoders still see every frame); the same scores in theory,
peak under 47 GB. --check --reference <check.json of an unchunked run> compares the chunked scores with that run's.
Set-size series (--dataset sizes; videos of layouts_sizes.py, layouts in layouts_sizes_k5, k = 1-5, normal timing): the intro lists all k
objects, the questions name the probed pair (or the single object):
  start_/end_<shape>  as above, candidates: the pair's two colours (k = 1: the object's colour and the removed object's)
  change   "Ignoring the camera motion and the gray blocks, did the <A> or the <B> change its color or its place ...?"
           (k = 1: "did the <A> change its color or its place ...?")
  what     "Compare the <A> and the <B> at the start and at the end ..." with the four options above
           (k = 1: Nothing changed / It changed color / It moved / It moved and changed color)
--null: score every question of every layout with no video (the same chat with the frames left out), written to
null.jsonl; the analysis subtracts these scores to remove each model's preference for an answer that does not depend
on the video (contextual calibration, Zhao et al. 2021; PMI scoring as in OLMES).
--pairs: the model itself picks one of two videos (written to pairs.jsonl). The two videos have the same layout,
condition and history: the still video (ending = history) and one changed video. Both go in one prompt, all 64 frames
each, headed "Video 1:" / "Video 2:" (observation numbers restart), in both orders. Two questions per prompt, on the
same cached videos: the specific one below, and
  change  "Ignoring the camera motion and the gray blocks, in which video did either object change its color or its
          place? ..."  (the single-video change question, as a choice between the two videos)
Specific questions:
  colors  "In which video do the two objects swap colors? ..."                         still vs colour swap
  places  "In which video do the two objects swap places? ..."                         still vs place swap
  both    "In which video do the two objects swap both their colors and their places? ..."   still vs both swaps
  kind    the colour-swap video against the place-swap video, asking both "... swap colors?" and "... swap places?"
          (no change question: both videos changed). Tests which change happened, not only that one did.
Only the still video is used as the alternative in colors / places / both (so the change question is asked there): swapping both colours and places leaves each colour where it was and
swaps the two shapes, so "swap places" or "swap colors" asked against that video would be ambiguous.
Candidates "Video 1" / "Video 2"; the answer is the higher-scoring one (they differ only in the digit, so length cannot
matter); the two orders cancel a preference for a position. Per history: 4 x 2 = 8 prompts, 16 questions. --timing restricts to one timing.
--pairs --dataset sizes: the same, without 'kind' (per history 3 x 2 = 6 prompts). The intro lists all k objects and the
questions name the swapped pair: "In which video do the <A> and the <B> swap colors?"; k = 1: "In which video does the
<A> change its color / change its place / change both its color and its place?" (it takes the colour or place of an
object that is never shown); change: "... did the <A> or the <B> change its color or its place?" (k = 1: "did the <A> ...").
--dtype bfloat16: weights and activations in bf16 (answer log-softmax still in fp32); default fp32, as in all runs so far.
Run on a GPU node from the repo root (see eval_vlm_k2.slurm).
"""
import itertools
import argparse
import json
import os
from pathlib import Path
import subprocess

import time

import copy

import numpy as np
import torch
from PIL import Image

ROOT = Path('occlusion_memory_benchmark/memory_v2')
MODELS = {k: f'.local/models/vlm/{k}' for k in ('qwen3_vl_2b', 'internvl35_2b',   # bigger ones: download_vlms.slurm
                                                 'qwen3_vl_8b', 'qwen3_vl_32b', 'qwen3_vl_30b_a3b', 'internvl35_8b', 'internvl35_38b')}
FFMPEG = '.local/video/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2'
FPS, N, W = 8, 64, 512
WHAT = ['Nothing changed', 'They swapped colors', 'They swapped places', 'They swapped places and colors']
WHAT_ONE = ['Nothing changed', 'It changed color', 'It moved', 'It moved and changed color']
DATASETS = {'k2': ('dataset_k2', 'layouts'), 'sizes': ('dataset_sizes', 'layouts_sizes_k5')}
NUMBER = {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six'}
MARK = '@@QUESTION@@'


def chunked_prefill(lm, chunk):
    """Wrap lm.forward so that a long input with a cache runs in blocks of `chunk` tokens (causal attention over cache + block).
    Slices the per-token inputs: position ids (last dim), the 2-D padding mask (up to the block end), and Qwen3-VL's
    deepstack inputs (visual_pos_masks and the rows of deepstack_visual_embeds that belong to the block). Returns the last
    block's output, whose final position is the prefix's last token (the only logit used)."""
    orig = lm.forward

    def forward(*args, inputs_embeds=None, position_ids=None, attention_mask=None, past_key_values=None,
                visual_pos_masks=None, deepstack_visual_embeds=None, cache_position=None, **kw):
        assert not args, 'positional arguments not expected'
        L = inputs_embeds.shape[1]
        if L <= chunk or past_key_values is None:
            extra = {} if visual_pos_masks is None else {'visual_pos_masks': visual_pos_masks, 'deepstack_visual_embeds': deepstack_visual_embeds}
            if cache_position is not None:
                extra['cache_position'] = cache_position
            return orig(inputs_embeds=inputs_embeds, position_ids=position_ids, attention_mask=attention_mask,
                        past_key_values=past_key_values, **extra, **kw)
        past0, used = past_key_values.get_seq_length(), 0
        for s in range(0, L, chunk):
            e = min(s + chunk, L); extra = {}
            if visual_pos_masks is not None:
                m = visual_pos_masks[:, s:e]; n = int(m.sum())
                extra = {'visual_pos_masks': m, 'deepstack_visual_embeds': [d[used:used + n] for d in deepstack_visual_embeds]}; used += n
            if cache_position is not None:
                extra['cache_position'] = cache_position[s:e]
            out = orig(inputs_embeds=inputs_embeds[:, s:e], position_ids=None if position_ids is None else position_ids[..., s:e],
                       attention_mask=None if attention_mask is None else attention_mask[:, :past0 + e],
                       past_key_values=past_key_values, **extra, **kw)
        assert visual_pos_masks is None or used == deepstack_visual_embeds[0].shape[0], 'deepstack rows not all used'
        assert past_key_values.get_seq_length() == past0 + L
        return out
    lm.forward = forward


def world_objects(layout, world):
    """Same as render_layout.world_objects (that module imports Blender): W1/W3 swap colours, W2/W3 swap positions
    (k = 1: the single object takes the ghost's colour / position)."""
    t = copy.deepcopy(layout['targets'])
    if 'ghost' in layout:
        if world in ('W1', 'W3'):
            t[0]['color'] = layout['ghost']['color']
        if world in ('W2', 'W3'):
            t[0]['position'] = list(layout['ghost']['position'])
        return t
    i, j = layout['probed_pair']
    if world in ('W1', 'W3'):
        t[i]['color'], t[j]['color'] = t[j]['color'], t[i]['color']
    if world in ('W2', 'W3'):
        t[i]['position'], t[j]['position'] = t[j]['position'], t[i]['position']
    return t


def decode(path):
    raw = subprocess.run([FFMPEG, '-hide_banner', '-loglevel', 'error', '-i', str(path), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                         check=True, capture_output=True).stdout
    a = np.frombuffer(raw, np.uint8).reshape(-1, W, W, 3); assert len(a) == N, (path, len(a))
    return [Image.fromarray(x) for x in a]


def videos(dataset='k2'):
    out = []
    for mp4 in sorted((ROOT / DATASETS[dataset][0] / 'videos').glob('*/*/*/occ_*/W?_W?.mp4')):
        layout, timing, path, occ = mp4.parts[-5:-1]
        h, f = mp4.stem.split('_')
        out.append({'video': str(mp4), 'layout': layout, 'timing': timing, 'path': path, 'occluders': occ[4:], 'history': h, 'ending': f})
    return out


def questions(v, dataset='k2'):
    if dataset == 'sizes':
        return questions_sizes(v)
    lay = json.loads((ROOT / 'layouts' / f"{v['layout']}.json").read_text())
    hist, end = world_objects(lay, v['history']), world_objects(lay, v['ending'])
    shapes = [t['shape'] for t in lay['targets']]; colors = [t['color'] for t in lay['targets']]
    intro = (f"These are the frames of a video, in order. It shows two colored objects, a {shapes[0]} and a {shapes[1]}, on a floor; "
             "there may also be gray blocks. The camera moves during the video.\n")
    qs = []
    for when, objs in (('start', hist), ('end', end)):
        for s in shapes:
            truth = next(o['color'] for o in objs if o['shape'] == s)
            qs.append({'q': f'{when}_{s}', 'text': intro + f'At the {when} of the video, what color is the {s}? Answer {{0}} or {{1}}.',
                       'candidates': list(colors), 'truth': truth})
    rel = int(v['history'][1]) ^ int(v['ending'][1])
    qs.append({'q': 'change', 'text': intro + 'Ignoring the camera motion and the gray blocks, did either object change its color or its place '
               'during the video? Answer {0} or {1}.', 'candidates': ['yes', 'no'], 'truth': 'yes' if rel else 'no'})
    qs.append({'q': 'what', 'text': intro + 'Compare the two objects at the start and at the end of the video. Which describes what happened? '
               'Answer with one of:\n{0}\n{1}\n{2}\n{3}', 'candidates': list(WHAT), 'truth': WHAT[rel]})
    return qs


def questions_sizes(v):
    """Questions for the set-size series (see the module docstring); truth from the history / ending worlds."""
    lay = json.loads((ROOT / DATASETS['sizes'][1] / f"{v['layout']}.json").read_text()); k = lay['k']
    hist, end = world_objects(lay, v['history']), world_objects(lay, v['ending'])
    names = [t['shape'] for t in lay['targets']]
    listed = ', '.join(f'a {n}' for n in names[:-1]) + (f' and a {names[-1]}' if k > 1 else f'a {names[0]}')
    intro = (f"These are the frames of a video, in order. It shows {NUMBER[k]} colored object{'s' if k > 1 else ''}"
             f"{', ' if k == 1 else ': '}{listed}, on a floor; there may also be gray blocks. The camera moves during the video.\n")
    if k == 1:
        probed, colors = [names[0]], [lay['targets'][0]['color'], lay['ghost']['color']]
    else:
        i, j = lay['probed_pair']; probed = [names[i], names[j]]; colors = [lay['targets'][i]['color'], lay['targets'][j]['color']]
    qs = []
    for when, objs in (('start', hist), ('end', end)):
        for s in probed:
            truth = next(o['color'] for o in objs if o['shape'] == s)
            qs.append({'q': f'{when}_{s}', 'text': intro + f'At the {when} of the video, what color is the {s}? Answer {{0}} or {{1}}.',
                       'candidates': list(colors), 'truth': truth})
    rel = int(v['history'][1]) ^ int(v['ending'][1])
    who = f'the {probed[0]}' if k == 1 else f'the {probed[0]} or the {probed[1]}'
    both = f'the {probed[0]}' if k == 1 else f'the {probed[0]} and the {probed[1]}'
    opts = WHAT_ONE if k == 1 else WHAT
    qs.append({'q': 'change', 'text': intro + f'Ignoring the camera motion and the gray blocks, did {who} change its color or its place '
               'during the video? Answer {0} or {1}.', 'candidates': ['yes', 'no'], 'truth': 'yes' if rel else 'no'})
    qs.append({'q': 'what', 'text': intro + f'Compare {both} at the start and at the end of the video. Which describes what happened? '
               'Answer with one of:\n{0}\n{1}\n{2}\n{3}', 'candidates': list(opts), 'truth': opts[rel]})
    return qs


VIDEO_CANDIDATES = ['Video 1', 'Video 2']
PAIR_QUESTION = {'colors': 'swap colors', 'places': 'swap places', 'both': 'swap both their colors and their places'}


def relation(h, f):
    return int(h[1]) ^ int(f[1])


PAIR_RELATION = {'colors': 1, 'places': 2, 'both': 3}


PAIR_KINDS = ('colors', 'places', 'both', 'kind')   # 'kind': colour-swap video against place-swap video


def pair_valid(prop, r1, r2):
    """colors / places / both: the still video against the video with that change; kind: colour swap vs place swap."""
    return sorted((r1, r2)) == ([1, 2] if prop == 'kind' else [0, PAIR_RELATION[prop]])


def pair_prompts(timing=None, dataset='k2'):
    """One record per (layout, timing, path, occluders, history, property, first ending, second ending)."""
    groups = {}; kinds = PAIR_KINDS if dataset == 'k2' else ('colors', 'places', 'both')
    for v in videos(dataset):
        if timing and v['timing'] != timing:
            continue
        groups.setdefault((v['layout'], v['timing'], v['path'], v['occluders'], v['history']), {})[v['ending']] = v
    out = []
    for key, ends in sorted(groups.items()):
        for prop in kinds:
            for f1, f2 in itertools.permutations(sorted(ends), 2):
                if pair_valid(prop, relation(key[4], f1), relation(key[4], f2)):
                    out.append({'layout': key[0], 'timing': key[1], 'path': key[2], 'occluders': key[3], 'history': key[4],
                                'property': prop, 'relations': [relation(key[4], f1), relation(key[4], f2)],
                                'videos': [ends[f1]['video'], ends[f2]['video']], 'endings': [f1, f2]})
    return out


def pair_questions_sizes(p):
    lay = json.loads((ROOT / DATASETS['sizes'][1] / f"{p['layout']}.json").read_text()); k = lay['k']
    names = [t['shape'] for t in lay['targets']]
    listed = ', '.join(f'a {n}' for n in names[:-1]) + (f' and a {names[-1]}' if k > 1 else f'a {names[0]}')
    intro = (f"These are two videos, Video 1 and Video 2, each shown as its frames in order. Both show {NUMBER[k]} colored "
             f"object{'s' if k > 1 else ''}{', ' if k == 1 else ': '}{listed}, on a floor; there may also be gray blocks. "
             "The camera moves during the videos.\n")
    truth = VIDEO_CANDIDATES[p['relations'].index(PAIR_RELATION[p['property']])]
    if k == 1:
        what = {'colors': 'change its color', 'places': 'change its place', 'both': 'change both its color and its place'}
        spec = f"In which video does the {names[0]} {what[p['property']]}? Answer {{0}} or {{1}}."
        chg = f"Ignoring the camera motion and the gray blocks, in which video did the {names[0]} change its color or its place? Answer {{0}} or {{1}}."
    else:
        i, j = lay['probed_pair']; A, B = names[i], names[j]
        spec = f"In which video do the {A} and the {B} {PAIR_QUESTION[p['property']]}? Answer {{0}} or {{1}}."
        chg = f"Ignoring the camera motion and the gray blocks, in which video did the {A} or the {B} change its color or its place? Answer {{0}} or {{1}}."
    return [{'q': p['property'], 'text': intro + spec, 'truth': truth}, {'q': 'change', 'text': intro + chg, 'truth': truth}]


# --k1-places: other wordings of the 1-object place question ("change its place" gave chance even with blocks off, 16 Nov).
# All refer to the floor (fixed in the world), not to the image, where the camera motion also moves the object.
K1_PLACE_WORDINGS = {
    'places_moved': "In which video is the {A} moved to a different spot on the floor?",
    'places_jump': "In which video does the {A} suddenly jump to a different spot on the floor?",
    'places_endstart': "Ignoring the camera motion, in which video is the {A} at a different spot on the floor at the end of the video "
                       "than at the start?",
}


def k1_place_questions(p):
    """Extra questions for a 1-object place pair, same intro and truth as pair_questions_sizes."""
    base = pair_questions_sizes(p)[0]; intro = base['text'].split('\n')[0] + '\n'
    A = json.loads((ROOT / DATASETS['sizes'][1] / f"{p['layout']}.json").read_text())['targets'][0]['shape']
    return [{'q': q, 'text': intro + w.format(A=A) + ' Answer {0} or {1}.', 'truth': base['truth']} for q, w in K1_PLACE_WORDINGS.items()]


def pair_questions(p):
    if p['layout'].startswith('s'):
        return pair_questions_sizes(p)
    lay = json.loads((ROOT / 'layouts' / f"{p['layout']}.json").read_text())
    shapes = [t['shape'] for t in lay['targets']]
    intro = (f"These are two videos, Video 1 and Video 2, each shown as its frames in order. Both show two colored objects, "
             f"a {shapes[0]} and a {shapes[1]}, on a floor; there may also be gray blocks. The camera moves during the videos.\n")
    ask = lambda prop: intro + f"In which video do the two objects {PAIR_QUESTION[prop]}? Answer {{0}} or {{1}}."
    if p['property'] == 'kind':   # both videos changed: which one is the colour swap, which one the place swap
        return [{'q': f'kind_{prop}', 'text': ask(prop), 'truth': VIDEO_CANDIDATES[p['relations'].index(PAIR_RELATION[prop])]}
                for prop in ('colors', 'places')]
    truth = VIDEO_CANDIDATES[p['relations'].index(PAIR_RELATION[p['property']])]
    return [{'q': p['property'], 'text': intro + f"In which video do the two objects {PAIR_QUESTION[p['property']]}? Answer {{0}} or {{1}}.",
             'truth': truth},
            {'q': 'change', 'text': intro + 'Ignoring the camera motion and the gray blocks, in which video did either object change '
             'its color or its place? Answer {0} or {1}.', 'truth': truth}]


class FP32Head(torch.nn.Module):
    """Language-model output layer computed in fp32 from the bf16 hidden state."""
    def __init__(self, head):
        super().__init__()
        self.weight = torch.nn.Parameter(head.weight.detach().float().clone(), requires_grad=False)
        self.bias = None if head.bias is None else torch.nn.Parameter(head.bias.detach().float().clone(), requires_grad=False)

    def forward(self, x):
        return torch.nn.functional.linear(x.float(), self.weight, self.bias)


class Scorer:
    def __init__(self, key, chunk=0, dtype='float32'):
        from transformers import AutoProcessor, AutoModelForImageTextToText
        self.key = key
        self.proc = AutoProcessor.from_pretrained(MODELS[key], local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(MODELS[key], local_files_only=True, dtype=getattr(torch, dtype),
                                                                 device_map={'': 'cuda'}, attn_implementation='sdpa').eval()
        self.tok = self.proc.tokenizer
        if dtype != 'float32':
            # Output layer in fp32 on a separate copy of its weights (Qwen3-VL ties them to the input embedding).
            # A bf16 output layer rounds the logits to steps of 0.125 at |logit| 16-32: answer-score gaps then take ~60
            # distinct values and 3-15% of "Video 1" / "Video 2" scores tie exactly (runs pairs-bf16-*, 16 Nov).
            self.model.lm_head = FP32Head(self.model.lm_head)
            assert self.model.get_output_embeddings() is self.model.lm_head
        if chunk:
            chunked_prefill(self.model.model.language_model, chunk)

    def render(self, text, frames=N, n_videos=1):
        content = []
        for m in range(n_videos):
            if n_videos > 1:
                content.append({'type': 'text', 'text': f'Video {m + 1}:\n'})
            for j in range(frames // n_videos):
                content += [{'type': 'text', 'text': f'Observation {j + 1}, time {j / FPS:.3f} seconds:\n'}, {'type': 'image'}]
        content.append({'type': 'text', 'text': text})
        return self.proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)

    def to(self, values):
        return {k: (v.to(self.model.device, self.model.dtype) if v.is_floating_point() else v.to(self.model.device))
                if isinstance(v, torch.Tensor) else v for k, v in values.items()}

    @torch.inference_mode()
    def prefill(self, images, n_videos=1):
        """Run the frames once; return the cache and the prompt split at the question. images=[]: no frames (--null)."""
        from transformers import DynamicCache
        full = self.render(MARK, len(images), n_videos); pre_text, self.post_template = full.split(MARK)
        values = self.proc(text=pre_text, images=images or None, return_tensors='pt')
        self.pre_ids = values['input_ids']
        self.cache = DynamicCache(config=self.model.config)
        self.model(**self.to(values), past_key_values=self.cache, use_cache=True, logits_to_keep=1)
        self.P = self.cache.get_seq_length(); assert self.P == self.pre_ids.shape[-1]
        return values

    @torch.inference_mode()
    def score(self, question_text, candidates):
        """Log-probabilities of each candidate answer after prefix + question (cache cropped back afterwards)."""
        q_ids = self.tok(question_text + self.post_template, add_special_tokens=False, return_tensors='pt')['input_ids']
        out = []
        for c in candidates:
            ids = self.tok(question_text + self.post_template + c, add_special_tokens=False, return_tensors='pt')['input_ids']
            assert torch.equal(ids[0, :q_ids.shape[-1]], q_ids[0]), 'candidate changed question tokenization'
            logits = self.model(input_ids=ids.to(self.model.device), past_key_values=self.cache, use_cache=True,
                                cache_position=torch.arange(self.P, self.P + ids.shape[-1], device=self.model.device)).logits[0]
            self.cache.crop(self.P)
            n = q_ids.shape[-1]
            lp = logits[n - 1:-1].float().log_softmax(-1).gather(1, ids[0, n:].to(logits.device)[:, None])[:, 0]
            out.append({'sum': lp.sum().item(), 'mean': lp.mean().item(), 'tokens': int(lp.numel())})
        return out

    @torch.inference_mode()
    def score_full(self, images, question_text, candidates):
        """Reference: full forward pass of the whole prompt + candidate, no cache (for --check)."""
        rendered = self.render(question_text)
        prefix = self.proc(text=rendered, images=images, return_tensors='pt'); n = prefix['input_ids'].shape[-1]
        out = []
        for c in candidates:
            values = self.proc(text=rendered + c, images=images, return_tensors='pt'); ids = values['input_ids']
            assert torch.equal(ids[0, :n], prefix['input_ids'][0])
            logits = self.model(**self.to(values), logits_to_keep=ids.shape[-1] - n + 1).logits[0, :-1].float().log_softmax(-1)
            lp = logits.gather(1, ids[0, n:].to(logits.device)[:, None])[:, 0]
            out.append({'sum': lp.sum().item(), 'mean': lp.mean().item(), 'tokens': int(lp.numel())})
        return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', choices=MODELS, required=True)
    ap.add_argument('--output', type=Path, required=True); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--shards', type=int, default=1)
    ap.add_argument('--check', action='store_true', help='compare cached scoring with full forward passes on the first video, then stop')
    ap.add_argument('--chunk', type=int, default=2048, help='prefix block length for the language model (0 = whole prefix at once)')
    ap.add_argument('--reference', type=Path, help='with --check: compare with the cached and full scores in this check.json instead of running full passes')
    ap.add_argument('--dataset', choices=DATASETS, default='k2'); ap.add_argument('--null', action='store_true', help='score the questions with no video')
    ap.add_argument('--pairs', action='store_true', help='two videos per prompt, the model picks one')
    ap.add_argument('--timing', help='with --pairs: only this timing')
    ap.add_argument('--dtype', choices=('float32', 'bfloat16'), default='float32', help='model weights and activations (log-softmax always in fp32)')
    ap.add_argument('--k1-places', action='store_true', help='with --pairs --dataset sizes: only the 1-object place pairs, '
                    'with the original question plus the wordings in K1_PLACE_WORDINGS')
    a = ap.parse_args()
    torch.manual_seed(0); torch.backends.cuda.matmul.allow_tf32 = False
    sc = Scorer(a.model, a.chunk, a.dtype)
    if a.pairs:
        return run_pairs(sc, a)
    vids = videos(a.dataset)[a.shard::a.shards]
    a.output.mkdir(parents=True, exist_ok=True)
    if a.null:
        rows, seen = [], set()
        for v in vids:
            for q in questions(v, a.dataset):
                for order in ('listed', 'reversed'):
                    cands = q['candidates'] if order == 'listed' else q['candidates'][::-1]
                    text = q['text'].format(*cands)
                    if (text, tuple(cands)) in seen:
                        continue
                    seen.add((text, tuple(cands)))
                    sc.prefill([])
                    rows.append({'layout': v['layout'], 'q': q['q'], 'order': order, 'text': text, 'candidates': cands,
                                 'scores': sc.score(text, cands)})
        (a.output / 'null.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        print(f"{a.model}: null (no-video) scores for {len(rows)} question prompts written to {a.output / 'null.jsonl'} "
              f"(gpu={torch.cuda.get_device_name()}, slurm job {os.environ.get('SLURM_JOB_ID')})", flush=True)
        return
    if a.limit:
        vids = vids[:a.limit]
    a.output.mkdir(parents=True, exist_ok=True)
    if a.check:
        ref = json.loads(a.reference.read_text()) if a.reference else None
        v = ref['video'] if ref else vids[0]; images = decode(v['video']); sc.prefill(images); rows = []
        for q in questions(v, a.dataset):
            text = q['text'].format(*q['candidates'])
            c = sc.score(text, q['candidates'])
            if ref:
                r = next(x for x in ref['rows'] if x['q'] == q['q']); f = r['full']
                d_cached = max(abs(x['sum'] - y['sum']) for x, y in zip(c, r['cached']))
            else:
                f = sc.score_full(images, text, q['candidates']); d_cached = None
            rows.append({'q': q['q'], 'cached': c, 'full': f, 'max_abs_diff': max(abs(x['sum'] - y['sum']) for x, y in zip(c, f)),
                         'max_abs_diff_vs_reference_cached': d_cached})
            print(f"check {v['video']} {q['q']}: chunk {a.chunk} cached {[round(x['sum'], 3) for x in c]} "
                  f"{'reference full' if ref else 'full'} {[round(x['sum'], 3) for x in f]} max |diff| {rows[-1]['max_abs_diff']:.4f}"
                  + (f", vs reference cached {d_cached:.4f}" if ref else ''), flush=True)
        (a.output / 'check.json').write_text(json.dumps({'video': v, 'chunk': a.chunk, 'reference': str(a.reference) if ref else None,
                                                         'reference_gpu': ref['gpu'] if ref else None, 'rows': rows,
                                                         'gpu': torch.cuda.get_device_name(),
                                                         'peak_vram_gb': torch.cuda.max_memory_allocated() / 1e9}, indent=1) + '\n')
        print(f"peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.1f} GB on {torch.cuda.get_device_name()}", flush=True)
        return
    path = a.output / 'responses.jsonl'
    good = []  # resume (also after a bulk preemption): keep complete lines only, drop a line cut off by a kill
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                good.append(json.loads(line))
            except json.JSONDecodeError:
                print(f'dropping an incomplete line of {len(line)} characters from {path}', flush=True)
        path.write_text(''.join(json.dumps(r) + '\n' for r in good))
    done = {r['video'] for r in good}
    print(f"{a.model}: {len(done)} videos already done (SLURM_RESTART_COUNT={os.environ.get('SLURM_RESTART_COUNT', 0)})", flush=True)
    out = path.open('a'); t0 = time.monotonic(); n_new = 0
    for k, v in enumerate(vids):
        if v['video'] in done:
            continue
        images = decode(v['video']); sc.prefill(images)
        row = {**v, 'model': a.model, 'prefix_tokens': sc.P, 'prefill_chunk': a.chunk, 'answers': []}
        for q in questions(v, a.dataset):
            for order in ('listed', 'reversed'):
                cands = q['candidates'] if order == 'listed' else q['candidates'][::-1]
                row['answers'].append({'q': q['q'], 'order': order, 'candidates': cands, 'truth': q['truth'],
                                       'scores': sc.score(q['text'].format(*cands), cands)})
        out.write(json.dumps(row) + '\n'); out.flush(); n_new += 1
        print(f"{a.model}: {k + 1}/{len(vids)} videos ({n_new} new) in {time.monotonic() - t0:.0f}s", flush=True)
    print(f"{a.model}: finished shard {a.shard}/{a.shards}, {n_new} new videos in {time.monotonic() - t0:.0f}s "
          f"(gpu={torch.cuda.get_device_name()}, peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.1f} GB, slurm job {os.environ.get('SLURM_JOB_ID')})", flush=True)


def run_pairs(sc, a):
    prompts = pair_prompts(a.timing, a.dataset)
    if a.k1_places:
        prompts = [p for p in prompts if p['layout'].startswith('s1_') and p['property'] == 'places']
    prompts = prompts[a.shard::a.shards]
    if a.limit:
        prompts = prompts[:a.limit]
    a.output.mkdir(parents=True, exist_ok=True); path = a.output / 'pairs.jsonl'
    key = lambda p: (p['layout'], p['timing'], p['path'], p['occluders'], p['history'], p['property'], *p['endings'])
    good = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                good.append(json.loads(line))
            except json.JSONDecodeError:
                print(f'dropping an incomplete line of {len(line)} characters from {path}', flush=True)
        path.write_text(''.join(json.dumps(r) + '\n' for r in good))
    done = {key(r) for r in good}
    limit = sc.model.config.get_text_config().max_position_embeddings
    print(f"{a.model}: pairs, {len(done)} of {len(prompts)} prompts already done", flush=True)
    out = path.open('a'); t0 = time.monotonic(); n_new = 0
    for k, p in enumerate(prompts):
        if key(p) in done:
            continue
        sc.prefill(decode(p['videos'][0]) + decode(p['videos'][1]), n_videos=2)
        assert sc.P + 200 < limit, f'prompt of {sc.P} tokens is too close to the context limit {limit}'
        row = {**p, 'model': a.model, 'prefix_tokens': sc.P, 'answers': []}
        for q in pair_questions(p) + (k1_place_questions(p) if a.k1_places else []):
            row['answers'].append({'q': q['q'], 'truth': q['truth'], 'candidates': VIDEO_CANDIDATES,
                                   'scores': sc.score(q['text'].format(*VIDEO_CANDIDATES), VIDEO_CANDIDATES)})
        out.write(json.dumps(row) + '\n'); out.flush(); n_new += 1
        print(f"{a.model}: {k + 1}/{len(prompts)} pair prompts ({n_new} new, {sc.P} tokens) in {time.monotonic() - t0:.0f}s, "
              f"peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    print(f"{a.model}: finished pairs shard {a.shard}/{a.shards}, {n_new} new prompts in {time.monotonic() - t0:.0f}s "
          f"(gpu={torch.cuda.get_device_name()}, peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.1f} GB, slurm job {os.environ.get('SLURM_JOB_ID')})", flush=True)


if __name__ == '__main__':
    main()
