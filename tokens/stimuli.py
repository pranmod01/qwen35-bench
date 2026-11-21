"""Token-sequence stimuli: the text counterpart of an image, for the `tokens` dataset.

An item is a fixed-length sequence of token IDs drawn at random from a filtered slice of the vocabulary.
Like an image's visual tokens, it has no label and no meaning as a whole, and old vs new is defined at the
token-ID level. Items are spliced into the prompt as IDs (see Qwen35Evaluator._splice_token_items): decoding
16 random tokens to text and re-tokenizing gives back different IDs in about half of cases, because
neighbouring pieces merge, so a text round-trip would break the ID-level definition.

Within an episode no token is used twice, so a novel foil shares no token with the study list, and a
recombined foil is made only of studied tokens.

The `natural` and `scrambled` pools (tokens/corpus.py) draw items that are spans of real text instead: there
old vs new holds at the span level, and the builders below are shared unchanged.

A `baseline` trial tests an item that is not in the study list, so the forced choice can only follow the
model's language prior (an intact span reads better than a recombined one; a sentence's true tail follows its
cue). Memory in the natural pools is the lift over this baseline; with random tokens it sits at chance.

Trial builders mirror tasks/recognition.py, tasks/serial_order_memory.py and tasks/paired_associate_memory.py: the
same dict shape, and the global `random` that the adapters seed. The keys "images"/"image" are kept so the adapters
need no second code path.
"""
import random
import re
from dataclasses import dataclass
from tasks.serial_order_memory import lag_bin
from tokens import corpus

DATASET = "tokens"

# Precedes every item, as the vision-start token does for an image. Newline is excluded from both pools,
# so an item can never contain its own boundary.
ITEM_SEPARATOR = "\n"

# Sizes for the Qwen3.5 tokenizer (shared by 0.8B-27B), needed before any model loads so the runner can
# refuse sizes the pool cannot supply. build_pool checks them against the real filter.
POOL_SIZES = {"alpha": 104164, "clean": 245450}


@dataclass(frozen=True)
class TokenItem:
    ids: tuple

    def __len__(self):
        return len(self.ids)


def _keep(token_text, pool):
    # Digits are the answer tokens ("1"/"2"); a stimulus containing one could prime the forced choice.
    if "�" in token_text or any(c.isdigit() for c in token_text):
        return False
    if pool == "alpha":
        return re.fullmatch(r" ?[A-Za-z]+", token_text) is not None
    if pool == "clean":
        # Nothing whitespace-only and no whitespace inside, so no token can look like an item boundary.
        body = token_text[1:] if token_text.startswith(" ") else token_text
        return bool(body) and not any(c.isspace() for c in body)
    raise ValueError(f"unknown token pool {pool!r}; expected one of {sorted(POOL_SIZES)}")


_POOLS = {}


def build_pool(tokenizer, pool):
    """Sorted token IDs that decode on their own to a clean piece of text (see _keep), or a corpus SpanPool."""
    if pool in corpus.POOLS:
        return corpus.SpanPool(pool, tokenizer)
    key = (tokenizer.name_or_path, pool)
    if key not in _POOLS:
        special = set(tokenizer.all_special_ids) | set(tokenizer.added_tokens_decoder)
        ids = [i for i in range(len(tokenizer)) if i not in special and _keep(tokenizer.decode([i]), pool)]
        if len(ids) != POOL_SIZES[pool]:
            raise ValueError(f"{pool} pool has {len(ids)} tokens, POOL_SIZES says {POOL_SIZES[pool]}: "
                             "a different tokenizer or filter; update POOL_SIZES")
        _POOLS[key] = ids
    return _POOLS[key]


def max_items(pool, item_length):
    if pool in corpus.POOLS:
        return corpus.n_spans(item_length)
    return POOL_SIZES[pool] // item_length


def sample_items(pool_ids, n_items, item_length):
    if isinstance(pool_ids, corpus.SpanPool):
        return [TokenItem(ids) for ids in pool_ids.sample(n_items, item_length)]
    if n_items * item_length > len(pool_ids):
        raise ValueError(f"{n_items} disjoint items of {item_length} tokens need {n_items * item_length} "
                         f"tokens, the pool has {len(pool_ids)}")
    ids = random.sample(pool_ids, n_items * item_length)
    return [TokenItem(tuple(ids[k * item_length:(k + 1) * item_length])) for k in range(n_items)]


def recognition_trials(pool_ids, n_items, item_length, foil_type, baseline=False, test_position=None):
    """One 2-AFC test (studied item vs foil) on a studied item at a random position.

    test_position: novel only; pins the tested item to this 1-based study position instead.

    novel:      the foil is a fresh item, sharing no token with the study list.
    recombined: the foil is the first half of studied item A joined to the second half of studied item B,
                so every foil token was studied and only the binding of tokens into items rejects it.
                The correct option is a third studied item, so neither option shares a half with the other.
    baseline:   recombined only; the "correct" option and both halves of the foil are unstudied items, so the
                choice measures the preference for an intact item over a seamed one with no memory to draw on.
                (A novel baseline would be two unstudied intact items, 50% by construction.)
    """
    if test_position is not None and (baseline or foil_type != "novel"):
        raise ValueError("test_position is defined for novel foils only")
    if test_position is not None and not 1 <= test_position <= n_items:
        raise ValueError(f"test_position {test_position} is outside the study list (1..{n_items})")
    if baseline:
        if foil_type != "recombined":
            raise ValueError("baseline trials are defined for recombined foils only")
        if item_length < 2:
            raise ValueError("recombined foils join two half items, so items need at least 2 tokens")
        items = sample_items(pool_ids, n_items + 3, item_length)
        study, correct, a, b = items[:n_items], items[n_items], items[n_items + 1], items[n_items + 2]
        half = item_length // 2
        foil = TokenItem(a.ids[:half] + b.ids[half:])
        sources = {"foil_head_position": None, "foil_tail_position": None}
        tested = None
    elif foil_type == "novel":
        items = sample_items(pool_ids, n_items + 1, item_length)
        study, foil = items[:n_items], items[n_items]
        tested = random.randrange(n_items)
        if test_position is not None:
            # Swap rather than redraw, so the random stream (and with it the tested item, its foil and the
            # rest of the list) is the same for every position under one seed: only the place changes.
            k = test_position - 1
            study[tested], study[k] = study[k], study[tested]
            tested = k
        sources = {}
    elif foil_type == "recombined":
        if n_items < 3:
            raise ValueError("recombined foils need at least 3 studied items")
        if item_length < 2:
            raise ValueError("recombined foils join two half items, so items need at least 2 tokens")
        study = sample_items(pool_ids, n_items, item_length)
        tested, a, b = random.sample(range(n_items), 3)
        half = item_length // 2
        foil = TokenItem(study[a].ids[:half] + study[b].ids[half:])
        sources = {"foil_head_position": a + 1, "foil_tail_position": b + 1}
    else:
        raise ValueError(f"token stimuli support foil types novel and recombined, not {foil_type!r}")

    if not baseline:
        correct = study[tested]
    target = 1 if random.random() < 0.5 else 2
    options = [correct, foil] if target == 1 else [foil, correct]
    return {
        "study_prompt": "Here is a sequence of items to remember.",
        "study_sequence": study,
        "test_phase": [{
            "images": options,
            "target": target,
            "type": foil_type,
            "metadata": {"test_position": None if baseline else tested + 1, **sources,
                         "option_ids": [list(o.ids) for o in options]},
        }],
    }


def recall_trials(pool_ids, n_items, item_length, baseline=False):
    """Cued recall of a studied item at a random position: its first half is the cue, its second half the target.

    The foil tail is the second half of an unstudied item, so it shares no token with the study list. Scoring the
    target against it by likelihood is a 2-way choice with no answer digit, the control for recognition's 1/2 mapping.

    baseline: the cued item is unstudied too, so the true tail can only win on the language prior.
    """
    if item_length < 2:
        raise ValueError("cued recall cues with half an item, so items need at least 2 tokens")
    items = sample_items(pool_ids, n_items + 1 + baseline, item_length)
    study, unstudied = items[:n_items], items[-1]
    if baseline:
        tested, cued = None, items[n_items]
    else:
        tested = random.randrange(n_items)
        cued = study[tested]
    half = item_length // 2
    return {
        "study_prompt": "Here is a sequence of items to remember.",
        "study_sequence": study,
        "cue": cued.ids[:half],
        "target_tail": cued.ids[half:],
        "foil_tail": unstudied.ids[half:],
        "metadata": {"test_position": None if baseline else tested + 1},
    }


def pam_trials(pool_ids, n_pairs, item_length, wordpool):
    """Study (token item, word) pairs, then one cued test at a random position: the item is the cue, its word the target.

    The token version of tasks/paired_associate_memory._get_word_trials: items stand in for the images, the words come
    from the same pool, and the dict has the same shape, so bench/tasks/pam_eval.py builds and scores both alike. The
    model must produce the word, so as for images chance is ~1/n, not 50%.
    """
    if n_pairs > len(wordpool):
        raise ValueError(f"{n_pairs} pairs need {n_pairs} distinct words, the pool has {len(wordpool)}")
    items = sample_items(pool_ids, n_pairs, item_length)
    words = random.sample(wordpool, n_pairs)
    tested = random.randrange(n_pairs)
    return {
        "study_prompt": "Remember the word paired with each item.",
        "study_sequence": list(zip(items, words)),
        "test_phase": [{
            "image": items[tested],
            "target": words[tested],
            "metadata": {"test_position": tested + 1, "cue_ids": list(items[tested].ids)},
        }],
    }


ASSOC_STUDY_PROMPTS = {
    # tasks/associative_inference.py's wording; bench/tasks/associative_inference_eval.py rewords "image" to "item".
    "image": ("Remember these pairs, and pay attention to hidden connections between them. First you will see a "
              "sequence of image-image pairs. Then you will be tested on your memory for connections between items."),
    "word": ("Remember these pairs, and pay attention to hidden connections between them. First you will see a "
             "sequence of image-image or image-word pairs. Then you will be tested on your memory for connections "
             "between items."),
}


def assoc_inference_trials(pool_ids, n_chains, item_length, pair_type, wordpool):
    """One associative-inference episode: study every A-B pair, then every B-C pair, as in tasks/associative_inference.py.

    The token version of AssociativeInferenceTask.get_trials, with the same dict shape so the adapter builds both
    alike. `image`: A, B and C are token items (3 per chain). `word`: A and B are items and C is a word from the
    task's word pool. test_phase holds one inference probe (cue A, options C vs another chain's C) per chain, in
    chain order; with one chain the foil is an extra unstudied item (or word), as the image task's fallback.
    """
    if pair_type not in ASSOC_STUDY_PROMPTS:
        raise ValueError(f"pair_type must be one of {sorted(ASSOC_STUDY_PROMPTS)}, not {pair_type!r}")
    per_chain = 3 if pair_type == "image" else 2
    extra = 1 if n_chains == 1 and pair_type == "image" else 0
    items = sample_items(pool_ids, per_chain * n_chains + extra, item_length)
    a, b = items[:n_chains], items[n_chains:2 * n_chains]
    if pair_type == "image":
        c = items[2 * n_chains:3 * n_chains]
        fallback = items[-1] if extra else None
    else:
        if n_chains + (n_chains == 1) > len(wordpool):
            raise ValueError(f"{n_chains} chains need {n_chains} distinct words, the pool has {len(wordpool)}")
        words = random.sample(wordpool, n_chains + (1 if n_chains == 1 else 0))
        c, fallback = words[:n_chains], (words[-1] if n_chains == 1 else None)

    def meta(role, k):
        return {"role": role, "chain_index": k}

    study = [{"images": [a[k], b[k]], "pair_type": "AB",
              "metadata": {"chain_index": k, "left_role": "A", "right_role": "B",
                           "left_ids": list(a[k].ids), "right_ids": list(b[k].ids)}} for k in range(n_chains)]
    for k in range(n_chains):
        meta_bc = {"chain_index": k, "left_role": "B", "right_role": "C", "left_ids": list(b[k].ids)}
        if pair_type == "image":
            study.append({"images": [b[k], c[k]], "pair_type": "BC",
                          "metadata": {**meta_bc, "right_ids": list(c[k].ids)}})
        else:
            study.append({"image": b[k], "word": c[k], "pair_type": "BC",
                          "metadata": {**meta_bc, "right_word": c[k]}})

    test_phase = []
    for k in range(n_chains):
        others = [j for j in range(n_chains) if j != k]
        foil_chain = random.choice(others) if others else None
        foil = c[foil_chain] if foil_chain is not None else fallback
        target = 1 if random.random() < 0.5 else 2
        options = [c[k], foil] if target == 1 else [foil, c[k]]
        test_phase.append({
            "cue_image": a[k],
            ("images" if pair_type == "image" else "options"): options,
            "target": target,
            "metadata": {"chain_index": k, "cue_item": {**meta("A", k), "ids": list(a[k].ids)},
                         "correct_option": meta("C", k),
                         "foil_option": meta("C", foil_chain) if foil_chain is not None else meta("foil_C", None)},
        })
    return {"study_prompt": ASSOC_STUDY_PROMPTS[pair_type], "study_sequence": study, "test_phase": test_phase}


# Serial lags covered by each of tasks/serial_order_memory.lag_bin's bins; the last is open-ended.
LAG_BINS = [(1, 1), (2, 3), (4, 10), (11, 100), (101, None)]


def sample_pair_by_lag(n):
    """One study pair (i, j), i < j, with the distribution of balanced_sample_by_lag(all pairs, 1).

    That function lists every pair, which at n=27,000 is 364M tuples. With one test it picks a lag bin
    uniformly among the non-empty ones and then a pair uniformly within it; drawing the lag in proportion
    to its n - d pairs and then the start position gives the same distribution without the list.
    """
    bins = [(lo, min(hi or n - 1, n - 1)) for lo, hi in LAG_BINS if lo <= n - 1]
    lo, hi = random.choice(bins)
    lags = range(lo, hi + 1)
    d = random.choices(lags, weights=[n - lag for lag in lags])[0]
    i = random.randrange(n - d)
    return i, i + d


def serial_order_trials(pool_ids, n_items, item_length):
    """One test pair, lag-balanced as in AFCSerialOrderMemoryTask with n_tests=1."""
    study = sample_items(pool_ids, n_items, item_length)
    i, j = sample_pair_by_lag(n_items)
    shown = [i, j]
    random.shuffle(shown)
    target = 1 if shown[0] < shown[1] else 2
    lag = abs(i - j)
    return {
        "study_prompt": f"Here is a sequence of {n_items} items to remember in order.",
        "study_sequence": study,
        "test_phase": [{
            "images": [study[k] for k in shown],
            "target": target,
            "metadata": {
                "first_serial_position": min(i, j) + 1,
                "second_serial_position": max(i, j) + 1,
                "serial_lag": lag,
                "lag_bin": lag_bin(lag),
                "distance": lag - 1,
                "left_image_serial_position": shown[0] + 1,
                "right_image_serial_position": shown[1] + 1,
                "option_ids": [list(study[k].ids) for k in shown],
            },
        }],
    }


def encode(evaluator, item):
    if isinstance(item, TokenItem):
        return [{"type": "text", "text": ITEM_SEPARATOR}, evaluator._encode_tokens(item.ids)]
    return [evaluator._encode_image(item)]


def encode_all(evaluator, items):
    return [entry for item in items for entry in encode(evaluator, item)]


def reword(text, items):
    """The image wording with "image" read as "item", so the two modalities share one prompt."""
    if not isinstance(items[0], TokenItem):
        return text
    return text.replace("images", "items").replace("image", "item").replace("Image", "Item")
