"""Checks for bench/tasks/associative_inference_eval.py that need no model: balanced sides, the thinking path,
and that run() rebuilds saved cells trial for trial (same episodes, tested chains, targets and side swaps).
Run from the repo root with the venv python: python -m bench.test_assoc_inf [results dirs to replay ...]

With no arguments the replay covers results/runpod_import/assoc_ladder_27b (balanced sides, RunPod
`counterbalance_sides`), results/runpod_import/assoc_think_27b (thinking on) and results/assoc_inf_ab (random
sides), at up to 25 chains, where they exist."""
import json
import sys
from pathlib import Path

from bench.tasks import associative_inference_eval as ai

REPLAY_DIRS = ["results/runpod_import/assoc_ladder_27b", "results/runpod_import/assoc_think_27b",
               "results/assoc_inf_ab"]
REPLAY_MAX_CHAINS = 25


class FakeEvaluator:
    """Answers "1" on every trial; records each think() seed. `thinking` switches the trace on."""

    def __init__(self, thinking=False):
        self.thinking = thinking
        self.seeds = []
        self.thoughts_seen = []

    def _encode_image(self, image):
        return {"type": "image", "image": image}

    def _encode_tokens(self, ids):
        return {"type": "tokens", "ids": list(ids)}

    def think(self, messages, trial_seed):
        if not self.thinking:
            return None
        self.seeds.append(trial_seed)
        return {"trace": "t", "n_tokens": 3, "stop": "closed", "seed": trial_seed, "prefill": "t\n</think>\n\n"}

    def score_choices(self, messages, thought=None):
        self.thoughts_seen.append(thought)
        return {"choice": "1", "probs": {"1": 0.9, "2": 0.1}, "choice_mass": 1.0, "top_tokens": []}

    def _call_api(self, messages, thought=None):
        self.thoughts_seen.append(thought)
        return "1"


def condition(**over):
    base = {"dataset": "Brady2008", "pair_type": "image", "probe": "inference", "n_chains": 2, "n_images": 8,
            "prompt": "cue_turn", "n_trials": 10}
    return {**base, **over}


def test_balanced_sides():
    for n in (10, 11, 50):
        sides = ai.balanced_sides(condition(n_trials=n, balanced_sides=True), seed=0)
        assert len(sides) == n and abs(sides.count(1) - sides.count(2)) <= n % 2, sides
    # The key leaves `balanced_sides` out, so sides match the RunPod option's draw for the same condition.
    assert ai.balanced_sides(condition(balanced_sides=True), 0) == ai.balanced_sides(condition(), 0)
    assert ai.balanced_sides(condition(), 0) != ai.balanced_sides(condition(), 1)


def test_put_target_on():
    probe = {"images": ["c", "f"], "target": 1, "metadata": {"chain_index": 0}}
    same = ai.put_target_on(probe, 1)
    assert same["images"] == ["c", "f"] and same["metadata"]["side_swapped"] is False
    moved = ai.put_target_on(probe, 2)
    assert moved["images"] == ["f", "c"] and moved["target"] == 2 and moved["metadata"]["side_swapped"] is True
    words = ai.put_target_on({"options": ["cat", "dog"], "target": 2, "metadata": {}}, 1)
    assert words["options"] == ["dog", "cat"] and words["target"] == 1


def test_expand_conditions():
    cfg = {"task": "associative_inference", "datasets": ["Brady2008"], "pair_types": ["word"],
           "probe_types": ["inference"], "n_chains": [2], "prompts": ["cue_turn"], "n_trials": 4}
    assert "balanced_sides" not in ai.expand_conditions(cfg)[0]
    assert ai.expand_conditions({**cfg, "balanced_sides": True})[0]["balanced_sides"] is True


def test_run_balanced_and_thinking():
    ev = FakeEvaluator(thinking=True)
    result = ai.run(ev, condition(n_trials=6, balanced_sides=True), seed=1)
    targets = [t["target"] for t in result["trials"]]
    assert targets.count(1) == targets.count(2) == 3, targets
    assert ev.seeds == [f"1:{i}" for i in range(6)]
    # Both the forced choice and the free reply read after the trial's trace.
    assert all(t is not None for t in ev.thoughts_seen) and len(ev.thoughts_seen) == 12
    assert all(t["thinking"]["stop"] == "closed" for t in result["trials"])
    assert result["metrics"]["thinking_n_traces"] == 6
    assert result["metrics"]["balanced_accuracy"] == 0.5        # always answers "1"

    off = FakeEvaluator()
    result = ai.run(off, condition(n_trials=4), seed=0)
    assert "thinking" not in result["trials"][0] and "thinking_n_traces" not in result["metrics"]
    assert all(t is None for t in off.thoughts_seen)


WORDS = [f"WORD{i}" for i in range(50)]


def test_token_episode():
    import random

    from tokens import stimuli as ts

    random.seed(0)
    pool = list(range(1000))
    for pair_type, per_chain in (("image", 3), ("word", 2)):
        for n in (1, 2, 7):
            ep = ts.assoc_inference_trials(pool, n, 4, pair_type, WORDS)
            ab, bc = ep["study_sequence"][:n], ep["study_sequence"][n:]
            assert [p["pair_type"] for p in ep["study_sequence"]] == ["AB"] * n + ["BC"] * n
            items = [p["images"][0] for p in ab] + [p["images"][1] for p in ab]
            items += [p["images"][1] for p in bc] if pair_type == "image" else []
            ids = [i for item in items for i in item.ids]
            assert len(ids) == len(set(ids)) == per_chain * n * 4, "no token is used twice in an episode"
            for k, probe in enumerate(ep["test_phase"]):
                # B links the two study pairs of a chain; the cue is A, the correct option is C.
                assert ab[k]["images"][1] == (bc[k]["images"][0] if pair_type == "image" else bc[k]["image"])
                assert probe["cue_image"] == ab[k]["images"][0]
                opts = probe["images" if pair_type == "image" else "options"]
                correct = bc[k]["images"][1] if pair_type == "image" else bc[k]["word"]
                assert opts[probe["target"] - 1] == correct and opts[2 - probe["target"]] != correct
                foil_chain = probe["metadata"]["foil_option"]["chain_index"]
                assert (foil_chain is None) == (n == 1) and foil_chain != k


def test_token_messages():
    import random

    from tokens import stimuli as ts

    random.seed(1)
    ev = FakeEvaluator()
    for pair_type in ("image", "word"):
        ep = ts.assoc_inference_trials(list(range(500)), 3, 4, pair_type, WORDS)
        probe = ai.make_probe(ep, "inference", random.Random(0))
        for prompt in ai.PROMPTS:
            messages = ai.build_messages(ev, ep["study_sequence"], ep["study_prompt"], probe, prompt)
            n_tokens = sum(e.get("type") == "tokens" for m in messages if isinstance(m["content"], list)
                           for e in m["content"])
            # Study items, the cue, and two options when they are items.
            assert n_tokens == ai.IMAGES_PER_CHAIN[pair_type] * 3 + 1 + (2 if pair_type == "image" else 0)
            for m in messages:
                text = m["content"] if isinstance(m["content"], str) else " ".join(
                    e["text"] for e in m["content"] if e.get("type") == "text")
                assert "image" not in text.lower(), (prompt, text)
                if isinstance(m["content"], list):
                    for prev, entry in zip(m["content"], m["content"][1:]):
                        if prev.get("type") == "tokens" and entry.get("type") == "text":
                            assert entry["text"].startswith("\n"), (prompt, entry["text"])


def test_token_conditions():
    cfg = {"task": "associative_inference", "datasets": ["tokens"], "pair_types": ["image", "word"],
           "probe_types": ["inference"], "n_chains": [2], "prompts": ["cue_turn"], "n_trials": 4,
           "item_lengths": [8, 64], "token_pools": ["clean"]}
    conds = ai.expand_conditions(cfg)
    assert len(conds) == 4 and {c["item_length"] for c in conds} == {8, 64}
    # clean pool: 245,450 tokens; image needs 3 items a chain, word 2 (capped by the 1,637-word pool).
    image8 = next(c for c in conds if c["pair_type"] == "image" and c["item_length"] == 8)
    assert ai.max_n_images(image8) == (245450 // 8 // 3) * 4
    word64 = next(c for c in conds if c["pair_type"] == "word" and c["item_length"] == 64)
    assert ai.max_n_images(word64) == min(245450 // 64 // 2, len(ai.load_wordpool())) * 3
    image_cfg = {**cfg, "datasets": ["Brady2008"]}
    assert all("item_length" not in c for c in ai.expand_conditions(image_cfg))


def test_token_run(monkeypatch_pool=list(range(2000))):
    from tokens import stimuli as ts

    original = ts.build_pool
    ts.build_pool = lambda tokenizer, pool: monkeypatch_pool
    try:
        ev = FakeEvaluator()
        ev.processor = type("P", (), {"tokenizer": None})()
        cond = condition(dataset="tokens", item_length=4, token_pool="clean", n_trials=4, balanced_sides=True,
                         pair_type="word", n_images=6)
        result = ai.run(ev, cond, seed=0)
        assert len(result["trials"]) == 4 and [t["target"] for t in result["trials"]].count(1) == 2
    finally:
        ts.build_pool = original


def test_where():
    from bench.runner import matches

    cond = condition(balanced_sides=True)
    assert matches(cond, {"pair_type": {"image"}, "n_chains": {"2", "5"}})
    assert not matches(cond, {"pair_type": {"word"}})
    assert matches(cond, {"balanced_sides": {"True"}}) and not matches(cond, {"item_length": {"8"}})


def replay(path):
    """Rerun one saved cell's condition with the fake evaluator; return the first mismatching trial or None."""
    saved = json.loads(Path(path).read_text())
    cond, seed = dict(saved["run"]["condition"]), saved["run"]["seed"]
    if saved["run"]["model"].get("counterbalance_sides"):
        cond["balanced_sides"] = True       # the RunPod wrapper's option, now this condition key
    result = ai.run(FakeEvaluator(), cond, seed)
    for old, new in zip(saved["trials"], result["trials"]):
        if old["target"] != new["target"] or old["metadata"] != new["metadata"]:
            return old["trial"], old["target"], new["target"], old["metadata"], new["metadata"]
    if len(saved["trials"]) != len(result["trials"]):
        return "trial count", len(saved["trials"]), len(result["trials"])
    return None


def test_replay(dirs=REPLAY_DIRS):
    paths = [p for d in dirs for p in sorted(Path(d).glob("associative_inference/*.json"))]
    paths = [p for p in paths if json.loads(p.read_text())["run"]["condition"]["n_chains"] <= REPLAY_MAX_CHAINS]
    for p in paths:
        mismatch = replay(p)
        assert mismatch is None, (p.name, mismatch)
    print(f"  replayed {len(paths)} saved cells (n_chains <= {REPLAY_MAX_CHAINS}) from {dirs}: all match")


if __name__ == "__main__":
    test_balanced_sides()
    test_put_target_on()
    test_expand_conditions()
    test_run_balanced_and_thinking()
    test_token_episode()
    test_token_messages()
    test_token_conditions()
    test_token_run()
    test_where()
    test_replay(sys.argv[1:] or REPLAY_DIRS)
    print("all associative inference checks passed")
