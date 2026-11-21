# In-context episodic memory in Qwen3.5: what the models remember, how it fails, and where it lives

*Findings summary, 2026-11-18. Numbers are pooled from `results/` (2 seeds × 50 trials = 100 episodes per benchmark
cell; 50 trials per patching cell). Out of scope here: the image-corruption sweep and the three tasks ported from the
older suite (MST, color memory, associative inference).*

---

## Summary

We tested the five Qwen3.5 sizes (0.8B–27B) on three classic episodic-memory tasks: recognition, serial order and
paired associates. The study list ran from 1 to 3,500 images, and up to 122,000 items when the items were text
tokens. The whole list always sits in the prompt, so every task measures **retrieval from the model's own context**.

Five results:

1. **The three tasks fail in the same order for every model.** Image–word pairing lasts longest relative to its
   chance level. Recognition comes next. Serial order fails first, near chance by about 100 items for every model
   below 27B.
2. **Below 27B, recognition comes from familiar pieces, not whole items.** The models reject new items but accept
   foils built from the halves of two studied items. Only the 27B rejects those foils.
3. **When the evidence runs out, models do not guess at random; each settles on its own fixed answer.** Unless the
   task is counterbalanced, that habit reads like memory.
4. **Thinking mode helps serial order, the task that fails first.** It helps recognition and pairing little or not
   at all.
5. **Activation patching shows the memory is read entirely from the softmax-attention keys/values (K/V).** The
   recurrent DeltaNet state carries none of it, at every list length tested. Forgetting is the attention lookup
   losing its signal, not a fixed-size state filling up.

---

## 1. Setup

### 1.1 Models and why the architecture matters

Qwen3.5 is a hybrid. Layers come in repeating groups of four: three **Gated DeltaNet** layers, then one ordinary
**softmax attention** layer. The two kinds hold the context in very different ways:

| | Softmax attention ("library") | Gated DeltaNet ("notebook") |
|---|---|---|
| What it keeps | a key and value vector for every token seen | one 128×128 matrix per head, updated token by token |
| Size | grows with the context | fixed, the same for 5 items or 27,000 |
| Retrieval | exact lookup by content | a blurred sum of everything written into it |

A line of work on recall capacity (Zoology, Based) argues that fixed-size recurrent states are where long-list recall
should break down. Section 5 tests that idea directly.

| Model | Layers (DeltaNet + attention) | Notes |
|---|---|---|
| 0.8B, 2B | 18 + 6 | |
| 4B, 9B | 24 + 8 | same depth and head counts; the 9B is wider |
| 27B | 48 + 16 | needs 2–4 GPUs at long context |

### 1.2 Tasks

Every trial is: the study list in one turn, then a question in the next. n is the number of studied items.

| Task | Question after the study list | Chance |
|---|---|---|
| **Recognition** (2AFC) | two items, one studied and one never shown (the *foil*): which was in the list? | 50% |
| **Serial order** (2AFC) | two studied items: which came first? | 50% |
| **Paired associates (PAM)** | items were studied as item + word pairs; given one item, which word went with it? | ≈ 1/n |

### 1.3 Stimuli

- **Images.** Brady2008 objects (isolated objects on white, 66 tokens each); THINGS photos (one per concept, shown at
  256 px); ImageNet-21k crops (one per concept, up to 3,500 studied).
- **Token items.** Random strings of L = 1, 8, 64 or 256 tokens. They test the same tasks with no vision encoder,
  which separates memory from vision.
- **Natural text.** WikiText fragments, compared with the same fragments scrambled.
- **Recombined foils** (tokens only). A foil made from the first half of one studied item and the second half of
  another. Every piece is familiar; only the combination is new.

### 1.4 Scoring

Recognition and serial order are scored from the model's next-token probability of "1" vs "2" after a prefilled
`Answer: `, never from parsing its free text. PAM is scored as exact word recall. The context window (262k tokens)
is the hard ceiling: about 3,700 Brady-sized images, or 122,000 single-token items.

---

## 2. Getting the measurement right

Many early results turned out to be measurement problems. Each one below changed a headline conclusion, and each
fix is now built into the final setup.

| Problem | What it looked like | Fix |
|---|---|---|
| Free-text parsing | scores driven by truncation and stray digits | read the forced-choice probability of "1"/"2" |
| **One-answer fallback** | accuracy ≈ 0.5 that reads like weak memory, but the model answers "1" on most trials | report the answer distribution and d′; flag cells where one answer is given on >80% of trials |
| **The 9B read "first" as "the first test image"** | the 9B scored 0.74 on two-item lists. Asked "which came *later*?", it flipped to picking the second test image (says "1" on 2–19% of trials) | **counterbalanced** serial order: each trial is asked with both test orders and the two are summed. The 9B went from 0.76 to 1.00 at n=2 |
| **Recognition always tested list position 1** | the 4B, 9B and 27B looked perfect up to 1,200 images | test a random position. The 4B fell from 0.99 to 0.78 at n=1,000 |
| **PAM pairs ran together** | answers were the *previous* pair's word, which made the 9B look better than the 27B | add explicit pair boundaries. With them the 27B beats the 9B everywhere |
| Alphabetical samplers | every n=1 THINGS trial was "aardvark" | seeded shuffles |

**Takeaway.** With these models, response habits and layout leaks can look exactly like memory. Every result below
uses random test positions, counterbalanced serial order and pair boundaries.

---

## 3. The basic curves

![Accuracy against list size for every model, task and modality](plots/decay/decay_curves.png)

*Figure 1. Accuracy against list length. Rows: recognition, serial order, PAM. Columns: Brady, THINGS, ImageNet,
8-token items. Solid lines: logistic fits, as a guide only. Dashed lines: chance.*

Brady images, accuracy:

| Model | Recognition n = 100 / 1,000 / 2,399 | Serial order n = 5 / 25 / 100 | PAM n = 100 / 1,000 / 1,637 |
|---|---|---|---|
| 0.8B | 0.52 / 0.52 / 0.45 | 0.69 / 0.64 / 0.57 | 0.62 / 0.08 / 0.01 |
| 2B | 0.82 / 0.65 / 0.58 | 0.78 / 0.68 / 0.54 | 0.96 / 0.77 / 0.57 |
| 4B | 0.99 / 0.78 / 0.60 | 0.97 / 0.88 / 0.60 | 0.98 / 0.76 / 0.68 |
| 9B | 1.00 / 0.97 / 0.86 | 0.96 / 0.94 / 0.62 | 0.96 / 0.76 / 0.71 |
| 27B | 1.00 / 1.00 / 0.97 | 1.00 / 1.00 / 0.83 | 0.99 / 0.99 / 0.91 |

Per-dataset figures: `plots/baseline/{afc_recognition,serial_order,paired_associates}_{Brady2008,things,imagenet}.png`.

### 3.1 The tasks fail in the same order for every model

- **Serial order fails first.** Every model below 27B is near chance by n≈100–250, on Brady, THINGS, ImageNet and
  tokens alike.
- **Recognition lasts an order of magnitude longer.** The 4B starts to slip around n=500, the 9B around 1,500. The
  27B is still at 0.97 at 2,399.
- **PAM lasts longest relative to chance.** The 4B's 0.68 at 1,637 pairs is about 1,000× chance. On ImageNet the 4B
  still recalls 58% of 3,500 pairs.

So *what* was studied and *what went with what* survive long lists, and *when* it was studied does not.

### 3.2 Bigger is better, and the 27B is in a different class

Once the problems in Section 2 are fixed, accuracy rises with size. The 27B is the only model that keeps order
information at long lists: 0.83 at n=100 and about 0.65 at n≥1,000. Its ImageNet serial-order and PAM cells were
still running at the time of writing.

### 3.3 The 0.8B and 2B mostly show their fallback answer

Near chance, the two small models answer "1" on most trials. The 0.8B is even *below* chance at n=5 (0.25–0.34),
which is not yet explained. Treat them as floors.

### 3.4 Bias fills the gap wherever memory runs out

The fallback is not limited to small models. It shows up wherever evidence runs out:

- On clean ImageNet recognition the 9B answers "2" on 45/50 trials at n=2,500, and the 4B answers "1" on 45/50 at
  n=1,000.
- The direction is a property of each checkpoint. The 0.8B, 4B and 9B fall back to "1"; the 27B falls back to "2".

Larger models look less biased only because they run out of evidence later.

---

## 4. Taking the curves apart

### 4.1 Tokens instead of images: the same pattern, so the limit is not visual

![Token recognition, novel foils, by item length](plots/tokens/tokens_recognition_novel.png)

*Figure 2. Recognition of token items against new foils, one panel per item length L.*

Token lists show the same ordering of models and tasks as images:

- Serial order is near chance by about 100 items for every model below 27B.
- PAM lasts longest.
- Recognition sits in between. Single-token items (L=1), 4B: 0.87 at 100 items, 0.71 at 1,000, chance near 122,000.
  The 9B is at 0.89 at 1,000 items and the 27B at 0.94 at 60,000.

Whatever limits memory is in the language model, not the image encoder. Image-vs-token comparisons:
`plots/tokens/tokens_vs_images_*.png`.

### 4.2 Recombined foils: below 27B the models remember pieces, not items

![Token recognition, recombined foils](plots/tokens/tokens_recognition_recombined.png)

*Figure 3. Recognition when the foil is built from halves of two studied items. 0.8B–9B are at chance at every
length and list size. The 27B is the only model above chance (≈0.9 at L=8, falling with list length).*

Against completely new foils the 9B is at 0.90–1.00 out to 10,000 eight-token items. Against recombined foils it is
at chance. For 0.8B–9B, recognition works on familiar pieces: "have I seen these tokens?", not "have I seen this
exact item?". Linking an item's parts together is what the 27B adds.

### 4.3 Natural text: meaning helps, but partly through the model's own expectations

![Recombined foils, natural vs scrambled text](plots/tokens/natural_recognition_recombined.png)

*Figure 4. Recombined foils on natural (blue) vs scrambled (orange) text. The no-study baselines quoted below are
not drawn; `python3 -m bench.plot_natural --baselines` adds them.*

- **Meaningful text is remembered better.** Against new foils, the 4B scores 0.84 on natural text vs 0.62 on
  scrambled at 10,000 items. On serial order at n=100 it scores 0.84 vs 0.67. Figures:
  `plots/tokens/natural_recognition_novel.png` and `natural_serial_order.png`.
- **Part of that advantage is the language prior, not memory.** On recombined foils the no-study baseline already
  favours the intact fragment (≈0.6–0.8).
- **The part due to memory** is clear for the 9B at L=8: natural 0.89–0.93 vs a baseline of 0.45–0.71 at short
  lists. It is small for the 4B, and nil at L=64, where the natural curve sits at or below its baseline.

### 4.4 Position in the list: flat, nothing like human primacy and recency curves

![Accuracy by position of the tested item](plots/position/position_curves.png)

*Figure 5. Accuracy by where the tested item sat in the list (left = first, right = last), pooled over list
sizes ≥ 25. For serial order, the position is that of the earlier of the two items.*

- Recognition and PAM are roughly **flat** across the list.
- Serial order shows mild **primacy** (27B on THINGS: 0.93 near the start, 0.68 near the end) and **no recency**.

A recurrent state that fades over time would predict recency: recent items easier. Flat retrieval from anywhere in
the context is what lookup by attention predicts. Section 5 confirms it. Per-size panels:
`plots/position/by_size/`.

### 4.5 Thinking mode helps the task that fails first

![Serial order, thinking off vs on, Brady](plots/thinking/thinking_vs_off_serial_order_Brady2008.png)

*Figure 6. Serial order on Brady with thinking off (blue) and on (orange), n ≤ 500.*

| Brady, n=100 | Serial order off → on | Recognition off → on | PAM off → on |
|---|---|---|---|
| 2B | 0.54 → 0.64 | 0.82 → 0.56 | 0.96 → 0.72 |
| 4B | 0.60 → 0.77 | 0.99 → 0.97 | 0.98 → 0.96 |
| 9B | 0.62 → 0.83 | 1.00 → 0.97 | 0.96 → 0.97 |
| 27B | 0.83 → 0.96 | 1.00 → 1.00 | 0.99 → 1.00 |

- For the 4B, 9B and 27B, thinking lifts serial order by 13–21 points at n=100 and keeps it at ceiling to n=25.
- Recognition and PAM are flat or slightly worse. 4B recognition at n=500 goes from 0.93 to 0.85.
- The 2B gets worse almost everywhere (serial order at n=2: 0.96 → 0.47).
- Reasoning traces loop more as the prompt grows: at n=500 the 4B hits the 12k-token budget on 83% of recognition
  trials.

A plausible reading: reasoning lets the model compare two positions step by step, which a single forward pass does
badly. Recognition and PAM are already one-step lookups, so reasoning mostly adds room to drift. Token versions:
`plots/thinking/thinking_vs_off_tokens_*.png`.

---

## 5. Where the memory lives: activation patching

### 5.1 Method

1. Build two versions of a trial that differ in exactly one studied item, chosen so the correct answer flips. The
   *clean* version's answer is X and the *corrupted* version's is Y.
2. Run both on the study list and keep each model's internal memory of it (the cache).
3. Copy one part of the clean memory into the corrupted run and ask the question again.
4. **Recovery** = how far the answer moves back toward X, measured on the logit difference between the two answers:
   0 means no effect and 1 means fully restored.

The parts swapped:

- **all K/V**: every attention layer's keys and values;
- **all M**: every DeltaNet state matrix;
- **all conv**: DeltaNet's short convolution state;
- per-layer versions of each.

The 4B is the primary model, with the 9B as replication.

### 5.2 Short lists: the answer is read entirely from attention K/V

![Recovery by surface, 4B Brady, short lists](plots/interp/phase2_brady_4b/surfaces.png)

*Figure 7. Recovery from swapping whole memory surfaces, 4B, Brady, short lists, both patch directions. Swapping
K/V restores the clean answer (≈1.0); swapping the DeltaNet states or conv states restores nothing (≈0.0).*

This holds for all three tasks, in both patch directions, on images and tokens alike, and on the 9B
(`plots/interp/phase2_{brady,tokens}_{4b,9b}/`). The layers that matter differ by task:

- **Recognition and serial order** read from shallow attention layers, mainly **layer 11**, with layer 7 (layer 7
  leads for token recognition).
- **PAM** reads from a deep layer, mainly **layer 27**, with 19, 23 and 31. Its answer forms only in the last few
  layers.
- No single attention head recovers more than about 0.4, so retrieval is spread over several heads in each layer.

Per-layer figures: `plots/interp/phase2_brady_4b/layers.png`.

### 5.3 Study time: the question reads the item's own K/V, and nothing relays it

**How this differs from Section 5.2.** Section 5.2 lets both runs read the whole study list, then edits the
finished memory just before the question. Here the edit happens *while the list is being read*.

Picture the model's processing as a grid. Columns are token positions in the prompt, rows are layers 0–31, and each
cell is the model's internal representation of that token at that depth. The model fills the grid left to right and
bottom to top. Every attention layer stores a key and value for each position from the cell just below it; those
stored K/V are what later tokens, and finally the question, look things up in.

The study-span patch:

1. Run the **corrupted** study list, but at one layer ℓ paste the **clean** run's cells over a chosen span of
   positions:
   - **item**: the manipulated item's own tokens;
   - **after**: every study position after the item.
2. Recompute everything that depends on those cells (all deeper layers, all later positions), then ask the question.
3. Ask it three ways: as is; with every DeltaNet state reset to the unpatched corrupted run's (**reset M**); and
   with every K/V reset (**reset K/V**). This shows which channel carried the patch to the answer.

Recovery is the same measure as before: 0 = the corrupted answer is unchanged, 1 = the clean answer is fully
restored.

*Reading the layer sweep.* Pasting at layer ℓ changes only what is computed *above* ℓ. The K/V that attention
layers at or below ℓ already stored for the item still describe the corrupted item. So as ℓ rises past each
attention layer the question depends on, recovery drops by that layer's share. Each drop locates a layer the
question reads.

4B, Brady (recognition and PAM n=25, serial order n=5), clean pasted into corrupted:

| Patch on the item's tokens | Recognition | Serial order | PAM |
|---|---|---|---|
| input embedding (check: the re-run is the clean run) | 1.00 | 1.00 | 1.00 |
| … then reset DeltaNet state | 0.99 | 0.99 | 0.99 |
| … then reset K/V | −0.01 | 0.02 | 0.01 |
| output of layer 6 | 0.97 | 1.00 | 0.99 |
| output of layer 7 | 0.56 | 0.68 | 0.99 |
| output of layer 11 | 0.03 | 0.02 | 0.97 |
| output of layer 18 | 0.00 | 0.00 | 0.84 |
| output of layer 19 | 0.00 | 0.00 | 0.45 |
| output of layer 23 | 0.00 | 0.00 | 0.37 |
| output of layer 27 | 0.00 | 0.00 | 0.05 |
| any layer, on the positions *after* the item | 0.00 | 0.00 | 0.00 |

- **The item reaches the question only through K/V.** Resetting K/V erases a study-time patch; resetting the
  DeltaNet state leaves it intact.
- **It is read straight from the item's own positions.** Pasting clean values over everything *after* the item
  does nothing at any layer. No later token carries a relayed copy, whether through the DeltaNet state or through
  attention, that the question uses.
- **The drops match Section 5.2.**
  - Recognition and serial order fall at layers 7 and 11, the attention layers whose K/V the question reads.
  - PAM falls at 19, 23 and 27, the layers its boundary sweep picked out.
  - The study-time and question-time methods reach the same layers.
- **What it cannot separate.** Within the item's own tokens, the DeltaNet layers among layers 0–6 may still help
  *build* the representation that layers 7 and 11 then store as K/V. A whole-layer paste does not separate the
  DeltaNet mixer's share from attention's or the MLP's. Supported: the DeltaNet state is not where the item is
  stored, nor the route it takes. Open: whether DeltaNet helps encode it.

### 5.4 Long lists: forgetting happens inside the attention lookup

![Patching against list size, 4B Brady](plots/interp/phase3_brady_4b/by_n.png)

*Figure 8. 4B, Brady, list sizes up to 2,000. Left: accuracy of the clean and corrupted runs. Middle: logit
difference with no patch. Right: recovery from whole-surface swaps.*

- Across every list size, K/V recovers about 1.0 and the DeltaNet state about 0.0. That covers recognition n = 1 to
  2,000, PAM n = 1 to 1,000, and serial order n = 2 to 500.
- As lists grow, the gap between the clean and corrupted runs shrinks. For recognition it is 8.7 logits at n=25 and
  1.6 at n=2,000. The information fades, but it fades **inside K/V**; the DeltaNet state never takes over.
- Layer 11 carries a *growing* share of the recognition answer as n increases (0.38 at n=25, 0.55–0.66 at
  n=1,000–1,500). Figure: `plots/interp/phase3_brady_4b/by_n_layers.png`.

**Caveat.** From n=25 on, the serial-order patching trials sit at chance even on the clean run: clean accuracy
0.48–0.52, because the patching pairs are single-order, not counterbalanced. Recovery ≈ 1 there mostly means the
answer bias was copied across, and at n=500 the gap (±0.06) is too small for the ratio to mean anything. A metric
that separates signal from bias for this range is still to be chosen.

---

## 6. Patterns across the tasks

1. **One mechanism serves all three tasks.** Recognition, order and pairs are all read from softmax K/V, never from
   the recurrent state. That holds for images and text alike, on short and long lists. For this kind of memory the
   hybrid behaves like a plain transformer, and the fixed-state capacity argument does not explain where it fails.

2. **Lookup by content survives; relations don't.**
   - What lasts: "have I seen this?" (recognition with new foils) and "what was next to this?" (PAM). Both are
     lookups by content, exactly what attention is built for.
   - What fails early: relations between items, such as relative position (serial order) and which parts belong
     together (recombined foils).
   - This also explains why position in the list barely matters: an attention lookup reaches every position equally.

3. **What scale and reasoning add is relations.** Lookup is largely saturated by 9B. The 27B's gains are
   relational: order at long lists and rejecting recombined foils. Thinking mode buys some of the same (order) at
   4B and 9B.

4. **Where evidence is weak, habits take over.** Shrinking evidence (longer lists, smaller models) brings out each
   checkpoint's default answer. Every 2AFC result needs counterbalancing or a bias-free measure next to raw
   accuracy.

5. **What this suggests for fixes.** Interventions should target attention retrieval, not the recurrent state.
   Candidates from the interpretability plan:
   - put the question before the list (*query-first*);
   - show the list twice (*Just Read Twice*);
   - target the retrieval heads in layers 7, 11 and 27.

---

## 7. Limitations and open questions

- **In-context only.** Every task keeps the study list in the prompt. Nothing here tests storage in the weights or
  memory across conversations.
- **Hardware is mixed.** Cells ran on A6000, H100, L40S and RTX PRO 6000 cards. That doesn't affect accuracy, but
  timing and memory figures are not comparable across models.
- **Still running at the time of writing:** 27B ImageNet serial order and PAM; the 4B/9B natural-text cells at the
  largest sizes; the Phase 3 patching cells above n=1,000.
- **Patching** covers the 4B (Brady, all n) and the 9B (short lists only). A 9B decay-zone replication and per-head
  localisation at long lists remain.
- **Unexplained:**
  - the 2B beats the 4B on 8-token recognition (0.86 vs 0.57 at n=1,000);
  - the 9B is at 0.78 on one-item, 8-token recognition despite being at ceiling from n=5;
  - the 0.8B is below chance at n=5;
  - Brady is harder than THINGS for the 0.8B.

---

## Appendix: where the numbers come from

| Section | Results | Figure script |
|---|---|---|
| 3 | `results/recognition_single_foil`, `serial_order_final`, `pam_final` | `python -m bench.plot_decay`; `python -m bench.plot … --out plots/baseline` |
| 4.1–4.2 | `results/tokens_full`, `tokens_pam` | `python -m bench.plot_tokens --out plots` |
| 4.3 | `results/tokens_natural` | `python3 -m bench.plot_natural` |
| 4.4 | the Section 3 and 4.1 runs, binned by test position | `bench/plot_position.py` |
| 4.5 | `results/*_thinking`, `tokens_*_thinking` | `python -m bench.plot_thinking`; `bench.plot_thinking_tokens` |
| 5.2 | `results/interp/phase2_{brady,tokens}_{4b,9b}` | `python -m interp.phase2_3.plot_patch` |
| 5.3 | `results/interp/studyspan_brady_4b` | (table computed from the result files) |
| 5.4 | `results/interp/phase3_brady_4b` | `python -m interp.phase2_3.plot_by_n` |

Measurement history and hardware notes are in `LIMITATIONS.md`; the interpretability design is in `INTERP_PLAN.md`.
