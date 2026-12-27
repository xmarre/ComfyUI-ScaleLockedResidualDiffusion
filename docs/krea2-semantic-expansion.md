# Krea 2 Semantic Expansion

Optional expansion of marked phrases inside `Krea 2 Semantic Text Encode`, for **Krea 2 Turbo**. Put an open phrase in
`[[...]]`. The text encoder of Krea 2 then picks one specific kind of it, and `semantic_seed` decides which. The
diffusion seed, the words outside the marker and the marked words themselves stay as written.

`lush [[tropical plants]] beside a pot` is encoded as `lush tropical plants, Banana tree beside a pot`.

The names come from the frozen Qwen3-VL-4B encoder that the workflow already loads. The node contains no list of names and
uses no other language model, network access, download or training.

## Quick start

1. Connect a Krea 2 `CLIP` (`qwen3vl_4b`) to `Krea 2 Semantic Text Encode`.
2. Mark any number of phrases: `Soft light in a conservatory with lush [[tropical plants]] beside a terracotta pot.`
3. Switch on `semantic_expand`.
4. Set the control of `semantic_seed` to `increment` and queue several images.
5. Read the chosen names in the text field that appears at the bottom of the node after a run.

To keep a choice, leave `semantic_seed` on `fixed`, or write the name into the prompt and remove the marker.

## Inputs

The inputs stand at the end of the node, so saved workflows keep their values.

| Input | Default | Purpose |
| --- | --- | --- |
| `semantic_expand` | off | Expands `[[phrase]]` markers. Off: the node encodes exactly as before and does no extra work. |
| `semantic_seed` | 0, fixed | Selects the names, independently of the diffusion seed. A changed value encodes and samples again, also while `semantic_expand` is off. |
| `expand_pool_mode` (advanced) | `fixed_8` | How a seed leads to a name, see below. |
| `expand_reject_duplicates` (advanced) | off | Tries again up to twice on its own or up to three times with membership checking enabled, when an answer repeats an earlier name of its pool. Unusable answers are always replaced, also when this is off. Off is the configuration of the image tests. |
| `expand_member_check` (advanced) | off | Opt-in yes/no category-membership check (`P(yes) >= P(no)`, exact full-string tokenization, up to three retries). Keeps the highest-scoring usable answer and emits a warning if all attempts score negative. Adds ~48 ms per checked candidate (+~194 ms average cold across 22 pools; ~0.6–0.9 ms warm cache). |

### Seeds and pools

In the three pool-based modes, for one phrase in one prompt, the encoder answers up to eight times. Each request excludes the earlier names in words
("It is not A or B."). These eight answers form a pool. An entry is computed when a seed first needs it, together with the
entries before it, and then kept in memory.

| Mode | Seeds 0 to 7 | Other seeds | Use |
| --- | --- | --- | --- |
| `fixed_8` | the eight entries of the pool | repeat the pool (`seed mod 8`) | seeds in a row |
| `anchored` | the same entries as `fixed_8` | one new answer for each seed, behind the first entries of the pool | random seeds |
| `independent_blocks` | the same entries as `fixed_8` | every block of eight seeds forms a new pool, up to eight answers for a random seed | reference for random seeds |
| `direct` | one draw per marker before retries | same behavior for every seed | random seeds and changing prompts |

**Direct mode** skips all preliminary pool entries. Each marker has its own deterministic draw seed. Repeated
phrases still exclude earlier answers in this prompt. Recovery and optional checks still apply. Common names may
recur across seeds because there is no cross-seed exclusion. Changing modes can change the selected names.
The expansion log reports candidate draws including retries and host elapsed time for resolution and insertion.
This excludes subsequent conditioning and image generation.

For the pool-based modes:

- **Several markers:** every marker has its own pool and is asked about the prompt as written. For seeds 0 to 7 all markers
  take the same entry number, so each of these eight seeds gives every marker a new entry.
  - Up to four markers, higher digits of the seed then move the later markers: seeds 0 to 63 reach all 64 pairs of two
    markers in `fixed_8`.
  - From five markers on, each marker has its own offset, computed from the seed and its position. Every block of eight seeds
    in a row still visits all eight entries of every marker, and two different seeds practically never give the same picture
    text.
- **The same phrase marked several times:** each marker takes another entry with another name. The pool grows when a phrase is
  marked more than four times. In `anchored` the used names are excluded in words only, so a repeat remains possible.
- **Different phrases do not know each other's names.** "Tropical plants" and "exotic flowers" can both become "Bird of
  Paradise".
- **Repeats:** a pool can hold one name twice, and random seeds repeat names more often than seeds in a row.
- **Reproducibility:** the choice depends on the prompt, the phrase, the seed, the mode, the encoder weights and its
  patches. It does not depend on earlier runs, the order of the seeds or the contents of the cache. Another precision or another
  PyTorch or GPU version can change a close decision, and an early change alters the later entries of that pool.
- **Four and five markers differ:** from the seed 8 on, a prompt with five markers takes other pool entries than one with four,
  as described above. The node also computes larger prompts in fixed groups of 16 phrases, and the numbers of the encoder depend
  slightly on this layout. A fifth marker can therefore change the names of the other four. Within a larger prompt, adding or
  removing a marker can change names too.

## Marker syntax

- `[[phrase]]`, as many as the prompt needs. Spaces at the edges of the phrase do not belong to it.
- Write literal double brackets as `\[[` and `\]]`. This applies only while `semantic_expand` is on.
- Empty, nested or unbalanced markers give a warning and stay in the text as written.
- An inline weight group may enclose a marker: `([[a baby animal]]:1.4)`. The weight then applies to the phrase and to the
  added name.
- Brackets that come from a verified wildcard expansion never act as markers. A marker that you write around a wildcard, such as
  `[[__color__ dress]]`, works.
- With `semantic_expand` off, brackets are ordinary text and reach the encoder. The node logs a warning.

## What enters the prompt

The node adds a comma and the name behind the phrase. It inserts the token ids that the encoder generated, so the words
around the name keep their own tokens. The phrase stays open for the image model, which keeps the subject recognizable when
a name is rare.

### Unusable answers

A name normally has up to eight tokens. In about 2% of 1,264 first answers from three rich prompts, the encoder had not ended by
then. Eleven of these 25 answers were complete names that lacked only the end mark ("Rosewood-veneered ornate frame"),
others were longer descriptions, and five were sentences or lists. An empty answer, a sentence ("Oak is excluded") and template,
escape or underscore text cannot be used either.

The node repairs all of these by itself, independently of the two optional checks:

1. An unfinished answer goes on for up to eight more tokens. It is used if it ends and is a name, not a list or a remark.
2. Otherwise the node makes up to three new draws, each with its own noise.
3. Then it takes the most likely answer of the encoder, without noise.
4. Only if all of this fails, the phrase stays without a name and the node shows a warning.

A usable first answer costs nothing extra. A repaired answer depends on the same things as every other answer and is stored
like it.

In prompts with up to four markers, earlier names stay the same as before this repair existed, with two exceptions: a phrase
that is marked more than once, and the optional checks, can lead to other names after an answer that was unusable. With an
optional check, such a prompt starts at step 2.

Expansion is skipped, with the markers removed and a warning, for scheduled CLIP hooks, image inputs in the prompt, another
tokenizer, and prompts with their own chat template or embeddings.

## Report

`targets_json` contains `semantic_expansion`. `summary` holds the lines that the node displays. `entries[]` holds for each
marker the phrase, slot, answer, token ids, character spans, conditioning rows, attempts, cache use and seconds.
`initially_unusable`, `recovered` and `unexpanded` count markers, `encoder_passes` counts the encoder runs for names, and
`text_rows` gives the length of the prompt without and with the names. For each marker, `initial_failure` holds the reason of an
unusable first answer, `recovery_method` is `continued`, `new_draw` or `most_likely`, and `attempt_log` lists every attempt with its text.
The two optional checks share one attempt budget. Unusable answers do not use it up. `member_check_exhausted` flags a retained answer below the membership threshold even when duplicate checks are off. Retry flags indicate failures that triggered another draw. An exhausted check can still return a name.

`duplicate_status` is one of:

| Value | Meaning |
| --- | --- |
| `not_checked` | `expand_reject_duplicates` is off |
| `unique` | the first answer was new |
| `replaced_duplicate`, `recovered_from_unfinished` | another attempt gave a new name |
| `exhausted_kept_duplicate` | every retry failed, the repeated name is used, with a warning |
| `exhausted_kept_best_member` | both checks enabled, retries exhausted, highest-scoring usable nonduplicate retained below threshold |
| `fallback_unfinished` | no usable name, the phrase stays unexpanded |

The displayed name is the choice of the encoder. It does not confirm that the picture shows it.

## Use with other nodes

- **Semantic targets and `Krea 2 Token Guidance`:** targets match the written prompt and never the added names. Rows are
  aligned after the insertion. A written target cannot reach across the end of a marker, because the name stands there.
- **Text Box selection (`semantic_selection`):** the expansion inputs of the node stay active. A selection that reaches across
  a marker includes the name, and one that starts directly behind a marker does not.
- **Counterfactual:** `drop` and `replace` edit the target phrase and keep the added name, with the same tokens.
- **Scale-Locked and refinement stages:** the choice is made once, during encoding. All stages use the same conditioning.
- **LoRA and other encoder patches:** every patch state has its own pools. A patch that replaces its tensors or changes
  through ComfyUI's patch functions is noticed. A custom node that overwrites a patch tensor in place inside
  `torch.inference_mode()` is not. Patches that cannot be identified switch the reuse of answers off.

## Limits

- **Names are not checked.** The encoder sometimes gives an invented name, a name that does not fit the scene, or
  a kind that the image model draws only roughly. In tests with 12 prompts, about 60% of the pool entries were
  valid kinds of the phrase. The share varies from a quarter to nearly all between phrases.
- **Length:** the number of markers has no limit of its own. The reference pipeline of Krea 2 gives the image model at most
  512 text rows and cuts longer prompts. ComfyUI does not cut, and this node does not either, but it warns above 512 rows,
  because the image model may follow such a prompt less well. A name adds about six rows. A rich prompt with 25 to 30 markers has 300 to 350 rows.
- The insertion can move other parts of the picture slightly.
- A fixed phrase such as `a red apple` gains little. Use markers for open categories.
- There is no strength control. Weights on the phrase act on the phrase only.
- On ComfyUI versions with the native `Qwen2Tokenizer`, targets, weights and the row numbers of the report need a
  `krea2_semantic` that reads this tokenizer. The expansion itself works without it.

## Cost

Measured on an RTX PRO 6000 Blackwell with the FP8 encoder in ComfyUI, for prompts of about 50 words:

| Step | Time |
| --- | --- |
| Encoding without expansion, or with a known name | 0.07 s |
| One new answer | 0.2 s |
| Complete pool of eight answers | 1.5 to 2.5 s |
| New random seed, `anchored`, pool known | 0.2 s |
| New random seed, `anchored`, pool not complete | 0.2 to 1.5 s, more when the entry needs a longer part of the pool |
| New random seed, `independent_blocks` | 0.9 s on average, up to 2 s |
| First use after loading the encoder | about 1 s more |

From five markers on, the names of 16 phrases are computed together, in 0.30 to 0.35 s instead of 2.8 to 4.3 s one by one.
One prompt of 283 words with a growing number of markers, random seeds in `anchored`:

| Markers | First run | New seed | Known seed |
| --- | --- | --- | --- |
| 1 | 1.8 s | 0.2 s | 0 s |
| 4 | 3.9 s | 0.9 to 3.0 s | 0 s |
| 8 | 1.5 s | 0.3 to 1.7 s | 0 s |
| 16 | 2.8 s | 0.4 to 1.0 s | 0 s |
| 32 | 6.6 s | 0.7 to 1.9 s | 0 s |
| 51 | 10.8 s | 1.2 to 3.3 s | 0 s |

The first new seeds take longer, because they fill the pools. Up to four markers are computed one at a time, which keeps the
names of earlier versions, so four markers take longer than eight. The groups need up to 1.4 GB of memory during the run. If
the memory does not suffice, the node computes the names one by one and shows a warning.

In three rich prompts with 24 to 28 markers and 20 seeds each, 44 of 1,580 selected names were unusable at first (2.8%). All 44
were repaired. A repaired name is complete, but it can still be invented or a poor fit, like any other name.

The stored instruction needs about 8 MB of memory. A known name costs nothing more than ordinary encoding.
Every new conditioning is sampled again, as with any changed prompt.

## Recommended settings

| Goal | Settings |
| --- | --- |
| Up to eight images of one prompt | `fixed_8`, `semantic_seed` 0 with `increment` |
| Two markers | the same, seeds 0 to 63 give 64 pairs |
| Many markers | `anchored`, any seed control |
| More than eight images, or random seeds | `anchored`. With `increment` from 0 it first takes the pool and then new answers |
| Compare choices with the same composition | fixed diffusion seed, changing `semantic_seed` |
| Keep one choice | `semantic_seed` control `fixed` |

Switch on `expand_reject_duplicates` when a prompt repeats names. It can change the names of the affected pool.

A text test with 12 prompts supports these settings. An independent language model judged which names are valid, without the settings:

| Eight images of one prompt | Valid names | Different valid kinds |
| --- | --- | --- |
| Pool, seeds in a row | 64% | 4.9 |
| `fixed_8`, random seeds (computed from the pools) | 64% | 3.3 |
| `anchored`, random seeds | 72% | 4.2 |
| `independent_blocks`, random seeds | 76% | 4.6 |

The difference between `anchored` and `independent_blocks` is within the variation between prompts.

Over longer sequences, only new answers add kinds. Mean number of different valid kinds, 12 prompts, seeds in order from 0:

| Images | `fixed_8` | `independent_blocks` | `anchored` |
| --- | --- | --- | --- |
| 8 | 5.0 | 5.0 | 5.0 |
| 16 | 5.0 | 7.8 | 7.8 |
| 32 | 5.0 | 11.0 | 11.9 |
| 64 | 5.0 | not measured | 16.8 |

New kinds become rarer with every block, and the number after 64 seeds lies between 9 and 32, by prompt. Two markers take
their names independently of each other.

In 24 Turbo images of three scenes, random `anchored` seeds showed 17 and 22 different kinds in two sets of 12 images.
`fixed_8` showed 20 and the ordinary prompt 6. In one scene without a stated style, four of eight `anchored` pictures looked
drawn instead of photographic. A name can change the style of the picture, so compare a few seeds before a long series.

In 24 further images of three scenes with 24 to 28 marked phrases, all phrases were expanded at once. About 69% of the names were visible,
against 12% in images of the ordinary prompt. Every unmarked condition was met. 82% of the names were valid kinds of their phrase. 10
of 316 marked objects were missing, mostly where a name did not fit. Large objects with a clear shape follow their name best: dog
breeds, vehicles, instruments, roofs, lamps and fruit. Pens, spectacles, exact species and place names mostly do not show it. Prompts
with more than 28 markers were tested for their names only and not in images.
