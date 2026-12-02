---
title: "Reachy Mini comes alive: teaching Reachy empathy"
thumbnail: /blog/assets/reachy-mini-gestures/thumbnail.png
authors:
- user: andito
---

# Reachy Mini comes alive: teaching Reachy empathy

For the past year, Reachy Mini has had a library of recorded emotions, exposed as a tool the conversation LLM could call whenever it saw fit. In practice, it almost never bothered. Across real conversations, the LLM triggered an emotion on fewer than 1% of turns, leaving the robot sitting mostly still while talking to you.

Half the fun of talking to a physical robot is watching it react: perking up at good news, looking sheepish when something goes wrong, or tilting its head in surprise. Rather than hoping the LLM remembers to call a tool, we trained a small multilingual classifier to handle gestures automatically. It runs directly on Reachy Mini's Raspberry Pi CM4, reads every sentence the robot says and every turn it hears, and picks a matching emotion (or skips it) in under 100 ms without adding any latency to the conversation.

<figure class="image text-center">
  <div style="display:flex;justify-content:center;gap:8px;flex-wrap:wrap">
    <img src="https://huggingface.co/HuggingFaceM4/reachy-gestures/resolve/main/assets/success1.gif" alt="Reachy Mini playing the success emotion" width="180">
    <img src="https://huggingface.co/HuggingFaceM4/reachy-gestures/resolve/main/assets/downcast1.gif" alt="Reachy Mini playing the downcast emotion" width="180">
    <img src="https://huggingface.co/HuggingFaceM4/reachy-gestures/resolve/main/assets/amazed1.gif" alt="Reachy Mini playing the amazed emotion" width="180">
    <img src="https://huggingface.co/HuggingFaceM4/reachy-gestures/resolve/main/assets/welcoming2.gif" alt="Reachy Mini playing the welcoming emotion" width="180">
  </div>
  <figcaption><em>Four of the recorded emotions the model picks from: success, downcast, amazed, and welcoming.</em></figcaption>
</figure>

## How it works

We had three hard constraints to design around. Gestures have to be chosen before a sentence's audio starts so they never slow down a reply; they need to work across the 12+ languages the conversation app supports (English, French, Spanish, Chinese, Japanese, and more); and everything has to run on the robot's four Cortex-A72 cores, which are already busy handling audio, motors, and the app itself.

Our solution is a 118 MB int8 ONNX model built by fine-tuning a multilingual MiniLM encoder (`paraphrase-multilingual-MiniLM-L12-v2`). Every sentence Reachy Mini is about to say, and every turn the user finishes speaking, goes through the same encoder on one CPU thread. On top sit two linear output layers: one for what the robot says (22 emotions plus `none`) and one for what it hears (15 emotions plus `none`).

<figure class="image text-center">
  <img src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/reachy-mini-gestures/architecture.png" alt="Diagram: what the robot says and what the user says both go through one MiniLM encoder, then one of two output layers, and the chosen emotion plays as the audio starts">
  <figcaption><em>How the gesture model fits into the conversation app.</em></figcaption>
</figure>

Splitting the outputs into two heads matters because the right gesture depends on who is speaking. If you tell Reachy Mini *"You're amazing, great work!"*, it reacts with gratitude (`grateful1`); if the robot says that to you, it should celebrate instead. Likewise, when you say *"I'm super nervous about my interview"*, the robot shouldn't look frightened — it plays a calming gesture (`calming1`). Several moves (a firm yes or no, looking uncertain, acting resigned) also only make sense for the robot's own replies, so they only exist on the robot-speech head.

Here is how the trained model compares to our first prototype, which matched each sentence against hand-written example phrases (more on that next):

| | Phrase lookup (first prototype) | Trained model |
|---|---|---|
| Right gesture on sentences from an unseen LLM | 41% | 84% |
| Right gesture on real conversation text | 83% | 95% |
| Opposite-feeling gestures (462 sentences) | 23 | 6 |
| Time per sentence on the robot | ~30 ms | 63 ms (user turn), 100 ms (robot sentence) |
| Size | 118 MB | 118 MB |

Conversation latency stays untouched, and the shipped model takes up the exact same footprint as the prototype it replaced.

## First try: matching against example phrases

Before training anything, we tried the simplest approach we could think of: write example phrases for each gesture (*"Ugh, that's so annoying"* for irritated, *"You're useless"* for something said to the robot), embed all 183 of them once with `paraphrase-multilingual-MiniLM-L12-v2`, and play the gesture of the nearest phrase whenever cosine similarity cleared a cut-off. Running the int8 ONNX build on the robot cost about 30 ms per sentence.

That worked well for sentences that sounded like our examples and fell apart everywhere else. A line like *"How on earth did the squirrels open the feeder again?"* didn't land near any example phrase, while neutral sentences containing an emotional word (like *"the movie is called Rage"*) latched onto the wrong gesture. On sentences written by an LLM the lookup had never seen, it picked an acceptable gesture only 41% of the time and chose an opposite-feeling gesture 23 times out of 462.

We also checked whether a stronger off-the-shelf encoder could solve it without training. EmbeddingGemma was the most accurate zero-shot option we tried, but even our fastest int8 export took 130–270 ms per sentence on the CM4. Newer decision models built for tool calling were too heavy as well, since they have to process the full list of candidate gestures in the prompt on every call. Keeping the tiny MiniLM backbone and training it specifically for this task turned out to be the cleanest path.

## Building the dataset with LLMs

No public dataset maps everyday sentences to Reachy Mini's recorded emotions, so we created one: roughly 370,000 sentences across more than 15 languages, with 38,000 of them labelled by two large LLMs.

To cover a wide range of phrasing, we prompted `gpt-oss-120b` and `Gemma 4 31B` to write batches of 20 sentences at a time, each batch aimed at one gesture or one specific edge case in a chosen language. We pushed for negations (*"I'm not angry, just tired"*), emotional words used neutrally, feelings that are implied without being named, questions about feelings, short fillers, and lowercase speech-recognition style text. That target gesture was only used to steer diversity during generation; every sentence was labelled blind afterward without seeing it. We also added 131,000 real sentences from permissively licensed datasets (OpenAssistant, GoEmotions, and BRIGHTER) so the model wasn't learning solely from synthetic text.

Many sentences honestly fit more than one emotion (`surprised` or `amazed`, `success` or `relief`), so each labelled row stores both a `best` gesture and a set of other acceptable ones. To decide which LLMs to use as labellers, we scored four candidates on 119 hand-written hard cases:

| Labeller | Hard cases right | Wrong gestures |
|---|---|---|
| Kimi-K3 | 110 / 119 | 7 |
| gpt-oss-120b | 106 / 119 | 6 |
| GLM-5.3 | 104 / 119 | 13 |
| Gemma 4 31B | 102 / 119 | 16 |

Having our top two labellers (`gpt-oss-120b` and `Kimi-K3`) independently label the same 38,000 sentences surfaced a real surprise: they only agreed on 78% of them. Most disagreements came down to whether a mildly emotional sentence deserved a gesture at all. That label noise showed up as a hard ceiling in early runs, so for our clean label set (~30,000 sentences) we kept only the examples where both labellers agreed, taking the intersection of their acceptable gestures.

To measure progress without fooling ourselves, we froze three held-out test sets that never entered training:

- **GLM test (462 sentences):** written by `GLM-5.3`, a model that generated none of our training data, kept where two labellers agreed.
- **Real text (411 sentences):** held-out lines from OpenAssistant, GoEmotions, and BRIGHTER. About 78% are neutral, much like a real conversation, and they span over 20 languages.
- **Hard cases (119 sentences):** the hand-written traps covering negation, implied feelings, neutral questions, and multilingual edge cases.

As a sanity check on the frozen labels themselves, `Kimi-K3` agrees with them on 92% of the GLM test set and 97% of the real-text set.

## Training and distilling into MiniLM

We took the same `paraphrase-multilingual-MiniLM-L12-v2` network the robot already ran, placed our two linear heads on top, and fine-tuned the entire model on Hugging Face Jobs (A100 and H200 GPUs). The loss rewards probability placed on any acceptable gesture in the label set, with a smaller pull toward the labellers' first choice.

<figure class="image text-center">
  <img src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/reachy-mini-gestures/training-runs.png" alt="Waterfall chart: GLM test accuracy rises from 41.3% for the phrase lookup to 83.5% for the shipped model, with the largest step from fine-tuning MiniLM on LLM labels">
  <figcaption><em>Training progression on the GLM-written test set (462 sentences).</em></figcaption>
</figure>

Fine-tuning MiniLM directly on the LLM labels gave the largest jump of the whole project, pushing GLM-test accuracy from 41.3% to 67.5%. From there, we used distillation to take advantage of the remaining 330,000 unlabelled sentences: we fine-tuned a larger encoder on the clean agreed labels, ran it over the full 370,000-sentence pool to generate soft probability targets, and trained MiniLM to copy those distributions. That added another 6.1 points right away.

At that point we expected bigger teachers to keep pulling the student upward. We tried seven teachers in total (five are listed below, each distilling into MiniLM on the exact same data and labels). The teachers themselves got much stronger as they scaled, while MiniLM barely budged:

| Teacher | Size | Teacher on GLM test | MiniLM student on GLM test |
|---|---|---|---|
| Qwen3-Embedding-8B | 8B | 91% | 80% |
| Qwen3-Embedding-4B | 4B | 89% | 78% |
| multilingual-e5-large | 560M | 84% | 79% |
| bge-m3 | 568M | 84% | 78% |
| EmbeddingGemma | 300M | 74% | 72% |

Most of MiniLM's 118M parameters sit in its 250k-word multilingual embedding table; the transformer itself is only about 21M parameters, so the student hits its own capacity limit well before an 8B teacher runs out of signal.

What did keep lifting MiniLM was better data and a gentler distillation schedule:

- **Cleaner labels:** filtering for agreement between both labellers added about 3 points in controlled runs (+1.1 points on top of the preceding step in the waterfall above).
- **More unlabelled data aimed at weak spots:** expanding the distillation pool from 230k to 370k sentences, weighted toward categories where MiniLM struggled (irritation, implied feelings, resignation, relief, and short neutral turns), added roughly 4 points.
- **Longer, softer distillation:** running for 15 epochs at temperature 2–4 added another 1–2 points, and with the larger pool, validation scores kept climbing past epoch 10.

Two things we tried didn't make the cut. Swapping the student to `e5-small` (same footprint) lost 4 points once quantized to int8, and splitting multi-sentence turns into individual sentences hurt badly, as we found when testing on real conversations.

You might notice the small `-0.5` red step at the end of the waterfall chart. Among our top runs, we chose MiniLM distilled from `Qwen3-Embedding-8B` at temperature 4 because it had the highest validation score and made the fewest opposite-feeling mistakes, even though it landed half a point lower on the GLM test set.

## Fitting it on the robot

On Reachy Mini, the model ships as a 118 MB int8 ONNX file and runs on one CPU thread, off the app's event loop. Because we kept MiniLM's original SentencePiece tokenizer, the app needed no extra runtime beyond `sentencepiece` and ONNX Runtime, and we verified that its token IDs match the training tokenizer on all 992 test sentences.

Runtime scales linearly with input length at roughly 3.7 ms per token. In a live conversation on a wireless Reachy Mini while audio and motors were active, a typical user turn took 63 ms and a robot sentence took 100 ms, with 88 of 117 decisions finishing in under 100 ms. A rare 64-token turn takes around 250 ms.

<figure class="image text-center">
  <img src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/reachy-mini-gestures/robot-latency.png" alt="Scatter plot of 117 gesture decisions on the robot: time grows by about 3.7 ms per token, and 88 decisions take under 100 ms">
  <figcaption><em>Live latency across one conversation on a wireless Reachy Mini (one CM4 thread while audio and motors run).</em></figcaption>
</figure>

None of this slowed down the conversation. With gestures turned on, median time from the user's transcript to the robot's first audio stayed at 141 ms, identical to the 141 ms we measured over 87 turns before gestures existed. Reactions to the user start about 0.08 s after their transcript arrives, and gestures for the robot's replies are ready around 0.15 s after the reply text arrives, right as the audio begins playing.

One deployment bug caught us off guard. Loading the model takes 3.8 seconds, and Reachy Mini's opening greeting kept stuttering. It looked like CPU contention at first, so we timed how long other Python threads stalled during each step of initialization. Creating the ONNX Runtime session turned out to hold Python's GIL for up to 800 ms, freezing the thread feeding the speaker (whereas running inference stalls other threads for only 9 ms). Deferring model loading until half a second after the greeting finishes playing solved it completely.

The first time gestures are enabled, the app downloads the model from the Hub pinned to a specific revision and stores it in the local Hugging Face cache, so later startups load from disk even offline. If the download fails, the app logs a warning and the conversation carries on without gestures.

## What only showed up on the robot

Offline benchmarks looked solid, so we sat down for an hour-long chat in Spanish on a wireless Reachy Mini. Within minutes we hit three pipeline and timing bugs that no offline test would have uncovered:

1. **The robot stopped gesturing on its own sentences.** The backend sends the robot's reply text just a few milliseconds after the user's transcript arrives, while the classifier is still taking ~50 ms to score the user's turn. Our first version dropped any incoming sentence if inference was already running, and since replies often arrive as one chunk, nothing was left for the robot to react to. Queueing the reply decision behind the user's turn fixed it.
2. **That queue broke everything after a dance.** Tool calls like dances cancel any pending gesture. With our new chained queue, every later gesture decision waited on that cancelled task and died silently. Replacing the chain with a simple cancellation counter solved it: any decision started before the latest cancellation plays nothing, and the next turn runs normally.
3. **Long turns lost their punchline.** The model reads at most 64 tokens, and we originally kept the *first* 64. In real speech, people usually land on the emotional point at the end (*"…tenía un mate en cinco y me asusté y jugué mal"* — "…I had mate in five, got scared, and played badly"). Switching to the *last* 64 tokens fixed it.

We also tested splitting multi-sentence turns into individual sentences and keeping the most confident prediction, the way the phrase lookup used to work. That turned out to be much worse, because reading *"I'm not angry."* and *"Just tired."* separately drops the context that ties them together:

| Multi-sentence turns (GLM test) | Accuracy | Opposite-feeling gestures |
|---|---|---|
| Whole turn | 82.4% | 2 |
| Each sentence, most confident | 65.7% | 15 |

Over that Spanish session, the model made 90 decisions and played 41 gestures. The visible misses fell into a clear pattern for the next training round: reading irritation into friendly teasing and the robot's own mock-impatience jokes (*"no tengo paciencia programada!"*), and triggering confident gestures on garbled transcripts.

Later sessions revealed one more physical snag. Whenever you start speaking, Reachy Mini stops its current gesture and holds still so motor noise doesn't drown out your voice on the microphone. Once the robot was gesturing regularly, "holding still" often meant freezing mid-pose, head tilted or looking down, for as long as you kept talking. Now, whenever the robot is listening with nothing playing, its head, antennas, and body glide back to rest on a slow minimum-jerk curve. The head moves at about 8° per second, taking 1–4 seconds depending on how far it has to travel. On the robot, the microphone picks up about as much motor noise during that slow glide as when holding completely still, and far less than with a faster return.

## How expressive should a robot be?

Once people started trying the robot, nobody agreed on how often it should move. Some preferred subtle reactions reserved for strong emotions; others wanted Reachy Mini animated on every reply. So we turned expressiveness into a setting with four levels.

Getting that setting to actually do something took a small detour. When a colleague asked for a livelier robot, we first tried lowering the confidence cut-off on the winning class. Below 0.3, almost nothing happened: on a neutral sentence, the model puts almost all of its probability on `none`, so `none` still wins and the cut-off never comes into play. Instead, we switched the cut-off to apply directly to the best gesture's own probability, allowing a gesture to play even when `none` is still likelier. At the new default of 0.4, it makes the exact same call as before on all but 5 of our 992 test sentences (bringing opposite-feeling mistakes on the GLM test from 6 down to 5), and now the knob works smoothly in both directions:

| Level | Cut-off | Real text: with a gesture | Real text: right | GLM test: with a gesture | GLM test: right | Opposite-feeling gestures (462) |
|---|---|---|---|---|---|---|
| When necessary | 0.8 | 21% | 93.7% | 51% | 74.2% | 0 |
| When sure (default) | 0.4 | 22% | 93.9% | 68% | 83.5% | 5 |
| Even when unsure | 0.05 | 27% | 91.7% | 74% | 82.9% | 7 |

Even at 0.05, though, only 27% of real conversation sentences get a gesture, because most everyday speech is neutral and the model is fairly decisive about it. Lowering the threshold further doesn't help: on genuinely neutral lines, the top non-`none` gesture is close to random, and about 30% of the time it picks something negative, like looking frightened while giving the weather.

So the fourth level, **Every sentence**, uses a different rule. It trusts the model down to 0.05 and fills the robot's remaining replies with a calm nod or a thinking look instead. It never adds those calm moves to what the user says, and it skips them when the robot already reacted to the user's turn. When both the user's turn and the robot's reply call for a gesture, the reply's plays right after the reaction instead of being dropped. In a 13-turn chat on the robot switching across all four levels, every gesture played or stayed quiet as expected.

## Try it out

Speech-driven gestures are on by default in the conversation app starting in [v1.3.0](https://github.com/pollen-robotics/reachy_mini_conversation_app/releases/tag/v1.3.0). A **Gestures while talking** switch in the app's settings toggles them without a restart, and an **Expressiveness** setting underneath picks any of the four levels (in `.env`, `GESTURES_ENABLED=false` and `GESTURES_LEVEL` do the same). Next on our list is a training round focused on jokes and teasing, plus staying still on garbled transcripts.

Everything behind this work is open on the Hub and GitHub, so you can drop the model into your own robot app or retrain it on your own set of emotions:

- [**HuggingFaceM4/reachy-gestures**](https://huggingface.co/HuggingFaceM4/reachy-gestures): the int8 ONNX model, animations of its gestures, and a short Python snippet to run it.
- [**HuggingFaceM4/reachy-gestures-data**](https://huggingface.co/datasets/HuggingFaceM4/reachy-gestures-data): the 38k labelled sentences, the 330k unlabelled pool, every script from generating sentences to exporting the int8 model, and step-by-step instructions to reproduce the shipped model on Hugging Face Jobs.
- [**HuggingFaceM4/reachy-gestures-teacher**](https://huggingface.co/HuggingFaceM4/reachy-gestures-teacher): the fine-tuned `Qwen3-Embedding-8B` teacher it was distilled from.
- [**pollen-robotics/reachy_mini_conversation_app#614**](https://github.com/pollen-robotics/reachy_mini_conversation_app/pull/614): the app integration — gesture playback, the settings toggle, expressiveness levels, and the glide back to rest, shipped in [v1.3.0](https://github.com/pollen-robotics/reachy_mini_conversation_app/releases/tag/v1.3.0).
