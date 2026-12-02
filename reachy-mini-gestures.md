---
title: "Improving Reachy Mini's gestures"
thumbnail: /blog/assets/reachy-mini-gestures/thumbnail.png
authors:
- user: andito
---

# Improving Reachy Mini's gestures

For the past year, Reachy Mini's emotions have been a tool the LLM calls in conversation whenever it sees fit. In practice it rarely does: it plays one in less than 1% of conversation turns. That matters, because emotions are how Reachy Mini shows you it's connecting with the conversation.

So we trained our own small multilingual model to do it instead. It reads every sentence Reachy Mini says and hears, and picks a matching emotion in under 100 ms on the robot's Raspberry Pi CM4, without adding any latency to the conversation. In this post, we explain why we chose this approach and how we got there.

<figure class="image text-center">
  <div style="display:flex;justify-content:center;gap:8px;flex-wrap:wrap">
    <img src="https://huggingface.co/HuggingFaceM4/reachy-gestures/resolve/main/assets/success1.gif" alt="Reachy Mini playing the success emotion" width="180">
    <img src="https://huggingface.co/HuggingFaceM4/reachy-gestures/resolve/main/assets/downcast1.gif" alt="Reachy Mini playing the downcast emotion" width="180">
    <img src="https://huggingface.co/HuggingFaceM4/reachy-gestures/resolve/main/assets/amazed1.gif" alt="Reachy Mini playing the amazed emotion" width="180">
    <img src="https://huggingface.co/HuggingFaceM4/reachy-gestures/resolve/main/assets/welcoming2.gif" alt="Reachy Mini playing the welcoming emotion" width="180">
  </div>
  <figcaption><em>Four of the recorded emotions the model picks from: success, downcast, amazed and welcoming</em></figcaption>
</figure>

## What we built

A 118 MB model, a multilingual MiniLM text encoder fine-tuned to classify each sentence into a gesture, picks the right gesture for 95% of sentences from real conversations it has never seen, at the size and speed of the model it replaced.

<figure class="image text-center">
  <img src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/reachy-mini-gestures/architecture.png" alt="Diagram: what the robot says and what the user says both go through one MiniLM encoder, then one of two output layers, and the chosen emotion plays as the audio starts">
  <figcaption><em>How the gesture model sits in the conversation app</em></figcaption>
</figure>

Every sentence Reachy Mini says, and every turn the user finishes, goes through one small model on the robot's CPU. It picks one of about twenty recorded emotions, or none, and the emotion plays as that sentence's audio starts.

| | Phrase lookup (before) | Our model |
|---|---|---|
| Right gesture on sentences from an unseen LLM | 41% | 84% |
| Right gesture on real conversation text | 83% | 95% |
| Gestures of the opposite feeling (462 sentences) | 23 | 6 |
| Time per sentence on the robot | about 30 ms | 63 ms for a user turn, 100 ms for a robot sentence |
| Size | 118 MB | 118 MB |

Added conversation latency: none. The rest of this post is how we got there.

## The constraints

Three constraints shaped every choice that follows:

- **No added latency.** The gesture must be decided before the sentence's audio begins, and never slow the conversation.
- **Many languages.** The conversation app supports over 12 languages, so gestures must work in all of them: English, French, Chinese, Japanese, and more.
- **A tiny CPU.** Four Cortex-A72 cores already busy with audio, motors and the app.

## First try: match against example phrases

The obvious first version picked the closest of 183 hand-written example phrases, and it was right less than half the time on sentences it had never seen.

We wrote example phrases for each gesture ("Ugh, that's so annoying" for irritated, "You're useless" as something said to the robot), embedded them once with `paraphrase-multilingual-MiniLM-L12-v2`, and played the gesture of the nearest phrase when the cosine similarity cleared a cut-off. On the robot that costs about 30 ms per sentence with the int8 ONNX build.

It works for sentences that sound like the examples and fails for everything else. A sentence like "How on earth did the squirrels open the feeder again?" sits near no example, and an emotional word used neutrally ("the movie is called *Rage*") sits near the wrong one.

We also looked at bigger encoders before training anything. EmbeddingGemma was the most accurate off the shelf, but even our fastest int8 build took 130–270 ms per sentence on the robot. Newer "decision models" built for tool calling take the list of options in the input on every call, which is too slow on a CM4. So we set out to train a small model for exactly this job.

## Making the data with LLMs

No dataset maps sentences to robot gestures, so we built one: about 370k sentences in 15+ languages, 38k of them labelled by two large LLMs.

**Sentences.** gpt-oss-120b and Gemma 4 31B wrote batches of 20 sentences, each batch aimed at one gesture or one hard case in one language: negations ("I'm not angry, just tired"), emotional words used neutrally, feelings implied but never named, questions about feelings, short fillers, and lowercase speech-recognition style. The target was only a way to get variety; every sentence was labelled afterwards without it. We added 131k real sentences from permissively licensed sets (OpenAssistant, GoEmotions, BRIGHTER) so the model also sees how people actually type and talk.

**Labels.** Each sentence gets a `best` gesture plus the set of gestures that would also be fine, because many sentences honestly fit two (surprised or amazed, success or relief). We picked labellers by scoring them on 119 hand-written hard cases:

| Labeller | Hard cases right | Wrong gestures |
|---|---|---|
| Kimi-K3 | 110 / 119 | 7 |
| gpt-oss-120b | 106 / 119 | 6 |
| GLM-5.3 | 104 / 119 | 13 |
| Gemma 4 31B | 102 / 119 | 16 |

**The surprise: the labels are noisy.** gpt-oss and Kimi-K3 agree on only 78% of sentences, mostly on whether a sentence deserves any gesture at all. That ceiling showed up everywhere later, so we kept only the sentences both labellers accept, with the intersection of their acceptable sets.

**Tests we never trained on.**

- **GLM test (462):** sentences written by GLM-5.3, a model we never used for training data, kept where two labellers agree.
- **Real text (411):** held-out OpenAssistant, GoEmotions and BRIGHTER sentences, 78% neutral, like a real conversation.
- **Hard cases (119):** written by hand.

As a sanity check, Kimi-K3 agrees with the frozen test labels on 92% of the GLM test and 97% of the real text.

## Training a small model, and what actually helped

The final model doubles the lookup's accuracy on unseen sentences (41% to 84%) at the same size and speed, and most of the gain came from data, not from bigger models.

<figure class="image text-center">
  <img src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/reachy-mini-gestures/training-runs.png" alt="Waterfall chart: GLM test accuracy rises from 41.3% for the phrase lookup to 83.5% for the shipped model, with the largest step from fine-tuning MiniLM on LLM labels">
  <figcaption><em>Gesture-model training runs, GLM-written test set (462 sentences)</em></figcaption>
</figure>

The biggest jump was training on LLM labels at all; after distillation, the largest gains came from more and cleaner data, not bigger teachers.

**The model.** We kept the exact network the robot already ran, MiniLM-L12 multilingual, and fine-tuned all of it with two small output layers on top: one for what the robot says (22 gestures + none) and one for what it hears (15 + none). The loss rewards probability on any acceptable gesture, with a smaller pull towards the labellers' first choice. All training ran on Hugging Face Jobs (A100 and H200).

**Distillation.** A big encoder is first fine-tuned on the labels, then labels every unlabelled sentence with probabilities. MiniLM learns to copy those probabilities. That lets 38k LLM labels teach from 370k sentences.

**Bigger teachers did not make better students.** We tried seven teachers; here are five. They got much better, while MiniLM barely moved:

| Teacher | Size | Teacher on GLM test | MiniLM student on GLM test |
|---|---|---|---|
| Qwen3-Embedding-8B | 8B | 91% | 80% |
| Qwen3-Embedding-4B | 4B | 89% | 78% |
| multilingual-e5-large | 560M | 84% | 79% |
| bge-m3 | 568M | 84% | 78% |
| EmbeddingGemma | 300M | 74% | 72% |

Students trained on the same data and labels for each comparison. Our reading: MiniLM's 118M parameters are mostly its 250k-word vocabulary, and the transformer itself is only about 21M, so it hits its own ceiling.

**What did move the student:**

1. **Cleaner labels** (both labellers agree): +3 points.
2. **More unlabelled sentences** for the teacher to label, aimed at the student's weak spots (irritation, implied feelings, resignation, relief, short neutral turns): +4 points from 230k to 370k sentences.
3. **Longer and softer distillation** (15 epochs, temperature 2–4): +1–2 points, and with more data, scores kept rising past epoch 10.

What did not: e5-small as the student (same size, but it lost 4 points when quantized to 8-bit), and splitting long turns into sentences.

The pick, by validation score: MiniLM distilled from the 8B teacher at temperature 4.

## Fitting it on the robot

On the CM4 the model decides in 63 ms for a typical user turn and 100 ms for a robot sentence, and conversation latency did not change at all.

The model ships as a 118 MB int8 ONNX file and runs on one CPU thread, off the app's event loop. It keeps the base model's SentencePiece tokenizer, so the app needed no new runtime besides `sentencepiece`; token ids match the training tokenizer on all 992 test sentences. Cost grows with length, and a rare 64-token turn takes about 250 ms.

<figure class="image text-center">
  <img src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/reachy-mini-gestures/robot-latency.png" alt="Scatter plot of 117 gesture decisions on the robot: time grows by about 3.7 ms per token, and 88 decisions take under 100 ms">
  <figcaption><em>One conversation on a wireless Reachy Mini: one thread on a Raspberry Pi CM4, while audio and motors run</em></figcaption>
</figure>

With gestures on, the first robot audio still arrives 141 ms (median) after the user's transcript, the same 141 ms we measured over 87 turns before gestures existed. A gesture for something the user said starts about 0.08 s after their transcript arrives; a gesture for a robot sentence is ready about 0.15 s after its text arrives, which is when its audio starts playing.

**One trap: the load cut the greeting.** Loading takes 3.8 s, and the robot's greeting kept stuttering. Measuring how long other Python threads were frozen during each step found the culprit: creating the ONNX session holds Python's interpreter lock for up to 800 ms, freezing the thread that feeds the speaker. Matching itself stalls other threads for only 9 ms. The fix was to load the model only after the first reply has finished playing, plus half a second; the greeting has played cleanly since.

**Download once, never block the conversation.** The app fetches the model from the Hub the first time gestures are on, pinned to one revision, and keeps it in the Hugging Face cache, so later starts load it from disk even offline. If the download fails, the app logs it and the conversation carries on without gestures.

## What only showed up on the robot

An hour of real conversation in Spanish found three bugs that no offline test could have, and all three were about timing, not the model.

1. **The robot never gestured on its own sentences.** The backend sends the robot's reply text a few milliseconds after the user's transcript, while the model is still deciding on the user's turn (about 50 ms). The code dropped any sentence that arrived while a decision was running, and since replies often arrive as one chunk, nothing was left. The fix queues the reply's decision behind the user's.
2. **The fix for that broke everything after a dance.** A tool call cancels the pending gesture, and every later decision waited on that cancelled one and died silently. A counter of cancellations replaced the chain: a decision made before the last cancel plays nothing, and the next one runs.
3. **Long turns lost their point.** The model reads at most 64 tokens, and it read the first ones. People tend to land on the feeling at the end ("…tenía un mate en cinco y me asusté y jugué mal"), so it now reads the last 64.

We also tested splitting a turn into sentences and keeping the most confident one, the way the old lookup worked. It was clearly worse, because a sentence read alone loses its context ("I'm not angry." + "Just tired."):

| Multi-sentence turns, GLM test | Accuracy | Opposite-feeling gestures |
|---|---|---|
| Whole turn | 82.4% | 2 |
| Each sentence, most confident | 65.7% | 15 |

Over the session the model made 90 decisions and played 41 gestures. The visible misses form a pattern worth the next training round: irritation read into teasing and into the robot's own mock-impatience jokes ("no tengo paciencia programada!"), and confident gestures on garbled transcripts.

**Frozen mid-gesture.** Later sessions showed a quieter problem. When the person starts talking, the robot stops its gesture and holds still, so the microphone hears them cleanly. With gestures, "holds still" often meant holding a pose from the middle of a move, head tilted or looking down, for as long as the person spoke. Now, while it listens with nothing playing, the head, antennas and body glide back to rest on a smooth minimum-jerk curve. The glide is slow on purpose, about 8° per second for the head, so it takes 1–4 s depending on how far it has to go. On the robot, the microphone picked up about as much motor noise during this glide as when holding still, and far less than with a faster return.

## How expressive should a robot be?

People who tried it disagreed on how much it should gesture, so expressiveness is now a setting with four levels, from gesturing only on clearly emotional sentences to gesturing on every reply.

**The obvious knob didn't move.** One colleague wanted a livelier robot, so we lowered the probability cut-off. Below 0.3 it changed almost nothing: on a neutral sentence the model puts nearly all its probability on "no gesture", and the cut-off never comes into play. We changed what the cut-off applies to: the best gesture's own probability, even when "no gesture" is likelier. At the new default of 0.4 it makes the same decision as before on all but 5 of 992 test sentences, and now it works in both directions.

| Level | Cut-off | Real text: with a gesture | Real text: right | GLM test: with a gesture | GLM test: right | Opposite-feeling gestures (462) |
|---|---|---|---|---|---|---|
| When necessary | 0.8 | 21% | 93.7% | 51% | 74.2% | 0 |
| When sure (default) | 0.4 | 22% | 93.9% | 68% | 83.5% | 5 |
| Even when unsure | 0.05 | 27% | 91.7% | 74% | 82.9% | 7 |

**A gesture on every reply needs a different rule.** The model is decisive: even at 0.05, only 27% of real conversation gets a gesture, because most of it is neutral. Going lower doesn't help. On neutral sentences the model's pick is close to random, and about 30% of them would get a negative gesture, like looking frightened while giving the weather. So the **Every sentence** level trusts the model down to 0.05 and fills the robot's other replies with a calm nod or a thinking look. It never adds one to what the user says, and skips it when the robot already reacted to the user's turn. When both the user's turn and the reply call for a gesture, the reply's plays right after the reaction instead of being dropped. In a 13-turn chat on the robot that switched between levels, every gesture played or was skipped as its level said.

## What we'd tell someone doing this next

Spend on data before model size, test on the device early, and measure what you suspect before fixing it.

- **Data beat model size.** Two labellers agreeing, and more sentences aimed at the student's weak spots, did more than an 8B teacher.
- **Measure two labellers before trusting one.** Strong LLMs agree on only 78% of gesture labels; that is your ceiling until you clean it.
- **The device finds a different class of bug.** Every robot-only bug was about timing between threads, not about the model.
- **Measure, then fix.** The greeting stutter looked like a model problem; timing each loading step showed it was a lock that froze the audio thread.
- **Check that a setting moves something.** Our first expressiveness knob turned a cut-off the model almost never came near.

Gestures are on by default in the conversation app since [v1.3.0](https://github.com/pollen-robotics/reachy_mini_conversation_app/releases/tag/v1.3.0). A **Gestures while talking** switch in the app's settings turns them off or on without a restart, and an **Expressiveness** setting under it picks one of the four levels. In the `.env`, `GESTURES_ENABLED=false` and `GESTURES_LEVEL` do the same. Next on the list: a training round for jokes and teasing, and no gesture on garbled transcripts.

## Everything is open

The model, the data it learned from and the code that trained it are all on the Hugging Face Hub, so you can use the model in your own robot app or retrain it with your own gestures.

- [**HuggingFaceM4/reachy-gestures**](https://huggingface.co/HuggingFaceM4/reachy-gestures): the model, with animations of its gestures and a few lines of code to run it.
- [**HuggingFaceM4/reachy-gestures-data**](https://huggingface.co/datasets/HuggingFaceM4/reachy-gestures-data): the 38k labelled sentences, the 330k unlabelled ones, every script from generating sentences to exporting the int8 model, and step-by-step instructions to reproduce the shipped model on Hugging Face Jobs.
- [**HuggingFaceM4/reachy-gestures-teacher**](https://huggingface.co/HuggingFaceM4/reachy-gestures-teacher): the fine-tuned Qwen3-Embedding-8B teacher it was distilled from.
- [**The conversation app change**](https://github.com/pollen-robotics/reachy_mini_conversation_app/pull/614): how the app plays the gestures, the settings switch, the expressiveness levels, and the glide back to rest. It shipped in [v1.3.0](https://github.com/pollen-robotics/reachy_mini_conversation_app/releases/tag/v1.3.0).
