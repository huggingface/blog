---
title: "Phonon gets smaller: open-sourcing three Text-to-Speech models from 12 MB to 22 MB"
thumbnail: /blog/assets/phonon-small/thumbnail.png
authors:
- user: olesiagradium
  guest: true
  org: gradium
- user: davencyw
  guest: true
  org: gradium
- user: lmz
  guest: true
  org: gradium
- user: bezzam
- user: eustlb
- user: andito
---

# Phonon gets smaller: open-sourcing three Text-to-Speech models from 12 MB to 22 MB

<iframe src="https://gradium-phonon-blog-figures.static.hf.space/small-elo-size.html" width="100%" height="480" frameborder="0" scrolling="no" title="Naturalness Elo against model size"></iframe>

On October 20, we released Gradium Phonon, open-source text-to-speech that runs with no server and no network. Many of you told us [31M parameters](https://huggingface.co/gradium/phonon-31m-en) is still too much for microcontrollers, wearables, toys, cars, browsers and older phones. Today we open-source three much smaller English models, down to an 11.5 MB download, more than 5x smaller.

- [**Phonon 4.5M**](https://huggingface.co/gradium/phonon-4.5m-en-9voices) with 9 built-in voices, embedded in the weights.
- [**Phonon 6.8M**](https://huggingface.co/gradium/phonon-6.8m-en) with any custom cloned and generated voices.
- [**Phonon 13M**](https://huggingface.co/gradium/phonon-13m-en) with any custom cloned and generated voices.

You can design custom voices from a text description or clone one from a short recording in [Gradium Studio](https://studio.gradium.ai/), then download it for Phonon. **No other model this small lets you choose your own voice with that much flexibility** (as far as we know).

Smaller, and better: on our [hard sentences](https://huggingface.co/datasets/gradium/tts-hard-sentences-202610) (numbers, dates, currencies, names), Phonon 13M makes fewer errors than the October Phonon 31M (1.83% vs 2.08% word error rate), and it sounds more natural too: in our blind listening test, listeners preferred it over the 31M model in 89 of 152 head-to-head comparisons (Elo 1563 vs 1512).

**A much smaller codec.** Each model generates speech with its main network, then a codec decoder turns that output into the audio you hear. The model names count only the main network. The codec shrank too: from 10.3M parameters in the October release to 2.7M today, almost 4x smaller, and all three models use a decoder of that size (Phonon 6.8M and 13M share [this one](https://huggingface.co/gradium/phonon-mimi-77f27d6a)). This is a big part of why the downloads are so small: the full Phonon 4.5M is 7.2M parameters, codec included.

All models are open-weight and available on the [Hugging Face Hub](https://huggingface.co/collections/gradium/phonon).

<video controls playsinline preload="metadata" width="100%" src="https://huggingface.co/datasets/gradium/phonon-blog-assets/resolve/main/phonon-small/phonon-small-hero.mp4"></video>

| Model | Language | Voices | Model size MB with codec included |
| --- | --- | --- | --- |
| [Phonon 4.5M 9 voices](https://huggingface.co/gradium/phonon-4.5m-en-9voices) | English | 9 built-in voices | 11.5 (q8), 21.9 (full precision) |
| [Phonon 6.8M](https://huggingface.co/gradium/phonon-6.8m-en) | English | Built-in voice, or any voice designed or cloned in Gradium Studio (Download for Phonon) | 14.6 (q8), 26.2 (full precision) |
| [Phonon 13M](https://huggingface.co/gradium/phonon-13m-en) | English | same as Phonon 6.8M | 22.1 (q8), 39.3 (full precision) |

<iframe
  src="https://andito-phonon-webgpu.static.hf.space/?embed=1"
  title="Try Phonon text to speech"
  width="100%" height="390"
  style="border:0" loading="lazy" allow="autoplay">
</iframe>

## How the small models compare

**Naturalness**

<iframe src="https://gradium-phonon-blog-figures.static.hf.space/small-elo.html" width="100%" height="440" frameborder="0" scrolling="no" title="Elo from the blind listening test, with 95% intervals"></iframe>

*Method: blind pairwise listening tests, December 2026, where every model meets every other: the three new models, Phonon 31M (released), [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) (82M) and [Magpie](https://huggingface.co/nvidia/magpie_tts_multilingual_357m) (357M). 2,851 votes in total, 60 to 160 per pair, 20 English sentences; Phonon models in 9 voices, Kokoro and Magpie in their own voices matched by gender. Elo: Bradley-Terry fit, 1500 = average.*

**Accuracy**

<iframe src="https://gradium-phonon-blog-figures.static.hf.space/small-accuracy.html" width="100%" height="400" frameborder="0" scrolling="no" title="LLM-judged word error rate, hard sentences and Seed-TTS"></iframe>

*LLM-judged word error rate, lower is better. Hard sentences: numbers, dates, currencies, abbreviations and names, published on Hugging Face as [gradium/tts-hard-sentences-202610](https://huggingface.co/datasets/gradium/tts-hard-sentences-202610). [Seed-TTS](https://github.com/BytedanceSpeech/seed-tts-eval): the English test set. Each model reads in its default voice. Measured December 2026.*

## Audio samples

<table>
  <tr><th>Phonon</th><th>Kokoro</th></tr>
  <tr><td colspan="2"><strong>Phonon 4.5M 9 voices vs Kokoro</strong>: "Could you tell me where the nearest pharmacy is, please?" (voice Russell)</td></tr>
  <tr><td><audio controls style="width:100%" preload="none" src="https://huggingface.co/datasets/gradium/phonon-blog-assets/resolve/main/phonon-small/phonon-4.5m-vs-kokoro-final_phonon.mp3"></audio></td><td><audio controls style="width:100%" preload="none" src="https://huggingface.co/datasets/gradium/phonon-blog-assets/resolve/main/phonon-small/phonon-4.5m-vs-kokoro-final_kokoro.mp3"></audio></td></tr>
  <tr><td colspan="2"><strong>Phonon 6.8M vs Kokoro</strong>: "You're right to be annoyed, that's the third window we've missed. No vague estimate this time." (voice Toby)</td></tr>
  <tr><td><audio controls style="width:100%" preload="none" src="https://huggingface.co/datasets/gradium/phonon-blog-assets/resolve/main/phonon-small/phonon-6.8m-vs-kokoro-final_phonon.mp3"></audio></td><td><audio controls style="width:100%" preload="none" src="https://huggingface.co/datasets/gradium/phonon-blog-assets/resolve/main/phonon-small/phonon-6.8m-vs-kokoro-final_kokoro.mp3"></audio></td></tr>
  <tr><td colspan="2"><strong>Phonon 13M vs Kokoro</strong>: "I'm sorry, the claim was denied. Let me take a look at it myself before you do anything." (voice Reuben)</td></tr>
  <tr><td><audio controls style="width:100%" preload="none" src="https://huggingface.co/datasets/gradium/phonon-blog-assets/resolve/main/phonon-small/phonon-13m-vs-kokoro-final_phonon.mp3"></audio></td><td><audio controls style="width:100%" preload="none" src="https://huggingface.co/datasets/gradium/phonon-blog-assets/resolve/main/phonon-small/phonon-13m-vs-kokoro-final_kokoro.mp3"></audio></td></tr>
</table>

**The 9 built-in voices of Phonon 4.5M 9 voices**: one sample per voice, each its clearest win in the blind listening test.

| Voice | Text | Listen |
| --- | --- | --- |
| Harper | "Watch out, the floor is still wet!" | <audio controls preload="none" src="https://huggingface.co/datasets/gradium/phonon-blog-assets/resolve/main/phonon-small/phonon-4.5m-voice-harper.mp3"></audio> |
| Brooklyn | "I got the job! I start on Monday, and I can't stop smiling." | <audio controls preload="none" src="https://huggingface.co/datasets/gradium/phonon-blog-assets/resolve/main/phonon-small/phonon-4.5m-voice-brooklyn.mp3"></audio> |
| Tilly | "Are you sure you want to cancel your subscription before the end of the month?" | <audio controls preload="none" src="https://huggingface.co/datasets/gradium/phonon-blog-assets/resolve/main/phonon-small/phonon-4.5m-voice-tilly.mp3"></audio> |
| Marlowe | "Take a breath, I'm right here. I'll approve it myself so you can pick it up today." | <audio controls preload="none" src="https://huggingface.co/datasets/gradium/phonon-blog-assets/resolve/main/phonon-small/phonon-4.5m-voice-marlowe.mp3"></audio> |
| Freya | "She waited by the window all evening, but he never came home." | <audio controls preload="none" src="https://huggingface.co/datasets/gradium/phonon-blog-assets/resolve/main/phonon-small/phonon-4.5m-voice-freya.mp3"></audio> |
| Sterling | "I kept his letters for years, but I never found the courage to read them again." | <audio controls preload="none" src="https://huggingface.co/datasets/gradium/phonon-blog-assets/resolve/main/phonon-small/phonon-4.5m-voice-sterling.mp3"></audio> |
| Reuben | "Hello, I'm your virtual agent. How can I help you today?" | <audio controls preload="none" src="https://huggingface.co/datasets/gradium/phonon-blog-assets/resolve/main/phonon-small/phonon-4.5m-voice-reuben.mp3"></audio> |
| Russell | "You're right to be annoyed, that's the third window we've missed. No vague estimate this time." | <audio controls preload="none" src="https://huggingface.co/datasets/gradium/phonon-blog-assets/resolve/main/phonon-small/phonon-4.5m-voice-russell.mp3"></audio> |
| Toby | "Yes, the refund went out this morning. It should show up in about three days." | <audio controls preload="none" src="https://huggingface.co/datasets/gradium/phonon-blog-assets/resolve/main/phonon-small/phonon-4.5m-voice-toby.mp3"></audio> |

## Performance on selected devices

RTF here is how many times faster than real time the model generates audio: higher is better, and 175x means one second of compute produces 175 seconds of speech. TTFA (time to first audio) is how long until the first sound can play.

Each cell: speed x real time / TTFA.

| Device | Phonon 4.5M | Phonon 6.8M | Phonon 13M |
| --- | --- | --- | --- |
| Mac M5 Pro, CPU 1 core + KleidiAI | 93.5x / 1 ms | 88.5x / 1 ms | 82.0x / 2 ms |
| Mac M5 Pro, WebGPU | 288x / 2 ms | 267x / 2 ms | 238x / 2 ms |
| iPhone 16 Pro, Core ML (ANE) | 86.2x / 4 ms | 81.5x / 4 ms | 77.3x / 6 ms |
| L4, CUDA | 127x / 4 ms | 120x / 4 ms | 114x / 4 ms |
| VENTUNO Q, NPU | 35.6x / 6 ms | 34.8x / 6 ms | 30.5x / 7 ms |
| Pi 5, CPU 1 core | 9.6x / 12 ms | 9.2x / 16 ms | 8.5x / 24 ms |

Small does not mean lower quality. On the Hugging Face [Open TTS Leaderboard](https://huggingface.co/spaces/hf-audio/open_tts_leaderboard), the new models still rank among the top 10 models in particular with voice cloning, while being optimised for size: they are a fraction of the size of the models around them.

## How the small models work

Phonon builds on earlier research at Kyutai on [Continuous Audio Language Models](https://huggingface.co/papers/2509.06926), which led to the development of [Pocket TTS](https://huggingface.co/kyutai/pocket-tts) and demonstrated real-time, high-quality speech synthesis on consumer CPUs, including latest developments that push miniaturization even further [[Orsini, 2026](https://kyutai.org/blog/2026-10-20-pocket-tts-small/)]. The three new models continue this line of work: at Gradium, we are extending this research towards accurate, controllable on-device speech synthesis for real-world applications, at a size small enough for microcontrollers and browsers.

Like the larger Phonon models, the small ones use a causal transformer backbone that reads raw text through a SentencePiece tokenizer, generates a latent vector for each 80 ms frame, and turns it into audio with a flow-matching head and a smaller variant of the [Mimi](https://huggingface.co/kyutai/mimi) decoder. Two changes make them this small: fewer and narrower backbone layers, distilled from a larger Phonon teacher, and a new codec decoder of 2.7M parameters instead of 10.3M. In Phonon 4.5M 9 voices, the 9 voices are embedded in the weights.

## How to get started

### Download the model

All three models are on Hugging Face under the CC BY-NC 4.0 license: free for research and non-commercial use. Each model contains `config.json`, `model.safetensors`, `model.q8.gguf` and `tokenizer.json`; Phonon 6.8M and 13M also include their built-in voice (`default-voice.safetensors`).

| Model | Repo |
| --- | --- |
| Phonon 4.5M 9 voices | [gradium/phonon-4.5m-en-9voices](https://huggingface.co/gradium/phonon-4.5m-en-9voices) |
| Phonon 6.8M | [gradium/phonon-6.8m-en](https://huggingface.co/gradium/phonon-6.8m-en) |
| Phonon 13M | [gradium/phonon-13m-en](https://huggingface.co/gradium/phonon-13m-en) |

### Generate speech

You only need [uv](https://docs.astral.sh/uv/). One line downloads the model and writes a WAV:

```bash
uvx ptts --lang en --model hf://gradium/phonon-13m-en "This is Phonon, Gradium's on-device text-to-speech model." -o out.wav
```

Open `out.wav` to hear the result, or run `afplay out.wav` on macOS. For the other models, use `hf://gradium/phonon-6.8m-en` or `hf://gradium/phonon-4.5m-en-9voices`.

For Python, browser, Swift, Android or C integration, follow the README: [github.com/gradium-ai/xn-ptts](https://github.com/gradium-ai/xn-ptts).

### Using a coding agent?

Paste this prompt into your agent:

```txt
Set up Phonon from https://github.com/gradium-ai/xn-ptts (latest release).
Use gradium/phonon-4.5m-en-9voices (9 built-in voices), gradium/phonon-6.8m-en or gradium/phonon-13m-en (custom voices).
First run:
uvx ptts --lang en --model hf://gradium/phonon-13m-en "This is Phonon, Gradium's on-device text-to-speech model." -o out.wav
Verify the audio file and tell me how to play it.
Then follow the README to integrate Phonon into my stack and report the model size, real-time factor and time to first audio on my device.
```

## Let's build your version

**Want a version tuned for your product?** The open weights are a starting point. We also build small models with companies for their own products: your voices built in, designed from a description or cloned with the speaker's consent; quality tuned on your own texts and vocabulary; the languages you ship in; and a size and speed matched to your hardware, from a microcontroller to a car's cockpit computer.

This is how we work with FORVIA, our design partner for Phonon in the car. Together we fine-tune Phonon and build custom models for automotive use cases, from cockpit assistants and navigation prompts to brand signature voices. The voice runs fully inside the vehicle, so it works the same in a tunnel, in an underground car park or on a rural road with no coverage, and in-cabin conversations stay in the car.

If you have a device and a use case in mind, [tell us about it](https://gradium.ai/contact).
