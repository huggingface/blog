---
title: "Phonon TTS now speaks 15 languages"
thumbnail: /blog/assets/phonon-15-languages/thumbnail.png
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
---

# Phonon TTS now speaks 15 languages

<video src="https://huggingface.co/datasets/gradium/phonon-blog-assets/resolve/main/phonon-15-languages/hero.mp4" controls autoplay muted loop playsinline width="100%"></video>

In October earlier this year, [we released Phonon](https://huggingface.co/blog/phonon-tts), a small text-to-speech (TTS) model that runs on your own device. Since then the [Phonon models](https://huggingface.co/collections/gradium/phonon) have passed one million downloads on Hugging Face.

<iframe src="https://eustlb-phonon-on-the-hub.static.hf.space" width="100%" height="320" frameborder="0" scrolling="no"></iframe>

The feedback from the community has been really positive, and today we're happy to extend Phonon's capabilities with **ten more languages**: **🇸🇦 [Arabic](https://huggingface.co/gradium/phonon-40m-ar), 🇳🇱 [Dutch](https://huggingface.co/gradium/phonon-40m-nl), 🇫🇮 [Finnish](https://huggingface.co/gradium/phonon-40m-fi), 🇮🇳 [Hindi](https://huggingface.co/gradium/phonon-40m-hi), 🇮🇹 [Italian](https://huggingface.co/gradium/phonon-40m-it), 🇯🇵 [Japanese](https://huggingface.co/gradium/phonon-40m-ja), 🇰🇷 [Korean](https://huggingface.co/gradium/phonon-40m-ko), 🇳🇴 [Norwegian](https://huggingface.co/gradium/phonon-40m-no), 🇵🇱 [Polish](https://huggingface.co/gradium/phonon-40m-pl) and 🇸🇪 [Swedish](https://huggingface.co/gradium/phonon-40m-sv)**. Together with English, French, German, Spanish and Portuguese, that makes 15 in total.

In blind tests, native listeners preferred Phonon over the open on-device models we compared it with, in every language we could test.

<iframe src="https://gradium-phonon-blog-figures.static.hf.space/prefs.html" width="100%" height="390" frameborder="0" scrolling="no" title="Native listener preference per language"></iframe>

## More natural and expressive

For naturalness and expressiveness, we compared Phonon with the leading on-device model in each language: [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) for Hindi and Italian, the tiny-voca models for Arabic and Hindi, [Supertonic 3](https://huggingface.co/Supertone/supertonic-3) for Arabic, Dutch, Finnish, Japanese, Korean, Polish and Swedish, and OmniVoice for Norwegian. For intelligibility, we compared it with every model on the Open TTS Leaderboard. In blind tests on expressive sentences, native listeners picked Phonon in 78 to 97% of the votes in nine of the ten languages. In Norwegian, against OmniVoice, a model about 15 times its size, Phonon won 61% of the votes. As with the first release, the new models sound more natural and more expressive than the models we compared them with.

Here is each model and how it sounds:

| Language | Model | Listen |
| --- | --- | --- |
| 🇸🇦 Arabic | [gradium/phonon-40m-ar](https://huggingface.co/gradium/phonon-40m-ar) | حسنًا، دعنا نحل المشكلة معًا. هل ما زال الضوء الصغير على جهاز الراوتر يومض؟ <audio controls preload="none" src="https://huggingface.co/datasets/gradium/phonon-blog-assets/resolve/main/phonon-15-languages/sample-ar.mp3"></audio> |
| 🇳🇱 Dutch | [gradium/phonon-40m-nl](https://huggingface.co/gradium/phonon-40m-nl) | Haal even diep adem, ik ben er voor je. Ik keur het zelf goed, dan kun je het vandaag nog ophalen. <audio controls preload="none" src="https://huggingface.co/datasets/gradium/phonon-blog-assets/resolve/main/phonon-15-languages/sample-nl.mp3"></audio> |
| 🇫🇮 Finnish | [gradium/phonon-40m-fi](https://huggingface.co/gradium/phonon-40m-fi) | Sain sen työpaikan! Aloitan maanantaina, enkä voi lakata hymyilemästä. <audio controls preload="none" src="https://huggingface.co/datasets/gradium/phonon-blog-assets/resolve/main/phonon-15-languages/sample-fi.mp3"></audio> |
| 🇮🇳 Hindi | [gradium/phonon-40m-hi](https://huggingface.co/gradium/phonon-40m-hi) | ठीक है, चलिए साथ मिलकर इसे सुलझाते हैं। क्या राउटर की छोटी लाइट अभी भी ब्लिंक कर रही है? <audio controls preload="none" src="https://huggingface.co/datasets/gradium/phonon-blog-assets/resolve/main/phonon-15-languages/sample-hi.mp3"></audio> |
| 🇮🇹 Italian | [gradium/phonon-40m-it](https://huggingface.co/gradium/phonon-40m-it) | Non sarà disponibile fino al 12. So che non è quello che sperava di sentirsi dire. <audio controls preload="none" src="https://huggingface.co/datasets/gradium/phonon-blog-assets/resolve/main/phonon-15-languages/sample-it.mp3"></audio> |
| 🇯🇵 Japanese | [gradium/phonon-40m-ja](https://huggingface.co/gradium/phonon-40m-ja) | 採用されました！月曜日から働き始めます。もう笑顔が止まりません。 <audio controls preload="none" src="https://huggingface.co/datasets/gradium/phonon-blog-assets/resolve/main/phonon-15-languages/sample-ja.mp3"></audio> |
| 🇰🇷 Korean | [gradium/phonon-40m-ko](https://huggingface.co/gradium/phonon-40m-ko) | 네, 환불은 오늘 아침에 처리됐어요. 사흘 정도 후에 확인하실 수 있을 거예요. <audio controls preload="none" src="https://huggingface.co/datasets/gradium/phonon-blog-assets/resolve/main/phonon-15-languages/sample-ko.mp3"></audio> |
| 🇳🇴 Norwegian | [gradium/phonon-40m-no](https://huggingface.co/gradium/phonon-40m-no) | Vi skal ha barn, og vi ville at du skulle være den første som fikk vite det! <audio controls preload="none" src="https://huggingface.co/datasets/gradium/phonon-blog-assets/resolve/main/phonon-15-languages/sample-no.mp3"></audio> |
| 🇵🇱 Polish | [gradium/phonon-40m-pl](https://huggingface.co/gradium/phonon-40m-pl) | Szczerze mówiąc, chyba powinniśmy po prostu zamówić pizzę i dać sobie na dziś spokój. <audio controls preload="none" src="https://huggingface.co/datasets/gradium/phonon-blog-assets/resolve/main/phonon-15-languages/sample-pl.mp3"></audio> |
| 🇸🇪 Swedish | [gradium/phonon-40m-sv](https://huggingface.co/gradium/phonon-40m-sv) | Andas lugnt, jag finns här. Jag godkänner det själv så att du kan hämta det i dag. <audio controls preload="none" src="https://huggingface.co/datasets/gradium/phonon-blog-assets/resolve/main/phonon-15-languages/sample-sv.mp3"></audio> |

## Accuracy on the Open TTS Leaderboard

The [Open TTS Leaderboard](https://huggingface.co/spaces/hf-audio/open_tts_leaderboard) now covers 35 languages. It ranks models by intelligibility: it transcribes what each model says and computes the word error rate. So the ranks below measure how clearly each model speaks, while the listening tests above cover naturalness. There is one table for a fixed voice, and one for voice cloning, where the model has to copy the voice of a reference clip.

Phonon scores first in both fixed voice and voice cloning in nine out of the ten languages. Overall, the next best model is usually 10-100x larger (OmniVoice 0.6B, Ming-3.0 0.5B, IndexTTS-2.5 0.8B, Qwen3-TTS 1.7B, VoxCPM2 2B, higgs-tts-3 4B). The one ranking where Phonon scores second is Italian with a fixed voice, where Reverb-TTS, about 7 times its size, leads by a very small margin.

<iframe src="https://gradium-phonon-blog-figures.static.hf.space/ranks.html" width="100%" height="560" frameborder="0" scrolling="no" title="Phonon's rank on the Open TTS Leaderboard per language"></iframe>

## Small enough to run anywhere

Each language has its own model of about 40M parameters, so like the first release it runs on a phone, a laptop or in a browser tab on CPU. You can build a voice that works offline and keeps what it says private, in your users' language: a reading app on a phone, a smart-home assistant, a car that keeps talking in a tunnel, or any device that has to speak without a network. On a single core of a MacBook Pro (Apple M5 Pro), it generates speech about 35 times faster than real time, and the first audio comes out after about 5 ms. Every model ships with a built-in voice for its language and more voices in [gradium/phonon-voices](https://huggingface.co/gradium/phonon-voices). Like the first release, the models can also clone a voice from a short recording, or use a voice you [design in Gradium Studio](https://studio.gradium.ai).

All ten models are released under the CC BY-NC 4.0 licence, like Phonon 40M: free for research and non-commercial use.

## Phonon in 🤗 Transformers

Of course, the new checkpoints work in Transformers from day one. Point `model_id` at the model for your language and give it text in that language:

```bash
pip install -U "transformers>=5.21"
```

```py
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoModelForTextToWaveform, AutoProcessor

model_id = "gradium/phonon-40m-sv"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForTextToWaveform.from_pretrained(model_id)

voice_path = hf_hub_download(model_id, "default-voice.safetensors")
voice = load_file(voice_path)["speaker_wavs"][0].T.float()

conversation = [
    {
        "role": "user",
        "content": [
            {"type": "audio"},
            {"type": "text", "text": "Hej, jag heter Phonon och nu talar jag svenska också."},
        ],
    }
]

inputs = processor.apply_chat_template(
    conversation,
    tokenize=True,
    return_dict=True,
    add_generation_prompt=True,
    processor_kwargs={"audio_prompt_latents": [voice]},
).to(model.device)

outputs = model.generate(**inputs)

audio = processor.decode(outputs.audio_latents, outputs.audio_latents_mask)
processor.save_audio(audio, "hej.wav")
```

## Try it

You can hear the new languages running in your very own browser in [the Phonon Space](https://huggingface.co/spaces/gradium/phonon).

To run Phonon with different runtimes on your own machine, use [ptts](https://github.com/gradium-ai/xn-ptts), the open-source inference engine we built for it. It is written in Rust and needs no PyTorch. The same models run on CPUs (x86, Arm, and WebAssembly in the browser), on GPUs through CUDA, Metal, Vulkan and WebGPU, and on NPUs: Apple's Neural Engine through Core ML, and Snapdragon through QNN.

From a terminal, with [uv](https://docs.astral.sh/uv/) installed:

```bash
uvx ptts --lang it --model hf://gradium/phonon-40m-it \
  "Ciao, sono Phonon e adesso parlo anche italiano." -o ciao.wav
```

For the other languages, change `--lang` (ar, nl, fi, hi, it, ja, ko, no, pl, sv) and `--model`.

From Python, after `pip install ptts`:

```py
import ptts

tts = ptts.TTS("hf://gradium/phonon-40m-ko", lang="ko")
tts.save("annyeong.wav", "안녕하세요, 저는 포논이에요. 이제 한국어로도 말할 수 있어요.")
```

`ptts` also has packages for web apps (`phonon-tts` on npm), iPhone and Mac apps (Swift), Android, Rust and C, a Docker image with an OpenAI-compatible API, and a Home Assistant app that gives its voice assistant a local voice. The [README](https://github.com/gradium-ai/xn-ptts) has a quickstart for each.

It's been amazing to see the reaction and community projects with the first set of Phonon models, and we're excited to see what you build next 🚀
