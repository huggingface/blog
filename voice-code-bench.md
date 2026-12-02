---
title: "Voice Code Bench joins the Open ASR Leaderboard"
thumbnail: /blog/assets/voice-code-bench/thumbnail.png
authors:
- user: yizz-z
  guest: true
  org: besimple-ai
- user: bezzam
---

# Voice Code Bench joins the Open ASR Leaderboard

*What happens when a voice agent gets your email or member ID wrong?*

Word Error Rate (WER) measures transcript similarity, treating every word as equal. However, not every word is equal.  For critical entities like email addresses, commands, account identifiers, URLs, dates, file paths, dollar amounts, product codes, and measurements, downstream systems need the exact value to act on.

Besimple built [**Voice Code Bench**](https://huggingface.co/datasets/besimple-ai/voice-code-bench) to measure these errors. It’s now part of the English short-form results on Hugging Face’s [Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard). The benchmark contains 300 human-recorded English workplace clips with 1,482 annotated values, including command-line flags, file paths, and phone numbers. The leaderboard reports **Critical Token Entity Match** alongside word error rate (WER), so you can see how often a transcript preserves the exact values a workflow depends on.

On Voice Code Bench, [Whisper large-v3](https://huggingface.co/openai/whisper-large-v3) and NVIDIA [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) both landed near 10% WER. Their Entity Match scores were **87.31% and 78.81%**, respectively. That’s an 8.5 percentage-point gap between two models with nearly the same word error rate on the same recordings.

To score an Entity Match, we use a pinned checkpoint of the open-weight [**Qwen3.8-27B**](https://huggingface.co/Qwen/Qwen3.8-27B) as a judge. A value gets credit when it can be recovered from the transcript, whether it’s written as `--dry-run` or spelled out unambiguously. The model weights, dataset revision, and scoring code are [public](https://github.com/huggingface/open_asr_leaderboard/blob/main/voice_code_bench.md), so anyone can inspect the rubric, rerun the evaluation, or suggest improvements.

If your voice application acts on what people say, test the exact values it needs to get right. You can start by sorting the English short-form results by **VoiceCodeBench Entity Match**.

<div align="center">
<img src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/open_asr_leaderboard/voicecodebench.png" width="1024px" alt="English short-form results sorted by VoiceCodeBench Entity Match" />
</div>
