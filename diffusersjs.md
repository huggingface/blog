---
title: "Introducing Diffusers.js: local image, video and music generation in your browser"
thumbnail: /blog/assets/diffusersjs/thumbnail.png
authors:
  - user: Xenova
---

# Introducing Diffusers.js: local image, video and music generation in your browser

Today we're releasing **[Diffusers.js](https://www.npmjs.com/package/@huggingface/diffusers)**, a JavaScript library that runs state-of-the-art diffusion models locally, in your browser at native speeds. You can generate, edit, and upscale images, make short videos and even compose songs, all on your own GPU powered by custom WebGPU kernels. There's no server and no API key, meaning none of your prompts or generations leave your device.

<figure class="image text-center">
  <video class="mx-auto" src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/diffusersjs/diffusersjs-launch-video-small.mp4" width="100%" autoplay muted loop playsinline controls aria-label="The Diffusers.js launch video"></video>
</figure>

## TL;DR

- **Eight model families, running locally:** images with Qwen-Image 2.1, FLUX.3 Klein, Ideogram 4.6, DreamLite, Bonsai Image and Kandinsky ImageSR 2.0; video with Wan 2.1; music with ACE-Step 1.5.
- **The Diffusers API in JavaScript:** `from_pretrained`, LoRAs, schedulers, CPU offload, and seeded generators that match PyTorch's.
- **No conversion step:** models load straight from the Hugging Face Hub, in the formats their authors published (safetensors, GGUF, MLX and even bitsandbytes NF4).
- **Fast:** it runs on [`@huggingface/kernels`](https://huggingface.co/blog/webgpu-kernels), our optimized WebGPU kernels. See [how fast](#performance).
- **Open source:** the code is at [huggingface/diffusers.js](https://github.com/huggingface/diffusers.js). Building with a coding agent? Point it at the repository's [AGENTS.md](https://github.com/huggingface/diffusers.js/blob/main/AGENTS.md), which also ships in the npm package.
- **Try it:** the [demo](https://huggingface.co/spaces/webgpu-kernels/diffusers.js) generates images, videos and songs in your browser.

## From Transformers.js to Diffusers.js

We released [Transformers.js](https://github.com/huggingface/transformers.js) in February 2023 to bring 🤗 Transformers to the web. In October 2026 alone, it was downloaded over 24.5 million times on npm. Diffusers was always next on the list, but the technology wasn't ready:
- diffusion models are large;
- every model had to be converted to another format before it could run;
- the GPU code available to browsers was nowhere near fast enough for the work a single image takes.

Now, that has changed. We recently published [`@huggingface/kernels`](https://huggingface.co/blog/webgpu-kernels): optimized WebGPU kernels on the Hub, tested and benchmarked across real devices. With today's release there are 257 of them, and Diffusers.js builds on them. Each model is implemented directly in JavaScript, so Diffusers.js reads the same checkpoint files Python does, and runs them on your GPU with those kernels.

## Getting started

Install the preview from npm:

```bash
npm install @huggingface/diffusers@preview
```

Or, on a page without a bundler, import it from a CDN such as [jsDelivr](https://cdn.jsdelivr.net/npm/@huggingface/diffusers@0.0.1-preview.1). The examples below work the same way with this import:

```html
<script type="module">
  import { DiffusionPipeline, Generator } from "https://cdn.jsdelivr.net/npm/@huggingface/diffusers@0.0.1-preview.1";
</script>
```

> [!WARNING]
> Diffusers.js is in preview, and its API may change between releases. We recommend pinning the exact version you build against (e.g., with `--save-exact`).

Diffusers.js needs a browser with WebGPU. For now, we recommend Chrome or Edge (or other Chromium-based browsers), but most major browsers should support WebGPU. The first run downloads the model weights (typically several gigabytes) and caches them for later visits.

For the best performance, we recommend enabling `chrome://flags/#enable-unsafe-webgpu`. It turns on experimental WebGPU features like subgroup matrices that our fastest kernels use. Without it, everything still works, just slower.

If you've used [🤗 Diffusers](https://github.com/huggingface/diffusers) in Python, you already know how to use it: load a checkpoint with `from_pretrained`, then call the pipeline. This example generates an image with [Bonsai Image](https://huggingface.co/prism-ml/bonsai-image-ternary-4B-mlx-2bit) and shows it on the page:

```js
import { DiffusionPipeline, Generator } from "@huggingface/diffusers";

const model_id = "prism-ml/bonsai-image-ternary-4B-mlx-2bit";

// Check that this browser and GPU can run the model, before downloading anything.
const { ok, reason } = await DiffusionPipeline.checkAvailability(model_id);
if (!ok) throw new Error(reason);

const pipe = await DiffusionPipeline.from_pretrained(model_id);
const { images } = await pipe({
  prompt: "An icy Bonsai tree, in a rainy forest with snowy mountains in the background, photo realistic",
  height: 1024,
  width: 1024,
  num_inference_steps: 4,
  generator: new Generator().manual_seed(0),
});

// Show the result, or download it with `await images[0].save("icy-bonsai.png")`.
document.querySelector("img").src = URL.createObjectURL(await images[0].toBlob());
```

<figure class="image text-center">
  <img class="mx-auto" src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/diffusersjs/icy-bonsai.png" alt="A snow-covered bonsai tree in a stone pot, in a rainy pine forest with snowy mountains behind it" width="60%">
  <figcaption>The image this example makes.</figcaption>
</figure>

A few things to know:
- Each pipeline runs one generation at a time, so `await` each call before starting the next.
- `await pipe.dispose()` frees the GPU memory when you're done.
- `DiffusionPipeline` picks the right pipeline class for the checkpoint. Importing that class directly instead, such as `Flux2KleinPipeline`, lets your bundler leave the others out.

<details>
<summary>Coming from Python</summary>

Calls look the same, with a few rules:
- Keyword arguments become one options object.
- Anything that loads or runs is `await`ed.
- Names keep their Python spelling.

| Diffusers (Python) | Diffusers.js |
| --- | --- |
| `pipe = WanPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16)` | `const pipe = await WanPipeline.from_pretrained(model_id, { dtype: "bfloat16" })` |
| `frames = pipe(prompt=prompt, num_frames=33).frames[0]` | `const { frames } = await pipe({ prompt, num_frames: 33 })` |
| `generator=torch.Generator().manual_seed(0)` | `generator: new Generator().manual_seed(0)` |
| `pipe.load_lora_weights(repo_id, weight_name=name)` | `await pipe.load_lora_weights(repo_id, { weight_name: name })` |
| `pipe.scheduler = Scheduler.from_config(pipe.scheduler.config, shift=1)` | `pipe.scheduler = Scheduler.from_config(pipe.scheduler.config, { shift: 1 })` |
| `pipe.enable_model_cpu_offload()` | `pipe.enable_model_cpu_offload()` |
| `export_to_video(frames, "video.mp4", fps=16)` | `await export_to_video(frames[0], "video.mp4", 16)` |

</details>

## What you can build

This first release is a set of models that we have curated and tested: before a checkpoint is listed, we compare a seeded run in the browser against the Python Diffusers pipeline. Each model links to the Hub repository that Diffusers.js loads by default.

| Model | Task | Default repository | Format | Download | License |
| --- | --- | --- | --- | ---: | --- |
| [Qwen-Image 2.1](#qwen-image-21) | Text-to-image, image editing | [`unsloth/Qwen-Image-2.1-Turbo-GGUF`](https://huggingface.co/unsloth/Qwen-Image-2.1-Turbo-GGUF) | GGUF | 9.3 GB | Qwen research |
| [FLUX.3 Klein](#flux3-klein) | Text-to-image | [`unsloth/flux-3-image-klein-GGUF`](https://huggingface.co/unsloth/flux-3-image-klein-GGUF) | GGUF | 13.1 GB | FLUX Kommunity License |
| [Ideogram 4.6](#ideogram-46) | Text-to-image | [`ideogram-ai/Ideogram-4.6-dev-nf4`](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-nf4) | bitsandbytes NF4 | 9.7 GB | Non-commercial (gated) |
| [DreamLite](#dreamlite) | Text-to-image | [`carlofkl/DreamLite-mobile`](https://huggingface.co/carlofkl/DreamLite-mobile) | safetensors | 3.6 GB | CC BY-NC 4.0 |
| [Bonsai Image](#getting-started) | Text-to-image | [`prism-ml/bonsai-image-ternary-4B-mlx-2bit`](https://huggingface.co/prism-ml/bonsai-image-ternary-4B-mlx-2bit) | MLX 2-bit | 3.9 GB | Apache 2.0 |
| [Kandinsky ImageSR 2.0](#kandinsky-imagesr-20) | Upscaling (2×, 4×) | [`kandinskylab/Kandinsky-ImageSR-2.0-GGUF`](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF) | GGUF | 4.4 GB | MIT |
| [Wan 2.1 1.3B](#wan-21) | Text-to-video | [`Wan-AI/Wan2.1-T2V-1.3B-Diffusers`](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) | safetensors + GGUF | 6.7 GB | Apache 2.0 |
| [ACE-Step 1.5 XL Turbo](#ace-step-15) | Text-to-music | [`ACE-Music/acestep-v15-xl-turbo-diffusers`](https://huggingface.co/ACE-Music/acestep-v15-xl-turbo-diffusers) | safetensors | 10.8 GB | MIT |

`SUPPORTED_MODELS`, exported by the library, lists every supported repository, including other versions of these models (such as Qwen-Image 2.1 base and Bonsai Image 1-bit), their LoRAs, and a tiny autoencoder for fast Qwen-Image previews. Every example below is seeded, so it makes the image, video or song shown.

### Qwen-Image 2.1

[Qwen-Image 2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) generates images from a prompt, and edits or combines pictures you give it: refer to them as "Picture 1", "Picture 2" and so on in the prompt. Turbo is its 8-step version.

<figure class="image text-center">
  <img class="mx-auto" src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/diffusersjs/qwen-poster.png" alt="A hand-drawn chemistry study poster titled 'Chemical Reactions and Equations', with the equation Fe + CuSO4 → FeSO4 + Cu, a reactivity series, a table comparing iron and copper, and an iron nail before and after a dip in copper sulfate solution" width="60%">
  <figcaption>The poster the example below makes, from the prompt in the <a href="https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo">Qwen-Image 2.1 Turbo model card</a>.</figcaption>
</figure>

<details>
<summary>Code</summary>

```js
import { Generator, QwenImage21Pipeline } from "@huggingface/diffusers";

// For the base model, use "unsloth/Qwen-Image-2.1-GGUF" (see the LoRA example below).
// Pick a smaller or larger quantization with { gguf_file: "qwen-image-2.1-turbo-Q3_K_M.gguf" }.
const pipe = await QwenImage21Pipeline.from_pretrained("unsloth/Qwen-Image-2.1-Turbo-GGUF");

// The model card's poster prompt
const prompt =
  'A vertically oriented educational chemistry study poster fills the frame, designed like a ' +
  'hand-drawn classroom notes page with a clean white background, thick dark navy-blue outer ' +
  'border, and thin inner navy rectangular border lines. The overall aesthetic is colorful, ' +
  'high-contrast, and hand-lettered in a signature Topper style using marker and watercolor ' +
  'effects. At the top left, a small header in black handwriting reads "Topper’s Notes", accented ' +
  'by short decorative navy strokes radiating from it. Centered across the top is the main lesson ' +
  'heading in large stylized black-and-yellow bold lettering: "Science – Chapter 1:" followed below ' +
  'by the much larger title "Chemical Reactions and Equations". The title has energetic yellow ' +
  'highlighter strokes underneath and small sparkle doodles nearby. At the top right, inside a ' +
  'small outlined page-number box, the label reads "Page X". Below the header, a wide rounded ' +
  'rectangle framed in dark navy contains a pink brush-stroke highlight banner with the subheading ' +
  '"IMPORTANT CHEMICAL EQUATION:" in black. Inside the same equation panel, the reaction is written ' +
  'very large as "Fe + CuSO₄ → FeSO₄ + Cu". The symbol "Fe" is highlighted in bright orange with an ' +
  'underline, "CuSO₄" is vivid blue and underlined, "FeSO₄" is bright green and underlined, and ' +
  '"Cu" is metallic bronze and underlined. Beneath the left side of the equation is a lavender ' +
  'rounded label connected by a leader line to the iron component; it says "Reactants" and below it ' +
  '"(before the reaction)", with "Reactants" colored purple and underlined. Beneath the right side ' +
  'is a matching pale-green rounded label connected by a leader line to the products; it says ' +
  '"Products" and below it "(after the reaction)", with "Products" colored green and underlined. ' +
  'Along the lower part of this equation box are stylized ball-and-stick molecule models and atomic ' +
  'orbital drawings: a silver-gray sphere labeled "Fe" sits left of center, another cluster shows ' +
  'gray, red, and white spheres representing sulfate groups around blue and green atoms, and a ' +
  'copper-colored sphere appears near the right. Small atom-and-orbit icons sit along the bottom ' +
  'edge of the panel in blue, green, and brown outline styles. The middle portion is enclosed by a ' +
  'large dashed green rounded rectangle titled "REACTIVITY CONCEPT" in green uppercase letters with ' +
  'decorative rays. On the left side of this section, a stepped vertical reactivity-series ladder ' +
  'is drawn with alternating colored horizontal blocks. From top to bottom it lists "K", "Na", ' +
  '"Ca", "Mg", "Al", "Zn", "Fe" with a green oval callout reading "(More reactive)", then continues ' +
  'downward with "Cu", "Ag", "Hg", "Pt", "Au" with an orange oval callout reading "(Less ' +
  'reactive)". Each step is marked by a dark upward-pointing triangular arrow, showing decreasing ' +
  'reactivity downward. In the central-right area, full body text as follows: "Iron (Fe) is higher ' +
  'in the reactivity series than Copper (Cu). This makes Iron more reactive." Below this definition ' +
  'is a visual arrow sequence of overlapping circles: orange "Fe" overlaps blue "Cu", followed by a ' +
  'red arrow pointing toward the phrase "→ More displacement ↓ less reactivity". Under it, a ' +
  'prominent statement in dark handwriting reads "More reactive element displaces less reactive ' +
  'element", emphasized with a bright pink marker underline. On the right, a shield-like badge with ' +
  'a navy outline and light interior contains the bold contrasting font label "DISPLACEMENT ' +
  'REACTION". Below the badge, full body text as follows: "A more reactive element displaces a less ' +
  'reactive element from its compound." The badge includes an internal miniature illustration of ' +
  'circular electron shells and colored particles, reinforcing the chemistry theme. Directly below ' +
  'the reactivity concept box, a smaller rounded rectangular table titled "PROPERTY COMPARISON" ' +
  'compares Iron and Copper. The table has three columns: "IRON (Fe)", "COPPER (Cu)", and a central ' +
  'property column. Row one reads "Reactivity series position" with Iron shown as "Higher (more ' +
  'reactive)" and Copper shown as "Lower (less reactive)". Row two reads "Displaces hydrogen from ' +
  'acids" with Iron marked "Yes" and Copper marked "No". Row three reads "Displaced by other ' +
  'metals" with Iron shown as "Displaced by Zn, Mg, Al, etc." and Copper shown as "Displaced by Fe, ' +
  'Zn, Mg, etc.". Row four reads "Oxidation tendency" with Iron shown as "Gets oxidized easily" and ' +
  'Copper shown as "Does not get oxidized easily". Row five reads "Useful property" with Iron ' +
  'described as "Used where strength & corrosion resistance needed" and Copper described as "Used ' +
  'where conductivity & corrosion resistance needed". The table uses thin navy grid lines, orange ' +
  'tinting for the iron column, pale blue tinting for the copper column, black condensed ' +
  'handwriting, and green checkmarks next to positive traits and red crosses next to limitations. ' +
  'The lower half introduces a large illustrated experiment section with a cream highlight behind ' +
  'the title "BEFORE/AFTER IRON NAIL EXPERIMENT" in bold dark navy uppercase letters. The section ' +
  'is split visually into a left "Before" state and a right "After" state. On the left, a beaker ' +
  'filled with bright blue solution contains a shiny silver iron nail standing diagonally. The ' +
  'beaker label reads "CuSO₄(aq)" in blue, and the bottom label near the nail reads "Fe(s)". A ' +
  'rounded annotation box beside the beaker says "Initial State: Blue Solution & Silver Nail". Two ' +
  'glass test tubes stand to the right of this beaker: the upper test tube is filled with blue ' +
  'solution and labeled "CuSO₄(aq)", while the lower one contains a pale green liquid. Red and blue ' +
  'directional arrows connect these visual elements to explanations: one red arrow points toward ' +
  'the nail with the text "Copper gets deposited", and one blue arrow points toward the liquid with ' +
  'the text "Solution turns pale green". On the right side of the experiment section, another ' +
  'beaker shows the after state with the iron nail now coated in brown copper deposits. Its ' +
  'solution is faded to a pale greenish-blue, and the beaker label reads "FeSO₄(aq)" in green. A ' +
  'nearby rounded annotation box says "Final State: Pale Green Solution & Brown Coated Nail". To ' +
  'the far right are additional test tubes and ion symbols: a test tube containing blue liquid ' +
  'labeled "CuSO₄(aq)" with the note "Blue colour due to Cu²⁺ ions", and a lower test tube ' +
  'containing pale green liquid labeled "FeSO₄(aq)" with the note "Pale green due to Fe²⁺ ions". ' +
  'Beside them are ion diagrams labeled "Cu²⁺(aq)" and "Fe²⁺(aq)", shown as colored charged ' +
  'particles encircled by simple electron-shell rings; the copper ion uses blue particles and the ' +
  'iron ion uses green particles. Small sparkles, arrows, and dashed guide lines emphasize the ' +
  'transformation from blue copper sulfate solution to pale green iron sulfate solution. Near the ' +
  'bottom, a horizontal summary strip has a blue star icon followed by the heading "SUMMARY". Full ' +
  'body text as follows: "In this reaction, Iron (Fe) displaces Copper (Cu) from Copper Sulphate ' +
  '(CuSO₄) solution to form Iron(II) Sulphate (FeSO₄) solution and Copper (Cu)." To the lower left, ' +
  'a bordered key-points box titled "KEY POINTS" lists three starred bullet statements: "Iron is ' +
  'above copper in the reactivity series.", "Fe displaces Cu from CuSO₄ solution.", and "Result: ' +
  'Blue solution turns pale green; copper metal deposits on iron nail." At the very bottom, inside ' +
  'the footer border, spaced text reads "CHEMISTRY • CHANGE IS EVERYWHERE • TOPPER’S NOTES", ' +
  'flanked by small leaf-like ornaments and thin horizontal divider lines. The entire page uses ' +
  'dark navy borders and headings, bright highlighter strokes, watercolor shading, realistic ' +
  'glassware illustrations, and playful scientific doodles to present a chemistry lesson clearly ' +
  'and attractively.';

// Pass one or more pictures as `image` to edit them (see the LoRA example below).
const { images } = await pipe({
  prompt,
  height: 2528,
  width: 1696,
  generator: new Generator().manual_seed(0),
});
```

</details>

### FLUX.3 Klein

[FLUX.3 Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein) from Black Forest Labs is a distilled text-to-image model. It loads through `ModularPipeline`, as it does in Diffusers.

<figure class="image text-center">
  <img class="mx-auto" src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/diffusersjs/flux-kyoto.png" alt="A quiet lane of dark wooden houses under a red maple tree, with fallen red leaves on the road" width="60%">
  <figcaption>"A quiet street in Kyoto in autumn, red maple leaves, wooden houses, soft evening light, film photo"</figcaption>
</figure>

<details>
<summary>Code</summary>

```js
import { Generator, ModularPipeline } from "@huggingface/diffusers";

const pipe = await ModularPipeline.from_pretrained("unsloth/flux-3-image-klein-GGUF");
await pipe.load_components();

const [image] = await pipe({
  prompt: "A quiet street in Kyoto in autumn, red maple leaves, wooden houses, soft evening light, film photo",
  generator: new Generator().manual_seed(0),
  output: "images",
});
```

</details>

### Ideogram 4.6

[Ideogram 4.6](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-nf4) is the largest model in this release. It runs from the 4-bit NF4 checkpoint Ideogram publishes. It generates at 2048×2048 by default; 1024×1024 is much faster, and the [DMD2 LoRA](https://huggingface.co/linoyts/Ideogram-4.6-dev-DMD2-2steps) brings it from 12 steps down to 2.

The model is gated, so you'll need to accept its license on the Hub while signed in, then pass a Hugging Face [access token](https://huggingface.co/settings/tokens) as `token`. If you're building a demo, ask for the token after the page loads (e.g., in a password field), and never hard-code it or ship it in your bundle.

<figure class="image text-center">
  <div style="display: flex; gap: 8px;">
    <img src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/diffusersjs/ideogram-open-late.png" alt="A neon sign reading 'Open Late' glows in the window of a dark, empty diner" style="flex: 1; min-width: 0; width: 100%;">
    <img src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/diffusersjs/ideogram-visit-the-moon.png" alt="A flat-color travel poster reading 'VISIT THE MOON', with a large moon over orange mountains and a crater" style="flex: 1; min-width: 0; width: 100%;">
    <img src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/diffusersjs/ideogram-fresh-bread.png" alt="A weathered wooden sign reading 'Fresh Bread' hangs on chains in front of a bakery door" style="flex: 1; min-width: 0; width: 100%;">
  </div>
  <figcaption>"A neon sign that reads 'Open Late' in the window of a rainy diner at night" (the example below), "A vintage travel poster that reads 'VISIT THE MOON', bold lettering, flat colors" and "A hand-painted wooden sign that reads 'Fresh Bread' above a bakery door, morning light".</figcaption>
</figure>

<details>
<summary>Code</summary>

```js
import { Generator, Ideogram46Pipeline } from "@huggingface/diffusers";

const pipe = await Ideogram46Pipeline.from_pretrained("ideogram-ai/Ideogram-4.6-dev-nf4", {
  token: tokenInput.value, // the user's own token, entered at runtime
});
const { images } = await pipe({
  prompt: "A neon sign that reads 'Open Late' in the window of a rainy diner at night",
  height: 1024,
  width: 1024,
  generator: new Generator().manual_seed(0),
});
```

For 2 steps, load the DMD2 LoRA (non-commercial, like the model) and pass `num_inference_steps: 2`:

```js
await pipe.load_lora_weights("linoyts/Ideogram-4.6-dev-DMD2-2steps");
```

</details>

### DreamLite

[DreamLite](https://huggingface.co/carlofkl/DreamLite-mobile) is a lightweight text-to-image model. It makes a 1024×1024 image in 4 steps.

<figure class="image text-center">
  <div style="display: flex; gap: 8px;">
    <img src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/diffusersjs/dreamlite-lighthouse.png" alt="An oil painting of a white lighthouse with two lit towers on a cliff above the sea at dusk" style="flex: 1; min-width: 0; width: 100%;">
    <img src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/diffusersjs/dreamlite-balloon.png" alt="A watercolor of a striped hot air balloon over lavender fields at sunrise" style="flex: 1; min-width: 0; width: 100%;">
    <img src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/diffusersjs/dreamlite-ramen.png" alt="A bowl of ramen topped with an egg and greens, with chopsticks resting on the rim" style="flex: 1; min-width: 0; width: 100%;">
  </div>
  <figcaption>"A lighthouse on a cliff at dusk, oil painting" (the example below), "A hot air balloon over lavender fields at sunrise, watercolor" and "A bowl of ramen with a soft-boiled egg, food photography".</figcaption>
</figure>

<details>
<summary>Code</summary>

```js
import { DreamLiteMobilePipeline, Generator } from "@huggingface/diffusers";

const pipe = await DreamLiteMobilePipeline.from_pretrained("carlofkl/DreamLite-mobile");
const { images } = await pipe({
  prompt: "A lighthouse on a cliff at dusk, oil painting",
  generator: new Generator().manual_seed(0),
});
```

</details>

### Kandinsky ImageSR 2.0

[Kandinsky ImageSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF) upscales a picture 2× or 4× in a single step, or cleans one up at its own size. `creativity`, from 0 to 8, sets how much new detail it may add.

<figure class="image text-center">
  <img class="mx-auto" src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/diffusersjs/upscaling.gif" alt="A slider moves across an illustration of a bird's nest with three eggs, showing the blurry original and the sharp upscaled version" width="90%">
  <figcaption>Before and after Kandinsky ImageSR 2.0.</figcaption>
</figure>

<details>
<summary>Code</summary>

```js
import { ModularPipeline } from "@huggingface/diffusers";

const pipe = await ModularPipeline.from_pretrained("kandinskylab/Kandinsky-ImageSR-2.0-GGUF");
await pipe.load_components({ dtype: "bfloat16" }); // as in Diffusers; runs in float16 on WebGPU

const [upscaled] = await pipe({ image: picture, upscale_factor: 4, creativity: 4 });
```

</details>

### Wan 2.1

[Wan 2.1](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) turns a prompt into a video of up to 5 seconds, at 16 frames per second. The [CausVid LoRA](https://huggingface.co/Kijai/WanVideo_comfy) brings it down to 4 steps, which makes browser generation practical. Note that the LoRA is licensed for non-commercial use only. Without it, use around 30 steps with `guidance_scale: 5`.

<figure class="image text-center">
  <video class="mx-auto" src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/diffusersjs/wan-fox.mp4" width="90%" autoplay muted loop playsinline></video>
  <figcaption>A red fox trotting through a snowy birch forest, made by the example below.</figcaption>
</figure>

<details>
<summary>Code</summary>

```js
import { Generator, WanPipeline, export_to_video } from "@huggingface/diffusers";

const pipe = await WanPipeline.from_pretrained("Wan-AI/Wan2.1-T2V-1.3B-Diffusers");
await pipe.load_lora_weights("Kijai/WanVideo_comfy"); // CausVid

const { frames } = await pipe({
  prompt:
    "A red fox trots from left to right across fresh snow in a quiet birch forest. " +
    "The camera tracks alongside at the fox’s eye level in a single continuous shot. " +
    "Each paw sinks slightly into the snow and kicks up a small puff. " +
    "Nearby birch trunks slide past faster than the distant trees. " +
    "Soft blue winter shadows, warm late-afternoon rim light on the fox’s fur.",
  height: 480,
  width: 832,
  num_frames: 81, // 5 seconds; a smaller size or fewer frames is faster
  num_inference_steps: 4,
  guidance_scale: 1,
  generator: new Generator().manual_seed(0),
});

const video = await export_to_video(frames[0], undefined, 16); // an MP4 Blob
document.querySelector("video").src = URL.createObjectURL(video);
```

</details>

<figure class="image text-center">
  <div style="display: flex; gap: 8px;">
    <div style="flex: 3; min-width: 0; display: flex; flex-direction: column; gap: 8px;">
      <video src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/diffusersjs/wan-espresso.mp4" style="width: 100%;" autoplay muted loop playsinline aria-label="Espresso pours from a spout into a white cup"></video>
      <video src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/diffusersjs/wan-cat.mp4" style="width: 100%;" autoplay muted loop playsinline aria-label="A tabby and white cat walks through grass toward the camera"></video>
    </div>
    <video src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/diffusersjs/wan-moon-jelly.mp4" style="flex: 2; min-width: 0; width: 100%; object-fit: cover;" autoplay muted loop playsinline aria-label="A moon jellyfish drifts through green water"></video>
  </div>
  <figcaption>More clips from Wan 2.1, in landscape and portrait.</figcaption>
</figure>

### ACE-Step 1.5

[ACE-Step 1.5 XL Turbo](https://huggingface.co/ACE-Music/acestep-v15-xl-turbo-diffusers) writes a song from a description and lyrics, as 48 kHz stereo audio. Section tags such as `[Verse]` and `[Chorus]` structure the lyrics, and `vocal_language` sets the language they're sung in.

<figure class="text-center">
  <audio class="mx-auto w-full max-w-md" controls src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/diffusersjs/ace-porch-light.mp3"></audio>
  <figcaption>"Intimate indie folk ballad, fingerpicked acoustic guitar, warm male vocals, gentle waltz feel", at 76 BPM in D major.</figcaption>
</figure>

<figure class="text-center">
  <audio class="mx-auto w-full max-w-md" controls src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/diffusersjs/ace-city-lights.mp3"></audio>
  <figcaption>"Upbeat synth-pop, punchy drums, bright female vocals, catchy hook", at 118 BPM in A minor, with the lyrics "City lights are humming low / Every window starts to glow / We run until the morning comes".</figcaption>
</figure>

<details>
<summary>Code</summary>

```js
import { AceStepPipeline, Generator } from "@huggingface/diffusers";

const pipe = await AceStepPipeline.from_pretrained("ACE-Music/acestep-v15-xl-turbo-diffusers");
const { audios } = await pipe({
  prompt: "Intimate indie folk ballad, fingerpicked acoustic guitar, warm male vocals, gentle waltz feel",
  lyrics: "[Verse]\nThe kettle hums a quiet tune\nYour coat still hangs beside the door\n\n[Chorus]\nSo leave the porch light on for me",
  audio_duration: 60,
  bpm: 76,
  keyscale: "D major",
  generator: new Generator().manual_seed(0),
});

document.querySelector("audio").src = URL.createObjectURL(audios[0].toBlob()); // a WAV
```

</details>

## Performance

We timed one denoising step of each model on a MacBook Pro with an Apple M4 Max, in Diffusers.js and in Python Diffusers (PyTorch 2.14, MPS backend) on the same GPU. Multiply by the number of steps (for Kandinsky, tiles) to estimate how long denoising takes. A speedup above 1× means Diffusers.js is faster.

| Model | One step | Diffusers.js¹ | PyTorch² | Speedup |
| --- | --- | ---: | ---: | ---: |
| Qwen-Image 2.1 Turbo | 1024×1024 image | **5.77 s** | 6.56 s | 1.14× |
| FLUX.3 Klein | 1024×1024 image | **3.56 s** | 4.20 s | 1.18× |
| DreamLite | 1024×1024 image | **276 ms** | 280 ms | 1.01× |
| Kandinsky ImageSR 2.0 | 1024×1024 tile | **3.77 s** | 3.83 s | 1.02× |
| Wan 2.1 + CausVid LoRA | 33 frames at 480×832 | 6.63 s | 6.63 s | 1.00× |
| ACE-Step 1.5 XL Turbo | 60 s song | **593 ms** | 599 ms | 1.01× |
| Bonsai Image | 1024×1024 image | 2.76 s | n/a³ | n/a |
| Ideogram 4.6 | 1024×1024 image | 9.09 s | n/a³ | n/a |

¹ With the experimental WebGPU features that `enable-unsafe-webgpu` turns on, which let our fastest kernels use subgroup matrices (see [Getting started](#getting-started)). Diffusers.js ran on Dawn, Chrome's WebGPU implementation.

² Both ran the same weights: the GGUF files from the examples above (4-bit for Qwen-Image and FLUX.3, 8-bit for Kandinsky), the bfloat16 checkpoints of DreamLite and ACE-Step, and Wan's checkpoint in float16 (`dtype: "float16"`). Apart from Wan, PyTorch computes in bfloat16, and Diffusers.js in float32, as WebGPU doesn't currently support bfloat16.

³ No PyTorch run with the same weights: Diffusers in Python can't load Bonsai Image's 2-bit MLX weights, and Ideogram 4.6's NF4 weights run only in Ideogram's own code, on CUDA or ROCm.

For each run, we skipped the first step and took the median time of the remaining steps. This excludes model loading, shader compilation, prompt encoding and decoding. For Qwen-Image, Kandinsky and Wan, we ran the two backends in both orders and averaged the two medians for each backend.

Small differences can fall within run-to-run variation. On Wan, Diffusers.js took 6.61 s and 6.65 s per step, while PyTorch took 6.72 s and 6.55 s. Each backend was faster in one of the two comparisons.

## Features

Diffusers.js supports the parts of Diffusers that matter most in a browser app. The [API reference](https://github.com/huggingface/diffusers.js/blob/main/index.d.ts) documents every option.

- **LoRA adapters:** `load_lora_weights` loads an adapter from the Hub, and `set_adapters` sets its strength. Few-step LoRAs make big models practical in the browser (see below).
- **CPU offload:** `enable_model_cpu_offload()` keeps only one component (text encoder, denoiser or decoder) on the GPU at a time, for devices with less memory. `_exclude_from_cpu_offload` keeps the ones you name.
- **Reproducible seeds:** `new Generator().manual_seed(42)` draws the same starting noise as PyTorch's CPU generator, and `new Generator("mps")` matches Apple's MPS backend.
- **Live previews:** `callback_on_step_end` gives you the latents after every step, and `pipe.decode_latents` turns them into an image, cheaply with the tiny autoencoder [`madebyollin/taeqi2_1`](https://huggingface.co/madebyollin/taeqi2_1).
- **Progress and cancellation:** `progress_callback` reports downloads, loading and each denoising step, and an `AbortSignal` passed as `signal` stops a call between steps.
- **Modular pipelines:** every model also loads through `ModularPipeline`, Diffusers' newer, composable API.
- **And more:** schedulers you can swap with `from_config`, and a first-block cache for Wan that skips work in steps that change little.

<details>
<summary>Example: Qwen-Image in two steps with a DMD2 LoRA</summary>

This turns the Qwen-Image 2.1 base model into a two-step generator and editor, with the schedule the LoRA was trained with. Here it turns a sketch from the [Qwen-Image 2.1 Turbo model card](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) into a photo, with the model card's prompt:

```js
import { FlowMatchEulerDiscreteScheduler, Generator, QwenImage21Pipeline } from "@huggingface/diffusers";

const pipe = await QwenImage21Pipeline.from_pretrained("unsloth/Qwen-Image-2.1-GGUF");
await pipe.load_lora_weights("linoyts/Qwen-Image-2.1-DMD2-2steps", {
  weight_name: "pytorch_lora_weights_v1_5.safetensors",
  adapter_name: "dmd2",
});
pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config, {
  use_dynamic_shifting: false,
  shift: 1,
  shift_terminal: null,
});

// A picture is any ImageData, or an image a pipeline returned.
const response = await fetch("https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/resolve/main/assets/turbo-boat-input.png");
const bitmap = await createImageBitmap(await response.blob()); // or a file: input.files[0]
const context = new OffscreenCanvas(bitmap.width, bitmap.height).getContext("2d");
context.drawImage(bitmap, 0, 0);
const sketch = context.getImageData(0, 0, bitmap.width, bitmap.height);

const { images } = await pipe({
  prompt:
    "Create a photorealistic photograph of the motor yacht from the input sketch, sailing on open " +
    "sea, captured in full side profile with the camera at water level. Build the vessel with the " +
    "structure shown in the input sketch: a long low hull; one tall mast stepped forward with a " +
    "small cross-tree platform near its top; a wheelhouse superstructure with an open bridge wing " +
    "just behind the mast; a midships deckhouse carrying a row of four rectangular windows with a " +
    "lifeboat stowed on its roof; a rectangular funnel behind that deckhouse; an aft deckhouse " +
    "with a row of three rectangular windows and a second lifeboat above it; thin railings along " +
    "every deck edge; the hull side pierced by one small square window at the bow, an upper line " +
    "of five round portholes on the raised forward section, and a lower line of nine round " +
    "portholes along the main hull. Paint the hull black, the superstructures and the mast white, " +
    "and the funnel yellow. Set the yacht broadside on a calm deep-blue sea with a low gentle " +
    "swell and a thin white wake trailing from the bow, the straight horizon crossing behind the " +
    "funnel top, under a clear sky with soft scattered clouds; sunlight from the front left " +
    "lights the white superstructures and leaves a bright reflection path on the water beside the " +
    "hull with a soft contact shadow along the waterline; the entire vessel fits inside the frame " +
    "with open water in the foreground and sky above.",
  image: sketch,
  height: 768,
  width: 1344,
  num_inference_steps: 2,
  generator: new Generator().manual_seed(0),
});

pipe.set_adapters("dmd2", 0.8); // change its strength
pipe.unload_lora_weights();      // or remove it
```

<figure class="image text-center">
  <img class="mx-auto" src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/diffusersjs/qwen-yacht-sketch.png" alt="A pencil sketch of a long motor yacht in side view, with a mast, a wheelhouse, two lifeboats, a funnel and rows of portholes" width="90%">
  <img class="mx-auto" src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/diffusersjs/qwen-yacht.png" alt="The same yacht as a photo in warm evening light, with a black hull, white decks, two lifeboats and a yellow funnel, sailing on a calm blue sea" width="90%">
  <figcaption>The sketch, and the photo this example makes from it in two steps.</figcaption>
</figure>

</details>

<details>
<summary>Example: CPU offload</summary>

A browser can't tell you how much GPU memory it has, and these models are large. With offloading, each component is freed after its stage and loaded again from the browser's cache on the next call:

```js
pipe.enable_model_cpu_offload();
pipe._exclude_from_cpu_offload = ["text_encoder"]; // keep the text encoder on the GPU
```

Without offloading, every component stays on the GPU after the first call, so later calls skip loading.

</details>

## Limitations and future work

This is a first preview, so there are a few things to keep in mind:
- **Curated models only.** `from_pretrained` loads only the repositories listed in `SUPPORTED_MODELS`, each checked against Python Diffusers. Other checkpoints, even of the same architectures, aren't accepted yet.
- **Large downloads.** The first run downloads several gigabytes of weights. Later visits read them from the browser's cache.
- **GPU memory.** Browsers don't report how much GPU memory there is, and the largest models need a high-end GPU. `checkAvailability` and CPU offload help.
- **One output per call.** Each call takes one prompt and makes one image, video or song, and a pipeline runs one call at a time.

More models and tasks are on the way. Try the [demo](https://huggingface.co/spaces/webgpu-kernels/diffusers.js), and build something amazing with [the library](https://www.npmjs.com/package/@huggingface/diffusers). Diffusers.js is open source, and we encourage you to post any feedback or feature requests on [GitHub](https://github.com/huggingface/diffusers.js/issues). Also, if you're a company that makes models and would like yours to run in the browser, for example as a launch demo, we'd love to work with you, so please reach out!
