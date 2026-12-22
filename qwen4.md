---
title: "Welcome Qwen 4: Cutting-edge intelligence on-device"  
thumbnail: /blog/assets/qwen4/thumbnail.png  
authors:
- user: merve
- user: AdinaY
- user: pcuenq
- user: albertvillanova
- user: Jundot
- user: AntonV
- user: ngxson
- user: burtenshaw
- user: ariG23498
- user: alvarobartt
---

# Welcome Qwen 4: Cutting-edge intelligence on-device

[**Qwen4-35B-A3B**](https://huggingface.co/Qwen/Qwen4-35B-A3B/) by the Alibaba Qwen Team is out on Hugging Face!

Following the architectural preview in Qwen3.8-Flash-Next, **Qwen4-35B-A3B** brings Qwen's full next-generation hybrid design into production. It is a natively multimodal Mixture-of-Experts (MoE) model with **~35B main parameters and ~3.8B active parameters per token** and **~20.5B Per-Layer N-gram Embedding (PLE) parameters** (~56B total). It supports native **text, image, and video** inputs, a **1M token context window**, and is licensed under **Apache-2.0**.

We collaborated with the Qwen Team to ship day-0 support across transformers, llama.cpp, Llama App, vLLM, SGLang, MLX, Inference Providers, and Inference Endpoints. This post walks through the salient features of the architecture, how to run it, and how to fine-tune it for your own tasks.

**TL;DR**

* **Architecture:** Multimodal MoE with 256 routed experts, ~35B parameters with ~3.8B active, plus ~20.5B per-layer n-gram embeddings.
* **Modalities & Context:** Native text, image, and video inputs → text output, with a 1M token native context window.  
* **Checkpoints:** BF16, FP8, OMLX, GGUF quantized versions  
* **Inference:** Multi-Token Prediction (MTP) drafter for GGUF and OMLX, adjustable reasoning_effort levels ("xhigh", "high", "low", "off").  
* **Day-0 Ecosystem support:** transformers, llama.cpp / Llama App, vLLM, SGLang, TRL, Inference Providers, and Inference Endpoints.

## What is new with Qwen4?

![Qwen4-35B-A3B architecture showing text and vision inputs, sparse attention, gated residual connections, and expert routing."](https://huggingface.co/buckets/huggingface-projects/qwen-release-assets/resolve/qwen4-arch.png)

Qwen4-35B-A3B is a multimodal mixture-of-experts model with 1M-token context window. The text decoder repeats the same four-layer pattern ten times. The first three layers use Gated DeltaNet, which updates a fixed-size memory as it reads each token. The fourth uses Qwen Sparse Attention (QSA), which lets the current token look back at individual tokens from anywhere in the context. To decide where to look, a small indexer groups tokens in groups of four tokens and averages their keys. For each query, it picks up to 512 groups. The attention layer then reads the individual tokens in those groups, plus any tokens in the last unfinished group. That gives it up to 2,048 selected tokens and at most three more at the end.

Qwen4-35B-A3B also changes how information moves between layers. Each token starts with four copies of its 2,048-dimensional embedding. These become four residual streams. Before each attention or MoE block, learned gates mix the streams into a single input. The eight selected experts and the shared expert process that input and produce one combined output. Each stream then adds a scaled copy of that same output to its own state. A learned gate sets the scale separately for each stream.  
One of the biggest pieces of the model sits in the second decoder layer. This layer has a per-layer embedding table (PLE), which consists of 20.5B parameters. Each token reads just 16 rows of the PLE table. Eight lookups encode the last two tokens and the other eight lookups encode the last three tokens (the current token and two tokens immediately before that). The layer joins those 16 embeddings into one, gates their contribution to each residual stream, and uses a short convolution to mix in nearby patterns.

The model employs a vision transformer to encode images and video. The ViT reads images into 16 × 16 patches and merges each 2 × 2 group of spatial patches into one visual token, which is passed to the text decoder. For video, the processor samples 2 frames per second and groups consecutive sampled frames into pairs. The vision transformer then lets every patch attend to every other patch within that frame pair.

## Benchmark Results

Qwen team has published the model benchmarks in the model card, we have picked community favorites across different tasks below. Qwen4-35B-A3B punches way above its size and class across various benchmarks. For example, it is comparable to the much larger Qwen 3.8 Flash Next, or even better in some tasks. 

!["Eight Frontier List benchmarks comparing Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.8-27B, and Inkling2 Mini.](https://huggingface.co/buckets/huggingface-projects/qwen-release-assets/resolve/qwen-frontier-list-benchmarks.png)

## Inference Support

Qwen4-35B-A3B ships with day-0 support in transformers, llama.cpp, vLLM, SGLang, Inference Providers, and Inference Endpoints.

### Transformers

The quickest way to run the model is the `any-to-any` pipeline:

```py
from transformers import pipeline

pipe = pipeline("image-text-to-text", model="Qwen/Qwen4-35B-A3B", processor="huggingface/Qwen4-35B-A3B-processor", device_map="auto")

messages = [{"role": "user", "content": "Who are you?"}]
outputs = pipe(messages, max_new_tokens=2048, return_full_text=False)
print(outputs[0]["generated_text"])
```

Going one level lower, you can load the model and processor with the auto classes,  `AutoModelForMultimodalLM` and `AutoProcessor`. You can control reasoning effort directly, it takes four values (`"xhigh"`, `"high"`, `"low"`, or `"off”`) and defaults to high if no value is provided.

```py
from transformers import AutoModelForMultimodalLM, AutoProcessor

model_id = "Qwen/Qwen4-35B-A3B"

processor = AutoProcessor.from_pretrained("huggingface/Qwen4-35B-A3B-processor")
model = AutoModelForMultimodalLM.from_pretrained(
    model_id,
    device_map="auto"
)

messages = [{"role": "user", "content": "Who are you?"}]
inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
    reasoning_effort="off", # "xhigh", "high", "low", or "off
).to(model.device)


outputs = model.generate(**inputs, max_new_tokens=512)
print(processor.batch_decode(outputs, skip_special_tokens=True))
```

#### **Inference with different modalities**

In the following sections we will showcase how to run inference on different modalities. A common setup for all the sections will be to load the model and the processor.

```py
from transformers import AutoModelForMultimodalLM, AutoProcessor

model_id = "Qwen/Qwen4-35B-A3B"

processor = AutoProcessor.from_pretrained("huggingface/Qwen4-35B-A3B-processor")
model = AutoModelForMultimodalLM.from_pretrained(
    model_id,
    device_map="auto"
)

```

**Text-only inference**

```py
messages = [
    {"role": "system", "content": "You should only answer with a number."},
    {"role": "user", "content": "What is 17 * 23?"},
]

inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
    reasoning_effort="off", # "xhigh", "high", "low", or "off
).to(model.device)


outputs = model.generate(**inputs, max_new_tokens=512)
print(processor.batch_decode(outputs, skip_special_tokens=True))
```

**Images and text** 

To run inference with image and text you can simply add images to the messages and pass them to `apply_chat_template`.

```py
messages = [
    {
    "role": "user",
    "content": [
        {"type": "image", "image": "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/llama.cpp/pills.jpg"},
        {"type": "text", "text": "Do the components of these drugs interact with each other?"},
    ],
    }
]

inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
    reasoning_effort="off", 
).to(model.device)

outputs = model.generate(**inputs, max_new_tokens=512)
print(processor.batch_decode(outputs, skip_special_tokens=True))
```

**Video inference**

Similarly, you can also add videos to the messages and pass them to `apply_chat_template`. Note that you need to have `torchcodec` and `ffmpeg` installed.

```py
messages = [
    {
        "role": "user",
        "content": [
            {"type": "video", "video": "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/llama.cpp/pf.mp4"},
            {"type": "text", "text": "What is this video about?"},
        ],
    }
]

inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
    reasoning_effort="off",
).to(model.device)


outputs = model.generate(**inputs, max_new_tokens=512)
print(processor.batch_decode(outputs, skip_special_tokens=True))
```

**Tool calling**

We can also provide tools that the model can use to solve the request. This is how you would do it.

```py
def get_current_temperature(location: str, unit: str):
    """
    Get the current temperature at a location.

    Args:
        location: The location to get the temperature for, in the format "City, Country"
        unit: The unit to return the temperature in. (choices: ["celsius", "fahrenheit"])
    """
    return 22.0  # A real function would call a weather API here

messages = [{"role": "user", "content": "Hey, what's the temperature in Paris right now?"}]
inputs = processor.apply_chat_template(
    messages,
    tools=[get_current_temperature],
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
    reasoning_effort="off", 
).to(model.device)


outputs = model.generate(**inputs, max_new_tokens=512)
print(processor.batch_decode(outputs, skip_special_tokens=True))
```

### llama.cpp

Qwen4-35B-A3B comes with day-0 llama.cpp and Llama App support. We ship 3 quantized versions to the Hub, specifically `Q4_K_M` 4-bit, `Q6_K` 6-bit and `Q8_0` 8-bit. You can find them [in this GGUF repository](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF).

```sh
# llama serve  
llama serve -hf ggml-org/Qwen4-35B-A3B-GGUF:Q6_K
```

```sh
# llama cli  
llama cli -hf ggml-org/Qwen4-35B-A3B-GGUF:Q6_K
```

MTP speculative decoding is supported out of the box. You simply need to enable it using the `--spec-type` and `--spec-draft-n-max` options. We got great results using 3 draft tokens: generation speed increased 22% on an Apple Silicon M5 with the Q4 quant.

```sh
llama serve -hf ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M --spec-type draft-mtp --spec-draft-n-max 3
```

### MLX

Qwen4-35B-A3B runs on Apple Silicon with oMLX and mlx-lm.  

oMLX uses custom Metal kernels for QSA and the gated residual. It also supports image input, MTP and PLE offloading to SSD, with [oQ quants](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e) optimized for oMLX and mlx-lm.

mlx-lm support for the language model is on its way to the official repository. Pass `--chat-template-config '{"reasoning_effort": "low"}'` to change the reasoning effort.

```sh
mlx_lm.generate --model mlx-community/Qwen4-35B-A3B-4bit-text \ 
  --prompt "Explain sparse attention like I am 5" \
  --max-tokens 4096
```

### SGLang and vLLM

Qwen4-35B-A3B runs on vLLM and SGLang with their dedicated `qwen4` images. The recipes below serve the BF16 checkpoint on a single NVIDIA H200 141GB, with MTP speculative decoding (2 draft tokens), and with tool calling and reasoning enabled. For more recipes, check the [vLLM docs](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) and the [SGLang docs](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B).

#### vLLM

```sh
docker run --gpus all --shm-size 16g -p 8000:8000 \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    -e HF_TOKEN \
    vllm/vllm-openai:qwen4 \
    --model Qwen/Qwen4-35B-A3B \
    --trust-remote-code \
    --max-model-len auto \
    --kv-cache-dtype nvfp4 \
    --attention-config.indexer_kv_dtype fp8 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen4 \
    --reasoning-parser qwen4 \
    --speculative-config '{"method": "mtp", "num_speculative_tokens": 2, "index_share_for_mtp_iteration": true}'
```

In our benchmarks with this setup, a single request generates \~330 tokens per second (\~90 ms to first token), and the server sustains \~2,660 output tokens per second across 64 concurrent requests.

#### SGLang

```sh
docker run --gpus all --shm-size 16g -p 30000:30000 \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    -e HF_TOKEN \
    lmsysorg/sglang:qwen4 \
    python3 -m sglang.launch_server \
    --model-path Qwen/Qwen4-35B-A3B \
    --host 0.0.0.0 \
    --port 30000 \
    --trust-remote-code \
    --qsa-indexer-dtype fp8_e4m3 \
    --linear-attn-prefill-backend flashinfer \
    --linear-attn-decode-backend flashinfer \
    --linear-attn-verify-backend triton \
    --mamba-ssm-dtype bfloat16 \
    --tool-call-parser qwen4 \
    --reasoning-parser qwen4 \
    --speculative-algorithm NEXTN \
    --speculative-num-steps 2 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 3
```

In our benchmarks with this setup, a single request generates \~260 tokens per second (\~80 ms to first token), and the server sustains \~2,180 output tokens per second across 64 concurrent requests.

Both servers expose an OpenAI-compatible API, so you can send Chat Completions requests with text, image, or video inputs, and adjust the reasoning effort (`xhigh`, `high`, `low`, or `off`) via `chat_template_kwargs` (use port 30000 for SGLang):

```sh
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen4-35B-A3B",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What do you see in this image?"},
                    {"type": "image_url", "image_url": {"url": "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/rabbit.png"}}
                ]
            }
        ],
        "max_tokens": 1024,
        "chat_template_kwargs": {"reasoning_effort": "low"}
    }'
```

## **Reinforcement Learning of Qwen 4 for cyber defense with TRL**

Use the [Qwen4 harness-adapter recipe](https://huggingface.co/spaces/trl-lib/trl-recipes-qwen4#/harness-adapters/Qwen4-35B-A3B) to train a model that triages security alerts and cites the evidence behind each decision.

### The pipeline

We will use [`AsyncGRPOTrainer`](https://huggingface.co/docs/trl/en/async_grpo_trainer) in TRL to train Qwen4-35B-A3B to label vulnerabilities and cite evidence from the code base.

!["Alert triage training loop in which Qwen4 with LoRA samples replies, a verifier checks labels and evidence, and GRPO updates the adapter.](https://huggingface.co/buckets/huggingface-projects/qwen-release-assets/resolve/qwen4-alert-triage-training-pipeline.png)


First, we **send a case to Qwen4**. Give it a sanitized alert and its evidence records. For example, in a case with repeated sign-in failures and incomplete device data, the analyst’s expected reply might be to escalate and cite events like “A17”.

Next, we **sample and score replies**. vLLM samples several replies for the same alert. Each reply earns a reward of 1 when its triage label and citations match the analyst’s criteria, and 0 otherwise.

Then **we update the adapter.** TRL’s asynchronous GRPO trainer uses the relative rewards within each group of replies to update the LoRA adapter.

Finally, we **evaluate held-out incidents.** Give the base model and saved adapters the same cases and decoding settings. Compare triage label accuracy, citation accuracy, and missed escalations.

### Run the pipeline on Hugging Face Jobs

Use a two-GPU Job and a CUDA image with the trainer, vLLM, and the triage verifier. The bucket has a script that runs vLLM on one GPU and training on the other.

Sign in with hf auth login, then replace `<your-org>` with the namespace of your writable triage-runs bucket. Jobs mounts the model and triage dataset as inputs and the bucket for rewards and checkpoints.

```sh
hf jobs run --name qwen4-alert-triage \
  --flavor h200x2 --timeout 3h \
  --secrets HF_TOKEN \
  --volume hf://Qwen/qwen4-35b-a3b:/model \
  --volume hf://datasets/burtenshaw/alert-triage:/triage \
  --volume 'hf://buckets/<your-org>/triage-runs:/outputs' \
  ghcr.io/openenv/qwen4-triage:latest \
  /opt/qwen4/train-triage /model /triage /outputs
```

Use hf jobs logs `JOB_ID` to follow training and retrieve the saved checkpoints from the bucket.

### Training reward and cyber evaluation

Each point shows the mean reward of the training rollouts scored at that logging step. The verifier rewards successful outcomes and adds a small bonus for using fewer tool calls. Use the held-out CyberDefense Bench results to help choose which checkpoint to keep.

!["Qwen4-35B-A3B Pi v3 mean rollout reward by optimizer update, with a slightly rising trend through update 122."](https://huggingface.co/buckets/huggingface-projects/qwen-release-assets/resolve/qwen4-pi-v3-rollout-reward.png)

On the same 12 held-out CyberDefense Bench tasks, the base model passed **4/12**, the update-50 adapter passed **6/12**, and the update-100 adapter passed **3/12**. The earlier checkpoint performed best on this sample, even as the overall training reward trended upward.

If you train your own adapter, share it on the hub!

## Demos

We used Qwen4-35B-A3B with the Pi coding agent and paired it with some skills to see what it can do zero-shot.

All the html files and videos can be found [here](https://huggingface.co/buckets/huggingface-projects/qwen-release-assets).

**Animation videos**

We asked Qwen to make an introduction video to [a speculative decoding benchmarking tool](https://github.com/merveenoyan/specbench/blob/main/README.md) we developed. It picked up frontend design skills from Google and web animation skills from Vercel and built an introductory video you can find below.

<video controls playsinline preload="metadata" src="https://huggingface.co/buckets/huggingface-projects/qwen-release-assets/resolve/specbench-vid.mp4"></video>


**Slide Deck**

We asked Qwen4-35B-A3B make a presentation with just this prompt “make an educational slide deck on how llama app and llama.cpp relates to each other, [here's the docs](https://llama.app/docs/introduction)  use the similar branding on the website for the slide deck”

Qwen picked up the frontend-slides skill and asked us follow-up questions about density and audience, we asked it to build a slide deck for developers with high information density and it built the below slide deck.

<video controls playsinline preload="metadata" src="https://huggingface.co/buckets/huggingface-projects/qwen-release-assets/resolve/llama-cpp-app.mp4"></video>

**Real-time scene generation**

We asked Qwen4-35B-A3B to generate a scenery of a cinematic flight over mountains and clouds with no skills. You can find the prompt in the traces.

<video controls playsinline preload="metadata" src="https://huggingface.co/buckets/huggingface-projects/qwen-release-assets/resolve/flight.mp4"></video>

## Cloud Deployments

### AWS SageMaker AI

Qwen4-35B-A3B can be deployed on Amazon SageMaker AI with the Hugging Face vLLM container for SageMaker (`public.ecr.aws/huggingface/huggingface/hubcap:vllm-qwen4`), which reads the vLLM arguments from `SM_VLLM_*` environment variables. As SageMaker AI only pulls images from a private Amazon ECR repository, create a pull through cache rule for Amazon ECR Public (once per region), and cache the image in your account:

```shell
aws ecr create-pull-through-cache-rule \
    --ecr-repository-prefix ecr-public \
    --upstream-registry-url public.ecr.aws \
    --region us-east-1

aws ecr batch-get-image \
    --repository-name ecr-public/huggingface/huggingface/hubcap \
    --image-ids imageTag=vllm-qwen4 \
    --region us-east-1
```

Caching the image takes a few minutes, and requires permissions to create Amazon ECR repositories and pull through cache rules.

The recipe below serves the FP8 checkpoint on an `ml.p5.4xlarge` instance (1 x NVIDIA H100 80GB), with LMCache disabled as the hybrid attention layers of Qwen4-35B-A3B aren't supported by it:

```python
import json
import os

import boto3

region = "us-east-1"
name = "qwen4-35b-a3b"

sagemaker = boto3.client("sagemaker", region_name=region)
account_id = boto3.client("sts").get_caller_identity()["Account"]

sagemaker.create_model(
    ModelName=name,
    ExecutionRoleArn=os.getenv("SAGEMAKER_ROLE_ARN"),
    PrimaryContainer={
        "Image": f"{account_id}.dkr.ecr.{region}.amazonaws.com/ecr-public/huggingface/huggingface/hubcap:vllm-qwen4",
        "Environment": {
            "HF_ENABLE_LMCACHE": "0",
            "SM_VLLM_MODEL": "Qwen/Qwen4-35B-A3B-FP8",
            "SM_VLLM_TRUST_REMOTE_CODE": "true",
            "SM_VLLM_MAX_MODEL_LEN": "auto",
            "SM_VLLM_KV_CACHE_DTYPE": "nvfp4",
            "SM_VLLM_ENABLE_AUTO_TOOL_CHOICE": "true",
            "SM_VLLM_TOOL_CALL_PARSER": "qwen4",
            "SM_VLLM_REASONING_PARSER": "qwen4",
            "SM_VLLM_SPECULATIVE_CONFIG": json.dumps({"method": "mtp", "num_speculative_tokens": 2, "index_share_for_mtp_iteration": True}),
        },
    },
)

sagemaker.create_endpoint_config(
    EndpointConfigName=name,
    ProductionVariants=[
        {
            "VariantName": "AllTraffic",
            "ModelName": name,
            "InstanceType": "ml.p5.4xlarge",
            "InitialInstanceCount": 1,
            "ContainerStartupHealthCheckTimeoutInSeconds": 1800,
        }
    ],
)

sagemaker.create_endpoint(EndpointName=name, EndpointConfigName=name)
sagemaker.get_waiter("endpoint_in_service").wait(EndpointName=name)
```

### Google Cloud

You can deploy Qwen4-35B-A3B on [Gemini Enterprise Agent Platform](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/open-models/vllm/use-vllm) (formerly Vertex AI) with the [Hugging Face vLLM container for Google Cloud](https://github.com/huggingface/gcloud-containers). The recipe below runs the vLLM setup above on an `a3-highgpu-2g` instance (2 x NVIDIA H100 80GB).

```shell
pip install google-cloud-aiplatform openai --upgrade
```

```python
import os

from google.cloud import aiplatform

aiplatform.init(project=os.getenv("PROJECT_ID"), location="us-central1")

model = aiplatform.Model.upload(
    display_name="qwen4-35b-a3b",
    serving_container_image_uri="us-docker.pkg.dev/huggingface-public/containers/vllm:qwen4",
    serving_container_args=[
        "--model=Qwen/Qwen4-35B-A3B",
        "--trust-remote-code",
        "--max-model-len=auto",
        "--kv-cache-dtype=nvfp4",
        "--attention-config.indexer_kv_dtype=fp8",
        "--enable-auto-tool-choice",
        "--tool-call-parser=qwen4",
        "--reasoning-parser=qwen4",
        '--speculative-config={"method": "mtp", "num_speculative_tokens": 2, "index_share_for_mtp_iteration": true}',
        "--tensor-parallel-size=2",
    ],
    serving_container_invoke_route_prefix="/*",
    serving_container_shared_memory_size_mb=192 * 1024,  # weights are downloaded to /dev/shm
    serving_container_deployment_timeout=3600,
)

endpoint = aiplatform.Endpoint.create(display_name="qwen4-35b-a3b", dedicated_endpoint_enabled=True)

model.deploy(
    endpoint=endpoint,
    machine_type="a3-highgpu-2g",
    accelerator_type="NVIDIA_H100_80GB",
    accelerator_count=2,
    deploy_request_timeout=3600,
)
```

Once deployed, send OpenAI-compatible requests to the dedicated endpoint:

```python
import google.auth
from google.auth.transport.requests import Request
from openai import OpenAI

credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
credentials.refresh(Request())

client = OpenAI(
    base_url=f"https://{endpoint.dedicated_endpoint_dns}/v1/{endpoint.resource_name}/invoke/v1",
    api_key=credentials.token,
)

response = client.chat.completions.create(
    model="Qwen/Qwen4-35B-A3B",
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What do you see in this image?"},
                {"type": "image_url", "image_url": {"url": "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/rabbit.png"}},
            ],
        }
    ],
    max_tokens=1024,
    extra_body={"chat_template_kwargs": {"reasoning_effort": "low"}},
)
print(response.choices[0].message.content)
```

When you're done, delete the resources with `endpoint.delete(force=True)` and `model.delete()` to stop paying for the instance.

### Inference Endpoints

Both Qwen4-35B-A3B and Qwen4-35B-A3B-FP8 are available in the [Inference Endpoints Catalog](https://endpoints.huggingface.co/catalog), so you can deploy either with a tested vLLM recipe on 1 x NVIDIA H200 141GB with the `hf` CLI:

```shell
pip install huggingface_hub openai --upgrade
hf endpoints catalog deploy --repo Qwen/Qwen4-35B-A3B --name qwen4-35b-a3b
```

To deploy the FP8 checkpoint instead, use `--repo Qwen/Qwen4-35B-A3B-FP8`. Run `hf endpoints catalog ls` to list the other recipes, such as 2 x NVIDIA H200 141GB, and deploy one with `--recipe`. Once the endpoint is running, send OpenAI-compatible requests to it:

```python
from huggingface_hub import get_inference_endpoint, get_token
from openai import OpenAI

endpoint = get_inference_endpoint("qwen4-35b-a3b").wait()
client = OpenAI(base_url=f"{endpoint.url}/v1", api_key=get_token())

response = client.chat.completions.create(
    model="Qwen/Qwen4-35B-A3B",
    messages=[{"role": "user", "content": "Explain sparse attention like I am 5"}],
    max_tokens=1024,
    extra_body={"chat_template_kwargs": {"reasoning_effort": "low"}},
)
print(response.choices[0].message.content)
```

When you're done, delete the endpoint with `hf endpoints delete qwen4-35b-a3b`.

### Microsoft Foundry

Both Qwen4-35B-A3B and Qwen4-35B-A3B-FP8 are available in the Hugging Face collection on [Microsoft Foundry](https://ai.azure.com), so you can deploy them within your own Azure subscription on managed compute, powered by vLLM with an OpenAI-compatible API:

| Hugging Face Hub | Microsoft Foundry |
|---|---|
| [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) | `qwen--qwen4-35b-a3b` |
| [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | `qwen--qwen4-35b-a3b-fp8` |

You can deploy them from the Foundry portal (Discover > Models, filtering by Hugging Face), or with the Azure SDK for Python, given an existing Microsoft Foundry resource. Each model comes with ready-to-use deployment templates for NVIDIA A100 and H200 instances, at up to 1M context.

The recipe below serves Qwen4-35B-A3B with the template for 1 x NVIDIA H200 141GB at the full 1M context, with MTP, tool calling and reasoning enabled. In our benchmarks of this same recipe on 1 x NVIDIA H200 141GB with vLLM, a single request generates \~315 tokens per second (\~95 ms to first token), and it sustains \~2,590 output tokens per second across 64 concurrent requests.

```shell
pip install azure-identity azure-mgmt-cognitiveservices==15.0.0b6 openai
```

```python
import os

from azure.identity import DefaultAzureCredential
from azure.mgmt.cognitiveservices import CognitiveServicesManagementClient

client = CognitiveServicesManagementClient(
    credential=DefaultAzureCredential(),
    subscription_id=os.getenv("SUBSCRIPTION_ID"),
)

deployment = client.managed_compute_deployments.begin_create_or_update(
    resource_group_name=os.getenv("RESOURCE_GROUP"),
    account_name=os.getenv("ACCOUNT_NAME"),  # your Microsoft Foundry resource name
    deployment_name="qwen--qwen4-35b-a3b",
    resource={
        "sku": {"name": "GlobalManagedCompute", "capacity": 1},
        "properties": {
            "model": "azureml://registries/azure-huggingface/models/qwen--qwen4-35b-a3b/versions/1",
            "deploymentTemplate": "azureml://registries/azure-huggingface/deploymenttemplates/qwen--qwen4-35b-a3b--1m-nvidia-h200/labels/latest",
            "acceleratorType": "H200_141GB",
            "versionUpgradeOption": "OnceNewDefaultVersionAvailable",
        },
    },
).result()
```

Once deployed, send requests with the OpenAI Python SDK, using the deployment name as the model. Note that the deployment can't reach the internet by default, so images need to be sent base64-encoded rather than as URLs:

```python
import base64
from urllib.request import urlopen

from openai import OpenAI

image_url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/rabbit.png"
image = base64.b64encode(urlopen(image_url).read()).decode("utf-8")

api_key = client.accounts.list_keys(
    resource_group_name=os.getenv("RESOURCE_GROUP"),
    account_name=os.getenv("ACCOUNT_NAME"),
).key1

openai_client = OpenAI(
    base_url=f"https://{os.getenv('ACCOUNT_NAME')}.services.ai.azure.com/openai/v1",
    api_key=api_key,
)

response = openai_client.chat.completions.create(
    model="qwen--qwen4-35b-a3b",
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What do you see in this image?"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}},
            ],
        }
    ],
    max_completion_tokens=1024,
    extra_body={"chat_template_kwargs": {"reasoning_effort": "low"}},
)
print(response.choices[0].message.content)
```

When you're done, delete the deployment with `client.managed_compute_deployments.begin_delete(resource_group_name=..., account_name=..., deployment_name="qwen--qwen4-35b-a3b").result()` to stop paying for the instance. For more details, check the [Hugging Face on Microsoft Azure documentation](https://huggingface.co/docs/microsoft-azure).

### Dell Enterprise Hub

Qwen4-35B-A3B is available on the [Dell Enterprise Hub](https://dell.huggingface.co/authenticated/models/Qwen/Qwen4-35B-A3B), with optimized recipes for Dell AI Servers. Note that unlike the options above, this is an on-premises deployment rather than a managed cloud offering, so you need to own or have access to a Dell AI Server. To deploy it, install the `dell-ai` CLI:

```sh
pip install dell-ai && dell-ai login
```

And use it to deploy Qwen4-35B-A3B on e.g., a Dell PowerEdge XE9680 with NVIDIA H200:

```sh
dell-ai models deploy --model-id Qwen/Qwen4-35B-A3B \
    --engine docker \
    --platform-id xe9680-nvidia-h200 \
    --gpus 1
```

## **Wrapping Up**

We are very glad to partner with the Qwen team to ship Qwen4-35B-A3B, a high-quality mid-sized model for local setups. We are excited to see what you can do with it, give it a try and let us know what you think in the comments!
