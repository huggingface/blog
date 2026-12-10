---
title: "Copy hundreds of terabytes from S3 into Hugging Face Buckets"
thumbnail: /blog/assets/hf-s3ream/thumbnail.png
authors:
- user: glutamatt
  org: huggingface
---

# Copy hundreds of terabytes from S3 into Hugging Face Buckets

Today we introduce hf-s3ream, a tool that copies data from an AWS S3 bucket into a [Hugging Face Storage Bucket](https://huggingface.co/docs/hub/storage-buckets). You can start it from a terminal or from a web page. The copy itself runs on [HF Jobs](https://huggingface.co/docs/hub/jobs), billed by the minute. Many jobs share the work, so the data moves fast from cloud to cloud, and none of it goes through your laptop or your network.

hf-s3ream is built for large datasets: many terabytes, and hundreds of thousands of files. It is open source, and it is the tool we suggest to partners who bring large datasets from S3.

To use it from a terminal, install it as an extension of the `hf` CLI, and start a copy:

```bash
# if you don't have the hf CLI yet (version 2.4 or later):
curl -LsSf https://hf.co/cli/install.sh | bash

# add the hf-s3ream extension
hf extensions install glutamatt/hf-s3ream

# start the copy
hf s3ream s3://my-bucket/my/prefix/ hf://buckets/my-org/my-bucket
```

You can also start it from your browser: the [hf-s3ream Space](https://huggingface.co/spaces/glutamatt/hf-s3ream) is the web interface of the tool, on Hugging Face. There is nothing to install. A live graph shows the copy's progress and its cost.

If you close the terminal or the browser tab, the copy keeps going. To follow it again later, run `hf s3ream attach` from any terminal, or open the Space again with the same address, which names the copy.

Before starting, both show you a plan with the estimated time and cost. Then many copy jobs run in parallel, and the tool checks the destination once they're done. These jobs write with [Xet](https://huggingface.co/docs/hub/xet/index), the storage system of the Hub, which uploads only the chunks that the storage does not have yet. So when a part of the copy fails and starts again, or when you run the copy again, the data already stored is not uploaded again. In one test run on public data, hf-s3ream copied 30.2 TiB across 756,592 files in 17 minutes, for $21 worth of Jobs.

## When to use hf-s3ream

Say your data is in S3 and you want it in a [Hugging Face Bucket](https://huggingface.co/blog/storage-buckets). Today there are three common ways to move it:

- **Mount the S3 bucket with `mount-s3` and run `hf sync`.** This is the usual starting point. It needs no local disk, and since the data goes through the Xet client, only new chunks get uploaded.
- **Use rclone with the Hub's S3-compatible gateway.** It doesn't need a local disk either, but it sends every byte.
- **Run a script in a job.** This works for a folder of moderate size if you don't want to manage a machine.

With a mount or with rclone, the data goes through a machine that you run. That is fine for a few hundred gigabytes, but for tens of terabytes it becomes hard work: you must choose the machine, keep it running for hours or days, and watch it, and if something fails, you start the copy again. The network card of this machine also limits the speed.

For a very large S3 folder, hf-s3ream removes the machine. Each copier is a job with its own path from S3 to the bucket, so more copiers copy more data at the same time. This works until another limit stops it: one very large file, a very large number of small files, or the storage itself.

Like `hf sync`, hf-s3ream writes with Xet, the storage system of the Hub. Xet cuts files into chunks, and [sends only the chunks that the storage does not have yet](https://huggingface.co/docs/hub/xet/deduplication). If you run the copy a second time with `--skip-existing`, it skips the files that are already in the bucket with the same size.

**If `hf sync` or rclone already works for you, keep it.** They are simpler, and hf-s3ream is for the cases where the machine in the middle is the problem.

## Two ways to start the same copy

You can use hf-s3ream from a terminal, with the CLI, or from your browser, with the Space. Both start the same jobs, with the same plan and the same check at the end, so choose the one you like:

| | The CLI (terminal) | The Space (browser) |
|---|---|---|
| To install | the `hf` CLI and one extension | nothing |
| AWS credentials | your environment, or your AWS CLI profile (SSO too) | keys that you type in the Space |
| To follow the copy | live progress in the terminal; `attach` to follow it again later, from any terminal | a live graph of all the jobs, with the cost of each one; open the same address again to follow it later |
| Good for | scripts and AI agents; `status` and `stop` from anywhere | no setup; watching a copy live |

Both follow the same three steps:

1. **The plan.** A small test job, the "dry-run", lists the source from the Hugging Face side, which also checks that the jobs can really read it. It finds the AWS region of the bucket, counts the files and the bytes, and proposes a plan: the machine type of the copiers, how the work is cut into parts, how many copiers can run at the same time, a time limit, and the expected time and cost. On a very large bucket, it lists for two minutes only and makes the plan from that part, so the time and cost it shows are a minimum. If the destination bucket does not exist, the tool creates it as a private bucket: the CLI does it after you confirm, and the Space when you click **Analyze**.
2. **The copy.** Once you confirm, a single "planner" job starts and runs the whole copy. While it runs, you see the bytes and files copied, the number of copiers, and the cost so far. You can close the terminal or the browser tab: the copy keeps going. You can also stop it at any time, from the CLI, the Space or your Jobs page (see below).
3. **The check.** When all copiers are done, the planner lists the destination and compares it with the plan: first the number of files and bytes in each part, then the names and sizes where they differ. It does not compare the content of the files, as there is no checksum. You get the result, with the files and bytes copied and the cost. If files are missing, the planner's log names up to ten of them, with the command that copies each incomplete part again, and the Space shows these names too. More details: [Verification](https://github.com/glutamatt/hf-s3ream/blob/main/docs/DESIGN.md#verification).

Your Hugging Face account needs a positive [credit balance](https://huggingface.co/settings/billing). Pre-paid credits count, and so do the monthly credits of a PRO, Team or Enterprise plan. A public source needs no AWS key at all, for example the buckets of the [AWS Open Data registry](https://registry.opendata.aws/).

### The hf-s3ream CLI

`hf s3ream` is an extension of the [`hf` command line](https://huggingface.co/docs/huggingface_hub/guides/cli-extensions), and it uses your `hf auth login` token. It takes the AWS credentials from your environment or from your AWS CLI profile (SSO too), and for a public bucket, you add `--no-sign-request`.

```bash
hf extensions install glutamatt/hf-s3ream
hf s3ream s3://my-bucket/my/prefix/ hf://buckets/my-org/my-bucket/some/path
```

Each file keeps its path below the source folder: `my/prefix/a/b.bin` becomes `some/path/a/b.bin` in the bucket.

- `--dry-run` stops after the plan. It copies nothing and creates nothing.
- During the copy, press `d` to leave it while it continues. Later, from the same machine or another one, `hf s3ream attach <run>` follows the copy again until its end. `status` shows where the copy is and `stop` stops it, also for a copy that you started in the browser.
- For scripts and AI agents: `--json` prints one JSON event per line. `--yes` starts without a question. `--detach` returns as soon as the copy has started. `--max-cost` refuses to start if the cost is higher than your budget.
- `--namespace my-org` runs the jobs in an organization, and bills them to it.

All options and exit codes are in the [CLI README](https://github.com/glutamatt/hf-s3ream/blob/main/cli/README.md).

![hf s3ream in a terminal: the plan with its time and cost, then the live progress](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/hf-s3ream/terminal-copy.png)

*The figures of the first copy below (30.2 TiB, 756,592 files, 17 min). The names are examples.*

### The hf-s3ream Space

The [Space](https://huggingface.co/spaces/glutamatt/hf-s3ream) is a static page with no server of its own: your browser talks directly to the Hugging Face API. Sign in with Hugging Face, type the source and the destination, then AWS keys that can read the source. For a public source, switch on **Public bucket** instead, and the Space sends no keys at all.

- **Analyze** shows the plan. If the bucket already exists, the Space also shows whether it is public or private, so check it before you copy private data.
- **Run copy** starts the planner, and the Space draws the whole copy on one live graph, with the cost of each job read from your billing.
- At the end, the Space shows the result of the check, and one more line gives the total: the copier jobs, the billed minutes, the cost, and the cost per TiB copied.
- **Stop copy** stops the copy while the tab is open. The address in your browser then names the copy: open it again, even after you close the tab, and the Space shows the copy again, from its start. You can also follow it with `hf s3ream attach` or on your [Jobs page](https://huggingface.co/jobs).

![The Space during a copy: the throughput grows as the fleet grows, with the files, the time left and the cost so far](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/hf-s3ream/space-copy.png)

*The demo mode of the Space, which replays the third copy in the table below. Its costs are not real.*

**To stop a copy from anywhere**, cancel the planner job on your [Jobs page](https://huggingface.co/jobs): the planner then cancels its copiers, and a copier also cancels itself when its planner has ended. Files that are already copied stay in the bucket. To finish the copy later, run it again with `--skip-existing` (**Skip existing** in the Space), so that the files already there with the same size are skipped.

**A source that grows during the copy** does not make the copy fail. The planner lists the source once, at the start, so files that arrive after this list are not copied. They do not count as a failure, and the end of the copy says how many there are. To copy them, run the copy again with `--skip-existing`: the CLI prints the command, and in the Space, you switch on **Skip existing**. The [user guide](https://github.com/glutamatt/hf-s3ream/blob/main/docs/GUIDE.md#run-a-copy-again) and the [design page](https://github.com/glutamatt/hf-s3ream/blob/main/docs/DESIGN.md#a-source-that-grows-during-the-copy) give the details.

## Four copies of public data

On 25 November and 2 December 2026, I copied four folders of satellite images (NOAA's GOES satellites) from the [AWS Open Data registry](https://registry.opendata.aws/) into private test buckets. Each file is 40 to 50 MiB, and I had never copied this data before, so the storage did not already have its chunks.

| Started from | Source | Files | Data | Time | Copiers at the same time | Jobs cost |
|---|---|---|---|---|---|---|
| `hf s3ream` | `s3://noaa-goes18/ABI-L1b-RadF/2026/` | 756,592 | 30.2 TiB | 17 min | 16 → 60 | $21.32 |
| the Space | `s3://noaa-goes17/ABI-L1b-RadF/2018/` | 175,775 | 8.2 TiB, verified | 9 min | 16 → 36 | $5.07 |
| the Space | `s3://noaa-goes18/ABI-L1b-RadF/2024/` | 838,802 | 32.9 TiB, verified | 25 min | 16 → 64 | $25.02 |
| `hf s3ream` | `s3://noaa-goes18/ABI-L1b-RadF/2025/` | 839,981 | 32.8 TiB, verified | 20 min | 16 → 56 | $23.66 |

The time goes from the start of the planner to its end: the list, the copy and the check. The first folder was still receiving new files during the copy, so this copy is not marked "verified". The jobs cost between $0.62 and $0.76 per TiB copied, while AWS and the bucket storage are billed separately (see [What it costs](#what-it-costs)). The first three copies ran with an earlier rule for the number of copiers, which let it grow further past the point where more copiers stop helping. The fourth copy ran with the current rule ([below](#how-many-copiers-run-at-the-same-time)).

### What to expect for your bucket

![Throughput against copiers running](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/hf-s3ream/throughput-per-copier.png)

*Two copies of NOAA data that the storage had never seen (GOES-18, years 2023 and 2024), so every byte was uploaded and checked. The speed was measured while the number of copiers grew: up to about 40 copiers, each new copier adds about 1.1 GiB/s, and above about 45 copiers, the speed stays near 43 GiB/s.*

Two limits decide the time of a copy:

- **The bytes.** On these copies, each copier sent about 1.1 GiB/s. A copy starts with 16 copiers and adds 4 each minute while throughput keeps growing, up to 64 at the same time.
- **The files.** The destination registers about 1,000 files per second for each bucket, and this is the flat part of the graph: 43 GiB/s of files of about 42 MiB is about 1,000 files per second. With small files, this is the limit, even with more copiers: 10 million files, for example, take about three hours.

The time of a copy is about the longer of these two times, and the dry-run does this calculation for you, on your own bucket, with the estimated cost. The actual run may differ, because the speed also depends on the chunks that the storage already has ([lesson 4 below](#what-i-learned-when-i-built-it)) and on how busy the shared storage is at that moment. The figure of 1,000 files per second is the one I measured, and the plan uses it too ([The plan](https://github.com/glutamatt/hf-s3ream/blob/main/docs/DESIGN.md#the-plan)).

## How it works

One planner job lists the source once and cuts the list into parts of similar size, called "ranges". It starts one copier job for each range and watches them: if a copier fails, the planner starts it again, and at the end, it checks the result.

The planner never touches the data: each copier reads its own range from S3 and writes it to the bucket. The data stays in memory, and no file is written to a disk. The [architecture page](https://github.com/glutamatt/hf-s3ream/blob/main/docs/ARCHITECTURE.md) has a diagram of the jobs and of each step of a copy.

### How many copiers run at the same time

If there are too few copiers, the copy is slow. But each extra copier costs money, and past a certain point it only adds work for the shared storage. So the planner decides the number of copiers while the copy runs:

- **Each copier sends as fast as it can.** It slows down only when the storage answers "slow down" (errors 429 and 5xx).
- **The planner adds copiers only while they help.** It measures all the copiers every two minutes, and adds more only while they make the copy faster.
- **The planner follows the storage.** When more copiers do not make the copy faster, the planner goes back to the best number of copiers that it measured. When the storage answers more slowly, it uses fewer copiers.

![Fleet size and throughput during a 32.8 TiB copy](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/hf-s3ream/fleet-timeline.png)

*The fourth copy: 839,981 files, 32.8 TiB. The number of copiers grows from 16 to 56, but the speed stops near 40 to 44 GiB/s at about 42 copiers. More copiers do not make the copy faster, so the planner goes back to 42 copiers, the best number that it measured. Then no range is left to start, and the last copiers end.*

The exact rule, and the reasons for it: [Adaptive concurrency](https://github.com/glutamatt/hf-s3ream/blob/main/docs/ADAPTIVE-CONCURRENCY.md#the-rule).

## Your keys and tokens

Your AWS keys go from your machine (terminal) or from your browser (Space) to the Hugging Face API, which keeps them as [encrypted job secrets](https://huggingface.co/docs/hub/jobs-configuration#environment-variables-and-secrets). The Space has no server of its own, so your keys go nowhere else. The planner gives the keys to each copier, also as encrypted secrets, so you must trust the code that runs in these jobs. The CLI, the Space and the container image are all open source, and every copy runs a pinned release of the image (`hf s3ream --version` shows which one).

Still, give the copy the smallest key you can: a read-only key, for the source folder only (`s3:ListBucket` and `s3:GetObject`), that expires soon but not before the copy ends. A public source needs no key. Here is a minimal IAM policy for the folder `my/prefix/` of the bucket `my-bucket`:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": "s3:ListBucket",
      "Resource": "arn:aws:s3:::my-bucket",
      "Condition": { "StringLike": { "s3:prefix": ["my/prefix/*"] } }
    },
    {
      "Effect": "Allow",
      "Action": "s3:GetObject",
      "Resource": "arn:aws:s3:::my-bucket/my/prefix/*"
    }
  ]
}
```

With this policy, write the source with a `/` at the end: `s3://my-bucket/my/prefix/`. Without it, the list asks for a prefix that the policy does not allow, and the copy stops with `AccessDenied`. The [user guide](https://github.com/glutamatt/hf-s3ream/blob/main/docs/GUIDE.md#your-aws-credentials) has the same policy.

The jobs also need a Hugging Face token: your `hf auth login` token, or the token of your sign-in in the Space. Both can do more than the copy needs, as they can start jobs and create and write repositories and buckets. The token of the Space can also read your billing, and it stays in the secrets of the jobs until it expires, 60 hours after you sign in. The planner needs to start jobs and to write, while the copiers get the same token but only need to write. If you want a token with fewer rights, run the copy as one single program, with a token that cannot start jobs: `hf s3ream --local` on your machine, or the container in one single job.

## Limits, and when to use something else

- **Small copies.** For a few hundred gigabytes, `hf sync` with a mount, or rclone, is simpler.
- **What is copied.** Only the names and the bytes of the files in the folder: S3 versions, metadata, tags and original dates are not copied. The tool adds and replaces files, but it never deletes a file in the destination.
- **Some file names.** Buckets do not accept every S3 name: see the [rules for names](https://huggingface.co/docs/hub/storage-buckets-s3#object-key-naming). Names with an empty part, like `a//b`, are skipped and counted in the planner's log. Other names that the bucket refuses make their range fail, and the end of the copy says so.
- **Buckets that only accept your private network (VPC).** HF Jobs run outside your AWS network, so they get a `403` error, even with valid keys. The dry-run shows this before the copy starts. In this case, run `hf s3ream --local` (or the container) from a machine inside the private network.
- **A source that changes during the copy.** The planner lists the source once, at the start. New files are counted separately (see above), but the plan does not follow other changes. So the tool fits migrations, archives and a source that only grows, but not a bucket where files are overwritten.
- **Very long copies.** The planner job has a time limit of 48 hours at most, and a sign-in in the Space lasts 60 hours, so in the Space, sign in just before you click **Run copy**. A planner that stops does not continue later from where it was: run the copy again with `--skip-existing`.
- **Requester Pays and KMS.** Requester Pays buckets do not work. Files encrypted with a KMS key also need the `kms:Decrypt` permission.
- **S3 only, for now.** Google Cloud Storage has an API like S3, and in a first test, the tool already copied files from a public bucket there, run as one single program. The planner does not support it yet: if you need it, say so in a [GitHub issue](https://github.com/glutamatt/hf-s3ream/issues).

More limits, and what to do: the [user guide](https://github.com/glutamatt/hf-s3ream/blob/main/docs/GUIDE.md#limits).

## What it costs

- **HF Jobs**, billed to your Hugging Face account by the minute, at the [published prices](https://huggingface.co/docs/hub/jobs-pricing). The plan shows an estimate before you start, and during the copy, the CLI and the Space show what the jobs have cost so far, from your billing. With `--namespace`, the billing of an organization does not give the cost of each job, so the cost shown is an estimate: the minutes of each job, times its price.
- **AWS data transfer and requests**, billed to the owner of the source bucket. The data that leaves AWS can be the largest cost of a migration, as the [migration guide](https://huggingface.co/docs/hub/storage-buckets-migration#where-to-run-a-large-migration) says, so check it with the AWS prices before you start. With many small files, the requests cost money too. For a public dataset, read the page of the dataset.
- **Bucket storage** on Hugging Face, at the [storage prices](https://huggingface.co/storage).

## Use case: Common Crawl

[Common Crawl](https://commoncrawl.org) gives a free and open copy of the web, called a crawl, and its main copy is in S3. Since April 2026, some crawls are also in a public Hugging Face Bucket, [commoncrawl/commoncrawl](https://huggingface.co/buckets/commoncrawl/commoncrawl), as Common Crawl [explains](https://commoncrawl.org/blog/getting-started-with-common-crawl-data-on-hugging-face). Common Crawl uses hf-s3ream to copy its recent crawls there: one crawl each month, of about half a million files.

[Malte Ostendorff](https://huggingface.co/malteos), at Common Crawl, does not use the planner: he runs the container as one single program, in one HF job, for hours. He chose this way because it is simple, the speed is enough for one crawl each month, and he did not want to give the job a token that can start other jobs. He also added the `--skip-existing` option to hf-s3ream, so that a stopped copy can start again and skip what is already in the bucket. The planner is for when time is important, and when it is not, one container is enough.

## What I learned when I built it

**1. Buckets are very different.** One bucket has millions of files of a few kilobytes, and another has a few files of 200 GiB. For small files, the fixed cost of each file takes most of the time, while a huge file is limited by the speed of one copier. So two ranges with the same number of bytes can take very different times, and the planner looks at the share of small files in each range to give each copier its own settings.

**2. Reads and uploads must run at the same time.** A copier reads the next part of a file while it uploads the current one, so a single large file is not slow. The reader runs on its own, and if it crashes, the crash could look like a normal end of file. So a copier finishes a file only when it got exactly the expected number of bytes.

**3. Memory is shared, so share it fairly.** At its start, a copier reads its memory limit, makes one pool of memory from it, and gives each big file a fair share of this pool.

**4. Some data is already there.** Xet uploads only the chunks that the storage does not have, so the same copy can be fast or slow, depending on what was uploaded before. It also means that a load test needs data that was never uploaded.

**5. Each file must be registered.** For one bucket, the storage registers about a thousand files per second, so with many small files, more copiers do not finish sooner. The copiers register small groups of files while they upload, and the plan counts the files, not only the bytes.

**6. The speed of jobs varies.** On the smaller types of jobs, the speed changes a lot from one job to the next, so for big copies, the plan proposes the larger `cpu-performance` type. It also gives each copier a few minutes of work, because each new copier waits for a machine and pays for every minute that it starts.

## Try it

- A first test, without AWS keys: choose a public bucket in the [AWS Open Data registry](https://registry.opendata.aws/), and run only the dry-run, which runs one short job on the smallest machine.
  - From your browser: open the [Space](https://huggingface.co/spaces/glutamatt/hf-s3ream), switch on **Public bucket**, and click **Analyze** (if the destination bucket doesn't exist yet, **Analyze** creates it as a private bucket).
  - From a terminal:

    ```bash
    hf extensions install glutamatt/hf-s3ream
    hf s3ream s3://<public-bucket>/<prefix>/ hf://buckets/<namespace>/<bucket> \
      --no-sign-request --dry-run
    ```

- Then copy a small folder of your own bucket, with `--max-cost`, before the whole bucket.
- The code and the documentation, under the Apache-2.0 license: [github.com/glutamatt/hf-s3ream](https://github.com/glutamatt/hf-s3ream). Start with the [user guide](https://github.com/glutamatt/hf-s3ream/blob/main/docs/GUIDE.md).
- Bugs, questions, ideas: [GitHub issues](https://github.com/glutamatt/hf-s3ream/issues).

Thanks to [Daniel van Strien](https://huggingface.co/davanstrien), [Lucain Pouget](https://huggingface.co/Wauplin) and [Malte Ostendorff](https://huggingface.co/malteos). Each of them added a feature that they needed: public sources, destination paths, and `--skip-existing`. Thanks also to [Rajat Arya](https://huggingface.co/rajatarya), from the Xet team, for the work on the storage side and the feedback on my tests, which shaped the fleet rule.
