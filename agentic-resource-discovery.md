---
title: "Agentic Resource Discovery 1.0 and Banyan: Connecting Agents to the World's Open Data"
thumbnail: /blog/assets/agentic-resource-discovery/thumbnail.gif
authors:
- user: evalstate
- user: rvguha
  guest: true
---

# Agentic Resource Discovery 1.0 and Open Knowledge Format : Connecting Agents to Data, Open and Private

**TL;DR:** Today we're announcing **Agentic Resource Discovery (ARD) 1.0** alongside NeuralWeb **Banyan**—an open dataset and live discovery service covering over **125,000 public variables** from publishers like the SEC, the World Bank, Eurostat, and the US Census. Banyan describes data sources in the **Open Knowledge Format (OKF)** rather than copying the underlying tables, so any agent can connect over MCP or ARD, find the exact variable it needs, and fetch live numbers straight from the publisher.

**TL;DR: Agentic Resource Discovery (ARD) 1.0** and the Open Knowledge Format (OKF) give agents a standard way to find and use data. **Banyan**, a discovery service built on both, covers over **125,000 public variables** from publishers like the SEC, the World Bank, Eurostat, and the US Census. It describes data sources in OKF rather than copying the underlying tables, so any agent can connect over MCP or ARD, find the exact variable it needs, and fetch live numbers straight from the publisher. Hugging Face hosts a copy of the catalog and a search Space over it, and the same protocol federates across private and public catalogs.

## ARD reaches 1.0: From tools and skills to data

Back in June, we [introduced Agentic Resource Discovery](https://huggingface.co/blog/agentic-resource-discovery-launch) alongside `hf discover`, giving agents a standard way to search for MCP servers, Agent Skills, and Spaces at runtime rather than hardcoding every capability in a config file or crowding thousands of tool descriptions into the context window.

**ARD reaches 1.0**, stabilizing the protocol around three core pieces:

- **One entry model with AI Catalog (`ai-catalog.json`).** Every ARD entry—and every search result—is now a standard [AI Catalog](https://github.com/Agent-Card/ai-catalog) entry (`/.well-known/ai-catalog.json`), sharing publisher-bound `urn:air` identifiers, semantic multi-version resolution, and `trustManifests` for contributor identity, provenance, and compliance attestations.
- **Open vocabularies via JSON-LD (`@context`).** Entries keep a compact default envelope while letting domains attach typed metadata—such as `okf:*` fields for statistical tables and financial concepts—that registries can index and filter on without changing the core specification.
- **Built-in federation with provenance.** Registries expose a simple HTTP `POST /search` baseline and can federate queries across upstream services while preserving `source` attribution and keeping credentials scoped to each boundary.

Because ARD envelopes are keyed by media type, the exact same discovery layer that surfaces an MCP server or an Agent Skill can also surface a **dataset**. That's where **OKF** (the [Open Knowledge Format](https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md)) comes in: if MCP describes tools and Skills describe instructions, OKF describes *data*—what a variable measures, its units and caveats, where it comes from, and how to query it—in plain Markdown and frontmatter that language models read naturally.

To put ARD 1.0 and OKF to work together, we're making **Banyan**, which was first published at banyan.neuralweb.dev available on Hugging Face, and federating Hugging Face's existing [Discover endpoint](https://huggingface-hf-discover.hf.space) with it so agents can search across tools, skills, and open data in one place.

## See Banyan in action

The easiest way to give an agent access to Banyan is to point any MCP client at `https://huggingface-banyan-search.hf.space/mcp` (Streamable HTTP, no API key required):

```bash
https://huggingface-banyan-search.hf.space/mcp
```

Now ask a question—without giving the agent any SEC or World Bank connectors, custom prompts, or pre-configured API docs:

> Did Apple spend more on R&D in 2023 than the whole of Spain?

Using Banyan's `search_datasets` tool (backed by ARD 1.0 search), the agent looks up Apple's research and development expense, R&D expenditure as a share of GDP, and GDP in current US dollars. Instead of returning a scraped web page or a pre-chunked passage, Banyan returns the matching **OKF data records**—concise variable cards paired with source-level access templates and caveats:

```markdown
---
type: Financial Statement Concept
title: Research and Development Expense — SEC EDGAR
description: Amount of expense for research and development. Includes cost for
  computer software product to be sold, leased, or otherwise marketed...
source: ./_access.md
taxonomy: us-gaap
concept: ResearchAndDevelopmentExpense
periodType: duration
unit: currency
representativeQueries:
  - What is the total expense for research and development?
  - Can you tell me the amount spent on research and development this period?
---

Reports `us-gaap:ResearchAndDevelopmentExpense` (duration) per company, by fiscal period,
from SEC XBRL filings:
  GET https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:0>10}/us-gaap/{concept}.json

Caveats (from sec-edgar/_access.md):
- Zero-pad `cik` to 10 digits (`{cik:0>10}`) after resolving ticker via company_tickers.json.
- Do not rely on `frame` (`CY<year>`) for non-calendar fiscal years; select `10-K` / `20-F`
  filings (~350–380 day duration) and read the fiscal year from `end[:4]`.
```

With the exact concept name, URL template, and filing caveats in hand—plus the corresponding OKF cards for the World Bank's `GB.XPD.RSDV.GD.ZS` and `NY.GDP.MKTP.CD` indicators—the agent calls the original publishers directly:

```http
GET https://data.sec.gov/api/xbrl/companyconcept/CIK0000320193/us-gaap/ResearchAndDevelopmentExpense.json
GET https://api.worldbank.org/v2/country/ESP/indicator/GB.XPD.RSDV.GD.ZS;NY.GDP.MKTP.CD?format=json&source=2&date=2020:2023&per_page=1000
```

And synthesizes the answer:

> Apple's R&D expense for fiscal 2023 (year ended 2023-09-30) was **$29.915B** from its 10-K at the SEC. Spain's 2023 R&D expenditure was **1.49%** of a **$1,619B** GDP—about **$24.2B**—from the World Bank WDI. So yes, by roughly **$5.7B**.

![How Banyan indexes OKF metadata and connects agents to live data](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/agentic-resource-discovery/banyan-pipeline.svg)

Nothing about the SEC or the World Bank had to be hardcoded into the agent.

## Faster, leaner, and a big win for smaller models

Banyan is retrieval-augmented generation, except what gets retrieved is a description of a data source rather than a passage of text—the agent still goes straight to the publisher for live numbers.

Even frontier models that *can* hunt down public data with a shell and an internet connection routinely burn turns rediscovering unfamiliar schemas from scratch. On one of our test questions about sled-dog populations in Greenland, a frontier model went straight to Statistics Greenland, checked *"farm animals"*, came up empty, and spent extra turns exploring before finding the table filed under *"tourism"*. Handing the model the right OKF record skips that guesswork.

For smaller open-weight models, the effect is even more pronounced. Knowledge of which publisher holds which indicator, under what table code and API convention, no longer needs to sit inside model weights—and adding new data sources requires zero retraining.

![Banyan cuts agent wall time, token usage, and inference cost](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/agentic-resource-discovery/banyan-efficiency.svg)

Across 18 multi-step public-data questions (five runs per model, 720 attempts per setup), giving agents live discovery cut **average wall time by 65%** (130.8s to 45.9s), **agent context and output tokens by 56%** (41.2k to 18.3k uncached + output tokens, and **83% fewer cumulative input tokens** across turns), and **average inference cost by 50%** (4.30¢ to 2.15¢, including discovery inference)—while matching or improving accuracy on every model tested.

## Files on disk, CPU Spaces, and federated private data

Looking at the OKF snippet above makes another finding easy to understand: at Banyan's current size, if you sync the [`huggingface/banyan-okf`](https://huggingface.co/buckets/huggingface/banyan-okf) bucket straight to disk and let a coding agent access the directory, it already works remarkably well. Because OKF records are plain, self-contained Markdown files, even simple file search gets agents to the right API fast.

Wrapping OKF in an ARD 1.0 service solves everything that breaks once you move past a single local directory:

- **Catalogs grow, and not every agent has a filesystem.** Syncing hundreds of thousands of files to every machine turns into `hosts.txt` before DNS—and assistants in browsers, mobile apps, or remote MCP clients can't grep a local disk at all.
- **Search can improve under the hood without touching the agent.** ARD decouples clients from how a registry ranks entries. As a practical note on how [`huggingface/banyan-search`](https://huggingface.co/spaces/huggingface/banyan-search) is set up: the entire 125,000+ document index runs self-contained on a standard Hugging Face CPU Space, using [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) over precomputed float16 vectors in memory to serve both the typed MCP tool and ARD `POST /search`—no external API keys, and queries never leave the Space. Pairing vector recall with a small decision-model reranker, as [`banyan.neuralweb.dev`](https://banyan.neuralweb.dev) does, pushes retrieval precision higher still while speaking the exact same ARD 1.0 protocol.
- **Your private data + the world's open data.** Inside an organization, even knowing a table exists can be access-controlled. You can generate OKF descriptions from your existing warehouse metadata catalog, host an internal ARD 1.0 endpoint behind your firewall that enforces per-caller permissions, and federate outbound queries to public registries like Banyan and Hugging Face Discover.

![ARD 1.0 federation: combining private data, open data, and tools](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/agentic-resource-discovery/ard-federation.svg)

Your private data stays in your warehouse, open data stays with its publishers, and agents navigate both through one interface.

## What's in Banyan today?

We're starting with over **125,000 variables** spanning companies, countries, states, counties, industries, and ocean regions, described at the level of individual variables so an agent lands on the exact measure it needs rather than a top-level portal:

| Source | Variables | Entities | Example variables |
| :---- | ----: | :---- | :---- |
| US Census | 48,299 | US states and counties | Educational attainment, health insurance coverage, disability type |
| National statistics offices (Estonia, Slovenia, Philippines, Sweden, Singapore, …) | 20,623 | Those countries | Gender pay gap by economic activity, resident marriages by cohort |
| Census business statistics | 15,668 | US industries | Employees by industry, nonemployer establishments, firm closures |
| Data Commons | 15,097 | Countries, US states and counties | Total population, median income, unemployment rate |
| SEC EDGAR | 8,000+ | Public companies | Research and development expense, payments to acquire businesses |
| Eurostat | 7,559 | European countries | Final energy consumption by sector, first residence permits, air freight |
| NOAA ERDDAP (ocean) | 3,438 | Ocean regions | Chlorophyll concentration, fluorescence line height |
| World Bank | 1,498 | Countries | GDP (current US$), R&D expenditure (% of GDP) |
| UN SDG | 713 | Countries | Hazardous waste treated, HPV vaccination coverage |
| Federal Reserve G.17 | 400 | US industries | Industrial production, capacity utilization |
| US Treasury | 186 | United States | Average interest rates on Treasury securities, exchange rates |
| Other sources | 4,218 | Various | Mineral commodity statistics (USGS), cognitive disability (CDC PLACES) |
| **Total** | **125,000+** |  |  |

## Get started

- **Connect your agent over MCP.** Add `https://huggingface-banyan-search.hf.space/mcp` as a remote Streamable HTTP server in your MCP client (no API key needed; [connection guide](https://huggingface-banyan-search.hf.space)). For federation and CLI workflows, query ARD 1.0 directly via `hf discover` or `POST /search` on [`huggingface-banyan-search.hf.space`](https://huggingface-banyan-search.hf.space) and [`banyan.neuralweb.dev`](https://banyan.neuralweb.dev).
- **Use the OKF corpus on disk.** Browse or sync the raw OKF Markdown files from the [`huggingface/banyan-okf`](https://huggingface.co/buckets/huggingface/banyan-okf) bucket to hand straight to a local coding agent or build your own index.
- **Stand up or federate your own catalog.** Grab the [Space implementation](https://huggingface.co/spaces/huggingface/banyan-search), generate OKF for your internal or domain-specific datasets, and federate with Banyan and [Hugging Face Discover](https://huggingface-hf-discover.hf.space).

125,000 variables barely scratches the surface of the world's open data—we'd love your help growing the collection and building new registries.

**Learn more:** [ARD 1.0 Specification](https://agenticresourcediscovery.org) · [AI Catalog Specification](https://github.com/Agent-Card/ai-catalog) · [Open Knowledge Format (OKF)](https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md) · [ARD 0.5 Launch Post](https://huggingface.co/blog/agentic-resource-discovery-launch)
