# DocuMind AI — Chat with Documents using Open-Source LLMs

A hands-on notebook that walks through building a document Q&A assistant entirely with **open-source Hugging Face models** — no paid APIs required. It covers the Hugging Face ecosystem end-to-end: exploring the Model Hub, running inference pipelines, tokenization, loading a quantized causal LLM, extracting text from a PDF, prompting the model with document context, and wrapping everything in a Gradio chat UI.

> This notebook was built for and requires **GPU access** (e.g. Google Colab's free T4 GPU) to load and run the language models.

## What's inside

The notebook (`Chat_with_Documents_Using_Hugging_Face_Open_source_LLMs.ipynb`) is organized into tasks:

1. **Explore Hugging Face** — browsing the Model Hub and filtering for text-generation models.
2. **Setup** — installing `transformers`, `accelerate`, `bitsandbytes`, `torch`, `pypdf`, `gradio`, and authenticating with a Hugging Face access token.
3. **Pipelines** — using `pipeline()` for quick inference (e.g. sentiment analysis with `ProsusAI/finbert`).
4. **Tokenizers** — using `AutoTokenizer` to see how text is converted into token IDs.
5. **Causal LLMs** — loading a quantized (4-bit/8-bit) open-source model such as `microsoft/Phi-4-mini-instruct` with `AutoModelForCausalLM`.
6. **PDF extraction** — pulling text out of a PDF (a sample Google earnings call transcript) with `pypdf`.
7. **Q&A over documents** — prompting the loaded LLM with the extracted document text plus a user question.
8. **Gradio interface** — a small UI to swap between models and chat with the document interactively.

Each section includes a "Practice Opportunity" exercise (with worked solutions later in the notebook).

## Getting started

### Option 1 — Google Colab (recommended)

1. Upload `Chat_with_Documents_Using_Hugging_Face_Open_source_LLMs.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Go to **Runtime → Change runtime type** and select a **GPU** (T4 or better).
3. Run the cells top to bottom.

### Option 2 — Local Jupyter (requires a local GPU)

```bash
git clone https://github.com/RamithaMN/DocuMind-AI-Chat-with-Documents-using-Open-Source-LLMs.git
cd DocuMind-AI-Chat-with-Documents-using-Open-Source-LLMs
python -m venv venv
venv\Scripts\activate   # Windows
pip install -r requirements.txt
jupyter notebook Chat_with_Documents_Using_Hugging_Face_Open_source_LLMs.ipynb
```

You'll also need a [Hugging Face access token](https://huggingface.co/settings/tokens) (read scope) to download gated models, and you'll be prompted to log in via `huggingface_hub.notebook_login()` inside the notebook.

## Tech stack

- [Transformers](https://github.com/huggingface/transformers) — models, tokenizers, pipelines
- [Accelerate](https://github.com/huggingface/accelerate) — device/memory-efficient model loading
- [bitsandbytes](https://github.com/TimDettmers/bitsandbytes) — 4-bit/8-bit quantization
- [PyTorch](https://pytorch.org/) — model backend
- [pypdf](https://github.com/py-pdf/pypdf) — PDF text extraction
- [Gradio](https://www.gradio.app/) — interactive UI

## Notes

- Models used include `microsoft/Phi-4-mini-instruct`, with alternatives like `Qwen2.5`, `Gemma`, and `Llama` explored as practice exercises.
- The Q&A approach here truncates/fits document text directly into the prompt rather than using a full retrieval (RAG) pipeline with embeddings/vector search.
