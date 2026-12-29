# kg-token-budget

Is a knowledge graph useful to an LLM as an **index** (where to look), as **compressed context** (what to send), or both?

This repository compares graph-based and embedding-based retrieval for multi-hop question answering **at equal token budgets** (128 to 2048 tokens), crossing two factors:

- **Where to look:** dense passage ranking, or personalised PageRank over a knowledge graph
- **What to send:** whole passages, sentences, or extracted triples

A hop counts as covered only if its answer appears in text that came from that hop's gold supporting passage. Hyper-parameters are chosen on 300 development questions and results are reported on the other 700.

## Status

Work in progress. All retrieval results are complete; the question-answering test is still running.

## Fidelity of extracted triples (MuSiQue, 11,656 passages, 1,000 questions)

| Unit | Total tokens | Hop answers preserved | Questions with every hop answer preserved |
|---|---|---|---|
| Passage | 1,415,016 | 99.4% | 98.3% |
| Sentence (title-prefixed) | 1,590,833 | 97.8% | 94.1% |
| Triples, GPT-4o-mini | 1,454,877 | 90.3% | 75.6% |
| Triples, Llama-3.3-70B | 1,516,726 | 85.8% | 64.0% |

Preservation is a normalised exact string match, so a fact that a triple paraphrases counts as lost. Tokens are counted with the Qwen2.5 tokenizer.

## Retrieval at equal budgets (MuSiQue, 700 test questions)

Share of questions with every hop covered, by maximum context tokens:

| Where to look | What to send | 128 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|---|
| Dense | Passages | 0.6% | 5.0% | 12.9% | 20.9% | 30.3% |
| Dense | Sentences | 5.7% | 11.1% | 21.6% | 28.6% | 35.1% |
| Dense | Triples | 5.0% | 10.4% | 15.6% | 21.1% | 27.7% |
| Graph | Passages | 1.7% | 10.9% | 25.1% | 36.0% | 48.3% |
| Graph | Sentences | 3.6% | 13.7% | 25.0% | 36.6% | 46.9% |
| Graph | Triples | 3.9% | 12.4% | 22.9% | 31.1% | 39.1% |

Graph and triples: GPT-4o-mini extraction. All configurations are in `results/retrieval_musique.txt`, and paired bootstrap intervals in `results/contrasts_musique.txt`.

## Other datasets

Only an LLM-free title-link graph was available for 2WikiMultiHopQA and HotpotQA. It changes chain coverage by less than 2 points against dense retrieval on both, so these datasets do not test the LLM-built graph. See `results/retrieval_2wikimultihopqa.txt` and `results/retrieval_hotpotqa.txt`.

## Reproduce

```bash
pip install -r requirements.txt
```

```bash
./run.sh
```

`code/reader.py` runs the question-answering test with a local Qwen2.5-1.5B-Instruct model, after `run.sh`.

## Data and models

Datasets and the released triples come from [HippoRAG](https://github.com/OSU-NLP-Group/HippoRAG) (MIT). They are downloaded by `run.sh` and not redistributed here. Embeddings use BAAI/bge-small-en-v1.5.
