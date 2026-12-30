# evaluate.py
import asyncio
asyncio.set_event_loop(asyncio.new_event_loop())  # ← fixes the error

from eval_data import samples

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall, context_entity_recall, answer_similarity, answer_correctness
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_community.llms import Ollama
from langchain_community.embeddings import OllamaEmbeddings

# LLM judge
llm = LangchainLLMWrapper(Ollama(model="llama3.2"))

# Embeddings (local, no OpenAI needed)
embeddings = LangchainEmbeddingsWrapper(OllamaEmbeddings(model="nomic-embed-text"))

REQUIRED_KEYS = ("question", "contexts", "answer", "ground_truth")

# Fail fast with a clear message instead of a bare KeyError here or a
# confusing RAGAS error partway through the (slow) evaluation run.
if not samples:
    raise SystemExit("eval_data.samples is empty; nothing to evaluate")
for i, s in enumerate(samples):
    missing = [k for k in REQUIRED_KEYS if k not in s]
    if missing:
        raise SystemExit(f"eval_data.samples[{i}] is missing keys: {', '.join(missing)}")
    if not isinstance(s["contexts"], list) or not all(isinstance(c, str) for c in s["contexts"]):
        raise SystemExit(f"eval_data.samples[{i}]['contexts'] must be a list of strings")

data = {
    "question":     [s["question"]     for s in samples],
    "contexts":     [s["contexts"]     for s in samples],
    "answer":       [s["answer"]       for s in samples],
    "ground_truth": [s["ground_truth"] for s in samples],
}

dataset = Dataset.from_dict(data)

result = evaluate(
    dataset,
    metrics=[
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
        context_entity_recall,
        answer_similarity,
        answer_correctness,
    ],
    llm=llm,
    embeddings=embeddings
)

print(result)
result.to_pandas().to_csv("results.csv", index=False)
print("✅ Results saved to results.csv")