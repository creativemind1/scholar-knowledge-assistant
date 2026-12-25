const OLLAMA_BASE = process.env.OLLAMA_URL || "http://localhost:11434";

const HF_RERANK_URL =
  "https://router.huggingface.co/hf-inference/models/BAAI/bge-reranker-v2-m3";


type RerankableChunk = { embedText?: string; text?: string };

/**
 * Score each chunk against the query with the HF cross-encoder and return
 * the chunks sorted by `rerankScore` (highest first). Uses `embedText` when
 * present and falls back to `text`, so callers that only carry `text` still
 * send the passage to the reranker instead of an empty pair.
 */
export async function rerankDocuments<T extends RerankableChunk>(
  query: string,
  chunks: T[],
): Promise<Array<T & { rerankScore: number }>> {
  // Nothing to rerank: skip the network call entirely.
  if (!chunks || chunks.length === 0) return [];

  if (!process.env.HF_TOKEN) {
    throw new Error("HF_TOKEN is not set; cannot call the reranker");
  }

  const inputs = chunks.map(chunk => ({
    text: query,
    text_pair: chunk.embedText ?? chunk.text ?? ""
  }));


  const response = await fetch(
    HF_RERANK_URL,
    {
      method: "POST",
      headers: {
        Authorization: `Bearer ${process.env.HF_TOKEN}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        inputs
      })
    }
  );


  if (!response.ok) {
    const txt = await response.text();
    throw new Error(`Reranker request failed (${response.status}): ${txt}`);
  }

  const result = await response.json();


  if (!Array.isArray(result)) {
    throw new Error(
      `Reranker failed: ${JSON.stringify(result)}`
    );
  }


  // Expected shape: [[{ score }, ...]] with one score per chunk, in order.
  // Fail with a clear message instead of a TypeError or NaN-sorted results.
  const scores: unknown = result[0];
  if (!Array.isArray(scores) || scores.length !== chunks.length) {
    throw new Error(
      `Reranker returned an unexpected shape (expected ${chunks.length} scores): ${JSON.stringify(result).slice(0, 500)}`
    );
  }

  return chunks
    .map((chunk, index) => {
      const score = (scores[index] as { score?: unknown } | undefined)?.score;
      if (typeof score !== "number") {
        throw new Error(`Reranker returned no numeric score for chunk ${index}`);
      }
      return { ...chunk, rerankScore: score };
    })
    .sort(
      (a, b) =>
        b.rerankScore - a.rerankScore
    );
}

// Strip markdown code fences some models wrap JSON output in,
// even when format: "json" is requested.
function stripJsonFences(text: string): string {
  return text
    .replace(/```json/gi, "")
    .replace(/```/g, "")
    .trim();
}

function extractJsonSubstring(text: string): string | null {
  const m = text.match(/\{[\s\S]*\}/);
  return m ? m[0] : null;
}

// Rewrite the user's question as a concise retrieval query.
export async function rewriteQuestion(question: string): Promise<string> {
  const prompt = `Rewrite the user question as a concise retrieval query for a biography document.\n\nQuestion:\n${question}\n\nRules:\n- Keep meaning exactly.\n- Use short, factual retrieval language.\n- Do not add any explanation.\n- Return only the rewritten query.\n`;

  const res = await fetch(`${OLLAMA_BASE}/api/generate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: process.env.CHAT_MODEL || "mistral",
      prompt,
      stream: false,
      options: { temperature: 0 },
    }),
  });

  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`rewriteQuestion failed (${res.status}): ${txt}`);
  }

  const data = await res.json();
  const rewritten =
    typeof data?.response === "string" ? data.response.trim() : "";
  // An empty or missing model response would otherwise crash (or yield an
  // empty retrieval query); fall back to the user's original question.
  return rewritten || question;
}

export async function rerankCandidates(
  question: string,
  candidates: { id: string; text: string }[],
): Promise<Record<string, number>> {
  if (!candidates || candidates.length === 0) return {};
  const items = candidates
    .map((c) => `ITEM_ID:${c.id}\nTEXT:${c.text.replace(/\n/g, " ")}`)
    .join("\n\n---\n\n");

  const prompt = `You are a scorer that determines whether a text contains direct evidence to answer the question.\n\nRespond ONLY with a JSON object mapping item ids to a numeric score between 0 and 1.\n\nQuestion:\n${question}\n\nCandidates:\n${items}\n\nRules:\n- Do not add any extra commentary.\n- Output valid JSON only.\n- Example: {"item1":0.83,"item2":0.12}\n`;

  const res = await fetch(`${OLLAMA_BASE}/api/generate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: process.env.CHAT_MODEL || "mistral",
      prompt,
      stream: false,
      format: "json",
      options: { temperature: 0 },
    }),
  });

  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`rerankCandidates failed (${res.status}): ${txt}`);
  }

  const data = await res.json();
  const cleaned = stripJsonFences(data.response ?? "");

  const parsed = tryParseJson(cleaned) ?? tryParseJson(extractJsonSubstring(cleaned));
  if (parsed === undefined) {
    throw new Error("Could not parse reranker JSON response");
  }
  return toScoreMap(parsed);
}

function tryParseJson(text: string | null): unknown {
  if (!text) return undefined;
  try {
    return JSON.parse(text);
  } catch {
    return undefined;
  }
}

// Keep only finite numeric scores so callers never receive strings, nulls or
// nested objects typed as numbers (JSON.parse output is otherwise unchecked).
function toScoreMap(value: unknown): Record<string, number> {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new Error(
      `Reranker JSON was not an object of scores: ${JSON.stringify(value).slice(0, 200)}`,
    );
  }
  const scores: Record<string, number> = {};
  for (const [id, score] of Object.entries(value)) {
    if (typeof score === "number" && Number.isFinite(score)) scores[id] = score;
  }
  return scores;
}

type SelectorOutput = { found: boolean; chunk_ids: string[] };

// Runtime check that parsed model output matches the selector contract,
// including that every chunk id is a string.
function isSelectorOutput(value: unknown): value is SelectorOutput {
  if (!value || typeof value !== "object") return false;
  const v = value as { found?: unknown; chunk_ids?: unknown };
  return (
    typeof v.found === "boolean" &&
    Array.isArray(v.chunk_ids) &&
    v.chunk_ids.every((id) => typeof id === "string")
  );
}

/**
 * Ask the chat model which of the candidate chunks are genuinely relevant to
 * the question (not just keyword matches). Returns the selected chunk ids
 * only, never quoted or rewritten text: `{ found, chunk_ids }`, with
 * `found: false` and an empty list when nothing is relevant. Throws if the
 * model's output can't be parsed into that shape.
 */
export async function selectRelevantChunks(
  question: string,
  chunks: { id?: string; text: string; page: number }[],
  subjectName: string,
): Promise<SelectorOutput> {
  // No candidates means nothing can be relevant: skip the model call.
  if (!chunks || chunks.length === 0) return { found: false, chunk_ids: [] };

  const items = chunks
    .map(
      (c) =>
        `CHUNK_ID:${c.id || "unknown"}\nPAGE:${c.page}\nTEXT:${c.text.replace(/\n/g, " ")}`,
    )
    .join("\n\n---\n\n");

  const prompt = `You are selecting which document chunks are relevant to a question.

This document is a biography of ${subjectName}. It also contains parables, hadith, and unrelated anecdotes that share keywords with the question but aren't relevant.

Question:
${question}

Chunks:
${items}

Rules:
- Identify EVERY chunk that is genuinely relevant to answering the question.
- A chunk is relevant if it directly addresses the question topic — do not select a chunk just because it shares a keyword.
- Do NOT quote, rewrite, or summarize any text. Only return chunk IDs.
- Return JSON exactly in this format:
  {"found":true,"chunk_ids":["chunk_10","chunk_15"]}
- If no chunk is relevant, return exactly: {"found":false,"chunk_ids":[]}
- Do NOT add any other text or explanation.
`;

  const res = await fetch(`${OLLAMA_BASE}/api/generate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: process.env.CHAT_MODEL || "mistral",
      prompt,
      stream: false,
      format: "json",
      options: { temperature: 0 },
    }),
  });

  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`selectRelevantChunks failed (${res.status}): ${txt}`);
  }

  const data = await res.json();
  const cleaned = stripJsonFences(data.response ?? "");
  try {
    const parsed: unknown = JSON.parse(cleaned);
    if (isSelectorOutput(parsed)) return parsed;
    throw new Error("Invalid selector output");
  } catch {
    const sub = extractJsonSubstring(cleaned);
    if (sub) {
      try {
        const parsed: unknown = JSON.parse(sub);
        if (isSelectorOutput(parsed)) return parsed;
      } catch {
        // fall through
      }
    }
    throw new Error("Could not parse selector JSON response");
  }
}

// Very small verification: ensure named entities or numbers in answer exist in evidence
export function verifyAnswer(
  answer: string,
  hits: { chunk_id?: string; page: number; evidence: string }[],
): { verified: boolean; missing?: string[] } {
  const evidenceCorpus = hits.map((h) => h.evidence).join(" \n ");
  const missing: string[] = [];

  // find capitalized sequences (naive NER) and numbers/dates
  const named = Array.from(
    new Set(answer.match(/\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b/g) || []),
  );
  for (const n of named) {
    if (n.length > 2 && !evidenceCorpus.includes(n)) {
      missing.push(n);
    }
  }
  const nums = Array.from(new Set(answer.match(/\b\d{2,4}\b/g) || []));
  for (const num of nums) if (!evidenceCorpus.includes(num)) missing.push(num);

  return { verified: missing.length === 0, missing };
}
