// synonyms.ts

const STOPWORDS = new Set([
    "a", "an", "the", "is", "are", "was", "were", "in", "on", "at", "of",
    "to", "and", "or", "what", "who", "when", "where", "how", "why",
    "did", "does", "do", "this", "that", "with", "for", "as", "it", "be",
]);

async function getWord(word: string): Promise<string[]> {
    if (!process.env.MW_API_KEY) {
        console.error("MW_API_KEY is not set; skipping synonym lookup");
        return [];
    }

    const url = `https://www.dictionaryapi.com/api/v3/references/thesaurus/json/${encodeURIComponent(word)}?key=${process.env.MW_API_KEY}`;

    try {
        const res = await fetch(url);
        if (!res.ok) {
            console.error(`Synonym lookup failed for "${word}" (${res.status})`);
            return [];
        }
        const data: unknown = await res.json();
        // Unknown words return an array of suggestion strings, not entries.
        const first = Array.isArray(data) ? data[0] : undefined;
        const syns = (first as { meta?: { syns?: unknown[] } } | undefined)?.meta?.syns?.[0];
        const firstSenseSynonyms: string[] = Array.isArray(syns)
            ? syns.filter((s): s is string => typeof s === "string")
            : [];

        // Cap to top 3 to keep expansion tight
        return firstSenseSynonyms.slice(0, 3);
    } catch (err) {
        console.error(`Synonym lookup failed for "${word}":`, err);
        return [];
    }
}
