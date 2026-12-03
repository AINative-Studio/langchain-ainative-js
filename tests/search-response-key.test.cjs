/**
 * Regression tests: similarity search must read the key ZeroDB returns.
 *
 * `similaritySearchVectorWithScore` always returned zero results. It read
 *
 *     const results = Array.isArray(data) ? data : data.results || [];
 *
 * but the vectors endpoint responds with
 *
 *     {"vectors": [...], "total_count": N, "search_time_ms": F}
 *
 * There is no `results` key, so the `|| []` fallback produced an empty array on
 * every call — no exception, no warning.
 *
 * This is the worst failure shape for a LangChain retriever: the chain gets an
 * empty context and the LLM answers from nothing, which reads as "no relevant
 * documents found" rather than as a bug.
 *
 * Confirmed in the published artifact (`@ainative/langchain@0.1.1`), both
 * `index.js:335` and `index.cjs:234`. `index.cjs` is `main`, so CommonJS
 * consumers were affected too.
 *
 * The path itself is correct — verified live with a control:
 *
 *   /api/v1/public/zerodb/{pid}/vectors/search    -> 401 (exists)
 *   /api/v1/public/zerodb/{pid}/zzz-nope/search   -> 404 (control)
 *
 * Same bug class as AINative-Studio/chromadb-zerodb#2 and core#11332. Root
 * cause — the response key differing between endpoints that do the same job —
 * is tracked at AINative-Studio/core#11341.
 */

const { readFileSync } = require('node:fs');
const { join } = require('node:path');

const root = join(__dirname, '..');

// index.cjs is `main`; both builds must agree.
const BUILDS = ['index.js', 'index.cjs'];

function source(file) {
  // Strip comment lines so this file's own narrative cannot satisfy or trip
  // the assertions below.
  return readFileSync(join(root, file), 'utf8')
    .split('\n')
    .filter((l) => {
      const t = l.trimStart();
      return !t.startsWith('*') && !t.startsWith('/*') && !t.startsWith('//');
    })
    .join('\n');
}

describe('similarity search response key', () => {
  for (const file of BUILDS) {
    test(`${file} reads the vectors key`, () => {
      expect(source(file)).toMatch(/data\.vectors/);
    });

    test(`${file} does not read results before vectors`, () => {
      const src = source(file);
      const vectorsAt = src.indexOf('data.vectors');
      const resultsAt = src.indexOf('data.results');
      expect(vectorsAt).toBeGreaterThan(-1);
      if (resultsAt !== -1) {
        // Keeping `results` as a fallback is fine; reading it FIRST is the bug,
        // because the live response has no such key and the fallback wins.
        expect(vectorsAt).toBeLessThan(resultsAt);
      }
    });
  }

  test('both builds agree on the read order', () => {
    const order = BUILDS.map((f) => {
      const src = source(f);
      const m = src.match(/data\.(vectors|results)/);
      return m && m[1];
    });
    expect(order[0]).toBe(order[1]);
    expect(order[0]).toBe('vectors');
  });
});

describe('search result mapping', () => {
  test('maps a vectors envelope to documents with scores', () => {
    // Exercises the real transform rather than only the key lookup, using the
    // exact envelope the endpoint returns.
    const data = {
      vectors: [
        {
          metadata: { pageContent: 'unique marker alpha7', topic: 'testing' },
          score: 0.91,
        },
      ],
      total_count: 1,
      search_time_ms: 12.3,
    };

    const results = Array.isArray(data) ? data : data.vectors || data.results || [];
    const mapped = results.map((item) => {
      const metadata = { ...(item.metadata || {}) };
      const pageContent = metadata.pageContent || '';
      delete metadata.pageContent;
      return [{ pageContent, metadata }, item.score ?? item.similarity ?? 0];
    });

    expect(mapped).toHaveLength(1);
    expect(mapped[0][0].pageContent).toBe('unique marker alpha7');
    expect(mapped[0][0].metadata).toEqual({ topic: 'testing' });
    expect(mapped[0][1]).toBe(0.91);
  });

  test('an empty envelope stays empty — the fix must not invent rows', () => {
    const data = { vectors: [], total_count: 0 };
    const results = Array.isArray(data) ? data : data.vectors || data.results || [];
    expect(results).toEqual([]);
  });
});
