import assert from "node:assert/strict";
import test from "node:test";
import { deriveCitationView } from "./citations.js";

const fiveRetrieved = [1, 2, 3, 4, 5].map((idx) => ({
  source_index: idx,
  source: "1706.03762v7.pdf",
  page: idx,
  chunk_id: `chunk_${idx}`,
}));

test("shows only cited sources when backend returns cited_sources and unused retrieved", () => {
  const view = deriveCitationView({
    citations: fiveRetrieved,
    cited_sources: [fiveRetrieved[0], fiveRetrieved[1], fiveRetrieved[3]],
    retrieved_chunks: fiveRetrieved,
    citation_validation: {
      valid: true,
      referenced_sources: [1, 2, 4],
      valid_sources: [1, 2, 4],
      invalid_sources: [],
      unused_sources: [3, 5],
      has_citations: true,
    },
  });

  assert.deepEqual(
    view.citedSources.map((c) => c.source_index),
    [1, 2, 4]
  );
  assert.equal(view.unusedCount, 2);
  assert.equal(view.retrievedCount, 5);
  assert.match(view.summaryText, /3 cited: Source 1, Source 2, Source 4/);
  assert.match(view.summaryText, /2 retrieved not cited/);
});

test("never displays all retrieved sources as cited when none were cited", () => {
  const view = deriveCitationView({
    citations: fiveRetrieved,
    cited_sources: [],
    retrieved_chunks: fiveRetrieved,
    citation_validation: {
      valid: false,
      referenced_sources: [],
      valid_sources: [],
      invalid_sources: [],
      unused_sources: [1, 2, 3, 4, 5],
      has_citations: false,
    },
  });

  assert.deepEqual(view.citedSources, []);
  assert.equal(view.unusedCount, 5);
  assert.match(view.summaryText, /None cited \(5 retrieved not cited\)/);
});

test("separates valid cited sources from invalid citation identifiers", () => {
  const view = deriveCitationView({
    citations: fiveRetrieved,
    cited_sources: [],
    retrieved_chunks: fiveRetrieved,
    citation_validation: {
      valid: false,
      referenced_sources: [2, 99],
      valid_sources: [2],
      invalid_sources: [99],
      has_citations: true,
    },
  });

  assert.deepEqual(
    view.citedSources.map((c) => c.source_index),
    [2]
  );
  assert.deepEqual(view.invalidSources, [99]);
  assert.match(view.summaryText, /Invalid source references: \[99\]/);
  assert.match(view.summaryText, /valid cited: Source 2/);
});

test("falls back strictly to in-range referenced_sources for legacy payloads", () => {
  const view = deriveCitationView({
    citations: fiveRetrieved,
    retrieved_chunks: fiveRetrieved,
    citation_validation: {
      valid: true,
      referenced_sources: [1, 4],
      invalid_sources: [],
      has_citations: true,
    },
  });

  assert.deepEqual(
    view.citedSources.map((c) => c.source_index),
    [1, 4]
  );
  assert.equal(view.unusedCount, 3);
});

test("exposes ignored bibliography references without flagging invalid", () => {
  const view = deriveCitationView({
    citations: fiveRetrieved,
    cited_sources: [fiveRetrieved[0]],
    retrieved_chunks: fiveRetrieved,
    citation_validation: {
      valid: true,
      referenced_sources: [1],
      valid_sources: [1],
      invalid_sources: [],
      bibliography_references: [36, 42],
      unused_sources: [2, 3, 4, 5],
      has_citations: true,
    },
  });

  assert.deepEqual(view.invalidSources, []);
  assert.deepEqual(view.bibliographyReferences, [36, 42]);
  assert.deepEqual(
    view.citedSources.map((c) => c.source_index),
    [1]
  );
});
