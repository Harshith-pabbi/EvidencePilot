/**
 * Derive a consistent citation display model from an /ask response payload.
 * Never treats all retrieved sources as cited.
 */
export function deriveCitationView(data) {
  const retrievedSources = Array.isArray(data?.citations) ? data.citations : [];
  const retrievedChunks = Array.isArray(data?.retrieved_chunks)
    ? data.retrieved_chunks
    : [];
  const validation =
    data?.citation_validation && typeof data.citation_validation === "object"
      ? data.citation_validation
      : null;

  const invalidSources = Array.isArray(validation?.invalid_sources)
    ? validation.invalid_sources
    : [];

  const bibliographyReferences = Array.isArray(
    validation?.bibliography_references
  )
    ? validation.bibliography_references
    : [];

  let citedSources = [];
  if (Array.isArray(data?.cited_sources) && data.cited_sources.length > 0) {
    citedSources = data.cited_sources;
  } else if (validation) {
    const validIndices = Array.isArray(validation.valid_sources)
      ? validation.valid_sources
      : (Array.isArray(validation.referenced_sources)
          ? validation.referenced_sources
          : []
        ).filter((idx) =>
          retrievedSources.some((item) => item?.source_index === idx)
        );
    const validSet = new Set(validIndices);
    citedSources = retrievedSources.filter((item) =>
      validSet.has(item?.source_index)
    );
  }

  const citedIndexSet = new Set(
    citedSources
      .map((item) => item?.source_index)
      .filter((idx) => typeof idx === "number" && Number.isFinite(idx))
  );

  const retrievedCount = Math.max(
    retrievedSources.length,
    retrievedChunks.length
  );
  const unusedCount = Math.max(retrievedCount - citedSources.length, 0);

  const citedLabelList = [...citedIndexSet]
    .sort((a, b) => a - b)
    .map((idx) => `Source ${idx}`)
    .join(", ");

  let summaryText = "Validation unavailable";
  if (validation) {
    if (validation.valid) {
      summaryText =
        unusedCount > 0
          ? `Valid (${citedSources.length} cited: ${citedLabelList} · ${unusedCount} retrieved not cited)`
          : `Valid (${citedSources.length} cited: ${citedLabelList})`;
    } else if (validation.has_citations && invalidSources.length > 0) {
      const invalidLabels = invalidSources.map((idx) => `[${idx}]`).join(", ");
      summaryText =
        citedSources.length > 0
          ? `Invalid source references: ${invalidLabels} (valid cited: ${citedLabelList})`
          : `Invalid source references: ${invalidLabels}`;
    } else {
      summaryText =
        retrievedCount > 0
          ? `None cited (${retrievedCount} retrieved not cited)`
          : "None cited";
    }
  }

  return {
    citedSources,
    citedIndexSet,
    invalidSources,
    bibliographyReferences,
    unusedCount,
    retrievedCount,
    summaryText,
  };
}
