export function getAnswers(result) {
  if (!result) return [];
  const assignmentAnswers = result.assignment?.answers || result.json_output?.answers || result.answers;
  if (Array.isArray(assignmentAnswers) && assignmentAnswers.length) {
    return assignmentAnswers.map((item, index) => ({
      questionNumber: item.question_number || `${index + 1}`,
      questionId: item.question_id || `Q${item.question_number || index + 1}`,
      answer: item.answer || "",
      confidence: item.confidence ?? null,
      page: item.page ?? null,
      status: "Processed",
    }));
  }

  if (Array.isArray(result.structured_answers)) {
    return result.structured_answers.map((item, index) => ({
      questionNumber: item.question_number || `${index + 1}`,
      questionId: `Q${item.question_number || index + 1}`,
      answer: item.answer || "",
      confidence: item.confidence ?? null,
      page: item.page ?? null,
      status: "Processed",
    }));
  }

  return [];
}

export function getRawAnswers(result) {
  if (!result) return [];
  const pages = Array.isArray(result.pages) ? result.pages : [];
  const out = [];
  const seen = new Set();
  for (const page of pages) {
    const text = page?.text || page?.markdown || "";
    if (!text) continue;
    const pattern = /(?:^|\n)(?:\s*)(?:(?:Q|MCQ|VSA|SA|LA)\s*[.\-:]?\s*)?(\d+[a-zA-Z]?(?:\([a-zA-Z0-9]+\))?)\s*[).\-:]\s+([\s\S]*?)(?=(?:\n)(?:\s*)(?:(?:Q|MCQ|VSA|SA|LA)\s*[.\-:]?\s*)?\d+[a-zA-Z]?(?:\([A-Za-z0-9]+\))?\s*[).\-:]\s+|$)/g;
    const matches = text.matchAll(pattern);
    for (const m of matches) {
      const questionNumber = m[1];
      const answer = m[2].replace(/\s+/g, " ").trim();
      if (!answer || seen.has(questionNumber)) continue;
      seen.add(questionNumber);
      out.push({
        questionNumber,
        questionId: questionNumber.toUpperCase().startsWith("Q") ? questionNumber : `Q${questionNumber}`,
        answer,
        confidence: null,
        page: page?.page ?? null,
        status: "Processed",
      });
    }
  }
  if (!out.length && pages.length) {
    const text = pages[0]?.text || pages[0]?.markdown || "";
    return [{ questionNumber: "", questionId: "", answer: text, confidence: null, page: pages[0]?.page ?? null, status: "Processed" }];
  }
  return out;
}

export function formatConfidence(value) {
  if (typeof value !== "number") return "Not reported";
  return value <= 1 ? `${Math.round(value * 100)}%` : `${Math.round(value)}%`;
}

export function getPageLabel(answer, result) {
  if (answer.page) return `Page ${answer.page}`;
  const pageCount = result?.metadata?.pages || result?.pages?.length;
  return pageCount ? `Pages 1-${pageCount}` : "Page reference unavailable";
}

export function getDocumentImage(result, localPreviewUrl) {
  if (localPreviewUrl) return localPreviewUrl;
  if (result?.input_image) return `data:image/png;base64,${result.input_image}`;
  return "";
}
