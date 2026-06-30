import { useState } from "react";
import { createAssignment, mapEvaluation, uploadAnswerKey } from "../services/mappingApi.js";

export function useEvaluationMapping() {
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [isProcessing, setIsProcessing] = useState(false);
  const [successMessage, setSuccessMessage] = useState("");

  async function processMapping({ assignment, answerKey, studentOcr }) {
    setIsProcessing(true);
    setError("");
    setSuccessMessage("");
    setResult(null);

    try {
      const assignmentId = assignment?.assignment_id || assignment?.id || assignment?.assessment?.assessmentMeta?.title || `ASSIGN_${Date.now()}`;
      const assignmentPayload = { ...assignment, assignment_id: assignmentId };
      await createAssignment(assignmentPayload);
      let normalizedAnswerKey = answerKey;
      if (!normalizedAnswerKey && assignment?.assessment) {
        normalizedAnswerKey = buildAnswerKeyFromAssessment(assignment.assessment, assignmentId);
      }
      if (!normalizedAnswerKey || !Object.keys(normalizedAnswerKey).length) {
        throw new Error("Answer key is required for mapping.");
      }
      await uploadAnswerKey(normalizedAnswerKey);
      const mapped = await mapEvaluation({
        assignment_id: assignment.assignment_id || assignment.id || assignment.assessment?.assessmentMeta?.title,
        student_id:
          studentOcr.student_id ||
          studentOcr.assignment?.student_id ||
          studentOcr.json_output?.student_id,
        student_ocr: studentOcr,
      });
      setResult(mapped);
      setSuccessMessage("Evaluation mapping prepared successfully.");
      return mapped;
    } catch (err) {
      setError(err.message || "Unable to prepare evaluation mapping.");
      return null;
    } finally {
      setIsProcessing(false);
    }
  }

  return {
    result,
    error,
    isProcessing,
    successMessage,
    processMapping,
  };
}

function buildAnswerKeyFromAssessment(assessment, assignmentId) {
  if (!assessment || typeof assessment !== "object") return {};
  const mcq = Array.isArray(assessment.mcq) ? assessment.mcq : [];
  const shortAnswer = Array.isArray(assessment.shortAnswer) ? assessment.shortAnswer : [];
  const longAnswer = Array.isArray(assessment.longAnswer) ? assessment.longAnswer : [];
  const veryShortAnswer = Array.isArray(assessment.veryShortAnswer) ? assessment.veryShortAnswer : [];
  const answerKeys = [];
  const addItems = (items, subtype) => {
    for (const item of items) {
      if (!item || typeof item !== "object") continue;
      answerKeys.push({
        question_id: item.id || item.question_id || item.questionNumber,
        question_number: item.questionNumber || item.id || item.question_id,
        expected_answer: item.answer || item.expected_answer || item.model_answer || item.answer_key || "",
        questionSubtype: item.questionSubtype || subtype,
      });
    }
  };
  addItems(mcq, "mcq");
  addItems(veryShortAnswer, "veryShortAnswer");
  addItems(shortAnswer, "shortAnswer");
  addItems(longAnswer, "longAnswer");
  return {
    assignment_id: assignmentId,
    answer_keys: answerKeys,
  };
}
