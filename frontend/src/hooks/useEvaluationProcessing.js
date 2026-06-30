import { useCallback, useRef, useState } from "react";
import { runEvaluation, uploadAssignment } from "../services/evaluationApi.js";

export function useEvaluationProcessing() {
  const abortRef = useRef(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [isProcessing, setIsProcessing] = useState(false);
  const [progress, setProgress] = useState(null);

  const processEvaluation = useCallback(async ({ assignment, studentOcr }) => {
    if (!assignment || !studentOcr) return null;

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setIsProcessing(true);
    setError("");
    setResult(null);
    setProgress("Uploading assignment JSON...");

    try {
      const questions = resolveAssignmentQuestions(assignment);
      const uploadPayload = {
        assignment_id: assignment.assignment_id || assignment.id || assignment.assignmentId || assignment.assessment?.assessmentMeta?.title || `ASSIGN_${Date.now()}`,
        class: assignment.class || assignment.class_name || assignment.class || assignment.assessment?.assessmentMeta?.paperObjective,
        subject: assignment.subject,
        questions,
      };
      let resolvedAssignmentId = uploadPayload.assignment_id;
      if (questions && questions.length) {
        setProgress("Uploading assignment JSON...");
        const uploadResponse = await uploadAssignment(uploadPayload, controller.signal);
        resolvedAssignmentId = uploadResponse?.assignment_id || resolvedAssignmentId;
      }
      setProgress("Running evaluation pipeline...");
      const data = await runEvaluation(
        {
          student_id: studentOcr.student_id || studentOcr.assignment?.student_id || studentOcr.json_output?.student_id || "S001",
          assignment_id: resolvedAssignmentId,
          student_ocr: studentOcr,
        },
        controller.signal
      );
      setProgress("Finalizing results...");
      setResult(data);
      setProgress(null);
      return data;
    } catch (err) {
      if (err.name !== "AbortError") {
        setError(err.message || "Unable to complete evaluation.");
      }
      setProgress(null);
      return null;
    } finally {
      if (abortRef.current === controller) {
        setIsProcessing(false);
        abortRef.current = null;
      }
    }
  }, []);

  return {
    result,
    error,
    isProcessing,
    progress,
    processEvaluation,
  };
}

function normalizeRubricValue(value) {
  if (typeof value === "string") return value;
  if (Array.isArray(value)) return value;
  if (value && typeof value === "object") return [value];
  return [];
}

function resolveAssignmentQuestions(assignment) {
  if (!assignment || typeof assignment !== "object") return [];
  const assessment = assignment.assessment || assignment;
  const sections = [
    assignment.mcq,
    assignment.shortAnswer,
    assignment.longAnswer,
    assignment.veryShortAnswer,
    assessment.mcq,
    assessment.shortAnswer,
    assessment.longAnswer,
    assessment.veryShortAnswer,
    assessment.questions,
  ];
  for (const section of sections) {
    if (Array.isArray(section) && section.length) {
      return section.map((item, index) => {
        const rubric = normalizeRubricValue(item.rubric || item.rubrics);
        const marks = Number(item.marks || item.max_marks || item.maxScore || item.max_score || 0) || undefined;
        return {
          question_id: item.id || item.question_id || item.questionNumber || `Q${index + 1}`,
          question: item.question || item.question_text || item.text || item.q || "",
          question_number: item.id || item.question_id || item.questionNumber || `Q${index + 1}`,
          answer_key: item.answer || item.expected_answer || item.model_answer || item.answer_key || "",
          rubrics: rubric,
          max_marks: marks,
        };
      });
    }
  }
  if (Array.isArray(assignment.questions)) {
    return assignment.questions.map((item, index) => {
      const rubric = normalizeRubricValue(item.rubric || item.rubrics);
      const marks = Number(item.marks || item.max_marks || item.maxScore || item.max_score || 0) || undefined;
      return {
        question_id: item.question_id || item.id || item.questionNumber || `Q${index + 1}`,
        question: item.question || item.question_text || item.text || item.q || "",
        question_number: item.question_id || item.id || item.questionNumber || `Q${index + 1}`,
        answer_key: item.answer_key || item.expected_answer || item.answer || item.model_answer || "",
        rubrics: rubric,
        max_marks: marks,
      };
    });
  }
  return [];
}
