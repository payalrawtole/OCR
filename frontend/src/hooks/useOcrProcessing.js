import { useCallback, useRef, useState } from "react";
import { runOcr } from "../services/ocrApi.js";

export function useOcrProcessing() {
  const abortRef = useRef(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [isProcessing, setIsProcessing] = useState(false);

  const processFile = useCallback(async (file) => {
    if (!file) return;

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setIsProcessing(true);
    setError("");
    setResult(null);

    try {
      const data = await runOcr(file, controller.signal);
      setResult(data);
    } catch (err) {
      if (err.name !== "AbortError") {
        setError(err.message || "Unable to process the uploaded answer sheet.");
      }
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
    processFile,
  };
}
