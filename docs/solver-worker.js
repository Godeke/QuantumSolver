/* Web Worker wrapper for running QuantumSolver BFS off the main UI thread. */
"use strict";

importScripts("./quantum-solver.js");

self.onmessage = function (event) {
  const { id, config, timeoutSeconds } = event.data || {};
  try {
    const payload = self.QuantumSolver.solveConfig(config, {
      timeoutSeconds: timeoutSeconds ?? 15.0,
      onProgress(progress) {
        self.postMessage({ type: "progress", id, progress });
      },
    });
    self.postMessage({ type: "done", id, payload });
  } catch (err) {
    self.postMessage({
      type: "error",
      id,
      error: err instanceof Error ? err.message : String(err),
    });
  }
};
