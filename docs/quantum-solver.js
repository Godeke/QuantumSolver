/**
 * Pure Vanilla JavaScript port of QuantumSolver (gates, state, config, BFS solver, timeline).
 *
 * Zero dependencies. Works in:
 *  - Browser global scope (window.QuantumSolver)
 *  - Web Workers (self.QuantumSolver via importScripts)
 *  - Node.js (module.exports for automated parity testing against Python)
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.QuantumSolver = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const SQRT_HALF = 1.0 / Math.SQRT2;
  const nowMs =
    typeof performance !== "undefined" && typeof performance.now === "function"
      ? () => performance.now()
      : () => Date.now();

  const GATE_ORDER = ["H", "X", "Y", "Z", "S", "SX", "T", "I", "CNOT"];
  const GATE_DESCRIPTIONS = {
    H: "Hadamard — creates equal superposition",
    X: "Pauli-X — bit flip (NOT)",
    Y: "Pauli-Y — bit & phase flip",
    Z: "Pauli-Z — phase flip (π)",
    S: "Phase gate — π/2 Z-rotation",
    SX: "√X gate — π/2 X-rotation",
    T: "T gate — π/4 Z-rotation",
    I: "Identity — no-op / pad step",
    CNOT: "Controlled-NOT — flips target when control is |1⟩",
  };

  // --- Gate Definitions ---
  function createGate(name, numQubits, matrixRows) {
    const dim = 1 << numQubits;
    if (matrixRows.length !== dim) {
      throw new Error(`Gate ${name} expects ${dim} rows, received ${matrixRows.length}.`);
    }
    const flat = new Float64Array(dim * dim * 2);
    for (let r = 0; r < dim; r++) {
      const row = matrixRows[r];
      if (row.length !== dim) {
        throw new Error(`Gate ${name} matrix must be square.`);
      }
      for (let c = 0; c < dim; c++) {
        const entry = row[c];
        const idx = (r * dim + c) * 2;
        flat[idx] = entry[0];
        flat[idx + 1] = entry[1];
      }
    }
    return Object.freeze({
      name,
      numQubits,
      dim,
      matrix: flat,
    });
  }

  const X_GATE = createGate("X", 1, [
    [[0, 0], [1, 0]],
    [[1, 0], [0, 0]],
  ]);

  const Y_GATE = createGate("Y", 1, [
    [[0, 0], [0, -1]],
    [[0, 1], [0, 0]],
  ]);

  const Z_GATE = createGate("Z", 1, [
    [[1, 0], [0, 0]],
    [[0, 0], [-1, 0]],
  ]);

  const H_GATE = createGate("H", 1, [
    [[SQRT_HALF, 0], [SQRT_HALF, 0]],
    [[SQRT_HALF, 0], [-SQRT_HALF, 0]],
  ]);

  const S_GATE = createGate("S", 1, [
    [[1, 0], [0, 0]],
    [[0, 0], [0, 1]],
  ]);

  const SX_GATE = createGate("SX", 1, [
    [[0.5, 0.5], [0.5, -0.5]],
    [[0.5, -0.5], [0.5, 0.5]],
  ]);

  const T_GATE = createGate("T", 1, [
    [[1, 0], [0, 0]],
    [[0, 0], [Math.cos(Math.PI / 4), Math.sin(Math.PI / 4)]],
  ]);

  const ID_GATE = createGate("I", 1, [
    [[1, 0], [0, 0]],
    [[0, 0], [1, 0]],
  ]);

  const CNOT_GATE = createGate("CNOT", 2, [
    [[1, 0], [0, 0], [0, 0], [0, 0]],
    [[0, 0], [1, 0], [0, 0], [0, 0]],
    [[0, 0], [0, 0], [0, 0], [1, 0]],
    [[0, 0], [0, 0], [1, 0], [0, 0]],
  ]);

  const SUPPORTED_GATES = Object.freeze({
    X: X_GATE,
    Y: Y_GATE,
    Z: Z_GATE,
    H: H_GATE,
    S: S_GATE,
    SX: SX_GATE,
    T: T_GATE,
    I: ID_GATE,
    CNOT: CNOT_GATE,
  });

  function getGateMetadata() {
    return GATE_ORDER.filter((name) => Boolean(SUPPORTED_GATES[name])).map((name) => ({
      name,
      num_qubits: SUPPORTED_GATES[name].numQubits,
      description: GATE_DESCRIPTIONS[name] || name,
    }));
  }

  // --- Gate Operations ---
  function createOperation(gate, targets) {
    if (targets.length !== gate.numQubits) {
      throw new Error(
        `Gate ${gate.name} expects ${gate.numQubits} targets, received ${targets.length}.`
      );
    }
    const unique = new Set(targets);
    if (unique.size !== targets.length) {
      throw new Error("Target qubits must be unique for a gate operation.");
    }
    const frozenTargets = Object.freeze(targets.slice());
    return Object.freeze({
      gate,
      targets: frozenTargets,
      key: `${gate.name}:${frozenTargets.join(",")}`,
      describe() {
        if (gate.numQubits === 1) {
          return `${gate.name} q${frozenTargets[0]}`;
        }
        if (gate.name.toUpperCase() === "CNOT") {
          return `CNOT q${frozenTargets[0]}->q${frozenTargets[1]}`;
        }
        return `${gate.name} (${frozenTargets.map((q) => `q${q}`).join(",")})`;
      },
    });
  }

  /**
   * Apply a gate matrix to a flat interleaved Float64Array [re0, im0, re1, im1, ...].
   * Matches Python's gates.apply_gate_matrix bit-ordering convention identically.
   */
  function applyGateFlat(vec, gate, targets, numQubits) {
    const dimension = 1 << numQubits;
    if (vec.length !== dimension * 2) {
      throw new Error(
        `State length ${vec.length / 2} does not match expected dimension 2**${numQubits}.`
      );
    }

    const result = new Float64Array(dimension * 2);
    const mat = gate.matrix;

    // Fast path for single-qubit gates
    if (targets.length === 1) {
      const bit = 1 << targets[0];
      const m00r = mat[0], m00i = mat[1];
      const m01r = mat[2], m01i = mat[3];
      const m10r = mat[4], m10i = mat[5];
      const m11r = mat[6], m11i = mat[7];

      for (let base = 0; base < dimension; base++) {
        if (base & bit) continue;
        const i0 = base * 2;
        const i1 = (base | bit) * 2;
        const v0r = vec[i0], v0i = vec[i0 + 1];
        const v1r = vec[i1], v1i = vec[i1 + 1];

        result[i0] = m00r * v0r - m00i * v0i + (m01r * v1r - m01i * v1i);
        result[i0 + 1] = m00r * v0i + m00i * v0r + (m01r * v1i + m01i * v1r);

        result[i1] = m10r * v0r - m10i * v0i + (m11r * v1r - m11i * v1i);
        result[i1 + 1] = m10r * v0i + m10i * v0r + (m11r * v1i + m11i * v1r);
      }
      return result;
    }

    // Fast path for CNOT (control listed first: targets = [control, target])
    if (gate.name === "CNOT" && targets.length === 2) {
      const ctrlBit = 1 << targets[0];
      const tgtBit = 1 << targets[1];
      for (let idx = 0; idx < dimension; idx++) {
        const dst = idx & ctrlBit ? idx ^ tgtBit : idx;
        result[dst * 2] = vec[idx * 2];
        result[dst * 2 + 1] = vec[idx * 2 + 1];
      }
      return result;
    }

    // General n-qubit gate fallback (identical to Python apply_gate_matrix)
    let targetMask = 0;
    for (let i = 0; i < targets.length; i++) {
      targetMask |= 1 << targets[i];
    }
    const blockSize = 1 << targets.length;
    const reversedTargets = targets.slice().reverse();
    const indices = new Int32Array(blockSize);

    for (let base = 0; base < dimension; base++) {
      if (base & targetMask) continue;
      for (let pattern = 0; pattern < blockSize; pattern++) {
        let idx = base;
        for (let offset = 0; offset < reversedTargets.length; offset++) {
          if ((pattern >> offset) & 1) {
            idx |= 1 << reversedTargets[offset];
          }
        }
        indices[pattern] = idx;
      }

      for (let r = 0; r < blockSize; r++) {
        let sumR = 0;
        let sumI = 0;
        const rowOffset = r * blockSize;
        for (let c = 0; c < blockSize; c++) {
          const mIdx = (rowOffset + c) * 2;
          const vIdx = indices[c] * 2;
          const mr = mat[mIdx], mi = mat[mIdx + 1];
          const vr = vec[vIdx], vi = vec[vIdx + 1];
          sumR += mr * vr - mi * vi;
          sumI += mr * vi + mi * vr;
        }
        const outIdx = indices[r] * 2;
        result[outIdx] = sumR;
        result[outIdx + 1] = sumI;
      }
    }
    return result;
  }

  // --- State Vector Helpers ---
  function validateDimension(length) {
    if (length === 0) {
      throw new Error("Quantum state must contain at least one amplitude.");
    }
    const numQubits = Math.round(Math.log2(length));
    if (1 << numQubits !== length) {
      throw new Error(
        `State vector length ${length} is not a power of two and cannot represent qubits.`
      );
    }
    return numQubits;
  }

  function normaliseFlat(vec) {
    let normSq = 0;
    for (let i = 0; i < vec.length; i += 2) {
      const r = vec[i];
      const im = vec[i + 1];
      normSq += r * r + im * im;
    }
    if (Math.abs(normSq - 1.0) <= 1e-9) {
      return vec;
    }
    if (normSq <= 1e-12) {
      throw new Error("Cannot normalise the zero vector.");
    }
    const scale = 1.0 / Math.sqrt(normSq);
    const out = new Float64Array(vec.length);
    for (let i = 0; i < vec.length; i++) {
      out[i] = vec[i] * scale;
    }
    return out;
  }

  function distanceFlat(a, b) {
    let sumSq = 0;
    for (let i = 0; i < a.length; i++) {
      const diff = a[i] - b[i];
      sumSq += diff * diff;
    }
    return Math.sqrt(sumSq);
  }

  function flatToPairs(vec) {
    const pairs = [];
    for (let i = 0; i < vec.length; i += 2) {
      pairs.push([vec[i], vec[i + 1]]);
    }
    return pairs;
  }

  function flatToProbabilities(vec) {
    const probs = [];
    for (let i = 0; i < vec.length; i += 2) {
      probs.push(vec[i] * vec[i] + vec[i + 1] * vec[i + 1]);
    }
    return probs;
  }

  function flatToStatePayload(vec, numQubits) {
    return {
      num_qubits: numQubits,
      amplitudes: flatToPairs(vec),
      probabilities: flatToProbabilities(vec),
    };
  }

  function parseAmplitudes(raw, label) {
    if (!Array.isArray(raw)) {
      throw new Error(`Invalid ${label} state: expected a list of [real, imag] pairs.`);
    }
    const numQubits = validateDimension(raw.length);
    const vec = new Float64Array(raw.length * 2);
    for (let i = 0; i < raw.length; i++) {
      const pair = raw[i];
      if (!Array.isArray(pair) || pair.length !== 2) {
        throw new Error(
          `Invalid ${label} state: Amplitude at index ${i} must have real and imaginary components.`
        );
      }
      const re = Number(pair[0]);
      const im = Number(pair[1]);
      if (!Number.isFinite(re) || !Number.isFinite(im)) {
        throw new Error(`Invalid ${label} state: Amplitude at index ${i} is not numeric.`);
      }
      vec[i * 2] = re;
      vec[i * 2 + 1] = im;
    }
    return {
      numQubits,
      vec: normaliseFlat(vec),
    };
  }

  // --- Config Parsing (mirrors config.py) ---
  function parseGateList(raw, fieldName) {
    if (raw === undefined || raw === null) return null;
    if (!Array.isArray(raw)) {
      throw new Error(`Configuration field '${fieldName}' must be a list.`);
    }
    const cleaned = [];
    const seen = new Set();
    for (const gateName of raw) {
      if (typeof gateName !== "string") {
        throw new Error(`Entries in '${fieldName}' must be gate symbols.`);
      }
      if (!seen.has(gateName)) {
        cleaned.push(gateName);
        seen.add(gateName);
      }
    }
    if (cleaned.length === 0) {
      throw new Error(`Configuration field '${fieldName}' must list at least one gate.`);
    }
    return cleaned;
  }

  function parseOperation(raw, numQubits, context) {
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
      throw new Error(`${context} must be an object with 'gate' and 'targets'.`);
    }
    const gateName = raw.gate;
    if (typeof gateName !== "string") {
      throw new Error(`${context} must specify a gate name.`);
    }
    const gate = SUPPORTED_GATES[gateName];
    if (!gate) {
      throw new Error(`${context} uses unsupported gate '${gateName}'.`);
    }
    if (!Array.isArray(raw.targets)) {
      throw new Error(`${context} must define 'targets' as a list.`);
    }
    const targets = raw.targets.map((t) => {
      const n = Number(t);
      if (!Number.isInteger(n)) {
        throw new Error(`${context} targets must be integers.`);
      }
      if (n < 0 || n >= numQubits) {
        throw new Error(
          `${context} gate '${gateName}' targets qubit ${n}, but the solver is configured for ${numQubits} qubits.`
        );
      }
      return n;
    });
    return createOperation(gate, targets);
  }

  function parseFixedGates(raw, numQubits) {
    const fixed = new Map();
    if (raw === undefined || raw === null) return fixed;
    if (!Array.isArray(raw)) {
      throw new Error("Configuration field 'fixed_gates' must be a list.");
    }
    for (let idx = 0; idx < raw.length; idx++) {
      const item = raw[idx];
      if (!item || typeof item !== "object" || Array.isArray(item)) {
        throw new Error(
          "Each item in 'fixed_gates' must be an object with 'step', 'gate', and 'targets'."
        );
      }
      const stepValue = item.step !== undefined ? item.step : item.layer;
      if (stepValue === undefined || stepValue === null) {
        throw new Error("Fixed gate entry is missing 'step' (1-based index).");
      }
      const step = Number(stepValue);
      if (!Number.isInteger(step)) {
        throw new Error(`Fixed gate step at index ${idx + 1} must be an integer.`);
      }
      if (step <= 0) {
        throw new Error(`Fixed gate step must be positive; received ${step}.`);
      }
      const layerIndex = step - 1;
      if (fixed.has(layerIndex)) {
        throw new Error(`Multiple fixed gates defined for step ${step}.`);
      }
      fixed.set(layerIndex, parseOperation(item, numQubits, `Fixed gate at step ${step}`));
    }
    return fixed;
  }

  function parseLayerGateConstraints(raw) {
    const constraints = new Map();
    if (raw === undefined || raw === null) return constraints;
    if (!Array.isArray(raw)) {
      throw new Error("Configuration field 'layer_gate_constraints' must be a list.");
    }
    for (let idx = 0; idx < raw.length; idx++) {
      const item = raw[idx];
      if (!item || typeof item !== "object" || Array.isArray(item)) {
        throw new Error(
          "Entries in 'layer_gate_constraints' must contain 'step' and 'allowed_gates'."
        );
      }
      const stepValue = item.step !== undefined ? item.step : item.layer;
      if (stepValue === undefined || stepValue === null) {
        throw new Error("Layer gate constraint entry is missing 'step' (1-based index).");
      }
      const step = Number(stepValue);
      if (!Number.isInteger(step)) {
        throw new Error(`Layer gate constraint at index ${idx + 1} must have integer 'step'.`);
      }
      if (step <= 0) {
        throw new Error(`Layer gate constraint step must be positive; received ${step}.`);
      }
      const layerIndex = step - 1;
      const allowedRaw = item.allowed_gates || item.allowed;
      const allowed = parseGateList(allowedRaw, "layer_gate_constraints.allowed_gates");
      if (!allowed) {
        throw new Error(`Layer gate constraint at step ${step} must list 'allowed_gates'.`);
      }
      if (constraints.has(layerIndex)) {
        throw new Error(`Multiple gate constraints defined for step ${step}.`);
      }
      constraints.set(layerIndex, allowed);
    }
    return constraints;
  }

  function parseConfig(raw) {
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
      throw new Error("Configuration must be a JSON object.");
    }
    const numQubits = Number(raw.num_qubits);
    if (!Number.isInteger(numQubits) || numQubits <= 0) {
      throw new Error("Configuration must define a positive integer 'num_qubits'.");
    }
    if (raw.initial_state === undefined || raw.target_state === undefined) {
      throw new Error("Configuration must include 'initial_state' and 'target_state'.");
    }

    const initialState = parseAmplitudes(raw.initial_state, "initial");
    const targetState = parseAmplitudes(raw.target_state, "target");

    if (initialState.numQubits !== numQubits || targetState.numQubits !== numQubits) {
      throw new Error(
        `State vectors represent ${initialState.numQubits} and ${targetState.numQubits} qubits, but solver is configured for ${numQubits}.`
      );
    }

    const layers = Number(raw.layers);
    if (!Number.isInteger(layers) || layers <= 0) {
      throw new Error("Maximum number of layers must be a positive integer.");
    }

    const hadExplicitAllowed =
      Object.prototype.hasOwnProperty.call(raw, "allowed_gates") && raw.allowed_gates !== null;
    let allowedGates = hadExplicitAllowed
      ? parseGateList(raw.allowed_gates, "allowed_gates")
      : null;

    const fixedGates = parseFixedGates(raw.fixed_gates, numQubits);
    const layerGateConstraints = parseLayerGateConstraints(raw.layer_gate_constraints);
    const globalAllowedGates = parseGateList(raw.global_allowed_gates, "global_allowed_gates");

    if (allowedGates === null && globalAllowedGates !== null) {
      allowedGates = globalAllowedGates.slice();
    } else if (allowedGates !== null && globalAllowedGates !== null) {
      const missing = globalAllowedGates.filter((g) => !allowedGates.includes(g));
      if (missing.length > 0) {
        throw new Error(
          `'global_allowed_gates' contains gates [${missing.join(", ")}] not present in 'allowed_gates'.`
        );
      }
    }

    if (!hadExplicitAllowed && allowedGates !== null) {
      const extras = [];
      for (const op of fixedGates.values()) {
        if (!allowedGates.includes(op.gate.name) && !extras.includes(op.gate.name)) {
          extras.push(op.gate.name);
        }
      }
      for (const list of layerGateConstraints.values()) {
        for (const name of list) {
          if (!allowedGates.includes(name) && !extras.includes(name)) {
            extras.push(name);
          }
        }
      }
      if (extras.length > 0) {
        allowedGates = allowedGates.concat(extras);
      }
    }

    const tolerance = raw.tolerance !== undefined ? Number(raw.tolerance) : 1e-6;
    if (!Number.isFinite(tolerance) || tolerance < 0) {
      throw new Error("Configuration field 'tolerance' must be a non-negative number.");
    }

    return {
      numQubits,
      layers,
      initialState,
      targetState,
      allowedGates,
      fixedGates,
      layerGateConstraints,
      globalAllowedGates,
      tolerance,
    };
  }

  // --- GateSequenceSolver (mirrors solver.py) ---
  class GateSequenceSolver {
    constructor({
      numQubits,
      allowedGates = null,
      tolerance = 1e-6,
      quantisationDecimals = 8,
      fixedOperations = null,
      layerGateAllowlists = null,
      defaultLayerGateAllowlist = null,
    }) {
      if (!Number.isInteger(numQubits) || numQubits <= 0) {
        throw new Error("Solver must operate on at least one qubit.");
      }
      this.numQubits = numQubits;
      this.tolerance = tolerance;
      this.quantisationDecimals = quantisationDecimals;
      this._quantisationScale = Math.pow(10, quantisationDecimals);

      const gateSymbols = allowedGates !== null ? allowedGates : Object.keys(SUPPORTED_GATES);
      this.gates = gateSymbols.map((symbol) => {
        const g = SUPPORTED_GATES[symbol];
        if (!g) throw new Error(`Gate '${symbol}' is not supported.`);
        return g;
      });

      this.operations = this._buildOperations();
      this._operationsByGate = new Map();
      for (const op of this.operations) {
        let bucket = this._operationsByGate.get(op.gate.name);
        if (!bucket) {
          bucket = [];
          this._operationsByGate.set(op.gate.name, bucket);
        }
        bucket.push(op);
      }

      const idOps = this._operationsByGate.get("I");
      this._identityOperation = idOps && idOps.length > 0 ? idOps[0] : null;

      this.fixedOperations = fixedOperations ? new Map(fixedOperations) : new Map();
      for (const [layer, op] of this.fixedOperations.entries()) {
        if (layer < 0) {
          throw new Error("Fixed operation layers must be non-negative indices.");
        }
        for (const target of op.targets) {
          if (target < 0 || target >= this.numQubits) {
            throw new Error(
              `Fixed operation '${op.describe()}' targets invalid qubit ${target} for ${this.numQubits}-qubit solver.`
            );
          }
        }
      }
      this._fixedLayers = [...this.fixedOperations.keys()].sort((a, b) => a - b);

      const gateNames = new Set(this.gates.map((g) => g.name));
      this._layerSpecificOperations = new Map();
      if (layerGateAllowlists) {
        for (const [layer, allowed] of layerGateAllowlists.entries()) {
          if (layer < 0) {
            throw new Error("Layer gate constraint indices must be non-negative.");
          }
          const uniqueAllowed = [...new Set(allowed)];
          if (uniqueAllowed.length === 0) {
            throw new Error(`Layer gate constraint at layer ${layer} must list gates.`);
          }
          const unknown = uniqueAllowed.filter((n) => !gateNames.has(n));
          if (unknown.length > 0) {
            throw new Error(
              `Layer ${layer} constraint references unsupported gates: [${unknown.join(", ")}].`
            );
          }
          const ops = [];
          for (const name of uniqueAllowed) {
            const byName = this._operationsByGate.get(name);
            if (!byName || byName.length === 0) {
              throw new Error(
                `Layer ${layer} constraint references gate '${name}' which has no operations for ${this.numQubits} qubits.`
              );
            }
            ops.push(...byName);
          }
          this._layerSpecificOperations.set(layer, ops);
        }
      }

      this._defaultLayerOperations = null;
      if (defaultLayerGateAllowlist) {
        const uniqueDefault = [...new Set(defaultLayerGateAllowlist)];
        if (uniqueDefault.length === 0) {
          throw new Error("Global gate allowlist must list at least one gate.");
        }
        const unknown = uniqueDefault.filter((n) => !gateNames.has(n));
        if (unknown.length > 0) {
          throw new Error(
            `Global gate allowlist references unsupported gates: [${unknown.join(", ")}].`
          );
        }
        const defaultOps = [];
        for (const name of uniqueDefault) {
          const byName = this._operationsByGate.get(name);
          if (!byName || byName.length === 0) {
            throw new Error(
              `Global gate allowlist references gate '${name}' which has no operations for ${this.numQubits} qubits.`
            );
          }
          defaultOps.push(...byName);
        }
        this._defaultLayerOperations = defaultOps;
      }

      for (const [layer, op] of this.fixedOperations.entries()) {
        const allowed = this._layerSpecificOperations.get(layer);
        if (allowed && !allowed.some((cand) => cand.key === op.key)) {
          throw new Error(
            `Layer ${layer} has a fixed gate '${op.gate.name}' that is not allowed by the layer gate constraint.`
          );
        }
      }
    }

    _buildOperations() {
      const ops = [];
      for (const gate of this.gates) {
        if (gate.numQubits === 1) {
          for (let target = 0; target < this.numQubits; target++) {
            ops.push(createOperation(gate, [target]));
          }
        } else if (gate.numQubits === 2) {
          if (this.numQubits < 2) continue;
          for (let control = 0; control < this.numQubits; control++) {
            for (let target = 0; target < this.numQubits; target++) {
              if (control === target) continue;
              ops.push(createOperation(gate, [control, target]));
            }
          }
        } else {
          throw new Error(
            `Gate ${gate.name} with arity ${gate.numQubits} is not supported in solver.`
          );
        }
      }
      return ops;
    }

    _stateKey(vec) {
      const scale = this._quantisationScale;
      let key = "";
      for (let i = 0; i < vec.length; i++) {
        const q = Math.round(vec[i] * scale) || 0;
        key += i === 0 ? `${q}` : `,${q}`;
      }
      return key;
    }

    _operationsForDepth(depth) {
      const fixed = this.fixedOperations.get(depth);
      if (fixed) return [fixed];
      const constrained = this._layerSpecificOperations.get(depth);
      if (constrained) return constrained;
      if (this._defaultLayerOperations) return this._defaultLayerOperations;
      return this.operations;
    }

    _selectIdentityForLayer(depth) {
      const fixed = this.fixedOperations.get(depth);
      if (fixed) return fixed;
      const constrained = this._layerSpecificOperations.get(depth);
      if (constrained) {
        return constrained.find((op) => op.gate.name === "I") || null;
      }
      if (this._defaultLayerOperations) {
        const found = this._defaultLayerOperations.find((op) => op.gate.name === "I");
        if (found) return found;
      }
      if (this._identityOperation) return this._identityOperation;
      return this.operations.find((op) => op.gate.name === "I") || null;
    }

    _padSequenceToLayers(sequence, maxLayers) {
      if (sequence.length >= maxLayers) return sequence.slice();
      const padded = sequence.slice();
      for (let depth = sequence.length; depth < maxLayers; depth++) {
        const identityOp = this._selectIdentityForLayer(depth);
        if (!identityOp) break;
        padded.push(identityOp);
      }
      return padded;
    }

    _fixedLayersSatisfied(sequenceLength) {
      if (this._fixedLayers.length === 0) return true;
      const lastApplied = sequenceLength - 1;
      for (let i = 0; i < this._fixedLayers.length; i++) {
        if (this._fixedLayers[i] > lastApplied) return false;
      }
      return true;
    }

    _evolveStates(startVec, sequence) {
      const states = [];
      let current = startVec;
      for (let i = 0; i < sequence.length; i++) {
        const op = sequence[i];
        current = applyGateFlat(current, op.gate, op.targets, this.numQubits);
        states.push(current);
      }
      return states;
    }

    solve(startVec, targetVec, { maxLayers, timeoutSeconds = null, onProgress = null }) {
      const expectedLen = (1 << this.numQubits) * 2;
      if (startVec.length !== expectedLen || targetVec.length !== expectedLen) {
        throw new Error("Solver and states disagree on qubit count.");
      }
      if (
        this._fixedLayers.length > 0 &&
        this._fixedLayers[this._fixedLayers.length - 1] >= maxLayers
      ) {
        throw new Error("A fixed gate is defined beyond the configured maximum number of layers.");
      }
      for (const layer of this._layerSpecificOperations.keys()) {
        if (layer >= maxLayers) {
          throw new Error(
            "A layer gate constraint is defined beyond the configured maximum number of layers."
          );
        }
      }
      if (timeoutSeconds !== null && timeoutSeconds <= 0) {
        throw new Error("timeoutSeconds must be positive when provided.");
      }

      const initialDistance = distanceFlat(startVec, targetVec);
      if (initialDistance <= this.tolerance && this._fixedLayers.length === 0) {
        return {
          success: true,
          sequence: [],
          layersUsed: 0,
          finalState: new Float64Array(startVec),
          distance: initialDistance,
          states: [],
          timedOut: false,
          nodesVisited: 0,
        };
      }

      const startMs = nowMs();
      const deadlineMs = timeoutSeconds !== null ? startMs + timeoutSeconds * 1000 : null;
      let lastProgressMs = startMs;
      let timedOut = false;
      let nodesVisited = 0;

      // Head-indexed queue for O(1) dequeue
      let queue = [{ vec: startVec, sequence: [] }];
      let head = 0;

      const visitedLayers = new Map();
      visitedLayers.set(0, new Set([this._stateKey(startVec)]));

      let bestVec = startVec;
      let bestSequence = [];
      let bestDistance = initialDistance;

      while (head < queue.length) {
        if ((nodesVisited & 0xff) === 0) {
          const currentMs = nowMs();
          if (deadlineMs !== null && currentMs >= deadlineMs) {
            timedOut = true;
            break;
          }
          if (onProgress && currentMs - lastProgressMs >= 150) {
            lastProgressMs = currentMs;
            onProgress({
              nodesVisited,
              depth: queue[head].sequence.length,
              bestDistance,
              elapsedMs: currentMs - startMs,
            });
          }
        }
        nodesVisited++;

        const node = queue[head++];
        // Compact queue memory periodically on large frontiers
        if (head > 8192 && head * 2 > queue.length) {
          queue = queue.slice(head);
          head = 0;
        }

        const depth = node.sequence.length;
        if (depth >= maxLayers) continue;

        const ops = this._operationsForDepth(depth);
        for (let i = 0; i < ops.length; i++) {
          const operation = ops[i];
          const applied = applyGateFlat(
            node.vec,
            operation.gate,
            operation.targets,
            this.numQubits
          );
          const newVec = normaliseFlat(applied);
          const newDistance = distanceFlat(newVec, targetVec);
          const newSequence = node.sequence.concat(operation);

          if (newDistance < bestDistance - this.tolerance * 0.1) {
            bestDistance = newDistance;
            bestVec = newVec;
            bestSequence = newSequence.slice();
          }

          if (
            newDistance <= this.tolerance &&
            this._fixedLayersSatisfied(newSequence.length)
          ) {
            const finalSequence = this._padSequenceToLayers(newSequence, maxLayers);
            const states = this._evolveStates(startVec, finalSequence);
            const finalState = states.length > 0 ? states[states.length - 1] : new Float64Array(startVec);
            const finalDistance = distanceFlat(finalState, targetVec);
            return {
              success: true,
              sequence: finalSequence,
              layersUsed: newSequence.length,
              finalState,
              distance: finalDistance,
              states,
              timedOut: false,
              nodesVisited,
            };
          }

          const nextDepth = newSequence.length;
          if (nextDepth < maxLayers) {
            const key = this._stateKey(newVec);
            let bucket = visitedLayers.get(nextDepth);
            if (!bucket) {
              bucket = new Set();
              visitedLayers.set(nextDepth, bucket);
            }
            if (!bucket.has(key)) {
              bucket.add(key);
              queue.push({ vec: newVec, sequence: newSequence });
            }
          }
        }
      }

      const states = this._evolveStates(startVec, bestSequence);
      const finalState = states.length > 0 ? states[states.length - 1] : new Float64Array(bestVec);

      return {
        success: false,
        sequence: bestSequence,
        layersUsed: bestSequence.length,
        finalState,
        distance: bestDistance,
        states,
        timedOut,
        nodesVisited,
      };
    }
  }

  // --- Timeline Renderer (mirrors timeline.py) ---
  function formatSigned(value, precision) {
    const fixed = value.toFixed(precision);
    return value >= 0 && !fixed.startsWith("-") ? `+${fixed}` : fixed;
  }

  function formatAmplitude(re, im, precision = 6) {
    return `${re.toFixed(precision)}${formatSigned(im, precision)}i`;
  }

  function formatStateLines(vec, numQubits, precision = 6) {
    const lines = [];
    const dim = 1 << numQubits;
    for (let index = 0; index < dim; index++) {
      const label = index.toString(2).padStart(numQubits, "0");
      const re = vec[index * 2];
      const im = vec[index * 2 + 1];
      const prob = re * re + im * im;
      lines.push(
        `|${label}> amplitude=${formatAmplitude(re, im, precision)}, prob=${prob.toFixed(precision)}`
      );
    }
    return lines;
  }

  function renderLayerLines(operation, numQubits, width = 7) {
    const center = Math.floor(width / 2);
    const wires = Array.from({ length: numQubits }, () => Array(width).fill("─"));

    if (operation.gate.numQubits === 1) {
      const target = operation.targets[0];
      wires[target][center] = operation.gate.name.slice(0, 1) || "?";
    } else if (operation.gate.name.toUpperCase() === "CNOT") {
      const [control, target] = operation.targets;
      const top = Math.min(control, target);
      const bottom = Math.max(control, target);
      wires[control][center] = "●";
      wires[target][center] = "X";
      for (let idx = top + 1; idx < bottom; idx++) {
        wires[idx][center] = "│";
      }
    } else {
      const symbol = operation.gate.name.slice(0, 1) || "?";
      for (const qubit of operation.targets) {
        wires[qubit][center] = symbol;
      }
    }

    return wires.map((chars, idx) => `q${idx} ${chars.join("")}`);
  }

  function renderTimeline(startVec, numQubits, operations, intermediateStates, finalVec, precision = 6) {
    const lines = [];
    lines.push("Initial state:");
    lines.push(...formatStateLines(startVec, numQubits, precision));
    lines.push("");

    if (!operations || operations.length === 0) {
      lines.push("Timeline: (no operations)");
      lines.push("");
      lines.push("Final state:");
      lines.push(...formatStateLines(finalVec, numQubits, precision));
      return lines.join("\n");
    }

    lines.push("Timeline:");
    for (let i = 0; i < operations.length; i++) {
      const op = operations[i];
      const stateVec = intermediateStates[i];
      const layerNum = i + 1;
      lines.push(`Layer ${layerNum}: ${op.describe()}`);
      for (const wireLine of renderLayerLines(op, numQubits)) {
        lines.push("    " + wireLine);
      }
      lines.push(`    State after layer ${layerNum}:`);
      for (const stateLine of formatStateLines(stateVec, numQubits, precision)) {
        lines.push("        " + stateLine);
      }
      lines.push("");
    }

    lines.push("Final state:");
    lines.push(...formatStateLines(finalVec, numQubits, precision));
    return lines.join("\n");
  }

  // --- High-level API matching web.py responses ---
  function resultToPayload(result, numQubits) {
    const steps = result.sequence.map((op, idx) => ({
      layer: idx + 1,
      operation: {
        gate: op.gate.name,
        targets: op.targets.slice(),
      },
      state: flatToStatePayload(result.states[idx], numQubits),
    }));

    return {
      success: result.success,
      distance: result.distance,
      layers_used: result.layersUsed,
      sequence: result.sequence.map((op) => ({
        gate: op.gate.name,
        targets: op.targets.slice(),
      })),
      steps,
      final_state: flatToStatePayload(result.finalState, numQubits),
    };
  }

  function solveConfig(rawConfig, { timeoutSeconds = 15.0, onProgress = null } = {}) {
    const puzzle = parseConfig(rawConfig);
    const solver = new GateSequenceSolver({
      numQubits: puzzle.numQubits,
      allowedGates: puzzle.allowedGates,
      tolerance: puzzle.tolerance,
      fixedOperations: puzzle.fixedGates,
      layerGateAllowlists: puzzle.layerGateConstraints,
      defaultLayerGateAllowlist: puzzle.globalAllowedGates,
    });

    const t0 = nowMs();
    const result = solver.solve(puzzle.initialState.vec, puzzle.targetState.vec, {
      maxLayers: puzzle.layers,
      timeoutSeconds,
      onProgress,
    });
    const elapsedMs = nowMs() - t0;

    const timeline = renderTimeline(
      puzzle.initialState.vec,
      puzzle.numQubits,
      result.sequence,
      result.states,
      result.finalState
    );

    return {
      result: resultToPayload(result, puzzle.numQubits),
      timed_out: result.timedOut,
      elapsed_ms: Number(elapsedMs.toFixed(2)),
      nodes_visited: result.nodesVisited,
      timeline,
      initial_state: flatToStatePayload(puzzle.initialState.vec, puzzle.numQubits),
      target_state: flatToStatePayload(puzzle.targetState.vec, puzzle.numQubits),
    };
  }

  function simulateConfig({ num_qubits, initial_state, operations = [] }) {
    const numQubits = Number(num_qubits);
    if (!Number.isInteger(numQubits) || numQubits <= 0) {
      throw new Error("Simulation requires a positive integer 'num_qubits'.");
    }
    if (!Array.isArray(operations)) {
      throw new Error("'operations' must be a list.");
    }
    const init = parseAmplitudes(initial_state, "initial");
    if (init.numQubits !== numQubits) {
      throw new Error(
        `State vector represents ${init.numQubits} qubits, expected ${numQubits}.`
      );
    }

    const steps = [];
    let current = init.vec;
    for (let i = 0; i < operations.length; i++) {
      const op = parseOperation(operations[i], numQubits, `Operation ${i + 1}`);
      current = applyGateFlat(current, op.gate, op.targets, numQubits);
      steps.push({
        layer: i + 1,
        operation: {
          gate: op.gate.name,
          targets: op.targets.slice(),
        },
        state: flatToStatePayload(current, numQubits),
      });
    }

    return {
      initial_state: flatToStatePayload(init.vec, numQubits),
      final_state: flatToStatePayload(current, numQubits),
      steps,
    };
  }

  return {
    SUPPORTED_GATES,
    getGateMetadata,
    createOperation,
    applyGateFlat,
    parseAmplitudes,
    parseConfig,
    GateSequenceSolver,
    renderTimeline,
    resultToPayload,
    solveConfig,
    simulateConfig,
  };
});
