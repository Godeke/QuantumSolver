(() => {
  "use strict";

  const QS = window.QuantumSolver;
  const STORAGE_KEY = "quantum_solver_saved_circuits_v1";
  const LEGACY_STORAGE_KEY = "quantum_solver_saved_puzzles_v1";

  const GATE_COLORS = {
    H: "var(--gate-H)",
    X: "var(--gate-X)",
    Y: "var(--gate-Y)",
    Z: "var(--gate-Z)",
    S: "var(--gate-S)",
    SDG: "var(--gate-SDG)",
    SX: "var(--gate-SX)",
    SXDG: "var(--gate-SXDG)",
    SY: "var(--gate-SY)",
    T: "var(--gate-T)",
    TDG: "var(--gate-TDG)",
    R4: "var(--gate-R4)",
    I: "var(--gate-I)",
    CTRL: "var(--gate-CTRL)",
    NCTRL: "var(--gate-NCTRL)",
    CNOT: "var(--gate-CNOT)",
    SWAP: "var(--gate-SWAP)",
  };

  const TWO_QUBIT_PLACEMENT_GATES = new Set(["CNOT", "SWAP"]);
  const CONTROL_GATES = new Set(["CTRL", "NCTRL"]);
  const GATE_NODE_LABELS = {
    SDG: "S†",
    SXDG: "SX†",
    TDG: "T†",
  };

  function gateButtonLabel(gate) {
    return gate.label || gate.name;
  }

  function gateNodeLabel(gateName) {
    return GATE_NODE_LABELS[gateName] || gateName;
  }

  const SQRT_HALF = Math.SQRT1_2;

  const state = {
    gates: QS.getGateMetadata(),
    builtinExamples: Array.isArray(window.QUANTUM_SOLVER_EXAMPLES)
      ? window.QUANTUM_SOLVER_EXAMPLES
      : [],
    savedPuzzles: {}, // name -> config
    numQubits: 1,
    layers: 6,
    tolerance: 1e-6,
    parallelLayers: true,
    bitOrder: "msb", // "msb" (Big-Endian, default) | "lsb" (Little-Endian)
    zeroBasedQubits: false, // false -> q1, q2, ... (default); true -> q0, q1, ...
    globalGates: new Set(["H", "X", "Y", "Z", "S", "I"]),
    fixedGates: new Map(), // 1-based step -> Array<{ gate, targets }>
    layerConstraints: new Map(), // 1-based step -> Set<string>
    initialState: [[1, 0], [0, 0]],
    targetState: [[SQRT_HALF, 0], [SQRT_HALF, 0]],
    stateModes: { initial: "cartesian", target: "cartesian" },
    builderOps: { initial: [], target: [] },
    builderTargets: {
      initial: { single: 0, ctrl: 0, tgt: 1 },
      target: { single: 0, ctrl: 0, tgt: 1 },
    },
    activeTool: "H",
    pendingTwoQubit: null, // { gate: "CNOT" | "SWAP", step, first }
    selectedLayer: null,
    solution: null,
    solutionStale: false,
    inspectedStep: 0,
    solving: false,
    activeWorker: null,
    solveJobId: 0,
    activeResultTab: "inspector",
    currentExampleName: "",
  };

  // --- LocalStorage & URL Share Helpers ---
  function loadSavedPuzzles() {
    try {
      const merged = {};
      for (const key of [LEGACY_STORAGE_KEY, STORAGE_KEY]) {
        const raw = localStorage.getItem(key);
        if (!raw) continue;
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
          Object.assign(merged, parsed);
        }
      }
      return merged;
    } catch {
      return {};
    }
  }

  function persistSavedPuzzles() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(state.savedPuzzles));
    } catch {
      showToast("Browser storage is unavailable.", "error");
    }
  }

  function encodePuzzleToHash(config) {
    const json = JSON.stringify(config);
    const bytes = new TextEncoder().encode(json);
    let binary = "";
    for (let i = 0; i < bytes.length; i++) {
      binary += String.fromCharCode(bytes[i]);
    }
    const b64 = btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
    return `#circuit=${b64}`;
  }

  function decodePuzzleFromHash(hash) {
    let prefix = null;
    if (hash && hash.startsWith("#circuit=")) prefix = "#circuit=";
    else if (hash && hash.startsWith("#puzzle=")) prefix = "#puzzle=";
    if (!prefix) return null;
    const raw = hash.slice(prefix.length).replace(/-/g, "+").replace(/_/g, "/");
    const padded = raw + "=".repeat((4 - (raw.length % 4)) % 4);
    const binary = atob(padded);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) {
      bytes[i] = binary.charCodeAt(i);
    }
    const json = new TextDecoder().decode(bytes);
    return JSON.parse(json);
  }

  // --- Safe Math Expression Parser (no eval) ---
  function evalMathExpression(input) {
    const raw = String(input ?? "").trim();
    if (!raw) return 0;

    const tokens = [];
    let i = 0;
    while (i < raw.length) {
      const ch = raw[i];
      if (/\s/.test(ch)) {
        i++;
        continue;
      }
      if (/[0-9.]/.test(ch)) {
        let start = i;
        while (i < raw.length && /[0-9.]/.test(raw[i])) i++;
        if (i < raw.length && (raw[i] === "e" || raw[i] === "E")) {
          let j = i + 1;
          if (j < raw.length && (raw[j] === "+" || raw[j] === "-")) j++;
          if (j < raw.length && /[0-9]/.test(raw[j])) {
            i = j;
            while (i < raw.length && /[0-9]/.test(raw[i])) i++;
          }
        }
        const num = Number(raw.slice(start, i));
        if (!Number.isFinite(num)) throw new Error(`Invalid number: ${raw.slice(start, i)}`);
        tokens.push({ type: "num", value: num });
        continue;
      }
      if (/[a-zA-Z_]/.test(ch)) {
        let start = i;
        while (i < raw.length && /[a-zA-Z0-9_]/.test(raw[i])) i++;
        tokens.push({ type: "id", value: raw.slice(start, i).toLowerCase() });
        continue;
      }
      if (ch === "*" && raw[i + 1] === "*") {
        tokens.push({ type: "op", value: "^" });
        i += 2;
        continue;
      }
      if ("+-*/^()".includes(ch)) {
        tokens.push({ type: ch === "(" || ch === ")" ? ch : "op", value: ch });
        i++;
        continue;
      }
      throw new Error(`Unexpected character '${ch}'`);
    }

    let pos = 0;
    const peek = () => tokens[pos];
    const consume = () => tokens[pos++];

    function parseExpr() {
      let left = parseTerm();
      while (peek() && peek().type === "op" && (peek().value === "+" || peek().value === "-")) {
        const op = consume().value;
        const right = parseTerm();
        left = op === "+" ? left + right : left - right;
      }
      return left;
    }

    function parseTerm() {
      let left = parsePower();
      while (peek() && peek().type === "op" && (peek().value === "*" || peek().value === "/")) {
        const op = consume().value;
        const right = parsePower();
        if (op === "/" && right === 0) throw new Error("Division by zero");
        left = op === "*" ? left * right : left / right;
      }
      return left;
    }

    function parsePower() {
      let base = parseUnary();
      if (peek() && peek().type === "op" && peek().value === "^") {
        consume();
        const exp = parsePower();
        base = Math.pow(base, exp);
      }
      return base;
    }

    function parseUnary() {
      if (peek() && peek().type === "op" && (peek().value === "+" || peek().value === "-")) {
        const op = consume().value;
        const val = parseUnary();
        return op === "-" ? -val : val;
      }
      return parsePrimary();
    }

    function parsePrimary() {
      const tok = peek();
      if (!tok) throw new Error("Unexpected end of expression");
      if (tok.type === "num") {
        consume();
        return tok.value;
      }
      if (tok.type === "(") {
        consume();
        const val = parseExpr();
        if (!peek() || peek().type !== ")") throw new Error("Unmatched '('");
        consume();
        return val;
      }
      if (tok.type === "id") {
        consume();
        const name = tok.value;
        if (name === "pi") return Math.PI;
        if (name === "tau") return Math.PI * 2;
        if (name === "e") return Math.E;
        if (peek() && peek().type === "(") {
          consume();
          const arg = parseExpr();
          if (!peek() || peek().type !== ")") throw new Error(`Missing ')' after ${name}(`);
          consume();
          switch (name) {
            case "sqrt":
              if (arg < 0) throw new Error("sqrt of negative");
              return Math.sqrt(arg);
            case "sin":
              return Math.sin(arg);
            case "cos":
              return Math.cos(arg);
            case "tan":
              return Math.tan(arg);
            case "abs":
              return Math.abs(arg);
            default:
              throw new Error(`Unknown function '${name}'`);
          }
        }
        throw new Error(`Unknown identifier '${name}'`);
      }
      throw new Error(`Unexpected token '${tok.value}'`);
    }

    const result = parseExpr();
    if (pos !== tokens.length) throw new Error("Unexpected trailing tokens");
    if (!Number.isFinite(result)) throw new Error("Result is not finite");
    return result;
  }

  // --- Quantum State Math Helpers ---
  function stateNorm(amps) {
    let sumSq = 0;
    for (const [re, im] of amps) {
      sumSq += re * re + im * im;
    }
    return Math.sqrt(sumSq);
  }

  function normalizeAmplitudes(amps) {
    const norm = stateNorm(amps);
    if (norm < 1e-12) {
      return amps.map((_, idx) => (idx === 0 ? [1, 0] : [0, 0]));
    }
    return amps.map(([re, im]) => [cleanZero(re / norm), cleanZero(im / norm)]);
  }

  function cleanZero(n) {
    return Math.abs(n) < 1e-12 ? 0 : n;
  }

  function formatNum(n, decimals = 6) {
    const v = cleanZero(n);
    if (Math.abs(v - Math.round(v)) < 1e-9) return String(Math.round(v));
    return Number(v.toFixed(decimals)).toString();
  }

  function formatComplex(re, im, decimals = 4) {
    const r = cleanZero(re);
    const i = cleanZero(im);
    const sign = i >= 0 ? "+" : "−";
    return `${r.toFixed(decimals)} ${sign} ${Math.abs(i).toFixed(decimals)}i`;
  }

  function qLabel(q) {
    return `q${q + (state.zeroBasedQubits ? 0 : 1)}`;
  }

  function basisOrderText() {
    const indices = Array.from({ length: state.numQubits }, (_, i) =>
      state.bitOrder === "msb" ? i : state.numQubits - 1 - i
    );
    return `|${indices.map(qLabel).join(" ")}⟩`;
  }

  function formatTimelineForDisplay(timeline) {
    if (!timeline) return "";
    if (state.zeroBasedQubits) return timeline;
    return timeline.replace(/\bq(\d+)\b/g, (_, num) => `q${Number(num) + 1}`);
  }

  function basisLabel(index, numQubits) {
    return `|${index.toString(2).padStart(numQubits, "0")}⟩`;
  }

  function complexToPolarDeg(re, im) {
    const r = Math.hypot(re, im);
    if (r < 1e-12) return { r: 0, deg: 0 };
    let deg = (Math.atan2(im, re) * 180) / Math.PI;
    if (Math.abs(deg + 180) < 1e-6) deg = 180;
    return { r, deg: cleanZero(deg) };
  }

  function polarDegToComplex(r, deg) {
    const rad = (deg * Math.PI) / 180;
    return [cleanZero(r * Math.cos(rad)), cleanZero(r * Math.sin(rad))];
  }

  function stateDistance(a, b) {
    const na = normalizeAmplitudes(a);
    const nb = normalizeAmplitudes(b);
    if (na.length !== nb.length) return NaN;
    let sum = 0;
    for (let i = 0; i < na.length; i++) {
      const dr = na[i][0] - nb[i][0];
      const di = na[i][1] - nb[i][1];
      sum += dr * dr + di * di;
    }
    return Math.sqrt(sum);
  }

  function getPresetsForQubits(n) {
    const dim = 1 << n;
    const zero = () => Array.from({ length: dim }, () => [0, 0]);
    const basis = (idx) => {
      const v = zero();
      v[idx] = [1, 0];
      return v;
    };

    if (n === 1) {
      return [
        { label: "|0⟩", amps: [[1, 0], [0, 0]] },
        { label: "|1⟩", amps: [[0, 0], [1, 0]] },
        { label: "|+⟩", amps: [[SQRT_HALF, 0], [SQRT_HALF, 0]] },
        { label: "|−⟩", amps: [[SQRT_HALF, 0], [-SQRT_HALF, 0]] },
        { label: "|+i⟩", amps: [[SQRT_HALF, 0], [0, SQRT_HALF]] },
        { label: "|−i⟩", amps: [[SQRT_HALF, 0], [0, -SQRT_HALF]] },
        { label: "e^(iπ/4)|0⟩", amps: [[SQRT_HALF, SQRT_HALF], [0, 0]] },
      ];
    }

    if (n === 2) {
      return [
        { label: "|00⟩", amps: basis(0) },
        { label: "|01⟩", amps: basis(1) },
        { label: "|10⟩", amps: basis(2) },
        { label: "|11⟩", amps: basis(3) },
        { label: "|Φ+⟩", amps: [[SQRT_HALF, 0], [0, 0], [0, 0], [SQRT_HALF, 0]] },
        { label: "|Φ−⟩", amps: [[SQRT_HALF, 0], [0, 0], [0, 0], [-SQRT_HALF, 0]] },
        { label: "|Ψ+⟩", amps: [[0, 0], [SQRT_HALF, 0], [SQRT_HALF, 0], [0, 0]] },
        { label: "|Ψ−⟩", amps: [[0, 0], [SQRT_HALF, 0], [-SQRT_HALF, 0], [0, 0]] },
        { label: "|++⟩", amps: [[0.5, 0], [0.5, 0], [0.5, 0], [0.5, 0]] },
      ];
    }

    const ghz = zero();
    ghz[0] = [SQRT_HALF, 0];
    ghz[dim - 1] = [SQRT_HALF, 0];

    const plusAll = Array.from({ length: dim }, () => [1 / Math.sqrt(dim), 0]);

    const presets = [
      { label: `|${"0".repeat(n)}⟩`, amps: basis(0) },
      { label: `|${"1".repeat(n)}⟩`, amps: basis(dim - 1) },
      { label: "GHZ", amps: ghz },
      { label: `|${"+".repeat(n)}⟩`, amps: plusAll },
    ];

    if (n === 3) {
      const w = zero();
      const amp = 1 / Math.sqrt(3);
      w[1] = [amp, 0];
      w[2] = [amp, 0];
      w[4] = [amp, 0];
      presets.push({ label: "W", amps: w });
    }
    return presets;
  }

  // --- Config Serialization & Deserialization ---
  function validGatesForCurrentQubits() {
    return state.gates.filter((g) => g.num_qubits <= state.numQubits);
  }

  function orderedGateList(gateSet) {
    const order = state.gates.map((g) => g.name);
    return order.filter((name) => gateSet.has(name));
  }

  function buildConfig() {
    const validNames = new Set(validGatesForCurrentQubits().map((g) => g.name));
    const globalList = orderedGateList(
      new Set([...state.globalGates].filter((name) => validNames.has(name)))
    );

    const fixedList = [];
    for (const step of [...state.fixedGates.keys()].sort((a, b) => a - b)) {
      if (step < 1 || step > state.layers) continue;
      const ops = state.fixedGates.get(step) || [];
      for (const op of ops) {
        fixedList.push({
          step,
          gate: op.gate,
          targets: [...op.targets],
        });
      }
    }

    const constraintsList = [];
    for (const step of [...state.layerConstraints.keys()].sort((a, b) => a - b)) {
      if (step < 1 || step > state.layers) continue;
      const allowed = orderedGateList(
        new Set([...state.layerConstraints.get(step)].filter((name) => validNames.has(name)))
      );
      if (allowed.length > 0) {
        constraintsList.push({ step, allowed_gates: allowed });
      }
    }

    const allNeeded = new Set(globalList);
    for (const f of fixedList) allNeeded.add(f.gate);
    for (const c of constraintsList) {
      for (const g of c.allowed_gates) allNeeded.add(g);
    }
    const allNeededList = orderedGateList(allNeeded);

    const config = {
      num_qubits: state.numQubits,
      layers: state.layers,
      initial_state: state.initialState.map(([re, im]) => [cleanZero(re), cleanZero(im)]),
      target_state: state.targetState.map(([re, im]) => [cleanZero(re), cleanZero(im)]),
    };

    if (fixedList.length > 0) {
      config.fixed_gates = fixedList;
    }
    if (constraintsList.length > 0) {
      config.layer_gate_constraints = constraintsList;
    }

    const hasExtras = allNeededList.length > globalList.length;
    if (hasExtras) {
      config.allowed_gates = allNeededList;
      if (globalList.length > 0) {
        config.global_allowed_gates = globalList;
      }
    } else if (fixedList.length > 0 || constraintsList.length > 0) {
      if (globalList.length > 0) {
        config.global_allowed_gates = globalList;
      }
    } else if (globalList.length > 0) {
      config.allowed_gates = globalList;
    }

    config.tolerance = state.tolerance;
    if (!state.parallelLayers) {
      config.parallel_layers = false;
    }
    if (state.bitOrder !== "msb") {
      config.bit_order = state.bitOrder;
    }
    return config;
  }

  function loadConfigObject(raw, sourceLabel = "") {
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
      throw new Error("Config must be a JSON object.");
    }
    const numQubits = Number(raw.num_qubits);
    if (!Number.isInteger(numQubits) || numQubits < 1 || numQubits > 4) {
      throw new Error("num_qubits must be an integer between 1 and 4.");
    }
    const layers = Number(raw.layers);
    if (!Number.isInteger(layers) || layers < 1 || layers > 30) {
      throw new Error("layers must be an integer between 1 and 30.");
    }
    const expectedDim = 1 << numQubits;
    const parseState = (arr, label) => {
      if (!Array.isArray(arr) || arr.length !== expectedDim) {
        throw new Error(`${label} must have ${expectedDim} [real, imag] pairs.`);
      }
      return arr.map((pair, idx) => {
        if (!Array.isArray(pair) || pair.length !== 2) {
          throw new Error(`${label}[${idx}] must be [real, imag].`);
        }
        const re = Number(pair[0]);
        const im = Number(pair[1]);
        if (!Number.isFinite(re) || !Number.isFinite(im)) {
          throw new Error(`${label}[${idx}] contains non-numeric amplitude.`);
        }
        return [re, im];
      });
    };

    const initialState = parseState(raw.initial_state, "initial_state");
    const targetState = parseState(raw.target_state, "target_state");

    const validGateNames = new Set(
      state.gates.filter((g) => g.num_qubits <= numQubits).map((g) => g.name)
    );

    const globalRaw = raw.global_allowed_gates ?? raw.allowed_gates ?? [...validGateNames];
    const globalGates = new Set();
    if (Array.isArray(globalRaw)) {
      for (const g of globalRaw) {
        if (validGateNames.has(g)) globalGates.add(g);
      }
    }
    if (globalGates.size === 0) {
      for (const g of validGateNames) globalGates.add(g);
    }

    const fixedGates = new Map();
    if (Array.isArray(raw.fixed_gates)) {
      for (const item of raw.fixed_gates) {
        const step = Number(item.step ?? item.layer);
        if (!Number.isInteger(step) || step < 1 || step > layers) continue;
        if (!validGateNames.has(item.gate) || !Array.isArray(item.targets)) continue;
        const targets = item.targets.map(Number);
        const existing = fixedGates.get(step) || [];
        const filtered = existing.filter(
          (op) => !op.targets.some((q) => targets.includes(q))
        );
        filtered.push({ gate: item.gate, targets });
        filtered.sort((a, b) => Math.min(...a.targets) - Math.min(...b.targets));
        fixedGates.set(step, filtered);
      }
    }

    const layerConstraints = new Map();
    if (Array.isArray(raw.layer_gate_constraints)) {
      for (const item of raw.layer_gate_constraints) {
        const step = Number(item.step ?? item.layer);
        const list = item.allowed_gates ?? item.allowed;
        if (!Number.isInteger(step) || step < 1 || step > layers || !Array.isArray(list)) continue;
        const set = new Set(list.filter((g) => validGateNames.has(g)));
        if (set.size > 0) layerConstraints.set(step, set);
      }
    }

    state.numQubits = numQubits;
    state.layers = layers;
    state.tolerance = Number.isFinite(Number(raw.tolerance)) ? Number(raw.tolerance) : 1e-6;
    state.parallelLayers = raw.parallel_layers === undefined ? true : Boolean(raw.parallel_layers);
    if (typeof raw.bit_order === "string") {
      const cleaned = raw.bit_order.trim().toLowerCase();
      state.bitOrder = cleaned === "lsb" || cleaned === "little" || cleaned === "little-endian" ? "lsb" : "msb";
    } else {
      state.bitOrder = "msb";
    }
    state.initialState = initialState;
    state.targetState = targetState;
    state.globalGates = globalGates;
    state.fixedGates = fixedGates;
    state.layerConstraints = layerConstraints;
    state.builderOps = { initial: [], target: [] };
    state.builderTargets = {
      initial: { single: 0, ctrl: 0, tgt: Math.min(1, numQubits - 1) },
      target: { single: 0, ctrl: 0, tgt: Math.min(1, numQubits - 1) },
    };
    state.pendingTwoQubit = null;
    state.selectedLayer = null;
    state.solution = null;
    state.solutionStale = false;
    state.inspectedStep = 0;
    const activeGateDef = state.gates.find((g) => g.name === state.activeTool);
    if (activeGateDef && activeGateDef.num_qubits > numQubits) {
      state.activeTool = "H";
    }
    state.currentExampleName = sourceLabel;

    renderAll();
  }

  // --- State Mutation Helpers ---
  function markModified() {
    if (state.solution) {
      state.solutionStale = true;
    }
    renderJsonPreview();
    renderSummaryBadges();
  }

  function setNumQubits(newCount) {
    const clamped = Math.max(1, Math.min(4, Math.round(newCount)));
    if (clamped === state.numQubits) return;

    const oldDim = 1 << state.numQubits;
    const newDim = 1 << clamped;

    const resizeState = (amps) => {
      if (newDim > oldDim) {
        const next = amps.map(([r, i]) => [r, i]);
        while (next.length < newDim) next.push([0, 0]);
        return next;
      }
      const sliced = amps.slice(0, newDim).map(([r, i]) => [r, i]);
      return normalizeAmplitudes(sliced);
    };

    state.numQubits = clamped;
    state.initialState = resizeState(state.initialState);
    state.targetState = resizeState(state.targetState);
    state.builderOps = { initial: [], target: [] };
    state.builderTargets = {
      initial: { single: 0, ctrl: 0, tgt: Math.min(1, clamped - 1) },
      target: { single: 0, ctrl: 0, tgt: Math.min(1, clamped - 1) },
    };

    for (const g of state.gates) {
      if (g.num_qubits > clamped) {
        state.globalGates.delete(g.name);
        if (state.activeTool === g.name) state.activeTool = "H";
        for (const [, set] of state.layerConstraints) {
          set.delete(g.name);
        }
      }
    }

    for (const [step, ops] of [...state.fixedGates.entries()]) {
      const kept = ops.filter((op) => {
        const gateDef = state.gates.find((g) => g.name === op.gate);
        return gateDef && gateDef.num_qubits <= clamped && !op.targets.some((q) => q >= clamped);
      });
      if (kept.length > 0) state.fixedGates.set(step, kept);
      else state.fixedGates.delete(step);
    }
    for (const [step, set] of [...state.layerConstraints.entries()]) {
      if (set.size === 0) state.layerConstraints.delete(step);
    }

    if (state.globalGates.size === 0) {
      state.globalGates.add("H");
    }

    state.pendingTwoQubit = null;
    markModified();
    renderAll();
  }

  function setLayers(newLayers) {
    const clamped = Math.max(1, Math.min(30, Math.round(newLayers)));
    if (clamped === state.layers) return;
    state.layers = clamped;

    for (const step of [...state.fixedGates.keys()]) {
      if (step > clamped) state.fixedGates.delete(step);
    }
    for (const step of [...state.layerConstraints.keys()]) {
      if (step > clamped) state.layerConstraints.delete(step);
    }
    if (state.selectedLayer !== null && state.selectedLayer > clamped) {
      state.selectedLayer = clamped;
    }
    if (state.pendingTwoQubit && state.pendingTwoQubit.step > clamped) {
      state.pendingTwoQubit = null;
    }
    markModified();
    renderAll();
  }

  function insertLayerAt(position) {
    if (state.layers >= 30) {
      showToast("Maximum of 30 layers reached.", "error");
      return;
    }
    const nextFixed = new Map();
    for (const [step, op] of state.fixedGates.entries()) {
      nextFixed.set(step >= position ? step + 1 : step, op);
    }
    const nextConstraints = new Map();
    for (const [step, set] of state.layerConstraints.entries()) {
      nextConstraints.set(step >= position ? step + 1 : step, set);
    }
    state.layers += 1;
    state.fixedGates = nextFixed;
    state.layerConstraints = nextConstraints;
    state.selectedLayer = position;
    state.pendingTwoQubit = null;
    markModified();
    renderAll();
  }

  function duplicateLayerAt(position) {
    if (state.layers >= 30) {
      showToast("Maximum of 30 layers reached.", "error");
      return;
    }
    const origFixed = state.fixedGates.get(position);
    const origConstraint = state.layerConstraints.get(position);
    insertLayerAt(position + 1);
    if (origFixed && origFixed.length > 0) {
      state.fixedGates.set(
        position + 1,
        origFixed.map((op) => ({ gate: op.gate, targets: [...op.targets] }))
      );
    }
    if (origConstraint) {
      state.layerConstraints.set(position + 1, new Set(origConstraint));
    }
    markModified();
    renderAll();
  }

  function deleteLayerAt(position) {
    if (state.layers <= 1) {
      showToast("Circuit must have at least 1 layer.", "error");
      return;
    }
    const nextFixed = new Map();
    for (const [step, ops] of state.fixedGates.entries()) {
      if (step === position) continue;
      nextFixed.set(step > position ? step - 1 : step, ops);
    }
    const nextConstraints = new Map();
    for (const [step, set] of state.layerConstraints.entries()) {
      if (step === position) continue;
      nextConstraints.set(step > position ? step - 1 : step, set);
    }
    state.layers -= 1;
    state.fixedGates = nextFixed;
    state.layerConstraints = nextConstraints;
    state.selectedLayer = Math.min(position, state.layers);
    state.pendingTwoQubit = null;
    markModified();
    renderAll();
  }

  function pinFixedGate(step, gateName, targets) {
    const existing = state.fixedGates.get(step) || [];
    let nextOps;
    if (state.parallelLayers) {
      nextOps = existing.filter((op) => !op.targets.some((q) => targets.includes(q)));
      nextOps.push({ gate: gateName, targets: [...targets] });
      nextOps.sort((a, b) => Math.min(...a.targets) - Math.min(...b.targets));
    } else {
      nextOps = [{ gate: gateName, targets: [...targets] }];
    }
    state.fixedGates.set(step, nextOps);
    const constraint = state.layerConstraints.get(step);
    if (constraint && !constraint.has(gateName)) {
      constraint.add(gateName);
    }
    markModified();
    renderCircuitGrid();
    renderLayerInspector();
  }

  function clearFixedGateAtQubit(step, qubit) {
    const existing = state.fixedGates.get(step);
    if (!existing || existing.length === 0) return;
    const kept = existing.filter((op) => !op.targets.includes(qubit));
    if (kept.length === existing.length) return;
    if (kept.length > 0) state.fixedGates.set(step, kept);
    else state.fixedGates.delete(step);
    markModified();
    renderCircuitGrid();
    renderLayerInspector();
  }

  // --- DOM Helpers ---
  const $ = (id) => document.getElementById(id);

  function showToast(message, variant = "info") {
    const container = $("toastContainer");
    const el = document.createElement("div");
    el.className = `toast ${variant === "success" ? "toast-success" : variant === "error" ? "toast-error" : ""}`;
    el.textContent = message;
    container.appendChild(el);
    setTimeout(() => {
      el.remove();
    }, 3000);
  }

  // --- Rendering ---
  function renderSettingsUi() {
    $("bitOrderSelect").value = state.bitOrder;
    $("parallelLayersCheck").checked = state.parallelLayers;
    $("zeroBasedCheck").checked = state.zeroBasedQubits;

    const first = qLabel(0);
    const second = qLabel(1);
    const msbOpt = $("bitOrderSelect").querySelector('option[value="msb"]');
    const lsbOpt = $("bitOrderSelect").querySelector('option[value="lsb"]');
    if (msbOpt) msbOpt.textContent = `Big-Endian (|${first} ${second}…⟩ · Textbook)`;
    if (lsbOpt) lsbOpt.textContent = `Little-Endian (|…${second} ${first}⟩ · Qiskit)`;

    const orderLabel = state.bitOrder === "msb" ? "Big-Endian" : "Little-Endian";
    const layerLabel = state.parallelLayers ? "Parallel" : "Serial";
    const indexLabel = state.zeroBasedQubits ? "0-based" : "1-based";
    $("settingsSummary").textContent = `${orderLabel} · ${layerLabel} · ${indexLabel}`;

    const basisHint = basisOrderText();
    $("initialKetTag").textContent = `|ψ₀⟩ · ${basisHint}`;
    $("targetKetTag").textContent = `|ψₜ⟩ · ${basisHint}`;
  }

  function renderAll() {
    $("numQubitsInput").value = state.numQubits;
    $("layersInput").value = state.layers;
    $("toleranceInput").value = String(state.tolerance);
    renderSettingsUi();

    renderExamplesDropdown();
    renderGlobalGatesBar();
    renderToolPalette();
    renderCircuitGrid();
    renderLayerInspector();
    renderStateCard("initial");
    renderStateCard("target");
    renderResultsSection();
    renderSummaryBadges();
    renderJsonPreview();
  }

  function renderSummaryBadges() {
    let fixedCount = 0;
    for (const ops of state.fixedGates.values()) fixedCount += ops.length;
    const constraintCount = state.layerConstraints.size;
    $("circuitSummaryBadge").textContent = `${fixedCount} fixed · ${constraintCount} layer constraint${constraintCount === 1 ? "" : "s"}`;
    $("staleSolutionBadge").hidden = !(state.solution && state.solutionStale);
    $("clearSolutionBtn").hidden = !state.solution;
  }

  function formatConfigSummary(cfg) {
    if (!cfg || !cfg.num_qubits) return "";
    const fixedCount = Array.isArray(cfg.fixed_gates) ? cfg.fixed_gates.length : 0;
    return ` (${cfg.num_qubits}q · ${cfg.layers}L${fixedCount ? ` · ${fixedCount} fixed` : ""})`;
  }

  function renderExamplesDropdown() {
    const select = $("exampleSelect");
    const currentVal = state.currentExampleName;
    select.innerHTML = `<option value="">Load circuit…</option>`;

    if (state.builtinExamples.length > 0) {
      const group = document.createElement("optgroup");
      group.label = "Built-in Examples";
      for (const ex of state.builtinExamples) {
        const opt = document.createElement("option");
        opt.value = `builtin:${ex.name}`;
        opt.textContent = `${ex.name}${formatConfigSummary(ex.config)}`;
        if (currentVal === `builtin:${ex.name}` || currentVal === ex.name) opt.selected = true;
        group.appendChild(opt);
      }
      select.appendChild(group);
    }

    const savedNames = Object.keys(state.savedPuzzles).sort();
    if (savedNames.length > 0) {
      const group = document.createElement("optgroup");
      group.label = "Saved in Browser";
      for (const name of savedNames) {
        const opt = document.createElement("option");
        opt.value = `saved:${name}`;
        opt.textContent = `${name}${formatConfigSummary(state.savedPuzzles[name])}`;
        if (currentVal === `saved:${name}`) opt.selected = true;
        group.appendChild(opt);
      }
      select.appendChild(group);
    }
  }

  function renderSavedPuzzlesList() {
    const container = $("savedPuzzlesList");
    container.innerHTML = "";
    const names = Object.keys(state.savedPuzzles).sort();
    if (names.length === 0) return;

    for (const name of names) {
      const row = document.createElement("div");
      row.className = "saved-item";

      const title = document.createElement("span");
      title.textContent = name;

      const actions = document.createElement("div");
      actions.className = "saved-item-actions";

      const loadBtn = document.createElement("button");
      loadBtn.type = "button";
      loadBtn.className = "btn btn-sm btn-ghost";
      loadBtn.textContent = "Load";
      loadBtn.addEventListener("click", () => {
        loadConfigObject(state.savedPuzzles[name], `saved:${name}`);
        $("saveModal").hidden = true;
        showToast(`Loaded ${name}`, "success");
      });

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn btn-sm btn-danger-ghost";
      delBtn.textContent = "Delete";
      delBtn.addEventListener("click", () => {
        delete state.savedPuzzles[name];
        persistSavedPuzzles();
        if (state.currentExampleName === `saved:${name}`) {
          state.currentExampleName = "";
        }
        renderExamplesDropdown();
        renderSavedPuzzlesList();
        showToast(`Deleted ${name}`);
      });

      actions.append(loadBtn, delBtn);
      row.append(title, actions);
      container.appendChild(row);
    }
  }

  function renderGlobalGatesBar() {
    const bar = $("globalGatesBar");
    bar.innerHTML = "";
    for (const gate of state.gates) {
      const btn = document.createElement("button");
      const disabled = gate.num_qubits > state.numQubits;
      const active = !disabled && state.globalGates.has(gate.name);
      btn.type = "button";
      btn.className = `gate-pill${active ? " active" : ""}`;
      btn.style.setProperty("--gate-color", GATE_COLORS[gate.name] || "var(--accent)");
      btn.textContent = gateButtonLabel(gate);
      btn.title = disabled ? `${gateButtonLabel(gate)} requires at least ${gate.num_qubits} qubits` : gate.description;
      btn.disabled = disabled;
      btn.addEventListener("click", () => {
        if (state.globalGates.has(gate.name)) {
          if (state.globalGates.size === 1) {
            showToast("At least one global gate must remain selected.", "error");
            return;
          }
          state.globalGates.delete(gate.name);
        } else {
          state.globalGates.add(gate.name);
        }
        markModified();
        renderGlobalGatesBar();
      });
      bar.appendChild(btn);
    }
  }

  function renderToolPalette() {
    const palette = $("toolPalette");
    palette.innerHTML = "";
    for (const gate of state.gates) {
      const disabled = gate.num_qubits > state.numQubits;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `tool-btn${state.activeTool === gate.name ? " active" : ""}`;
      btn.style.setProperty("--gate-color", GATE_COLORS[gate.name] || "var(--accent)");
      btn.textContent = gateButtonLabel(gate);
      btn.title = disabled
        ? `${gateButtonLabel(gate)} requires at least ${gate.num_qubits} qubits`
        : `${gate.description} (click cell to pin)`;
      btn.disabled = disabled;
      btn.addEventListener("click", () => {
        state.activeTool = gate.name;
        state.pendingTwoQubit = null;
        renderToolPalette();
        renderCircuitGrid();
      });
      palette.appendChild(btn);
    }

    const eraser = document.createElement("button");
    eraser.type = "button";
    eraser.className = `tool-btn tool-eraser${state.activeTool === "ERASE" ? " active" : ""}`;
    eraser.textContent = "Eraser";
    eraser.title = "Click any cell to remove a fixed gate";
    eraser.addEventListener("click", () => {
      state.activeTool = "ERASE";
      state.pendingTwoQubit = null;
      renderToolPalette();
      renderCircuitGrid();
    });
    palette.appendChild(eraser);

    const hint = $("paletteHint");
    if (state.pendingTwoQubit) {
      const { gate, step, first } = state.pendingTwoQubit;
      if (gate === "SWAP") {
        hint.textContent = `SWAP first qubit set at ${qLabel(first)} on L${step} — click second qubit in L${step} (Esc to cancel)`;
      } else {
        hint.textContent = `CNOT control set at ${qLabel(first)} on L${step} — click target qubit in L${step} (Esc to cancel)`;
      }
    } else if (state.activeTool === "CNOT") {
      hint.textContent = "CNOT tool: click control qubit, then click target qubit in the same layer";
    } else if (state.activeTool === "SWAP") {
      hint.textContent = "SWAP tool: click first qubit, then click second qubit in the same layer";
    } else if (state.activeTool === "CTRL") {
      hint.textContent = "● CTRL tool: click a cell to gate all other gates in that layer on |1⟩";
    } else if (state.activeTool === "NCTRL") {
      hint.textContent = "○ NCTRL tool: click a cell to gate all other gates in that layer on |0⟩";
    } else if (state.activeTool === "ERASE") {
      hint.textContent = "Eraser tool: click any pinned gate to clear it";
    } else {
      hint.textContent = `Active stamp: ${gateNodeLabel(state.activeTool)} · Click a cell to pin · Right-click to clear · Click L# row for constraints`;
    }
  }

  function getSolvedOpsForStep(step) {
    if (!state.solution || !state.solution.result) return [];
    const res = state.solution.result;
    if (Array.isArray(res.layers)) {
      return res.layers[step - 1] || [];
    }
    if (Array.isArray(res.steps)) {
      const s = res.steps[step - 1];
      if (!s) return [];
      if (Array.isArray(s.operations)) return s.operations;
      if (s.operation) return [s.operation];
      return [];
    }
    if (Array.isArray(res.sequence) && res.sequence[step - 1]) {
      return [res.sequence[step - 1]];
    }
    return [];
  }

  function describeOp(op) {
    if (op.gate === "CNOT") return `CNOT ${qLabel(op.targets[0])}→${qLabel(op.targets[1])}`;
    if (op.gate === "SWAP") return `SWAP ${qLabel(op.targets[0])}↔${qLabel(op.targets[1])}`;
    if (op.gate === "CTRL") return `● CTRL ${qLabel(op.targets[0])}`;
    if (op.gate === "NCTRL") return `○ NCTRL ${qLabel(op.targets[0])}`;
    return `${gateNodeLabel(op.gate)} ${qLabel(op.targets[0])}`;
  }

  function describeOpCompact(op) {
    if (op.gate === "CNOT") return `CX(${qLabel(op.targets[0])}→${qLabel(op.targets[1])})`;
    if (op.gate === "SWAP") return `SWAP(${qLabel(op.targets[0])}↔${qLabel(op.targets[1])})`;
    if (op.gate === "CTRL") return `●(${qLabel(op.targets[0])})`;
    if (op.gate === "NCTRL") return `○(${qLabel(op.targets[0])})`;
    return `${gateNodeLabel(op.gate)}(${qLabel(op.targets[0])})`;
  }

  function renderCircuitGrid() {
    const grid = $("circuitGrid");
    grid.innerHTML = "";
    grid.style.gridTemplateColumns = `86px repeat(${state.numQubits}, minmax(62px, 84px))`;

    // Corner cell
    const corner = document.createElement("div");
    corner.className = "grid-corner";
    corner.textContent = "L \\ Q";
    grid.appendChild(corner);

    // Top row: Qubit column headers
    for (let q = 0; q < state.numQubits; q++) {
      const qLabelEl = document.createElement("div");
      qLabelEl.className = "qubit-label";
      qLabelEl.textContent = qLabel(q);
      grid.appendChild(qLabelEl);
    }

    // One row per layer (top-to-bottom time flow)
    for (let step = 1; step <= state.layers; step++) {
      const header = document.createElement("div");
      const isSelected = state.selectedLayer === step;
      const isInspected = state.solution && state.inspectedStep === step;
      header.className = `layer-header${isSelected ? " selected" : ""}${isInspected ? " inspected-step" : ""}`;
      header.title = `Click to inspect/edit Layer ${step} constraints or insert/delete layer`;

      const label = document.createElement("span");
      label.className = "layer-header-label";
      label.textContent = `L${step}`;
      header.appendChild(label);

      const meta = document.createElement("div");
      meta.className = "layer-header-meta";

      const fixedOpsForStep = state.fixedGates.get(step) || [];
      const solvedOpsForStep = getSolvedOpsForStep(step);
      if (fixedOpsForStep.length > 0) {
        const tag = document.createElement("span");
        tag.className = "layer-tag layer-tag-fixed";
        tag.textContent = fixedOpsForStep.length > 1 ? `PIN×${fixedOpsForStep.length}` : "PIN";
        meta.appendChild(tag);
      }
      if (solvedOpsForStep.length > fixedOpsForStep.length) {
        const tag = document.createElement("span");
        tag.className = "layer-tag layer-tag-solved";
        tag.textContent = "SOL";
        meta.appendChild(tag);
      }

      if (state.layerConstraints.has(step)) {
        const cset = state.layerConstraints.get(step);
        const tag = document.createElement("span");
        tag.className = "layer-tag layer-tag-constrained";
        tag.textContent = `${cset.size}g`;
        tag.title = `Allowed at L${step}: ${[...cset].join(", ")}`;
        meta.appendChild(tag);
      }

      header.appendChild(meta);
      header.addEventListener("click", () => {
        state.selectedLayer = state.selectedLayer === step ? null : step;
        if (state.solution && step <= (state.solution.result.steps?.length || 0)) {
          state.inspectedStep = step;
          renderStepInspectorView();
        }
        renderCircuitGrid();
        renderLayerInspector();
      });
      grid.appendChild(header);

      const fixedQubits = new Set();
      for (const op of fixedOpsForStep) {
        for (const t of op.targets) fixedQubits.add(t);
      }
      const extraSolvedOps = solvedOpsForStep.filter(
        (op) => !op.targets.some((t) => fixedQubits.has(t))
      );
      const allLayerOps = fixedOpsForStep.concat(extraSolvedOps);
      const ctrlOpsInLayer = allLayerOps.filter((op) => CONTROL_GATES.has(op.gate));

      for (let q = 0; q < state.numQubits; q++) {
        const cell = document.createElement("div");
        const isPendingFirst =
          state.pendingTwoQubit && state.pendingTwoQubit.step === step && state.pendingTwoQubit.first === q;
        const isPendingHint =
          state.pendingTwoQubit && state.pendingTwoQubit.step === step && state.pendingTwoQubit.first !== q;

        cell.className = `circuit-cell${isSelected ? " selected-col" : ""}${isInspected ? " inspected-col" : ""}${isPendingFirst ? " cnot-pending-ctrl" : ""}${isPendingHint ? " cnot-target-hint" : ""}`;
        cell.dataset.step = String(step);
        cell.dataset.qubit = String(q);

        if (isPendingFirst) {
          const pill = document.createElement("span");
          pill.className = "cnot-pending-pill";
          pill.style.setProperty("--gate-color", GATE_COLORS[state.pendingTwoQubit.gate] || "var(--gate-CNOT)");
          pill.textContent = state.pendingTwoQubit.gate === "SWAP" ? "SWAP" : "CTRL";
          cell.appendChild(pill);
        } else {
          // Draw horizontal layer-control connector when CTRL / NCTRL dot(s) gate this layer
          if (ctrlOpsInLayer.length > 0 && allLayerOps.length > ctrlOpsInLayer.length) {
            const qubitsInLayer = allLayerOps.flatMap((op) => op.targets);
            const left = Math.min(...qubitsInLayer);
            const right = Math.max(...qubitsInLayer);
            if (q >= left && q <= right && left !== right) {
              const allCtrlFixed = ctrlOpsInLayer.every((c) => fixedOpsForStep.includes(c));
              const onlyNctrl = ctrlOpsInLayer.every((c) => c.gate === "NCTRL");
              const line = document.createElement("div");
              line.className = `cnot-hline${allCtrlFixed ? "" : " solved-line"}`;
              if (onlyNctrl) {
                line.style.setProperty("--line-color", "var(--gate-NCTRL)");
              }
              if (q === left) line.classList.add("dir-right");
              else if (q === right) line.classList.add("dir-left");
              else line.classList.add("dir-through");
              cell.appendChild(line);
            }
          }
          for (const op of fixedOpsForStep) {
            renderOpInCell(cell, op, q, true, state.solutionStale);
          }
          for (const op of extraSolvedOps) {
            renderOpInCell(cell, op, q, false, state.solutionStale);
          }
        }

        cell.addEventListener("click", () => handleCellClick(step, q));
        cell.addEventListener("contextmenu", (ev) => {
          ev.preventDefault();
          state.pendingTwoQubit = null;
          clearFixedGateAtQubit(step, q);
        });
        grid.appendChild(cell);
      }
    }
  }

  function renderOpInCell(cell, op, qubit, isFixed, isStale) {
    if (op.gate === "CTRL" && op.targets.includes(qubit)) {
      const dot = document.createElement("div");
      dot.className = `cnot-ctrl-dot${isFixed ? "" : " is-solved"}${!isFixed && isStale ? " is-stale" : ""}`;
      dot.title = `${isFixed ? "Fixed" : "Solved"}: Control (●) on ${qLabel(qubit)} — turns all other gates in this layer OFF unless ${qLabel(qubit)} is |1⟩`;
      cell.appendChild(dot);
      return;
    }

    if (op.gate === "NCTRL" && op.targets.includes(qubit)) {
      const dot = document.createElement("div");
      dot.className = `nctrl-dot${isFixed ? "" : " is-solved"}${!isFixed && isStale ? " is-stale" : ""}`;
      dot.title = `${isFixed ? "Fixed" : "Solved"}: Anti-control (○) on ${qLabel(qubit)} — turns all other gates in this layer OFF unless ${qLabel(qubit)} is |0⟩`;
      cell.appendChild(dot);
      return;
    }

    if (op.gate === "CNOT" && op.targets.length === 2) {
      const [ctrl, tgt] = op.targets;
      const left = Math.min(ctrl, tgt);
      const right = Math.max(ctrl, tgt);
      if (qubit >= left && qubit <= right) {
        const line = document.createElement("div");
        line.className = `cnot-hline${isFixed ? "" : " solved-line"}`;
        if (qubit === left) line.classList.add("dir-right");
        else if (qubit === right) line.classList.add("dir-left");
        else line.classList.add("dir-through");
        cell.appendChild(line);
      }
      if (qubit === ctrl) {
        const dot = document.createElement("div");
        dot.className = `cnot-ctrl-dot${isFixed ? "" : " is-solved"}${!isFixed && isStale ? " is-stale" : ""}`;
        dot.title = `${isFixed ? "Fixed" : "Solved"}: CNOT ${qLabel(ctrl)}→${qLabel(tgt)}`;
        cell.appendChild(dot);
      } else if (qubit === tgt) {
        const circle = document.createElement("div");
        circle.className = `cnot-target-circle${isFixed ? "" : " is-solved"}${!isFixed && isStale ? " is-stale" : ""}`;
        circle.textContent = "+";
        circle.title = `${isFixed ? "Fixed" : "Solved"}: CNOT ${qLabel(ctrl)}→${qLabel(tgt)}`;
        cell.appendChild(circle);
      }
      return;
    }

    if (op.gate === "SWAP" && op.targets.length === 2) {
      const [first, second] = op.targets;
      const left = Math.min(first, second);
      const right = Math.max(first, second);
      if (qubit >= left && qubit <= right) {
        const line = document.createElement("div");
        line.className = `cnot-hline${isFixed ? "" : " solved-line"}`;
        line.style.setProperty("--line-color", "var(--gate-SWAP)");
        if (qubit === left) line.classList.add("dir-right");
        else if (qubit === right) line.classList.add("dir-left");
        else line.classList.add("dir-through");
        cell.appendChild(line);
      }
      if (qubit === first || qubit === second) {
        const cross = document.createElement("div");
        cross.className = `swap-cross${isFixed ? "" : " is-solved"}${!isFixed && isStale ? " is-stale" : ""}`;
        cross.textContent = "×";
        cross.title = `${isFixed ? "Fixed" : "Solved"}: SWAP ${qLabel(first)}↔${qLabel(second)}`;
        cell.appendChild(cross);
      }
      return;
    }

    if (op.targets.includes(qubit)) {
      const node = document.createElement("div");
      node.className = `gate-node ${isFixed ? "is-fixed" : "is-solved"}${!isFixed && isStale ? " is-stale" : ""}`;
      node.style.setProperty("--gate-color", GATE_COLORS[op.gate] || "var(--accent)");
      node.textContent = gateNodeLabel(op.gate);
      node.title = `${isFixed ? "Fixed gate" : "Solved gate"}: ${gateNodeLabel(op.gate)} ${qLabel(qubit)}`;

      if (isFixed) {
        const dot = document.createElement("span");
        dot.className = "gate-lock-dot";
        dot.textContent = "•";
        node.appendChild(dot);
      }
      cell.appendChild(node);
    }
  }

  function handleCellClick(step, qubit) {
    if (state.activeTool === "ERASE") {
      state.pendingTwoQubit = null;
      clearFixedGateAtQubit(step, qubit);
      return;
    }

    if (TWO_QUBIT_PLACEMENT_GATES.has(state.activeTool)) {
      if (state.numQubits < 2) {
        showToast(`${state.activeTool} requires at least 2 qubits.`, "error");
        return;
      }
      if (
        !state.pendingTwoQubit ||
        state.pendingTwoQubit.step !== step ||
        state.pendingTwoQubit.gate !== state.activeTool
      ) {
        state.pendingTwoQubit = { gate: state.activeTool, step, first: qubit };
        renderToolPalette();
        renderCircuitGrid();
        return;
      }
      if (state.pendingTwoQubit.first === qubit) {
        state.pendingTwoQubit = null;
        renderToolPalette();
        renderCircuitGrid();
        return;
      }
      const first = state.pendingTwoQubit.first;
      const gateName = state.pendingTwoQubit.gate;
      state.pendingTwoQubit = null;
      const targets =
        gateName === "SWAP" ? [Math.min(first, qubit), Math.max(first, qubit)] : [first, qubit];
      pinFixedGate(step, gateName, targets);
      renderToolPalette();
      return;
    }

    state.pendingTwoQubit = null;
    const existingList = state.fixedGates.get(step) || [];
    const sameGateHere = existingList.find(
      (op) =>
        op.gate === state.activeTool &&
        op.targets.length === 1 &&
        op.targets[0] === qubit
    );
    if (sameGateHere) {
      clearFixedGateAtQubit(step, qubit);
      return;
    }
    pinFixedGate(step, state.activeTool, [qubit]);
  }

  function renderLayerInspector() {
    const emptyEl = $("layerInspectorEmpty");
    const contentEl = $("layerInspectorContent");

    if (state.selectedLayer === null) {
      emptyEl.hidden = false;
      contentEl.hidden = true;
      return;
    }

    const step = state.selectedLayer;
    emptyEl.hidden = true;
    contentEl.hidden = false;

    $("inspectorStepTitle").textContent = `Layer ${step}`;
    const fixedOps = state.fixedGates.get(step) || [];
    const customSet = state.layerConstraints.get(step);

    const statusParts = [];
    if (fixedOps.length > 0) {
      statusParts.push(`Fixed: ${fixedOps.map(describeOp).join(", ")}`);
    }
    if (customSet) {
      statusParts.push(`Custom allowlist (${customSet.size})`);
    } else if (fixedOps.length === 0) {
      statusParts.push("Uses global gates");
    }
    $("inspectorStepStatus").textContent = statusParts.join(" · ");

    const checkbox = $("layerCustomConstraintCheck");
    checkbox.checked = Boolean(customSet);
    checkbox.onchange = () => {
      if (checkbox.checked) {
        const initSet = new Set(
          [...state.globalGates].filter((g) => {
            const def = state.gates.find((x) => x.name === g);
            return def && def.num_qubits <= state.numQubits;
          })
        );
        for (const op of fixedOps) initSet.add(op.gate);
        if (initSet.size === 0) initSet.add("H");
        state.layerConstraints.set(step, initSet);
      } else {
        state.layerConstraints.delete(step);
      }
      markModified();
      renderCircuitGrid();
      renderLayerInspector();
    };

    const gatesRow = $("layerConstraintGates");
    gatesRow.innerHTML = "";
    for (const gate of state.gates) {
      const btn = document.createElement("button");
      const tooManyQubits = gate.num_qubits > state.numQubits;
      const enabled = Boolean(customSet) && !tooManyQubits;
      const active = Boolean(customSet) && customSet.has(gate.name);
      btn.type = "button";
      btn.className = `gate-pill${active ? " active" : ""}`;
      btn.style.setProperty("--gate-color", GATE_COLORS[gate.name] || "var(--accent)");
      btn.textContent = gateButtonLabel(gate);
      btn.disabled = !enabled;
      btn.addEventListener("click", () => {
        const set = state.layerConstraints.get(step);
        if (!set) return;
        if (set.has(gate.name)) {
          if (fixedOps.some((op) => op.gate === gate.name)) {
            showToast(`Layer ${step} has a fixed ${gate.name} gate; remove the fixed gate first.`, "error");
            return;
          }
          if (set.size === 1) {
            showToast("Layer allowlist must contain at least one gate.", "error");
            return;
          }
          set.delete(gate.name);
        } else {
          set.add(gate.name);
        }
        markModified();
        renderCircuitGrid();
        renderLayerInspector();
      });
      gatesRow.appendChild(btn);
    }

    $("deleteLayerBtn").disabled = state.layers <= 1;
  }

  // --- State Cards Rendering ---
  function getStateArray(kind) {
    return kind === "initial" ? state.initialState : state.targetState;
  }

  function setStateArray(kind, amps) {
    if (kind === "initial") state.initialState = amps;
    else state.targetState = amps;
    markModified();
    renderStateCard(kind);
  }

  function renderStateCard(kind) {
    const amps = getStateArray(kind);
    const mode = state.stateModes[kind];
    const norm = stateNorm(amps);

    const normBadge = $(`${kind}NormBadge`);
    normBadge.textContent = `‖ψ‖ = ${norm.toFixed(3)}`;
    normBadge.className = "norm-badge";
    if (norm < 1e-9) {
      normBadge.classList.add("norm-error");
    } else if (Math.abs(norm - 1) > 1e-3) {
      normBadge.classList.add("norm-warn");
      normBadge.title = "Solver automatically normalizes non-unit state vectors";
    } else {
      normBadge.title = "Normalized state vector";
    }

    document.querySelectorAll(`.mode-tab[data-kind="${kind}"]`).forEach((tab) => {
      tab.classList.toggle("active", tab.dataset.mode === mode);
    });

    const presetsEl = $(`${kind}Presets`);
    presetsEl.innerHTML = "";
    for (const preset of getPresetsForQubits(state.numQubits)) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-btn";
      btn.textContent = preset.label;
      btn.addEventListener("click", () => {
        state.builderOps[kind] = [];
        setStateArray(
          kind,
          preset.amps.map(([r, i]) => [r, i])
        );
      });
      presetsEl.appendChild(btn);
    }

    const body = $(`${kind}EditorBody`);
    body.innerHTML = "";

    if (mode === "cartesian") {
      renderCartesianEditor(body, kind, amps, norm);
    } else if (mode === "polar") {
      renderPolarEditor(body, kind, amps, norm);
    } else {
      renderGateBuilderEditor(body, kind, amps, norm);
    }
  }

  function renderCartesianEditor(container, kind, amps, norm) {
    const table = document.createElement("div");
    table.className = "amp-table";

    amps.forEach(([re, im], idx) => {
      const row = document.createElement("div");
      row.className = "amp-row";

      const label = document.createElement("span");
      label.className = "basis-label";
      label.textContent = basisLabel(idx, state.numQubits);

      const reWrap = document.createElement("label");
      reWrap.className = "amp-field";
      reWrap.innerHTML = `<span>Re</span>`;
      const reInput = document.createElement("input");
      reInput.type = "text";
      reInput.className = "amp-input";
      reInput.value = formatNum(re, 6);
      reInput.title = "Supports math expressions like 1/sqrt(2), -0.5, cos(pi/4)";
      reWrap.appendChild(reInput);

      const imWrap = document.createElement("label");
      imWrap.className = "amp-field";
      imWrap.innerHTML = `<span>Im</span>`;
      const imInput = document.createElement("input");
      imInput.type = "text";
      imInput.className = "amp-input";
      imInput.value = formatNum(im, 6);
      imInput.title = "Supports math expressions like 1/sqrt(2), sin(pi/4)";
      imWrap.appendChild(imInput);

      const probBox = createProbMini(re, im, norm);

      const commit = () => {
        let parsedRe;
        let parsedIm;
        let valid = true;
        try {
          parsedRe = evalMathExpression(reInput.value);
          reInput.classList.remove("input-invalid");
        } catch {
          reInput.classList.add("input-invalid");
          valid = false;
        }
        try {
          parsedIm = evalMathExpression(imInput.value);
          imInput.classList.remove("input-invalid");
        } catch {
          imInput.classList.add("input-invalid");
          valid = false;
        }
        if (valid) {
          const next = getStateArray(kind).map(([r, i]) => [r, i]);
          next[idx] = [cleanZero(parsedRe), cleanZero(parsedIm)];
          if (kind === "initial") state.initialState = next;
          else state.targetState = next;
          state.builderOps[kind] = [];
          markModified();
          updateStateCardProbsOnly(kind);
        }
      };

      reInput.addEventListener("change", () => {
        commit();
        if (!reInput.classList.contains("input-invalid")) {
          reInput.value = formatNum(getStateArray(kind)[idx][0], 6);
        }
      });
      imInput.addEventListener("change", () => {
        commit();
        if (!imInput.classList.contains("input-invalid")) {
          imInput.value = formatNum(getStateArray(kind)[idx][1], 6);
        }
      });
      reInput.addEventListener("input", commit);
      imInput.addEventListener("input", commit);

      row.append(label, reWrap, imWrap, probBox);
      table.appendChild(row);
    });

    container.appendChild(table);
  }

  function renderPolarEditor(container, kind, amps, norm) {
    const table = document.createElement("div");
    table.className = "amp-table";
    const quickAngles = [0, 45, 90, 135, 180, -90];

    amps.forEach(([re, im], idx) => {
      const { r, deg } = complexToPolarDeg(re, im);
      const row = document.createElement("div");
      row.className = "amp-row polar-row";

      const label = document.createElement("span");
      label.className = "basis-label";
      label.textContent = basisLabel(idx, state.numQubits);

      const rWrap = document.createElement("label");
      rWrap.className = "amp-field";
      rWrap.innerHTML = `<span>r</span>`;
      const rInput = document.createElement("input");
      rInput.type = "text";
      rInput.className = "amp-input";
      rInput.value = formatNum(r, 5);
      rWrap.appendChild(rInput);

      const angleCol = document.createElement("div");
      const degWrap = document.createElement("label");
      degWrap.className = "amp-field";
      degWrap.innerHTML = `<span>θ°</span>`;
      const degInput = document.createElement("input");
      degInput.type = "text";
      degInput.className = "amp-input";
      degInput.value = formatNum(deg, 2);
      degWrap.appendChild(degInput);

      const chips = document.createElement("div");
      chips.className = "angle-chips";
      for (const ang of quickAngles) {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "angle-chip";
        chip.textContent = `${ang}°`;
        chip.addEventListener("click", () => {
          const curR = Math.hypot(getStateArray(kind)[idx][0], getStateArray(kind)[idx][1]);
          const effectiveR = curR < 1e-9 ? 1 : curR;
          const next = getStateArray(kind).map(([cr, ci]) => [cr, ci]);
          next[idx] = polarDegToComplex(effectiveR, ang);
          state.builderOps[kind] = [];
          setStateArray(kind, next);
        });
        chips.appendChild(chip);
      }
      angleCol.append(degWrap, chips);

      const probBox = createProbMini(re, im, norm);

      const applyPolar = (formatInputs = false) => {
        let newR;
        let newDeg;
        let valid = true;
        try {
          newR = evalMathExpression(rInput.value);
          rInput.classList.remove("input-invalid");
        } catch {
          rInput.classList.add("input-invalid");
          valid = false;
        }
        try {
          newDeg = evalMathExpression(degInput.value);
          degInput.classList.remove("input-invalid");
        } catch {
          degInput.classList.add("input-invalid");
          valid = false;
        }
        if (valid) {
          const next = getStateArray(kind).map(([cr, ci]) => [cr, ci]);
          next[idx] = polarDegToComplex(newR, newDeg);
          if (kind === "initial") state.initialState = next;
          else state.targetState = next;
          state.builderOps[kind] = [];
          markModified();
          updateStateCardProbsOnly(kind);
          if (formatInputs) {
            rInput.value = formatNum(newR, 5);
            degInput.value = formatNum(newDeg, 2);
          }
        }
      };

      rInput.addEventListener("input", () => applyPolar(false));
      degInput.addEventListener("input", () => applyPolar(false));
      rInput.addEventListener("change", () => applyPolar(true));
      degInput.addEventListener("change", () => applyPolar(true));

      row.append(label, rWrap, angleCol, probBox);
      table.appendChild(row);
    });

    container.appendChild(table);
  }

  function renderGateBuilderEditor(container, kind, amps, norm) {
    const box = document.createElement("div");
    box.className = "builder-box";

    const controls = document.createElement("div");
    controls.className = "builder-controls";

    const targets = state.builderTargets[kind];

    if (state.numQubits > 1) {
      const targetQLabel = document.createElement("label");
      targetQLabel.className = "inline-label";
      targetQLabel.innerHTML = `<span>Target q</span>`;
      const qSel = document.createElement("select");
      qSel.className = "select-input select-compact";
      for (let q = 0; q < state.numQubits; q++) {
        const opt = document.createElement("option");
        opt.value = String(q);
        opt.textContent = qLabel(q);
        if (q === targets.single) opt.selected = true;
        qSel.appendChild(opt);
      }
      qSel.addEventListener("change", () => {
        targets.single = Number(qSel.value);
      });
      targetQLabel.appendChild(qSel);
      controls.appendChild(targetQLabel);

      const twoQLabel = document.createElement("label");
      twoQLabel.className = "inline-label";
      twoQLabel.innerHTML = `<span>2Q</span>`;
      const ctrlSel = document.createElement("select");
      ctrlSel.className = "select-input select-compact";
      const tgtSel = document.createElement("select");
      tgtSel.className = "select-input select-compact";
      for (let q = 0; q < state.numQubits; q++) {
        const o1 = document.createElement("option");
        o1.value = String(q);
        o1.textContent = qLabel(q);
        if (q === targets.ctrl) o1.selected = true;
        ctrlSel.appendChild(o1);

        const o2 = document.createElement("option");
        o2.value = String(q);
        o2.textContent = qLabel(q);
        if (q === targets.tgt) o2.selected = true;
        tgtSel.appendChild(o2);
      }
      ctrlSel.addEventListener("change", () => {
        targets.ctrl = Number(ctrlSel.value);
        if (targets.ctrl === targets.tgt) {
          targets.tgt = (targets.ctrl + 1) % state.numQubits;
          tgtSel.value = String(targets.tgt);
        }
      });
      tgtSel.addEventListener("change", () => {
        targets.tgt = Number(tgtSel.value);
        if (targets.tgt === targets.ctrl) {
          targets.ctrl = (targets.tgt + 1) % state.numQubits;
          ctrlSel.value = String(targets.ctrl);
        }
      });
      const arrow = document.createElement("span");
      arrow.textContent = "→";
      twoQLabel.append(ctrlSel, arrow, tgtSel);
      controls.appendChild(twoQLabel);
    }

    const undoBtn = document.createElement("button");
    undoBtn.type = "button";
    undoBtn.className = "btn btn-sm btn-ghost";
    undoBtn.textContent = "Undo";
    undoBtn.disabled = state.builderOps[kind].length === 0;
    undoBtn.addEventListener("click", () => {
      state.builderOps[kind].pop();
      recomputeBuilderState(kind);
    });

    const resetBtn = document.createElement("button");
    resetBtn.type = "button";
    resetBtn.className = "btn btn-sm btn-ghost";
    resetBtn.textContent = "Reset |0…0⟩";
    resetBtn.addEventListener("click", () => {
      state.builderOps[kind] = [];
      const dim = 1 << state.numQubits;
      setStateArray(
        kind,
        Array.from({ length: dim }, (_, i) => (i === 0 ? [1, 0] : [0, 0]))
      );
    });

    controls.append(undoBtn, resetBtn);
    box.appendChild(controls);

    const gatesDiv = document.createElement("div");
    gatesDiv.className = "builder-gates";
    for (const gate of validGatesForCurrentQubits()) {
      if (CONTROL_GATES.has(gate.name)) continue;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "gate-pill active";
      btn.style.setProperty("--gate-color", GATE_COLORS[gate.name] || "var(--accent)");
      btn.textContent = `+ ${gateNodeLabel(gate.name)}`;
      btn.addEventListener("click", () => {
        const isTwoQubit = (gate.arity ?? gate.num_qubits) === 2;
        const op = isTwoQubit
          ? { gate: gate.name, targets: [targets.ctrl, targets.tgt] }
          : { gate: gate.name, targets: [targets.single] };
        applySingleBuilderGate(kind, op);
      });
      gatesDiv.appendChild(btn);
    }
    box.appendChild(gatesDiv);

    const hist = document.createElement("div");
    hist.className = "builder-history";
    if (state.builderOps[kind].length === 0) {
      hist.innerHTML = `<span class="muted">Click gates above to evolve this state interactively.</span>`;
    } else {
      for (const op of state.builderOps[kind]) {
        const chip = document.createElement("span");
        chip.className = "builder-chip";
        chip.textContent = describeOp(op);
        hist.appendChild(chip);
      }
    }
    box.appendChild(hist);

    const readout = document.createElement("div");
    readout.className = "amp-table";
    amps.forEach(([re, im], idx) => {
      const row = document.createElement("div");
      row.className = "amp-row";
      row.style.gridTemplateColumns = "56px 1fr 94px";
      const lbl = document.createElement("span");
      lbl.className = "basis-label";
      lbl.textContent = basisLabel(idx, state.numQubits);
      const val = document.createElement("span");
      val.className = "mono muted";
      val.style.fontSize = "12px";
      val.textContent = formatComplex(re, im, 4);
      row.append(lbl, val, createProbMini(re, im, norm));
      readout.appendChild(row);
    });
    box.appendChild(readout);

    container.appendChild(box);
  }

  function applySingleBuilderGate(kind, op) {
    try {
      const resp = QS.simulateConfig({
        num_qubits: state.numQubits,
        initial_state: getStateArray(kind),
        operations: [op],
        bit_order: state.bitOrder,
      });
      state.builderOps[kind].push(op);
      setStateArray(kind, resp.final_state.amplitudes);
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  function recomputeBuilderState(kind) {
    const dim = 1 << state.numQubits;
    const base = Array.from({ length: dim }, (_, i) => (i === 0 ? [1, 0] : [0, 0]));
    if (state.builderOps[kind].length === 0) {
      setStateArray(kind, base);
      return;
    }
    try {
      const resp = QS.simulateConfig({
        num_qubits: state.numQubits,
        initial_state: base,
        operations: state.builderOps[kind],
        bit_order: state.bitOrder,
      });
      setStateArray(kind, resp.final_state.amplitudes);
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  function createProbMini(re, im, norm) {
    const prob = norm > 1e-12 ? (re * re + im * im) / (norm * norm) : 0;
    const { deg } = complexToPolarDeg(re, im);
    const box = document.createElement("div");
    box.className = "prob-mini";
    box.innerHTML = `
      <div class="prob-bar-track"><div class="prob-bar-fill" style="width:${(prob * 100).toFixed(1)}%"></div></div>
      <div class="prob-meta"><span>${(prob * 100).toFixed(1)}%</span><span>${prob > 1e-6 ? `${formatNum(deg, 0)}°` : "—"}</span></div>
    `;
    return box;
  }

  function updateStateCardProbsOnly(kind) {
    const amps = getStateArray(kind);
    const norm = stateNorm(amps);
    const normBadge = $(`${kind}NormBadge`);
    normBadge.textContent = `‖ψ‖ = ${norm.toFixed(3)}`;
    normBadge.className = "norm-badge";
    if (norm < 1e-9) normBadge.classList.add("norm-error");
    else if (Math.abs(norm - 1) > 1e-3) normBadge.classList.add("norm-warn");

    const rows = $(`${kind}EditorBody`).querySelectorAll(".amp-row");
    rows.forEach((row, idx) => {
      const mini = row.querySelector(".prob-mini");
      if (mini && amps[idx]) {
        mini.replaceWith(createProbMini(amps[idx][0], amps[idx][1], norm));
      }
    });
  }

  // --- Results & JSON Rendering ---
  function renderResultsSection() {
    document.querySelectorAll(".result-tab").forEach((tab) => {
      tab.classList.toggle("active", tab.dataset.resultTab === state.activeResultTab);
    });
    $("panel-inspector").hidden = state.activeResultTab !== "inspector";
    $("panel-timeline").hidden = state.activeResultTab !== "timeline";
    $("panel-json").hidden = state.activeResultTab !== "json";

    const banner = $("resultStatusBanner");
    if (!state.solution) {
      banner.className = "result-status status-idle";
      banner.textContent = "Ready to solve (in-browser JS)";
      $("inspectorPlaceholder").hidden = false;
      $("solutionDetails").hidden = true;
      $("timelineOutput").textContent = "(Run the solver to generate the ASCII timeline.)";
      $("resultJsonPreview").textContent = "(No solver result yet.)";
      return;
    }

    const { result, timed_out, elapsed_ms, nodes_visited, timeline } = state.solution;
    $("inspectorPlaceholder").hidden = true;
    $("solutionDetails").hidden = false;

    if (result.success) {
      banner.className = "result-status status-success";
      banner.textContent = `Solved in ${result.layers_used} layer${result.layers_used === 1 ? "" : "s"} (${elapsed_ms} ms in JS)`;
      $("metricStatus").textContent = "Solved";
      $("metricStatus").style.color = "var(--success)";
    } else if (timed_out) {
      banner.className = "result-status status-warn";
      banner.textContent = `Timed out after ${elapsed_ms} ms (showing best partial sequence)`;
      $("metricStatus").textContent = "Timed Out";
      $("metricStatus").style.color = "var(--warn)";
    } else {
      banner.className = "result-status status-fail";
      banner.textContent = `No exact solution within ${state.layers} layers (${elapsed_ms} ms in JS)`;
      $("metricStatus").textContent = "Not Reached";
      $("metricStatus").style.color = "var(--danger)";
    }

    $("metricLayers").textContent = `${result.layers_used} / ${state.layers}`;
    $("metricDistance").textContent = Number(result.distance).toExponential(4);
    $("metricTime").textContent = `${elapsed_ms} ms`;
    $("metricNodes").textContent = Number(nodes_visited || 0).toLocaleString();

    $("timelineOutput").textContent = formatTimelineForDisplay(timeline || "");
    $("resultJsonPreview").textContent = JSON.stringify(result, null, 2);

    renderStepInspectorView();
  }

  function renderStepInspectorView() {
    if (!state.solution) return;
    const steps = state.solution.result.steps || [];
    const maxStep = steps.length;
    if (state.inspectedStep > maxStep) state.inspectedStep = maxStep;
    if (state.inspectedStep < 0) state.inspectedStep = 0;

    $("stepPrevBtn").disabled = state.inspectedStep <= 0;
    $("stepNextBtn").disabled = state.inspectedStep >= maxStep;

    const currentEntry = state.inspectedStep === 0 ? null : steps[state.inspectedStep - 1];
    const currentStateObj =
      state.inspectedStep === 0 ? state.solution.initial_state : currentEntry.state;

    if (state.inspectedStep === 0) {
      $("stepReadout").textContent = `Step 0 · Initial state`;
    } else {
      const ops = Array.isArray(currentEntry.operations)
        ? currentEntry.operations
        : currentEntry.operation
        ? [currentEntry.operation]
        : [];
      const opText = ops.map(describeOp).join(", ");
      const dist = stateDistance(currentStateObj.amplitudes, state.solution.target_state.amplitudes);
      $("stepReadout").textContent = `Step ${state.inspectedStep} · ${opText} · dist=${dist.toExponential(2)}`;
    }

    const pills = $("stepPills");
    pills.innerHTML = "";
    const addPill = (stepIdx, text) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `step-pill${state.inspectedStep === stepIdx ? " active" : ""}`;
      btn.textContent = text;
      btn.addEventListener("click", () => {
        state.inspectedStep = stepIdx;
        renderStepInspectorView();
        renderCircuitGrid();
      });
      pills.appendChild(btn);
    };

    addPill(0, "Init");
    steps.forEach((s, idx) => {
      const ops = Array.isArray(s.operations)
        ? s.operations
        : s.operation
        ? [s.operation]
        : [];
      const label = `L${idx + 1}: ${ops.map(describeOpCompact).join(", ")}`;
      addPill(idx + 1, label);
    });

    const view = $("stepStateView");
    view.innerHTML = "";
    const nq = currentStateObj.num_qubits;
    currentStateObj.amplitudes.forEach(([re, im], idx) => {
      const prob = currentStateObj.probabilities[idx];
      const { deg } = complexToPolarDeg(re, im);
      const card = document.createElement("div");
      card.className = "state-vector-card";
      card.innerHTML = `
        <div class="sv-top">
          <span class="basis-label">${basisLabel(idx, nq)}</span>
          <span>${(prob * 100).toFixed(2)}% ${prob > 1e-6 ? `· ${formatNum(deg, 1)}°` : ""}</span>
        </div>
        <div class="sv-amp">${formatComplex(re, im, 5)}</div>
        <div class="prob-bar-track"><div class="prob-bar-fill" style="width:${(prob * 100).toFixed(1)}%"></div></div>
      `;
      view.appendChild(card);
    });
  }

  function renderJsonPreview() {
    $("configJsonPreview").textContent = JSON.stringify(buildConfig(), null, 2);
  }

  // --- In-Browser JS Solver Execution (Web Worker with main-thread fallback) ---
  function setSolvingUi(solving, progressText = "") {
    state.solving = solving;
    $("solveBtn").disabled = solving;
    $("solveSpinner").hidden = !solving;
    $("cancelSolveBtn").hidden = !solving || !state.activeWorker;
    $("solveBtnLabel").textContent = solving ? progressText || "Solving…" : "Solve for Gates";
  }

  function finishSolveSuccess(data) {
    state.solution = data;
    state.solutionStale = false;
    state.inspectedStep = data.result.steps ? data.result.steps.length : 0;
    setSolvingUi(false);
    renderCircuitGrid();
    renderResultsSection();
    renderSummaryBadges();

    if (data.result.success) {
      showToast(`Solved in ${data.result.layers_used} layer(s) (${data.elapsed_ms} ms in JS)`, "success");
    } else if (data.timed_out) {
      showToast("Solver hit time limit — showing best partial sequence.", "error");
    } else {
      showToast("No solution found within the current layer/gate constraints.", "error");
    }
  }

  function finishSolveError(message) {
    setSolvingUi(false);
    const banner = $("resultStatusBanner");
    banner.className = "result-status status-fail";
    banner.textContent = message;
    showToast(message, "error");
  }

  function cancelSolve() {
    if (state.activeWorker) {
      state.activeWorker.terminate();
      state.activeWorker = null;
    }
    state.solveJobId++;
    setSolvingUi(false);
    const banner = $("resultStatusBanner");
    banner.className = "result-status status-warn";
    banner.textContent = "Search cancelled";
    showToast("Cancelled solver search");
  }

  function runSolve() {
    if (state.solving) return;
    const config = buildConfig();
    const timeoutSeconds = Number($("timeoutSelect").value) || 15;
    const jobId = ++state.solveJobId;

    const canUseWorker =
      typeof Worker !== "undefined" && window.location.protocol !== "file:";

    if (canUseWorker) {
      try {
        const worker = new Worker("./solver-worker.js");
        state.activeWorker = worker;
        setSolvingUi(true, "Solving…");

        worker.onmessage = (event) => {
          const msg = event.data || {};
          if (msg.id !== state.solveJobId) return;
          if (msg.type === "progress") {
            const p = msg.progress;
            $("solveBtnLabel").textContent = `L${p.depth} · ${p.nodesVisited.toLocaleString()} states`;
            return;
          }
          worker.terminate();
          if (state.activeWorker === worker) state.activeWorker = null;
          if (msg.type === "done") {
            finishSolveSuccess(msg.payload);
          } else {
            finishSolveError(msg.error || "Solver error");
          }
        };

        worker.onerror = (err) => {
          worker.terminate();
          if (state.activeWorker === worker) state.activeWorker = null;
          // Fall back to main-thread solve if worker script failed to load
          if (jobId === state.solveJobId) {
            runSolveMainThread(config, timeoutSeconds);
          }
        };

        worker.postMessage({ id: jobId, config, timeoutSeconds });
        return;
      } catch {
        state.activeWorker = null;
      }
    }

    runSolveMainThread(config, timeoutSeconds);
  }

  function runSolveMainThread(config, timeoutSeconds) {
    setSolvingUi(true, "Solving…");
    setTimeout(() => {
      try {
        const data = QS.solveConfig(config, { timeoutSeconds });
        finishSolveSuccess(data);
      } catch (err) {
        finishSolveError(err instanceof Error ? err.message : String(err));
      }
    }, 15);
  }

  // --- Utility Actions ---
  function loadExampleSelection(value) {
    if (!value) return;
    if (value.startsWith("builtin:")) {
      const name = value.slice("builtin:".length);
      const found = state.builtinExamples.find((ex) => ex.name === name);
      if (found) {
        loadConfigObject(found.config, value);
        showToast(`Loaded ${name}`, "success");
      }
    } else if (value.startsWith("saved:")) {
      const name = value.slice("saved:".length);
      const cfg = state.savedPuzzles[name];
      if (cfg) {
        loadConfigObject(cfg, value);
        showToast(`Loaded ${name}`, "success");
      }
    }
  }

  function downloadJson(obj, filename) {
    const cleanName = filename.replace(/^(builtin|saved):/, "") || "quantum_circuit.json";
    const finalName = cleanName.endsWith(".json") ? cleanName : `${cleanName}.json`;
    const blob = new Blob([JSON.stringify(obj, null, 2) + "\n"], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = finalName;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  async function copyText(text, label) {
    try {
      await navigator.clipboard.writeText(text);
      showToast(`Copied ${label} to clipboard`, "success");
    } catch {
      showToast("Clipboard unavailable — use Export instead.", "error");
    }
  }

  // --- Wire Events ---
  function bindEvents() {
    $("solveBtn").addEventListener("click", runSolve);
    $("cancelSolveBtn").addEventListener("click", cancelSolve);

    $("exampleSelect").addEventListener("change", (ev) => {
      loadExampleSelection(ev.target.value);
    });

    $("newPuzzleBtn").addEventListener("click", () => {
      loadConfigObject(
        {
          num_qubits: 1,
          layers: 6,
          initial_state: [[1, 0], [0, 0]],
          target_state: [[SQRT_HALF, 0], [SQRT_HALF, 0]],
          global_allowed_gates: ["H", "X", "Y", "Z", "S", "I"],
          tolerance: 1e-6,
        },
        ""
      );
      showToast("Started fresh circuit");
    });

    $("shareLinkBtn").addEventListener("click", () => {
      const hash = encodePuzzleToHash(buildConfig());
      const url = `${window.location.origin}${window.location.pathname}${hash}`;
      if (window.history && typeof window.history.replaceState === "function") {
        window.history.replaceState(null, "", hash);
      }
      copyText(url, "shareable circuit link");
    });

    // Qubits & Layers steppers
    $("qubitsDec").addEventListener("click", () => setNumQubits(state.numQubits - 1));
    $("qubitsInc").addEventListener("click", () => setNumQubits(state.numQubits + 1));
    $("numQubitsInput").addEventListener("change", (ev) => setNumQubits(Number(ev.target.value)));

    $("layersDec").addEventListener("click", () => setLayers(state.layers - 1));
    $("layersInc").addEventListener("click", () => setLayers(state.layers + 1));
    $("layersInput").addEventListener("change", (ev) => setLayers(Number(ev.target.value)));
    $("addLayerQuickBtn").addEventListener("click", () => setLayers(state.layers + 1));

    $("toleranceInput").addEventListener("change", (ev) => {
      const val = Number(ev.target.value);
      if (Number.isFinite(val) && val >= 0) {
        state.tolerance = val;
        markModified();
      } else {
        ev.target.value = String(state.tolerance);
        showToast("Tolerance must be a non-negative number.", "error");
      }
    });

    // Settings popover
    const closeSettingsPopover = () => {
      $("settingsPopover").hidden = true;
      $("settingsBtn").setAttribute("aria-expanded", "false");
    };

    $("settingsBtn").addEventListener("click", (ev) => {
      ev.stopPropagation();
      const willOpen = $("settingsPopover").hidden;
      $("settingsPopover").hidden = !willOpen;
      $("settingsBtn").setAttribute("aria-expanded", String(willOpen));
    });

    $("settingsPopover").addEventListener("click", (ev) => {
      ev.stopPropagation();
    });

    document.addEventListener("click", () => {
      if (!$("settingsPopover").hidden) closeSettingsPopover();
    });

    $("bitOrderSelect").addEventListener("change", (ev) => {
      state.bitOrder = ev.target.value === "lsb" ? "lsb" : "msb";
      markModified();
      renderAll();
    });

    $("zeroBasedCheck").addEventListener("change", (ev) => {
      state.zeroBasedQubits = ev.target.checked;
      renderAll();
    });

    $("parallelLayersCheck").addEventListener("change", (ev) => {
      state.parallelLayers = ev.target.checked;
      if (!state.parallelLayers) {
        for (const [step, ops] of state.fixedGates.entries()) {
          if (ops.length > 1) {
            state.fixedGates.set(step, [ops[0]]);
          }
        }
      }
      markModified();
      renderAll();
    });

    document.querySelectorAll("[data-gate-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = btn.dataset.gatePreset;
        if (preset === "bell" && state.numQubits < 2) {
          setNumQubits(2);
          showToast("Switched to 2 qubits for H+CNOT", "info");
        }
        const valid = new Set(validGatesForCurrentQubits().map((g) => g.name));
        let chosen;
        if (preset === "all") chosen = [...valid];
        else if (preset === "clifford") chosen = ["H", "S", "SDG", "X", "Y", "Z", "I", "CNOT"].filter((g) => valid.has(g));
        else if (preset === "pauli-h") chosen = ["H", "X", "Y", "Z", "I"].filter((g) => valid.has(g));
        else if (preset === "bell") chosen = ["H", "CNOT"].filter((g) => valid.has(g));
        state.globalGates = new Set(chosen);
        markModified();
        renderGlobalGatesBar();
      });
    });

    $("clearFixedBtn").addEventListener("click", () => {
      state.fixedGates.clear();
      state.pendingTwoQubit = null;
      markModified();
      renderCircuitGrid();
      renderLayerInspector();
    });

    $("clearConstraintsBtn").addEventListener("click", () => {
      state.layerConstraints.clear();
      markModified();
      renderCircuitGrid();
      renderLayerInspector();
    });

    $("clearSolutionBtn").addEventListener("click", () => {
      state.solution = null;
      state.solutionStale = false;
      state.inspectedStep = 0;
      renderCircuitGrid();
      renderResultsSection();
      renderSummaryBadges();
    });

    $("insertBeforeBtn").addEventListener("click", () => {
      if (state.selectedLayer !== null) insertLayerAt(state.selectedLayer);
    });
    $("insertAfterBtn").addEventListener("click", () => {
      if (state.selectedLayer !== null) insertLayerAt(state.selectedLayer + 1);
    });
    $("duplicateLayerBtn").addEventListener("click", () => {
      if (state.selectedLayer !== null) duplicateLayerAt(state.selectedLayer);
    });
    $("deleteLayerBtn").addEventListener("click", () => {
      if (state.selectedLayer !== null) deleteLayerAt(state.selectedLayer);
    });
    $("closeInspectorBtn").addEventListener("click", () => {
      state.selectedLayer = null;
      renderCircuitGrid();
      renderLayerInspector();
    });

    document.querySelectorAll(".mode-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        const kind = tab.dataset.kind;
        state.stateModes[kind] = tab.dataset.mode;
        renderStateCard(kind);
      });
    });

    $("initialNormalizeBtn").addEventListener("click", () => {
      setStateArray("initial", normalizeAmplitudes(state.initialState));
    });
    $("targetNormalizeBtn").addEventListener("click", () => {
      setStateArray("target", normalizeAmplitudes(state.targetState));
    });
    $("initialCopyTargetBtn").addEventListener("click", () => {
      state.builderOps.initial = [];
      setStateArray(
        "initial",
        state.targetState.map(([r, i]) => [r, i])
      );
      showToast("Copied Target state into Initial state");
    });
    $("swapStatesBtn").addEventListener("click", () => {
      const tmp = state.initialState;
      state.initialState = state.targetState;
      state.targetState = tmp;
      state.builderOps = { initial: [], target: [] };
      markModified();
      renderStateCard("initial");
      renderStateCard("target");
      showToast("Swapped Initial and Target states");
    });

    $("targetFromFixedBtn").addEventListener("click", () => {
      const steps = [...state.fixedGates.keys()].sort((a, b) => a - b);
      const layers = steps.map((step) => state.fixedGates.get(step) || []).filter((l) => l.length > 0);
      const totalOps = layers.reduce((acc, l) => acc + l.length, 0);
      try {
        const resp = QS.simulateConfig({
          num_qubits: state.numQubits,
          initial_state: state.initialState,
          layers,
          bit_order: state.bitOrder,
        });
        state.builderOps.target = [];
        setStateArray("target", resp.final_state.amplitudes);
        showToast(
          totalOps
            ? `Computed Target from ${totalOps} fixed gate(s)`
            : "No fixed gates pinned — copied Initial state",
          "success"
        );
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    document.querySelectorAll(".result-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        state.activeResultTab = tab.dataset.resultTab;
        renderResultsSection();
      });
    });

    $("stepPrevBtn").addEventListener("click", () => {
      state.inspectedStep = Math.max(0, state.inspectedStep - 1);
      renderStepInspectorView();
      renderCircuitGrid();
    });
    $("stepNextBtn").addEventListener("click", () => {
      const maxStep = state.solution?.result?.steps?.length || 0;
      state.inspectedStep = Math.min(maxStep, state.inspectedStep + 1);
      renderStepInspectorView();
      renderCircuitGrid();
    });

    $("pinSolutionBtn").addEventListener("click", () => {
      if (!state.solution || !state.solution.result) return;
      const res = state.solution.result;
      const layersList = Array.isArray(res.layers)
        ? res.layers
        : (res.sequence || []).map((op) => [op]);
      state.fixedGates.clear();
      layersList.forEach((layerOps, idx) => {
        if (idx + 1 <= state.layers && layerOps.length > 0) {
          state.fixedGates.set(
            idx + 1,
            layerOps.map((op) => ({ gate: op.gate, targets: [...op.targets] }))
          );
        }
      });
      markModified();
      renderCircuitGrid();
      renderLayerInspector();
      showToast("Pinned solved layers to Fixed Gates", "success");
    });

    $("copyJsonBtn").addEventListener("click", () =>
      copyText(JSON.stringify(buildConfig(), null, 2), "circuit config JSON")
    );
    $("copyConfigInlineBtn").addEventListener("click", () =>
      copyText(JSON.stringify(buildConfig(), null, 2), "circuit config JSON")
    );
    $("downloadJsonBtn").addEventListener("click", () =>
      downloadJson(buildConfig(), state.currentExampleName || "quantum_circuit.json")
    );
    $("downloadConfigInlineBtn").addEventListener("click", () =>
      downloadJson(buildConfig(), state.currentExampleName || "quantum_circuit.json")
    );
    $("copyTimelineBtn").addEventListener("click", () => {
      if (state.solution?.timeline) {
        copyText(formatTimelineForDisplay(state.solution.timeline), "ASCII timeline");
      }
    });
    $("copyResultInlineBtn").addEventListener("click", () => {
      if (state.solution?.result) {
        copyText(JSON.stringify(state.solution.result, null, 2), "solver result JSON");
      }
    });
    $("downloadResultInlineBtn").addEventListener("click", () => {
      if (state.solution?.result) {
        downloadJson(state.solution.result, "quantum_result.json");
      }
    });

    // Import Modal
    $("importBtn").addEventListener("click", () => {
      $("importError").hidden = true;
      $("importJsonTextarea").value = JSON.stringify(buildConfig(), null, 2);
      $("fileUploadStatus").textContent = "Or paste a circuit config below";
      $("importModal").hidden = false;
    });

    $("jsonFileInput").addEventListener("change", (ev) => {
      const file = ev.target.files?.[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        $("importJsonTextarea").value = String(reader.result || "");
        $("fileUploadStatus").textContent = `Loaded file: ${file.name}`;
      };
      reader.readAsText(file);
    });

    $("confirmImportBtn").addEventListener("click", () => {
      const errBox = $("importError");
      try {
        const parsed = JSON.parse($("importJsonTextarea").value);
        QS.parseConfig(parsed);
        loadConfigObject(parsed, "");
        $("importModal").hidden = true;
        showToast("Imported circuit config", "success");
      } catch (err) {
        errBox.textContent = err.message;
        errBox.hidden = false;
      }
    });

    // Save Modal (Browser localStorage)
    $("saveExampleBtn").addEventListener("click", () => {
      $("saveError").hidden = true;
      const defaultName = state.currentExampleName.replace(/^(builtin|saved):/, "") || "my_circuit.json";
      $("saveFilenameInput").value = defaultName;
      renderSavedPuzzlesList();
      $("saveModal").hidden = false;
      $("saveFilenameInput").focus();
    });

    $("confirmSaveBtn").addEventListener("click", () => {
      const errBox = $("saveError");
      errBox.hidden = true;
      let name = $("saveFilenameInput").value.trim();
      if (!name) {
        errBox.textContent = "Please enter a circuit name.";
        errBox.hidden = false;
        return;
      }
      if (!name.endsWith(".json")) name += ".json";
      try {
        const cfg = buildConfig();
        QS.parseConfig(cfg);
        state.savedPuzzles[name] = cfg;
        persistSavedPuzzles();
        state.currentExampleName = `saved:${name}`;
        renderExamplesDropdown();
        renderSavedPuzzlesList();
        showToast(`Saved "${name}" in browser storage`, "success");
      } catch (err) {
        errBox.textContent = err.message;
        errBox.hidden = false;
      }
    });

    document.querySelectorAll("[data-close-modal]").forEach((btn) => {
      btn.addEventListener("click", () => {
        $(btn.dataset.closeModal).hidden = true;
      });
    });

    document.querySelectorAll(".modal-backdrop").forEach((backdrop) => {
      backdrop.addEventListener("click", (ev) => {
        if (ev.target === backdrop) backdrop.hidden = true;
      });
    });

    document.addEventListener("keydown", (ev) => {
      if ((ev.ctrlKey || ev.metaKey) && ev.key === "Enter") {
        ev.preventDefault();
        runSolve();
        return;
      }
      if (ev.key === "Escape") {
        if (!$("settingsPopover").hidden) {
          $("settingsPopover").hidden = true;
          $("settingsBtn").setAttribute("aria-expanded", "false");
          return;
        }
        if (!$("importModal").hidden) {
          $("importModal").hidden = true;
          return;
        }
        if (!$("saveModal").hidden) {
          $("saveModal").hidden = true;
          return;
        }
        if (state.pendingTwoQubit) {
          state.pendingTwoQubit = null;
          renderToolPalette();
          renderCircuitGrid();
        }
        return;
      }

      const tag = document.activeElement?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;

      const keyMap = {
        h: "H",
        x: "X",
        y: "Y",
        z: "Z",
        s: "S",
        q: "SX",
        t: "T",
        i: "I",
        k: "CTRL",
        n: "NCTRL",
        c: "CNOT",
        w: "SWAP",
        e: "ERASE",
        backspace: "ERASE",
        delete: "ERASE",
      };
      const mapped = keyMap[ev.key.toLowerCase()];
      if (mapped) {
        const def = state.gates.find((g) => g.name === mapped);
        if (def && def.num_qubits > state.numQubits) return;
        state.activeTool = mapped;
        state.pendingTwoQubit = null;
        renderToolPalette();
        renderCircuitGrid();
      }
    });
  }

  // --- Bootstrap ---
  function init() {
    state.savedPuzzles = loadSavedPuzzles();

    // Show link back to Python backend only when hosted as the /standalone/ alternate page
    if (window.location.pathname.startsWith("/standalone")) {
      $("pythonEngineLink").hidden = false;
    }

    bindEvents();

    // Check for shared circuit in URL hash first
    let loadedFromHash = false;
    if (
      window.location.hash &&
      (window.location.hash.startsWith("#circuit=") || window.location.hash.startsWith("#puzzle="))
    ) {
      try {
        const shared = decodePuzzleFromHash(window.location.hash);
        if (shared) {
          loadConfigObject(shared, "");
          loadedFromHash = true;
          showToast("Loaded circuit from share link", "success");
        }
      } catch {
        showToast("Could not decode circuit from URL hash.", "error");
      }
    }

    if (!loadedFromHash) {
      renderAll();
      const preferred =
        state.builtinExamples.find((ex) => ex.name === "bell_state.json") ||
        state.builtinExamples[0];
      if (preferred) {
        loadConfigObject(preferred.config, `builtin:${preferred.name}`);
      }
    }
  }

  init();
})();
