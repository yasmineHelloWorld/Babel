import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const workspaceDir = "C:/Users/Lenovo/Downloads/Babel/Babel";
const skillDir = "C:/Users/Lenovo/.codex/plugins/cache/openai-primary-runtime/presentations/26.1201.11735/skills/presentations";
const runtimeNodeModules = "C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1201-1055-0_26.1201.1055.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules";
const runtimePython = "C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1201-1055-0_26.1201.1055.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe";
process.env.RUNTIME_NODE_MODULES = runtimeNodeModules;
const { resolvePresentationFont, finalizePresentation } = await import(
  pathToFileURL(path.join(skillDir, "container_tools/artifact_tool_utils.mjs")).href
);

const fontFamily = resolvePresentationFont();
const W = 1280;
const H = 720;
const C = {
  bg: "#090D1A", bg2: "#10182B", white: "#F4F6FB", muted: "#A8B2C8",
  dim: "#65718D", teal: "#56D6C8", amber: "#F3BB54", violet: "#9A83FF",
  red: "#FF737D", line: "#29344B", navy: "#18243B", mint: "#B1F0E6",
};
const presentation = Presentation.create({ slideSize: { width: W, height: H } });

function shape(slide, geometry, x, y, w, h, fill = "none", stroke = "none", sw = 0, name) {
  return slide.shapes.add({
    geometry, name, position: { left: x, top: y, width: w, height: h }, fill,
    line: { style: "solid", fill: stroke, width: sw },
  });
}
function txt(slide, value, x, y, w, h, size = 18, color = C.white, weight = false, opts = {}) {
  const s = shape(slide, "textbox", x, y, w, h, "none", "none", 0, opts.name);
  s.text = value;
  s.text.style = {
    typeface: fontFamily,
    fontSize: `${size}pt`,
    color,
    bold: weight,
    alignment: opts.align ?? "left",
    verticalAlignment: opts.valign ?? "middle",
    insets: 0,
    wrap: true,
  };
  return s;
}
function rect(slide, x, y, w, h, fill, opts = {}) {
  const s = shape(slide, "rect", x, y, w, h, fill, opts.stroke ?? "none", opts.sw ?? 0, opts.name);
  if (opts.radius) s.borderRadius = opts.radius;
  return s;
}
function circle(slide, x, y, d, fill, stroke = "none", sw = 0) {
  return shape(slide, "ellipse", x, y, d, d, fill, stroke, sw);
}
function line(slide, x, y, w, h, fill, thick = 2) {
  return rect(slide, x, y, Math.max(thick, w), Math.max(thick, h), fill);
}
function base(title, subtitle, n, source) {
  const slide = presentation.slides.add();
  slide.background.fill = C.bg;
  rect(slide, 0, 0, 8, H, C.teal);
  txt(slide, title, 76, 48, 1120, 66, 31.5, C.white, true);
  txt(slide, subtitle, 78, 119, 1090, 42, 16.5, C.muted);
  rect(slide, 78, 671, 1124, 1, C.line);
  txt(slide, "BABEL  /  TECHNICAL REVIEW", 78, 680, 430, 22, 9.5, C.dim, true);
  txt(slide, String(n).padStart(2, "0"), 1142, 678, 60, 24, 10, C.dim, true, { align: "right" });
  slide.speakerNotes.text = `${source}\n`;
  return slide;
}
function label(slide, text, x, y, w, color = C.teal) {
  txt(slide, text.toUpperCase(), x, y, w, 24, 10.5, color, true);
}
function dotLine(slide, rows, x, y, width, opts = {}) {
  const gap = opts.gap ?? 55;
  rows.forEach((row, i) => {
    circle(slide, x, y + i * gap + 10, 8, row.color ?? C.teal);
    txt(slide, row.text, x + 22, y + i * gap, width - 22, opts.height ?? 42, opts.size ?? 17.5, row.textColor ?? C.white, row.bold ?? false);
  });
}
function arrow(slide, x, y, w, color = C.dim) {
  rect(slide, x, y + 9, w - 10, 2, color);
  shape(slide, "triangle", x + w - 18, y, 18, 20, color, "none", 0).position = { left: x + w - 18, top: y, width: 18, height: 20, rotation: 90 };
}

// 1 — Cover: editable, project-specific communication illustration.
{
  const s = presentation.slides.add(); s.background.fill = C.bg;
  rect(s, 0, 0, 8, H, C.teal);
  label(s, "EMERGENT COMMUNICATION  /  TECHNICAL PRESENTATION", 78, 90, 600, C.teal);
  txt(s, "Can agents\ncoordinate without\nhuman words?", 76, 158, 590, 245, 46, C.white, true);
  txt(s, "Babel learns a discrete code for a shared task", 80, 430, 550, 54, 20, C.muted);
  rect(s, 80, 530, 120, 3, C.amber);
  txt(s, "Fashion-MNIST  ·  Speaker → symbols → Listener", 80, 548, 570, 38, 15.5, C.muted);
  txt(s, "UNIVERSITY PROJECT DEFENSE", 80, 651, 470, 22, 10, C.dim, true);
  // Pixel tile
  const px = 735, py = 168, cell = 16, grid = [
    "00111100","01111110","11100111","11011011","11011011","11111111","01111110","00111100",
  ];
  label(s, "IMAGE", px, 126, 100, C.muted);
  grid.forEach((row, ry) => [...row].forEach((v, rx) => {
    if (v === "1") rect(s, px + rx * cell, py + ry * cell, cell - 2, cell - 2, [C.dim, C.violet, C.teal][(rx + ry) % 3]);
  }));
  arrow(s, 878, 222, 64, C.dim);
  // Speaker network
  label(s, "SPEAKER", 935, 126, 150, C.amber);
  circle(s, 952, 187, 48, C.navy, C.amber, 2);
  circle(s, 1030, 165, 27, C.bg2, C.amber, 2); circle(s, 1030, 209, 27, C.bg2, C.amber, 2);
  circle(s, 1090, 172, 20, C.amber); circle(s, 1090, 207, 20, C.amber);
  line(s, 998, 201, 32, 2, C.amber); line(s, 1057, 181, 34, 2, C.amber); line(s, 1057, 219, 34, 2, C.amber);
  // Discrete message
  rect(s, 920, 286, 245, 80, C.bg2, { stroke: C.line, sw: 1 });
  txt(s, "DISCRETE CHANNEL", 934, 293, 216, 18, 9.5, C.muted, true, { align: "center" });
  txt(s, "◆  5       ◇  2", 940, 315, 205, 38, 20, C.teal, true, { align: "center" });
  arrow(s, 1165, 315, 45, C.violet);
  // Listener and class output
  label(s, "LISTENER", 952, 408, 150, C.violet);
  circle(s, 955, 450, 28, C.violet); circle(s, 1012, 439, 18, C.bg2, C.violet, 2); circle(s, 1012, 472, 18, C.bg2, C.violet, 2); circle(s, 1060, 448, 23, C.violet);
  line(s, 983, 462, 30, 2, C.violet); line(s, 1030, 450, 30, 2, C.violet); line(s, 1030, 481, 30, 2, C.violet);
  rect(s, 1110, 444, 112, 42, C.bg2, { stroke: C.teal, sw: 1 });
  txt(s, "SANDAL", 1114, 451, 104, 26, 12, C.mint, true, { align: "center" });
  txt(s, "The Listener sees symbols, never the image", 760, 576, 430, 32, 15, C.muted, false, { align: "center" });
  s.speakerNotes.text = "Opening: Babel asks whether agents can coordinate through a narrow channel without human-assigned words. In the Fashion-MNIST task the Speaker receives a compressed image and sends two symbol IDs; the Listener sees only those IDs and predicts the clothing class. The symbols are IDs, not words.\nSources: frontend/intro.html; src/babel/agents/neural.py; backend/fashion_trainer.py. The diagram is an editable conceptual illustration, not a screenshot or observed individual run.";
}

// 2 — task pipeline
{
  const s = base("A two-symbol channel turns pixels into a shared task", "The training target is a clothing class. The learned symbol-to-class mapping is the communication system.", 2, "Talk track: trace one image through the pipeline. Make clear the class label supervises the task but is not embedded in the message. Ask: what can the Listener access? Only integer IDs.\nSources: src/babel/datasets/vision.py; src/babel/preprocessing.py; src/babel/agents/neural.py.");
  const xs = [82, 314, 547, 780, 1014];
  const titles = ["IMAGE", "32 FEATURES", "SPEAKER", "2 SYMBOLS", "LISTENER"];
  const desc = ["28 × 28\ngray pixels", "Scaled pixels\nthen PCA", "Two 16-way\ndistributions", "IDs such as\n[5, 2]", "10 class\nlogits"];
  const colors = [C.muted, C.violet, C.amber, C.teal, C.violet];
  for (let i = 0; i < xs.length; i++) {
    label(s, titles[i], xs[i], 222, 170, colors[i]);
    rect(s, xs[i], 258, 172, 180, C.bg2, { stroke: C.line, sw: 1 });
    if (i === 0) {
      for (let r = 0; r < 5; r++) for (let c = 0; c < 5; c++) rect(s, xs[i] + 30 + c * 20, 289 + r * 20, 15, 15, (r + c) % 3 ? C.dim : C.teal);
      txt(s, "784 values", xs[i] + 15, 401, 142, 22, 12, C.muted, false, { align: "center" });
    } else if (i === 3) {
      txt(s, "◆ 5", xs[i] + 22, 310, 60, 48, 24, C.teal, true, { align: "center" });
      txt(s, "◇ 2", xs[i] + 92, 310, 60, 48, 24, C.amber, true, { align: "center" });
      txt(s, "discrete integer IDs", xs[i] + 8, 401, 156, 22, 11.5, C.muted, false, { align: "center" });
    } else {
      txt(s, desc[i], xs[i] + 14, 300, 144, 90, 17.5, C.white, true, { align: "center" });
    }
    txt(s, desc[i], xs[i] - 2, 458, 178, 54, 15, C.muted, false, { align: "center" });
    if (i < xs.length - 1) arrow(s, xs[i] + 177, 338, 48, C.dim);
  }
  txt(s, "The Listener never receives the 784 pixels or the 32 PCA values.", 197, 561, 886, 44, 20, C.mint, true, { align: "center" });
}

// 3 — software surfaces
{
  const s = base("One repository supports two different technical surfaces", "The web game demonstrates online interaction. The research package runs controlled experiments and analyzes artifacts.", 3, "Talk track: identify which surface produced a result before citing it. The game backend defaults to classic if mode is absent; the intro page explicitly links to Fashion mode.\nSources: backend/main.py; frontend/intro.html; frontend/babel-whispering-dart.html; src/babel/cli.py; src/babel/ui/app.py.");
  label(s, "INTERACTIVE WEB APP", 82, 214, 420, C.teal);
  txt(s, "Browser", 82, 254, 145, 40, 22, C.white, true);
  arrow(s, 232, 266, 58, C.dim);
  txt(s, "FastAPI + WebSocket", 300, 254, 245, 40, 20, C.white, true);
  arrow(s, 552, 266, 52, C.dim);
  txt(s, "Per-session trainer", 618, 254, 238, 40, 20, C.white, true);
  dotLine(s, [
    { text: "Fashion-MNIST mode loads the saved neural checkpoint", color: C.teal },
    { text: "Classic mode trains on a synthetic 4 × 4 object world", color: C.amber },
    { text: "Saved sessions feed the web Research Lab", color: C.violet },
  ], 90, 334, 720, { gap: 47, size: 16.5, height: 38 });
  rect(s, 866, 208, 1, 386, C.line);
  label(s, "RESEARCH FRAMEWORK", 908, 214, 310, C.amber);
  dotLine(s, [
    { text: "CLI and YAML experiment manifests", color: C.amber },
    { text: "Synthetic, tabular, and vision data", color: C.violet },
    { text: "Metrics, baselines, checkpoints, reports", color: C.teal },
    { text: "Separate Streamlit artifact viewer", color: C.muted },
  ], 914, 272, 300, { gap: 62, size: 15.5, height: 52 });
  txt(s, "Both paths share the research question. They do not share every model or metric.", 105, 588, 1060, 42, 18, C.muted, false, { align: "center" });
}

// 4 — data pipeline
{
  const s = base("The saved Fashion run keeps test examples separate", "All preprocessing is fitted on training rows. Validation and test rows only pass through those fitted transformations.", 4, "Talk track: the image starts as 784 scaled pixel values. The saved run uses a stratified split of the official training pool. PCA retained 75.15% variance. The official test split was used for the final recorded metrics.\nSources: backend/research.py; src/babel/datasets/vision.py; src/babel/preprocessing.py; saved Fashion-MNIST summary/config.");
  txt(s, "70,000", 90, 214, 280, 70, 44, C.white, true);
  txt(s, "official Fashion-MNIST images", 93, 285, 300, 26, 14, C.muted);
  rect(s, 438, 229, 1, 356, C.line);
  label(s, "OFFICIAL SPLIT", 92, 372, 250, C.teal);
  txt(s, "60,000", 92, 406, 175, 52, 31, C.amber, true);
  txt(s, "train pool", 95, 457, 150, 26, 14, C.muted);
  txt(s, "51,000 train", 95, 502, 180, 28, 16, C.white, true);
  txt(s, "9,000 validation", 95, 534, 220, 28, 16, C.white, true);
  txt(s, "10,000", 286, 406, 135, 52, 31, C.teal, true);
  txt(s, "official test", 290, 457, 140, 26, 14, C.muted);
  label(s, "ONE IMAGE THROUGH THE PIPELINE", 492, 214, 515, C.violet);
  const px = [497, 678, 859, 1040];
  const names = ["28 × 28", "784", "32", "CHANNEL"];
  const notes = ["grayscale", "scaled pixels", "PCA components", "2 symbols"];
  const cols = [C.muted, C.violet, C.teal, C.amber];
  for (let i = 0; i < px.length; i++) {
    txt(s, names[i], px[i], 288, 150, 44, 23, cols[i], true, { align: "center" });
    txt(s, notes[i], px[i], 336, 150, 38, 13.5, C.muted, false, { align: "center" });
    if (i < px.length - 1) arrow(s, px[i] + 143, 305, 34, C.dim);
  }
  rect(s, 495, 410, 675, 102, C.bg2, { stroke: C.line, sw: 1 });
  txt(s, "StandardScaler", 515, 429, 190, 33, 19, C.white, true);
  txt(s, "fit on train", 515, 468, 190, 24, 13, C.teal);
  arrow(s, 710, 440, 50, C.dim);
  txt(s, "PCA", 778, 429, 125, 33, 19, C.white, true);
  txt(s, "32 components", 778, 468, 150, 24, 13, C.teal);
  arrow(s, 934, 440, 50, C.dim);
  txt(s, "75.15%", 1004, 423, 140, 40, 24, C.amber, true, { align: "center" });
  txt(s, "variance retained", 1004, 468, 140, 22, 12.5, C.muted, false, { align: "center" });
  txt(s, "Split hash recorded: eba71fb5…c32269", 500, 547, 650, 28, 13, C.dim);
}

// 5 — networks
{
  const s = base("The two Fashion agents carry 18,346 trainable parameters", "Their roles differ: the Speaker maps image features to symbols. The Listener maps only symbol IDs to a class.", 5, "Talk track: distinguish agents from models, and the Fashion networks from backend/model.py used by classic mode. Fashion heads are independent over message positions.\nSources: src/babel/agents/neural.py; backend/fashion_trainer.py; saved checkpoint metadata.");
  label(s, "SPEAKER  ·  8,352 PARAMETERS", 84, 212, 480, C.amber);
  txt(s, "Input", 86, 267, 96, 30, 15, C.muted, true, { align: "center" });
  txt(s, "32", 86, 304, 96, 38, 25, C.white, true, { align: "center" });
  arrow(s, 184, 313, 45, C.dim);
  rect(s, 239, 273, 105, 96, C.bg2, { stroke: C.amber, sw: 1 });
  txt(s, "64", 242, 291, 99, 38, 22, C.white, true, { align: "center" });
  txt(s, "ReLU", 242, 332, 99, 22, 12, C.muted, false, { align: "center" });
  arrow(s, 346, 313, 44, C.dim);
  rect(s, 397, 273, 105, 96, C.bg2, { stroke: C.amber, sw: 1 });
  txt(s, "64", 400, 291, 99, 38, 22, C.white, true, { align: "center" });
  txt(s, "ReLU", 400, 332, 99, 22, 12, C.muted, false, { align: "center" });
  arrow(s, 504, 313, 44, C.dim);
  txt(s, "16 logits × 2", 554, 290, 168, 36, 18, C.amber, true, { align: "center" });
  txt(s, "sample 2 IDs", 554, 333, 168, 26, 13, C.muted, false, { align: "center" });
  rect(s, 84, 423, 648, 1, C.line);
  txt(s, "Two separate message-position heads share the 32 → 64 → 64 trunk.", 88, 449, 630, 38, 15, C.muted);

  rect(s, 764, 202, 1, 394, C.line);
  label(s, "LISTENER  ·  9,994 PARAMETERS", 800, 212, 390, C.teal);
  txt(s, "2 IDs", 805, 282, 102, 38, 18, C.white, true, { align: "center" });
  arrow(s, 906, 291, 40, C.dim);
  txt(s, "2 × 32\nembeddings", 950, 274, 130, 54, 16, C.teal, true, { align: "center" });
  arrow(s, 1083, 291, 40, C.dim);
  txt(s, "64 → 64", 1125, 282, 110, 38, 17, C.white, true, { align: "center" });
  txt(s, "ReLU after each layer", 947, 358, 285, 25, 12, C.muted, false, { align: "center" });
  arrow(s, 1072, 392, 48, C.dim);
  rect(s, 935, 431, 296, 92, C.bg2, { stroke: C.teal, sw: 1 });
  txt(s, "10 class logits", 952, 444, 260, 36, 23, C.white, true, { align: "center" });
  txt(s, "Listener never receives pixels", 954, 484, 260, 24, 13, C.teal, false, { align: "center" });
  txt(s, "PCA and StandardScaler are fitted preprocessing transforms, not neural agents.", 140, 572, 1000, 32, 16, C.muted, false, { align: "center" });
}

// 6 — objectives
{
  const s = base("Two optimizers match two different learning signals", "The Listener has a differentiable label loss. The Speaker samples discrete actions and learns from the Listener’s reward.", 6, "Talk track: give one sample update. Listener CE updates Listener; correct-class probability becomes reward; REINFORCE updates Speaker. Explain baseline and entropy. This is one-step reward learning, not long-horizon RL.\nSources: src/babel/agents/neural.py; artifacts/fashion_mnist/.../config.json; backend/fashion_trainer.py.");
  label(s, "PER BATCH", 84, 218, 150, C.teal);
  const steps = [
    { y: 268, n: "01", t: "Speaker samples", d: "two integer IDs per image", c: C.amber },
    { y: 346, n: "02", t: "Listener learns", d: "cross-entropy against class labels", c: C.teal },
    { y: 424, n: "03", t: "Reward is measured", d: "probability assigned to the correct class", c: C.violet },
    { y: 502, n: "04", t: "Speaker learns", d: "REINFORCE advantage + entropy term", c: C.amber },
  ];
  for (const st of steps) {
    circle(s, 90, st.y + 3, 38, C.bg2, st.c, 2);
    txt(s, st.n, 91, st.y + 7, 36, 28, 12, st.c, true, { align: "center" });
    txt(s, st.t, 153, st.y, 260, 32, 19, C.white, true);
    txt(s, st.d, 422, st.y + 2, 505, 29, 16, C.muted);
    if (st.n !== "04") rect(s, 108, st.y + 43, 2, 31, C.line);
  }
  rect(s, 966, 225, 237, 326, C.bg2, { stroke: C.line, sw: 1 });
  label(s, "RECORDED SETTINGS", 985, 249, 200, C.amber);
  dotLine(s, [
    { text: "20 epochs", color: C.amber },
    { text: "Batch 128", color: C.teal },
    { text: "Adam", color: C.violet },
    { text: "EMA baseline 0.05", color: C.amber },
    { text: "Entropy bonus 0.02", color: C.teal },
  ], 985, 294, 210, { gap: 43, size: 14.5, height: 36 });
  txt(s, "Baseline run: Listener LR .005 · Speaker LR .003", 103, 604, 850, 28, 14, C.dim);
}

// 7 — backend workflow
{
  const s = base("WebSockets keep the game responsive while training runs", "The backend validates each command, moves model work to an executor, then returns game events over the same connection.", 7, "Talk track: use Whisper as the trace. The executor prevents synchronous model work from blocking the async event loop; trainer locks serialize mutable state. The database is absent; state is per process and artifacts are files.\nSources: backend/main.py; backend/validation.py; backend/rate_limit.py; backend/fashion_trainer.py; backend/config.py.");
  const nodes = [
    { x: 84, w: 175, h: "Browser", d: "whisper / evolve / skip", c: C.teal },
    { x: 301, w: 200, h: "FastAPI /ws", d: "mode + connection slot", c: C.violet },
    { x: 543, w: 216, h: "Validate + limit", d: "Pydantic + sliding window", c: C.amber },
    { x: 800, w: 204, h: "Executor", d: "blocking model call", c: C.teal },
    { x: 1044, w: 168, h: "Trainer", d: "update + sample", c: C.violet },
  ];
  for (const node of nodes) {
    rect(s, node.x, 247, node.w, 106, C.bg2, { stroke: node.c, sw: 1 });
    txt(s, node.h, node.x + 8, 263, node.w - 16, 32, 18, C.white, true, { align: "center" });
    txt(s, node.d, node.x + 8, 307, node.w - 16, 30, 12.5, C.muted, false, { align: "center" });
  }
  for (let i = 0; i < nodes.length - 1; i++) arrow(s, nodes[i].x + nodes[i].w + 2, 289, 39, C.dim);
  rect(s, 146, 414, 983, 1, C.line);
  label(s, "COMMANDS", 149, 446, 160, C.amber);
  const commands = ["whisper · one step", "evolve · repeated steps", "skip · bounded N", "judge · 8 rounds", "reset · new seed"];
  commands.forEach((v, i) => {
    const x = 145 + i * 212;
    rect(s, x, 488, 192, 63, C.bg2, { stroke: C.line, sw: 1 });
    txt(s, v, x + 9, 502, 174, 36, 13.5, i === 0 ? C.teal : C.white, true, { align: "center" });
  });
  txt(s, "On disconnect: cancel Evolve → close trainer → release slot", 245, 587, 795, 34, 17, C.muted, false, { align: "center" });
}

// 8 — mode distinction
{
  const s = base("Fashion and classic are different modes", "The entry page selects Fashion. A bare /ws connection defaults to the synthetic classic environment.", 8, "Talk track: be explicit about which mode produced a screenshot or metric. Classic Speaker is autoregressive and Rival learns slowly. Fashion loads the saved neural pair and freezes its Rival. The frontend can simulate locally when the backend is offline.\nSources: frontend/intro.html; frontend/babel-whispering-dart.html; backend/main.py; backend/model.py; backend/trainer.py; backend/fashion_trainer.py.");
  const left = 90, right = 670;
  label(s, "FASHION-MNIST", left, 218, 420, C.teal);
  label(s, "CLASSIC SYNTHETIC", right, 218, 420, C.amber);
  const rows = [
    ["Input", "32 PCA features from real clothing images", "8 one-hot features from 4 shapes × 4 colors"],
    ["Start", "Saved 20-epoch project checkpoint", "Fresh per-connection trainer"],
    ["Message", "2 IDs from 16 symbols", "2 IDs, second conditions on first"],
    ["Rival", "Frozen copy of baseline Listener", "Separate Listener with much lower LR"],
    ["Evidence", "Saved test result + game traces", "Synthetic interaction stats"],
  ];
  rows.forEach((r, i) => {
    const y = 270 + i * 62;
    rect(s, 88, y, 1100, 1, C.line);
    txt(s, r[0], 92, y + 13, 110, 30, 14, C.muted, true);
    txt(s, r[1], 210, y + 8, 420, 40, 15, C.white);
    txt(s, r[2], 672, y + 8, 505, 40, 15, C.white);
  });
  rect(s, 89, 592, 1098, 48, C.bg2, { stroke: C.line, sw: 1 });
  txt(s, "If the backend is offline, the browser has a local simulation fallback. Verify the live model connection before reporting a game result.", 105, 600, 1065, 32, 13.5, C.amber, true, { align: "center" });
}

// 9 — Lab metrics
{
  const s = base("Research Lab scores describe traces, not human language difficulty", "The current web Lab summarizes symbol counts and computes weighted proxies. Their weights and thresholds are design choices.", 9, "Talk track: distinguish source metrics from proxy scores. Explain that a higher number means higher heuristic load by its formula, not higher human difficulty. The local survival island is scripted and random.\nSources: backend/language_analysis.py; frontend/research-lab.html.");
  label(s, "MEASURED FROM SAVED MESSAGES", 86, 214, 500, C.teal);
  dotLine(s, [
    { text: "Regularity: dominant symbol share per class and position", color: C.teal },
    { text: "Ambiguity: normalized label entropy for each symbol/position", color: C.violet },
    { text: "Vocabulary load: used symbols ÷ available symbols", color: C.amber },
    { text: "Message load: length ÷ reference length of 3", color: C.teal },
  ], 93, 265, 605, { gap: 68, size: 15.5, height: 48 });
  rect(s, 732, 218, 1, 352, C.line);
  label(s, "HEURISTIC COMPOSITES", 777, 214, 400, C.amber);
  txt(s, "Learning load", 784, 267, 240, 34, 20, C.white, true);
  txt(s, "35% ambiguity · 30% inconsistency\n20% vocabulary · 15% message length", 784, 311, 386, 68, 15, C.muted);
  rect(s, 784, 402, 389, 1, C.line);
  txt(s, "Arabic-inspired", 784, 429, 190, 29, 17, C.white, true);
  txt(s, "75% inconsistency + 25% length", 975, 429, 204, 29, 13.5, C.amber);
  txt(s, "Mandarin-inspired", 784, 482, 190, 29, 17, C.white, true);
  txt(s, "55% inventory + 45% ambiguity", 975, 482, 204, 29, 13.5, C.violet);
  txt(s, "No Arabic roots, Mandarin tones, English spelling, or human study are measured.", 126, 601, 1027, 34, 16, C.red, true, { align: "center" });
}

// 10 — baseline outcome
{
  const s = base("The recorded model reaches 81.27% on official test images", "This is end-to-end class accuracy through the deterministic Speaker → discrete message → Listener path.", 10, "Talk track: accuracy denominator is the 10,000-image official test set. Macro-F1 is 80.59%. The baseline uses 20 epochs, batch size 128, 32 PCA features, vocabulary 16, and message length two. This does not measure human code learning or test survival.\nSources: artifacts/fashion_mnist/fashion_mnist_research_lab_seed-1_20261209T205858_826834Z/summary.json; config.json; src/babel/train.py.");
  txt(s, "81.27", 92, 224, 390, 117, 68, C.teal, true);
  txt(s, "%", 430, 274, 90, 62, 30, C.teal, true);
  txt(s, "official test accuracy", 99, 350, 410, 38, 20, C.white, true);
  rect(s, 98, 415, 398, 14, C.bg2, { stroke: C.line, sw: 1 });
  rect(s, 99, 416, 323, 12, C.teal);
  txt(s, "0%", 98, 440, 65, 22, 11, C.dim);
  txt(s, "100%", 438, 440, 62, 22, 11, C.dim, false, { align: "right" });
  txt(s, "80.59%", 99, 498, 150, 34, 24, C.amber, true);
  txt(s, "macro-F1", 255, 503, 180, 27, 16, C.muted);
  rect(s, 570, 220, 1, 354, C.line);
  label(s, "RECORDED CONFIGURATION", 618, 224, 430, C.violet);
  dotLine(s, [
    { text: "Fashion-MNIST · 10 classes", color: C.violet },
    { text: "51k train · 9k validation · 10k test", color: C.teal },
    { text: "20 epochs · batch 128", color: C.amber },
    { text: "2 symbols from 16-ID vocabulary", color: C.violet },
    { text: "PCA32 retained 75.15% variance", color: C.teal },
  ], 622, 278, 520, { gap: 49, size: 16, height: 39 });
  txt(s, "One saved seed. Report it as a baseline, not a universal ceiling.", 623, 548, 526, 28, 13.5, C.muted);
}

// 11 — QA and operations
{
  const s = base("CI checks code; production deployment remains open", "The repository has meaningful quality automation, but a passing image build does not prove the container starts.", 11, "Talk track: distinguish CI from CD. GitHub Actions runs tests and quality scans on push/PR, builds a package and image, and publishes GHCR image on version tags. There is no production host. Point out the likely container dependency/package gap and the missing runtime smoke test.\nSources: .github/workflows/ci.yml; pyproject.toml; Dockerfile; requirements_backend.txt; docs/TESTING.md; docs/DEPLOYMENT.md; backend/main.py; backend/research.py.");
  label(s, "AUTOMATED ON PUSH / PULL REQUEST", 84, 214, 600, C.teal);
  const ci = ["Dependency check", "Ruff + limited mypy", "Bandit + pytest", "pip-audit + package build", "Docker image build"];
  ci.forEach((t, i) => {
    const x = 88 + (i % 3) * 218;
    const y = 266 + Math.floor(i / 3) * 80;
    circle(s, x, y + 4, 24, [C.teal, C.violet, C.amber][i % 3]);
    txt(s, String(i + 1), x, y + 5, 24, 21, 10, C.bg, true, { align: "center" });
    txt(s, t, x + 34, y, 177, 40, 14.5, C.white, true);
  });
  rect(s, 90, 449, 650, 1, C.line);
  txt(s, "No browser E2E or load suite is automated.", 91, 472, 590, 32, 15, C.muted);
  txt(s, "Version tags publish an image to GHCR. No production deploy job is configured.", 91, 520, 630, 46, 15, C.white, true);

  rect(s, 788, 210, 1, 384, C.line);
  label(s, "RUNTIME CHECK NEEDED", 830, 214, 360, C.red);
  txt(s, "Dockerfile copies backend/ and frontend/", 830, 274, 360, 50, 17, C.white, true);
  txt(s, "Fashion imports src/babel; backend.research imports scikit-learn.", 830, 343, 360, 64, 15, C.muted);
  txt(s, "Neither src/babel nor scikit-learn is installed in the current image recipe.", 830, 424, 360, 66, 15, C.red, true);
  txt(s, "CI builds the image but does not launch it. Verify before claiming Docker works.", 830, 511, 360, 57, 14, C.amber);
}

// 12 — next experiment
{
  const s = base("The next test asks how many examples a fresh Listener needs", "A candidate implementation is in the worktree. It has not been run, tested, or produced results yet.", 12, "Talk track: present this as the next experiment, not a result. A fresh Listener learns from label-message pairs; it never sees the image. Budgets are nested; optimizer steps are held fixed at 100 per budget; repeated seeds show range. Explain this is supervised transfer, not dialogue or a human experiment.\nSources: backend/transfer_learning.py; backend/main.py; frontend/research-lab.html. Status: unverified candidate code.");
  label(s, "DESIGN", 86, 219, 240, C.teal);
  dotLine(s, [
    { text: "Take saved Speaker from a selected Fashion game", color: C.teal },
    { text: "Generate messages on train and held-out validation images", color: C.violet },
    { text: "Train a fresh Listener on message + known class pairs", color: C.amber },
    { text: "Score only on held-out validation messages", color: C.teal },
  ], 91, 268, 550, { gap: 68, size: 15.5, height: 48 });
  rect(s, 681, 218, 1, 360, C.line);
  label(s, "TEACHING EXAMPLES", 723, 219, 460, C.amber);
  const budgets = ["0", "25", "50", "100", "250", "500", "1,000"];
  budgets.forEach((v, i) => {
    const x = 727 + i * 65;
    circle(s, x, 286, 42, i === 0 ? C.bg2 : (i < 4 ? C.navy : C.teal), i === 0 ? C.dim : C.teal, 1);
    txt(s, v, x - 5, 295, 52, 24, 10.5, i === 0 ? C.muted : C.white, true, { align: "center" });
  });
  txt(s, "3 default seeds · 100 Adam updates per budget · same held-out set", 727, 350, 450, 44, 14, C.white, true);
  txt(s, "Compare mean accuracy and range with the saved Listener and a train-class majority baseline.", 727, 406, 450, 70, 14, C.muted);
  rect(s, 725, 501, 454, 1, C.line);
  txt(s, "70% is an internal threshold, not a standard of language mastery.", 727, 524, 440, 38, 14, C.amber, true);
}

// 13 — conclusion
{
  const s = base("Babel demonstrates learned task communication; generation survival remains open", "The strongest claim is narrow, measurable, and supported by a saved end-to-end test run.", 13, "Close: summarize only measured claims. Invite questions about the channel, training split, and operational risks. Make clear that the next experiments address transfer, human learnability, and language transmission.\nSources: Fashion-MNIST saved run summary; backend/fashion_trainer.py; backend/language_analysis.py; frontend/research-lab.html; docs/DEPLOYMENT.md.");
  label(s, "WE CAN DEFEND", 96, 230, 400, C.teal);
  dotLine(s, [
    { text: "Speaker and Listener trained on a real public image dataset", color: C.teal },
    { text: "A discrete two-ID message separates the agents", color: C.violet },
    { text: "Saved baseline reached 81.27% on the official test split", color: C.amber },
  ], 100, 290, 490, { gap: 69, size: 16, height: 50 });
  rect(s, 640, 227, 1, 328, C.line);
  label(s, "WE MUST TEST NEXT", 689, 230, 450, C.amber);
  dotLine(s, [
    { text: "Fresh-agent transfer across seeds", color: C.amber },
    { text: "Controlled human learnability", color: C.violet },
    { text: "True multi-generation transmission", color: C.teal },
    { text: "Container runtime and deployment", color: C.red },
  ], 694, 290, 470, { gap: 57, size: 16, height: 44 });
  txt(s, "A working system gives us the tools to ask these questions. The experiments must earn the answers.", 143, 586, 1000, 46, 19, C.white, true, { align: "center" });
}

// Render previews and export a private candidate, then run the required finalizer.
const buildDir = path.join(workspaceDir, ".babel-presentation-build");
const outDir = path.join(workspaceDir, "deliverables");
await fs.mkdir(buildDir, { recursive: true });
await fs.mkdir(outDir, { recursive: true });
for (const [index, slide] of presentation.slides.items.entries()) {
  const png = await presentation.export({ slide, format: "png", scale: 1 });
  await fs.writeFile(path.join(buildDir, `slide-${String(index + 1).padStart(2, "0")}.png`), new Uint8Array(await png.arrayBuffer()));
}
const montage = await presentation.export({ format: "png", montage: true });
await fs.writeFile(path.join(buildDir, "deck-montage.png"), new Uint8Array(await montage.arrayBuffer()));
const candidatePath = path.join(buildDir, "candidate.pptx");
await (await PresentationFile.exportPptx(presentation)).save(candidatePath);

const finalPath = path.join(outDir, "BABEL_technical_presentation.pptx");
const result = await finalizePresentation({
  workspaceDir,
  candidatePath,
  finalPath,
  pythonExecutable: runtimePython,
  integrityValidatorPath: path.join(skillDir, "container_tools/inspect_presentation_package_integrity.py"),
  layoutValidatorPath: path.join(skillDir, "container_tools/inspect_presentation_layout_geometry.py"),
  layoutArgs: ["--expected-slide-size-emu", "12192000,6858000", "--validate-bullet-geometry", "--cover-role", "cover"],
  requestedSlideCount: 13,
  fontPolicy: { basis: "default", families: [fontFamily] },
  verifyArtifactToolImport: true,
  receiptPath: path.join(buildDir, "validation.json"),
});
console.log(JSON.stringify({ fontFamily, finalPath, slides: presentation.slides.items.length, result }, null, 2));
