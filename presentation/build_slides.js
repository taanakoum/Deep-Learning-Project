// Explore Mode — 12-slide presentation (Mohammad: 1-6, Dana: 7-12)
const pptxgen = require("pptxgenjs");
const path = require("path");
const { applyTheme } = require("C:/Users/ali_a/.claude/skills/synced/bc0905a8-32e2-41c4-860e-814c85fad80c_16a44b74-1fde-4f70-aadb-bf5f296153de/pptx/scripts/apply_theme.js");

const PROJ = "C:/Users/ali_a/OneDrive/Desktop/Deep Learning Project";
const FIG = (f) => path.join(PROJ, "report/figs", f);
const OUT = path.join(PROJ, "presentation/ExploreMode_presentation.pptx");

const THEME = {
  name: "Explore Mode",
  headFontFace: "Arial",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "14182E", lt1: "FFFFFF", dk2: "2B3256", lt2: "EEF1F8",
    accent1: "F47230", accent2: "257DE0", accent3: "00B894", accent4: "8B5CF6",
    accent5: "F2B705", accent6: "6B7280", hlink: "257DE0", folHlink: "8B5CF6",
  },
};
const HEX = THEME.colors;
const MUTED = "5B6275";

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.author = "Mohammad Taan Al Akoum, Dana Saad";
pres.title = "Explore Mode: Controllable Serendipitous Recommendation";
const C = pres.SchemeColor;

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "DARK",
  background: { color: HEX.dk1 },
  objects: [],
});
for (const [name, who] of [["CONTENT_M", "Mohammad"], ["CONTENT_D", "Dana"]]) {
  pres.defineSlideMaster({
    title: name,
    background: { color: "FFFFFF" },
    margin: [0.3, 0.5, 0.45, 0.5],
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.28, w: 7.6, h: 0.75, fontFace: "Arial", fontSize: 24, bold: true, color: C.text1, align: "left", valign: "middle", margin: 0 }, text: "" } },
      { text: { text: who, options: { shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.18, fill: { color: who === "Mohammad" ? C.accent2 : C.accent3 }, x: 8.35, y: 0.43, w: 1.15, h: 0.36, fontSize: 11, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0 } } },
      { text: { text: "Explore Mode  ·  Al Akoum & Saad  ·  Deep Learning project", options: { x: 0.5, y: 5.25, w: 6, h: 0.25, fontSize: 9, color: MUTED, margin: 0 } } },
    ],
    slideNumber: { x: 9.1, y: 5.25, w: 0.4, h: 0.25, fontSize: 9, color: MUTED, align: "right" },
  });
}
// pptxgenjs draws masters' rect as RECTANGLE; rounded pill comes from shape below. (rectRadius ignored there — fine)

// ---------- helpers ----------
const tb = (slide, text, o) => slide.addText(text, { isTextBox: true, margin: 0, ...o });
function card(slide, x, y, w, h, fill, name) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill }, rectRadius: 0.08, objectName: name });
}
function numCircle(slide, x, y, d, n, fill) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill } });
  tb(slide, String(n), { x, y, w: d, h: d, fontSize: 14, bold: true, color: C.background1, align: "center", valign: "middle" });
}
function arrow(slide, x1, y1, x2, y2, color = HEX.dk2, head = true) {
  const o = { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1), line: { color, width: 1.5 } };
  if (head) o.line.endArrowType = "triangle";
  if (y2 < y1) o.flipV = true;
  slide.addShape(pres.shapes.LINE, o);
}
const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt",
  catAxisLabelColor: "4A5068", valAxisLabelColor: "4A5068", catAxisLabelFontSize: 11, valAxisLabelFontSize: 10, dataLabelFontSize: 10, legendFontSize: 11,
  valGridLine: { color: "E3E6EE", size: 0.75 }, catGridLine: { style: "none" }, titleFontSize: 13, titleColor: HEX.dk1 };

// =====================================================================
// 1. POSTER
// =====================================================================
pres.addSection({ title: "Mohammad: problem and method" });
let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Mohammad: problem and method" });
// neural-network motif (right side)
const layers = [[1.3, 2.3, 3.3, 4.3], [0.9, 1.75, 2.6, 3.45, 4.3].map((y) => y + 0.05), [1.6, 2.8, 4.0], [2.8]];
const lx = [6.15, 7.3, 8.45, 9.35];
const node = (i, j) => ({ x: lx[i], y: layers[i][j] });
const hot = [[1, 2], [2, 0], [3, 0]]; // highlighted "serendipitous" path (layer, idx) after input 0..
const isHot = (i, j) => (i === 0 && j === 1) || hot.some(([a, b]) => a === i && b === j);
for (let i = 0; i < layers.length - 1; i++)
  for (let j = 0; j < layers[i].length; j++)
    for (let k = 0; k < layers[i + 1].length; k++) {
      const a = node(i, j), b = node(i + 1, k);
      const h = isHot(i, j) && isHot(i + 1, k);
      const o = { x: a.x, y: Math.min(a.y, b.y), w: b.x - a.x, h: Math.abs(b.y - a.y), line: { color: h ? HEX.accent1 : "3D4670", width: h ? 2.25 : 0.75 } };
      if (b.y < a.y) o.flipV = true;
      s.addShape(pres.shapes.LINE, o);
    }
for (let i = 0; i < layers.length; i++)
  for (let j = 0; j < layers[i].length; j++) {
    const { x, y } = node(i, j), d = 0.26, hcol = isHot(i, j);
    s.addShape(pres.shapes.OVAL, { x: x - d / 2, y: y - d / 2, w: d, h: d, fill: { color: hcol ? HEX.accent1 : HEX.dk2 }, line: { color: hcol ? "FFB58A" : "5A6699", width: 1.25 } });
  }
tb(s, "COURSE PROJECT  ·  RECOMMENDER SYSTEMS", { x: 0.6, y: 0.55, w: 5.4, h: 0.3, fontSize: 11, bold: true, color: C.accent1, charSpacing: 3 });
tb(s, "DEEP", { x: 0.55, y: 0.95, w: 5.6, h: 0.85, fontFace: "Arial", fontSize: 54, bold: true, color: C.background1, charSpacing: 5, valign: "middle" });
tb(s, "LEARNING", { x: 0.55, y: 1.78, w: 5.6, h: 0.85, fontFace: "Arial", fontSize: 54, bold: true, color: C.accent1, charSpacing: 5, valign: "middle" });
tb(s, "Explore Mode: Controllable Serendipitous Recommendation", { x: 0.6, y: 3.0, w: 5.3, h: 0.7, fontSize: 18, color: "CADCFC" });
// slider motif
s.addShape(pres.shapes.LINE, { x: 0.6, y: 3.98, w: 3.6, h: 0, line: { color: "5A6699", width: 3 } });
s.addShape(pres.shapes.LINE, { x: 0.6, y: 3.98, w: 2.3, h: 0, line: { color: HEX.accent1, width: 3 } });
s.addShape(pres.shapes.OVAL, { x: 2.78, y: 3.86, w: 0.24, h: 0.24, fill: { color: "FFFFFF" }, line: { color: HEX.accent1, width: 2 } });
tb(s, "more of what I like", { x: 0.6, y: 4.13, w: 1.8, h: 0.22, fontSize: 10, color: "9AA3C7" });
tb(s, "surprise me", { x: 2.6, y: 4.13, w: 1.6, h: 0.22, fontSize: 10, color: "9AA3C7", align: "right" });
tb(s, "λ", { x: 4.35, y: 3.83, w: 0.3, h: 0.3, fontSize: 16, italic: true, bold: true, color: C.accent1 });
tb(s, [
  { text: "Mohammad Taan Al Akoum", options: { bold: true } },
  { text: "   ·   ", options: { color: HEX.accent1 } },
  { text: "Dana Saad", options: { bold: true } },
], { x: 0.6, y: 4.6, w: 5.6, h: 0.35, fontSize: 16, color: C.background1 });
tb(s, "MovieLens Serendipity-2018  ·  NeuMF  ·  PyTorch  ·  Streamlit", { x: 0.6, y: 4.97, w: 5.6, h: 0.28, fontSize: 11, color: "9AA3C7" });
s.addNotes("Mohammad: Hi, I'm Mohammad and this is Dana. Our deep learning project is Explore Mode: a movie recommender with a slider that lets each user trade 'more of what I like' for 'surprise me'. The orange path through the network is the idea in one picture: a learned model that can deliberately take a less obvious route. I'll cover the goal, data, architecture and our first result; Dana covers the remaining experiments, the live demo and what we learned.");

// =====================================================================
// 2. OBJECTIVE
// =====================================================================
s = pres.addSlide({ masterName: "CONTENT_M", sectionTitle: "Mohammad: problem and method" });
s.addText("The goal: a slider out of the filter bubble", { placeholder: "title" });
tb(s, [
  { text: "Accuracy-trained recommenders keep users inside their known tastes.", options: { breakLine: true } },
  { text: "Serendipity — relevant and unexpected — is the cure, but almost no dataset labels it.", options: { breakLine: true } },
  { text: "We let users dial it, and measure honestly whether it works.", options: { bold: true, color: HEX.dk1 } },
], { x: 0.5, y: 1.3, w: 4.4, h: 1.75, fontSize: 15, color: "3A4060", paraSpaceAfter: 8, valign: "top" });
card(s, 0.5, 3.35, 4.4, 1.55, HEX.dk1, "formula card");
tb(s, "EXPLORE SCORE", { x: 0.75, y: 3.5, w: 3.9, h: 0.25, fontSize: 11, bold: true, color: C.accent1, charSpacing: 2 });
tb(s, "F = λR + (1−λ)[ηS + (1−η)D]", { x: 0.75, y: 3.78, w: 3.95, h: 0.5, fontFace: "Cambria", fontSize: 22, color: C.background1 });
tb(s, "R relevance  ·  S learned serendipity  ·  D unexpectedness", { x: 0.75, y: 4.35, w: 3.95, h: 0.35, fontSize: 12, color: "CADCFC" });
const rqs = [
  ["RQ1  Relevance", "Does a pretrained NeuMF beat simple baselines on a leakage-free split?", HEX.accent2],
  ["RQ2  Transfer", "Do NeuMF representations predict serendipity beyond item popularity?", HEX.accent4],
  ["RQ3  Explore Mode", "Does re-ranking raise judged serendipity at an acceptable accuracy cost?", HEX.accent1],
];
rqs.forEach(([h, d, col], i) => {
  const y = 1.3 + i * 1.22;
  card(s, 5.2, y, 4.3, 1.05, HEX.lt2, "rq" + (i + 1));
  numCircle(s, 5.38, y + 0.3, 0.45, i + 1, col);
  tb(s, h, { x: 6.0, y: y + 0.12, w: 3.35, h: 0.3, fontSize: 15, bold: true, color: C.text1 });
  tb(s, d, { x: 6.0, y: y + 0.43, w: 3.35, h: 0.55, fontSize: 13, color: "3A4060", valign: "top" });
});
s.addNotes("Mohammad: Recommenders trained only for accuracy narrow what people see. Serendipity, recommending something relevant that the user would not have found alone, is the usual remedy, but it is hard to measure because almost no dataset has labels for it. Our objective: build a controllable recommender whose score mixes relevance R, a learned serendipity score S and an unexpectedness score D, with two user sliders lambda and eta; lambda = 1 is the normal recommender. We framed three research questions: is the backbone good, does it transfer to serendipity, and does the slider actually help.");

// =====================================================================
// 3. DATASET + SPLIT
// =====================================================================
s = pres.addSlide({ masterName: "CONTENT_M", sectionTitle: "Mohammad: problem and method" });
s.addText("Data: real serendipity judgements", { placeholder: "title" });
const stats = [["~10M", "ratings"], ["104,661", "users"], ["481", "survey users"], ["2,150", "judged user–movie pairs"]];
stats.forEach(([n, l], i) => {
  const x = 0.5 + i * 2.3;
  card(s, x, 1.25, 2.1, 1.15, HEX.lt2, "stat" + i);
  tb(s, n, { x: x + 0.15, y: 1.32, w: 1.8, h: 0.62, fontFace: "Arial", fontSize: 30, bold: true, color: i < 2 ? C.accent2 : C.accent1 });
  tb(s, l, { x: x + 0.15, y: 1.93, w: 1.85, h: 0.35, fontSize: 13, color: "3A4060" });
});
tb(s, [
  { text: "MovieLens Serendipity-2018: ", options: { bold: true, color: HEX.dk1 } },
  { text: "users rated how surprising, novel and relevant recommended movies were.", options: { breakLine: true } },
  { text: "Train (5-core): ", options: { bold: true, color: HEX.dk1 } },
  { text: "82,454 users · 23,590 movies · 8.2M interactions (rating ≥ 3.5).", options: { breakLine: true } },
  { text: "Labels: ", options: { bold: true, color: HEX.dk1 } },
  { text: "259 serendipitous of 1,885 eligible pairs (13.7%), 158 users.", options: { breakLine: true } },
  { text: "Catch: ", options: { bold: true, color: HEX.accent1 } },
  { text: "the survey asked about users' least popular liked movies.", options: {} },
], { x: 0.5, y: 2.65, w: 4.6, h: 2.4, fontSize: 14, color: "3A4060", paraSpaceAfter: 6, valign: "top" });
// timeline
tb(s, "Leakage-free global temporal split", { x: 5.4, y: 2.65, w: 4.1, h: 0.3, fontSize: 15, bold: true, color: C.text1 });
card(s, 5.4, 3.1, 2.6, 0.55, HEX.accent2, "train");
card(s, 8.05, 3.1, 0.65, 0.55, HEX.accent4, "val");
card(s, 8.75, 3.1, 0.75, 0.55, HEX.accent1, "test");
tb(s, "Train", { x: 5.4, y: 3.1, w: 2.6, h: 0.55, fontSize: 14, bold: true, color: C.background1, align: "center", valign: "middle" });
tb(s, "Val", { x: 8.05, y: 3.1, w: 0.65, h: 0.55, fontSize: 13, bold: true, color: C.background1, align: "center", valign: "middle" });
tb(s, "Test", { x: 8.75, y: 3.1, w: 0.75, h: 0.55, fontSize: 13, bold: true, color: C.background1, align: "center", valign: "middle" });
tb(s, "2016-12-30", { x: 7.45, y: 3.72, w: 1.15, h: 0.25, fontSize: 10, color: MUTED, align: "center" });
tb(s, "2017-03-31", { x: 8.15, y: 3.97, w: 1.15, h: 0.25, fontSize: 10, color: MUTED, align: "center" });
tb(s, "Statistics from train only · tuning on val · test evaluated once (Ji et al. 2023)", { x: 5.4, y: 4.35, w: 4.1, h: 0.6, fontSize: 13, color: "3A4060", valign: "top" });
s.addNotes("Mohammad: Serendipity-2018 is the only public dataset with real serendipity judgements: 481 MovieLens users answered a survey on about 2,150 user-movie pairs. After 5-core filtering we train on 8.2 million interactions; 259 of 1,885 eligible pairs are serendipitous. Important catch: the survey targeted each user's least popular liked movies, so popularity is built into the labels; this comes back in our results. We split on a single global timeline following Ji et al., so no model ever sees the future, and every hyperparameter, including lambda and eta, is chosen on validation.");

// =====================================================================
// 4. ARCHITECTURE
// =====================================================================
s = pres.addSlide({ masterName: "CONTENT_M", sectionTitle: "Mohammad: problem and method" });
s.addText("Architecture: one backbone, three scores", { placeholder: "title" });
const box = (x, y, w, h, txt, fill, tc = HEX.dk1, fs = 12, bold = false) => {
  card(s, x, y, w, h, fill, "box");
  tb(s, txt, { x: x + 0.05, y, w: w - 0.1, h, fontSize: fs, bold, color: tc, align: "center", valign: "middle" });
};
const cy = 2.275;
box(0.4, cy - 0.4, 1.0, 0.8, "Training interactions", "DDE1EA");
box(1.65, cy - 0.4, 1.2, 0.8, "GMF + MLP pretraining", "CFE2FA");
box(3.1, cy - 0.5, 1.3, 1.0, "NeuMF-pre backbone (frozen)", HEX.accent2, "FFFFFF", 12, true);
box(4.7, 1.35, 1.7, 0.55, "R  relevance", "FDE3D3", HEX.dk1, 12, true);
box(4.7, 2.0, 1.7, 0.55, "S  SerRec head on z", "E9E1FD", HEX.dk1, 12, true);
box(4.7, 2.65, 1.7, 0.55, "D  unexpectedness", "D3F4EC", HEX.dk1, 12, true);
box(6.75, cy - 0.42, 1.75, 0.84, "F = λR + (1−λ)X\nX = ηS + (1−η)D", HEX.dk1, "FFFFFF", 12, true);
box(8.8, cy - 0.35, 0.8, 0.7, "Top-k list", HEX.accent1, "FFFFFF", 12, true);
tb(s, "user sliders λ, η", { x: 6.75, y: 1.5, w: 1.75, h: 0.3, fontSize: 12, italic: true, color: C.accent1, align: "center" });
arrow(s, 1.4, cy, 1.65, cy); arrow(s, 2.85, cy, 3.1, cy);
arrow(s, 4.4, cy, 4.55, cy, HEX.dk2, false);
arrow(s, 4.55, 1.625, 4.55, 2.925, HEX.dk2, false);
[1.625, 2.275, 2.925].forEach((y) => { arrow(s, 4.55, y, 4.7, y); arrow(s, 6.4, y, 6.55, y, HEX.dk2, false); });
arrow(s, 6.55, 1.625, 6.55, 2.925, HEX.dk2, false);
arrow(s, 6.55, cy, 6.75, cy); arrow(s, 8.5, cy, 8.8, cy);
const archCards = [
  ["Backbone R", "GMF and MLP trained separately, blended 0.5/0.5 into NeuMF, fine-tuned with AdamW", HEX.accent2],
  ["Serendipity head S", "49-parameter logistic probe on the frozen 48-d representation z", HEX.accent4],
  ["Unexpectedness D", "Distance to the user's history: embeddings, genres, co-occurrence, kNN", HEX.accent3],
];
archCards.forEach(([h, d, col], i) => {
  const x = 0.5 + i * 3.05;
  card(s, x, 3.55, 2.9, 1.5, HEX.lt2, "arch" + i);
  s.addShape(pres.shapes.OVAL, { x: x + 0.18, y: 3.72, w: 0.22, h: 0.22, fill: { color: col }, line: { color: col } });
  tb(s, h, { x: x + 0.5, y: 3.67, w: 2.3, h: 0.32, fontSize: 14, bold: true, color: C.text1 });
  tb(s, d, { x: x + 0.18, y: 4.05, w: 2.6, h: 0.95, fontSize: 13, color: "3A4060", valign: "top" });
});
s.addNotes("Mohammad: The backbone is NeuMF from Neural Collaborative Filtering: a GMF branch, an element-wise product of 32-d embeddings, and an MLP branch from 64 down to 16 dimensions. As in the original paper we pretrain both branches separately and blend them 0.5/0.5, then fine-tune with binary cross-entropy and 4 sampled negatives. Then we freeze it. S is a 49-parameter logistic head on the frozen 48-d hidden representation: transfer learning, a linear probe fitted to the survey labels. D measures how far an item is from the user's history. The re-ranker mixes the per-user-normalised scores with the two sliders.");

// =====================================================================
// 5. EVALUATION METHODOLOGY
// =====================================================================
s = pres.addSlide({ masterName: "CONTENT_M", sectionTitle: "Mohammad: problem and method" });
s.addText("Evaluation built to be hard to fool", { placeholder: "title" });
const protos = [
  ["Strict protocol", "Rank only each user's judged movies; score NDCG@3 (N@3) on the serendipity label.", HEX.accent2],
  ["SerRec-style protocol", "Adds 5 \u201cassumed non-serendipitous\u201d movies, as in the original paper. Unpopular items win by construction.", HEX.accent4],
];
protos.forEach(([h, d, col], i) => {
  const y = 1.3 + i * 1.85;
  card(s, 0.5, y, 4.2, 1.65, HEX.lt2, "proto" + i);
  tb(s, h, { x: 0.75, y: y + 0.18, w: 3.8, h: 0.35, fontSize: 16, bold: true, color: col });
  tb(s, d, { x: 0.75, y: y + 0.6, w: 3.75, h: 0.95, fontSize: 14, color: "3A4060", valign: "top" });
});
const rules = [
  ["Δrand", "N@3 minus a random ranking: > 0 beats chance"],
  ["95% CIs", "bootstrap over users on every result"],
  ["Cross-fitting", "5-fold user-grouped CV for learned heads"],
  ["Controls", "random frozen features, shuffled histories"],
  ["Matched accuracy", "pick λ, η on validation within a 5% NDCG budget"],
];
rules.forEach(([h, d], i) => {
  const y = 1.3 + i * 0.72;
  numCircle(s, 5.1, y + 0.08, 0.42, i + 1, i === 4 ? HEX.accent1 : HEX.dk2);
  tb(s, h, { x: 5.7, y: y + 0.02, w: 3.8, h: 0.28, fontSize: 14, bold: true, color: C.text1 });
  tb(s, d, { x: 5.7, y: y + 0.3, w: 3.8, h: 0.28, fontSize: 13, color: "3A4060" });
});
s.addNotes("Mohammad: With only 158 users with a positive label, it is easy to fool yourself, so we built the evaluation first. We report two protocols: strict, which ranks only the movies each user actually judged, and the SerRec-style protocol from the original paper, which adds assumed negatives. Every number is relative to random ranking, with user-bootstrap confidence intervals, and learned heads are scored with cross-fitting so no user is both train and test. Controls such as random frozen features and shuffled histories tell us whether a signal is really personal. The whole full-data pipeline ran in about 6 GPU-hours on an A100 on the Ruche cluster.");

// =====================================================================
// 6. RQ1 RESULTS
// =====================================================================
s = pres.addSlide({ masterName: "CONTENT_M", sectionTitle: "Mohammad: problem and method" });
s.addText("RQ1: pretraining helps NeuMF", { placeholder: "title" });
const rq1 = [["Popularity", .078], ["NeuMF (scratch)", .106], ["NeuMF-pre (ours)", .112], ["MLP", .113], ["GMF", .115], ["BPR-MF", .119], ["RecentPop", .147]];
s.addChart(pres.charts.BAR, [{ name: "Test NDCG@10", labels: rq1.map((r) => r[0]), values: rq1.map((r) => r[1]) }], {
  x: 0.4, y: 1.2, w: 5.2, h: 3.9, barDir: "bar", ...chartText,
  chartColors: ["9AA3B8", "9AA3B8", HEX.accent1, "9AA3B8", "9AA3B8", HEX.accent2, HEX.accent3],
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: ".000", dataLabelColor: "3A4060",
  valAxisMinVal: 0, valAxisMaxVal: 0.18, valAxisLabelFormatCode: "0.00", valAxisHidden: true, valGridLine: { style: "none" },
  showLegend: false, showTitle: true, title: "Full-catalog test NDCG@10 (full data)", barGapWidthPct: 45,
});
const rq1c = [
  ["+.006", "NeuMF-pre over NeuMF from scratch; on the tuned subsample it also beats BPR (+.007 to +.013)", HEX.accent1],
  [".119", "BPR-MF edges out NeuMF-pre when hyperparameters are transferred, not re-tuned", HEX.accent2],
  [".147", "RecentPop wins overall: on a temporal split, what is trending now matters most", HEX.accent3],
];
rq1c.forEach(([n, d, col], i) => {
  const y = 1.25 + i * 1.3;
  card(s, 5.85, y, 3.65, 1.15, HEX.lt2, "rq1c" + i);
  tb(s, n, { x: 6.0, y: y + 0.1, w: 1.1, h: 0.95, fontFace: "Arial", fontSize: 24, bold: true, color: col, valign: "middle" });
  tb(s, d, { x: 7.1, y: y + 0.1, w: 2.3, h: 0.95, fontSize: 12, color: "3A4060", valign: "middle" });
});
s.addNotes("Mohammad: RQ1. NeuMF with GMF/MLP pretraining beats NeuMF trained from scratch on both data sizes (.112 vs .106 on full data), and on the subsample where every model is tuned it beats BPR by a small but significant margin. On the full data, with hyperparameters transferred rather than re-tuned, BPR-MF is slightly better, so the NeuMF advantage is real but depends on tuning. The strongest signal is recency: RecentPop wins on a temporal split. Lesson: always compare against strong simple baselines. Now Dana will take over with the serendipity experiments.");

// =====================================================================
// 7. SERREC REPRODUCTION
// =====================================================================
pres.addSection({ title: "Dana: results, demo, conclusion" });
s = pres.addSlide({ masterName: "CONTENT_D", sectionTitle: "Dana: results, demo, conclusion" });
s.addText("Reproducing SerRec: 0.627 does not hold", { placeholder: "title" });
card(s, 0.5, 1.25, 2.2, 1.05, HEX.lt2, "ours");
tb(s, "0.469", { x: 0.65, y: 1.3, w: 1.9, h: 0.6, fontFace: "Arial", fontSize: 30, bold: true, color: C.accent2 });
tb(s, "our SerRec N@3 (20 splits)", { x: 0.65, y: 1.9, w: 2.0, h: 0.3, fontSize: 12, color: "3A4060" });
card(s, 2.9, 1.25, 2.2, 1.05, HEX.lt2, "paper");
tb(s, "0.627", { x: 3.05, y: 1.3, w: 1.9, h: 0.6, fontFace: "Arial", fontSize: 30, bold: true, color: C.accent1 });
tb(s, "reported in the paper", { x: 3.05, y: 1.9, w: 2.0, h: 0.3, fontSize: 12, color: "3A4060" });
s.addImage({ path: FIG("repro_split_luck.png"), x: 0.5, y: 2.5, w: 4.6, h: 4.6 * 411 / 815, altText: "Histogram of SerRec and UNPOP N@3 over 200 user splits; the paper's 0.627 lies beyond all of them" });
tb(s, "We tested three explanations", { x: 5.5, y: 1.25, w: 4.0, h: 0.32, fontSize: 15, bold: true, color: C.text1 });
const expl = [
  ["Convergence", "trained 50–73 epochs to convergence: no gain"],
  ["Batch size", "paper's batch of 256: .466"],
  ["Split luck", "200 random splits: best .612, none reach .627"],
];
expl.forEach(([h, d], i) => {
  const y = 1.7 + i * 0.75;
  s.addShape(pres.shapes.OVAL, { x: 5.5, y: y + 0.08, w: 0.36, h: 0.36, fill: { color: HEX.accent3 }, line: { color: HEX.accent3 } });
  tb(s, "✕", { x: 5.5, y: y + 0.08, w: 0.36, h: 0.36, fontSize: 12, bold: true, color: C.background1, align: "center", valign: "middle" });
  tb(s, h, { x: 6.0, y, w: 3.5, h: 0.28, fontSize: 14, bold: true, color: C.text1 });
  tb(s, d, { x: 6.0, y: y + 0.28, w: 3.5, h: 0.3, fontSize: 13, color: "3A4060" });
});
card(s, 5.5, 4.05, 4.0, 1.0, HEX.dk1, "verdict");
tb(s, "Ordering reproduces: POP < random < UNPOP ≤ SerRec — but SerRec beats simply ranking unpopular films by only +.022", { x: 5.7, y: 4.1, w: 3.65, h: 0.9, fontSize: 13, color: C.background1, valign: "middle" });
s.addNotes("Dana: Our serendipity head follows SerRec, so we first reproduced it with the paper's own architecture and protocol. The ordering of methods reproduces, but SerRec reaches .469 instead of .627. We ruled out three explanations: training to convergence did not help, the paper's batch size of 256 gives .466, and over 200 random user splits the best is .612. The paper's number lies beyond all 200 splits. Its margin over simply ranking unpopular movies is only +.022, which already hints that the labels mostly reward unpopularity.");

// =====================================================================
// 8. RQ2 TRANSFER
// =====================================================================
s = pres.addSlide({ masterName: "CONTENT_D", sectionTitle: "Dana: results, demo, conclusion" });
s.addText("RQ2: the signal is mostly popularity", { placeholder: "title" });
const rq2lab = ["pretrained z", "random z", "explicit + pop.", "explicit, no pop.", "z + 8 features"];
s.addChart(pres.charts.BAR, [
  { name: "Strict Δrand", labels: rq2lab, values: [.053, -.016, .044, .046, .062] },
  { name: "SerRec-style Δrand", labels: rq2lab, values: [.138, .010, .148, .134, .132] },
], {
  x: 0.4, y: 1.2, w: 5.4, h: 3.9, barDir: "col", barGrouping: "clustered", ...chartText,
  chartColors: [HEX.accent2, HEX.accent4], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "+.000;-.000", dataLabelColor: "3A4060", dataLabelFontSize: 9,
  valAxisMinVal: -0.05, valAxisMaxVal: 0.2, valAxisMajorUnit: 0.05, valAxisLabelFormatCode: "0.00", catAxisLabelFontSize: 10,
  showLegend: true, legendPos: "t", showTitle: true, title: "Learned serendipity head vs random ranking (full data)",
});
const rq2c = [
  ["Under the paper's protocol", "explicit popularity features score as well as the NeuMF representation (+.148 vs +.138)"],
  ["Regression on the labels", "relevance rank looks predictive (−.22) until log-popularity is added: then +.09, popularity −.51"],
  ["Under the strict protocol", "a small genuine signal survives: pretrained z +.053 [.012, .102]; random z ≈ 0"],
];
rq2c.forEach(([h, d], i) => {
  const y = 1.25 + i * 1.28;
  card(s, 6.05, y, 3.45, 1.13, HEX.lt2, "rq2c" + i);
  tb(s, h, { x: 6.2, y: y + 0.1, w: 3.2, h: 0.28, fontSize: 13, bold: true, color: i === 2 ? C.accent3 : C.text1 });
  tb(s, d, { x: 6.2, y: y + 0.4, w: 3.2, h: 0.68, fontSize: 12, color: "3A4060", valign: "top" });
});
s.addNotes("Dana: RQ2 asks whether the frozen NeuMF representation transfers to serendipity. Under the paper's protocol it looks great, +.138 over random, but three explicit features plus log-popularity do just as well. A regression on the labels explains why: highly ranked, popular movies are rarely judged serendipitous, and once popularity is controlled the relevance effect disappears. Under our strict protocol, which has no assumed negatives, the pretrained representation is the only feature set whose confidence interval clears zero: weak but real transfer beyond popularity.");

// =====================================================================
// 9. UNEXPECTEDNESS PERSONAL?
// =====================================================================
s = pres.addSlide({ masterName: "CONTENT_D", sectionTitle: "Dana: results, demo, conclusion" });
s.addText("Is unexpectedness personal?", { placeholder: "title" });
const dlab = ["Dn (NeuMF)", "Dc (co-occ.)", "Dg (genre)", "Dk (kNN)"];
s.addChart(pres.charts.BAR, [
  { name: "User's own history", labels: dlab, values: [.061, .050, .016, .010] },
  { name: "Someone else's history", labels: dlab, values: [.011, .019, .023, -.010] },
], {
  x: 0.4, y: 1.2, w: 5.4, h: 3.9, barDir: "col", barGrouping: "clustered", ...chartText,
  chartColors: [HEX.accent3, "9AA3B8"], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "+.000;-.000", dataLabelColor: "3A4060",
  valAxisMinVal: -0.02, valAxisMaxVal: 0.08, valAxisMajorUnit: 0.02, valAxisLabelFormatCode: "0.00",
  showLegend: true, legendPos: "t", showTitle: true, title: "Strict Δrand of unexpectedness D (full data)",
});
card(s, 6.05, 1.25, 3.45, 1.25, HEX.dk1, "idea");
tb(s, "If D is personal, computing it from someone else's history should hurt.", { x: 6.25, y: 1.3, w: 3.1, h: 1.15, fontSize: 14, color: C.background1, valign: "middle" });
tb(s, [
  { text: "NeuMF distance Dn: ", options: { bold: true, color: HEX.accent3 } },
  { text: "+.061 → +.011 when shuffled: personal", options: { breakLine: true } },
  { text: "Co-occurrence Dc: ", options: { bold: true, color: HEX.accent3 } },
  { text: "drops too (+.050 → +.019)", options: { breakLine: true } },
  { text: "Genre Dg: ", options: { bold: true, color: MUTED } },
  { text: "no drop: an item property, not personal", options: {} },
], { x: 6.05, y: 2.7, w: 3.45, h: 2.35, fontSize: 14, color: "3A4060", paraSpaceAfter: 9, valign: "top" });
s.addNotes("Dana: Explore Mode can also rely on unexpectedness D. Our control: recompute D from another user's history. A personal measure should then collapse. NeuMF-embedding distance does: +.061 with the user's own history, +.011 shuffled, and its popularity-controlled correlation with 'surprised me' also drops. Co-occurrence surprisal behaves similarly, while genre distance does not drop, so it is really measuring obscurity. This shuffled-history control is one of the contributions we are most proud of: it separates personal signal from item properties.");

// =====================================================================
// 10. RQ3 EXPLORE MODE
// =====================================================================
s = pres.addSlide({ masterName: "CONTENT_D", sectionTitle: "Dana: results, demo, conclusion" });
s.addText("RQ3: what the slider costs and buys", { placeholder: "title" });
const L = ["1.0", "0.9", "0.8", "0.7", "0.6", "0.5", "0.0"];
const SER = [["(S+Dn)/2", HEX.accent2], ["(S+Dc)/2", HEX.accent1], ["U (unpopularity)", HEX.accent3]];
const ndcg = [[.112, .103, .05, .018, .008, .004, 0], [.112, .108, .084, .023, .005, .001, 0], [.112, .087, .026, .008, .004, .002, 0]];
const gain = [[-.02, .006, .019, .048, .066, .077, .083], [-.02, -.004, .021, .034, .039, .008, .036], [-.02, -.009, 0, -.011, -.003, .024, .019]];
const lineOpts = (title, min, max) => ({
  ...chartText, chartColors: SER.map((x) => x[1]), lineSize: 2, lineDataSymbol: "circle", lineDataSymbolSize: 6,
  showLegend: true, legendPos: "t", showTitle: true, title, valAxisMinVal: min, valAxisMaxVal: max, valAxisLabelFormatCode: "0.00",
  showCatAxisTitle: true, catAxisTitle: "λ (1 = conventional)", catAxisTitleFontSize: 10, catAxisTitleColor: "4A5068", catAxisTitleFontFace: "+mn-lt",
});
s.addChart(pres.charts.LINE, SER.map(([n], i) => ({ name: n, labels: L, values: ndcg[i] })), { x: 0.4, y: 1.15, w: 4.5, h: 2.95, ...lineOpts("Cost: relevance (NDCG@10)", 0, 0.12) });
s.addChart(pres.charts.LINE, SER.map(([n], i) => ({ name: n, labels: L, values: gain[i] })), { x: 5.1, y: 1.15, w: 4.5, h: 2.95, ...lineOpts("Gain: judged serendipity (strict Δrand)", -0.04, 0.1) });
const rq3 = [["λ = 0.9", "chosen on validation at matched accuracy (Dn)"], ["−3%", "NDCG@10: .1120 → .1085"], ["3.7×", "catalogue coverage at moderate λ"], ["n.s.", "serendipity gain: CI includes zero"]];
rq3.forEach(([n, d], i) => {
  const x = 0.5 + i * 2.3;
  card(s, x, 4.2, 2.1, 0.92, i === 3 ? "FDE3D3" : HEX.lt2, "rq3s" + i);
  tb(s, n, { x: x + 0.12, y: 4.25, w: 1.9, h: 0.42, fontFace: "Arial", fontSize: 20, bold: true, color: i === 3 ? C.accent1 : C.text1 });
  tb(s, d, { x: x + 0.12, y: 4.66, w: 1.92, h: 0.42, fontSize: 11, color: "3A4060", valign: "top" });
});
s.addNotes("Dana: RQ3 is the slider itself. Left: the cost. Relevance stays nearly intact at lambda 0.9 and collapses by 0.7. Right: the gain in judged serendipity. The conventional list is slightly worse than chance, and the NeuMF-distance term rises steadily as lambda drops. The catch: most of the gain arrives after relevance is gone. At matched accuracy, validation picks lambda 0.9 with Dn: it costs 3% NDCG and moves serendipity the right way, but the confidence interval includes zero. Where Explore Mode clearly works is beyond accuracy: coverage triples, and long-tail exposure and genre diversity rise.");

// =====================================================================
// 11. STREAMLIT DEMO
// =====================================================================
s = pres.addSlide({ masterName: "CONTENT_D", sectionTitle: "Dana: results, demo, conclusion" });
s.addText("Live demo: Explore Mode in Streamlit", { placeholder: "title" });
const iw = 4.45, ih = iw * 580 / 1045;
s.addImage({ path: FIG("demo_default_crop.png"), x: 0.5, y: 1.15, w: iw, h: ih, altText: "Streamlit demo at lambda 0.9: conventional and Explore lists side by side" });
s.addImage({ path: FIG("demo_longtail_crop.png"), x: 5.05, y: 1.15, w: iw, h: ih, altText: "Streamlit demo at lambda 0.6 with unpopularity boost: long-tail list" });
[[0.5], [5.05]].forEach(([x]) => s.addShape(pres.shapes.RECTANGLE, { x, y: 1.15, w: iw, h: ih, fill: { type: "none" }, line: { color: "C9CED9", width: 0.75 } }));
tb(s, [{ text: "λ = 0.9: ", options: { bold: true, color: HEX.dk1 } }, { text: "keeps 7 of 10 items, adds 3 new picks" }], { x: 0.5, y: 3.68, w: iw, h: 0.28, fontSize: 12, color: "3A4060" });
tb(s, [{ text: "λ = 0.6 + unpopularity boost: ", options: { bold: true, color: HEX.dk1 } }, { text: "median likes 801 → 8" }], { x: 5.05, y: 3.68, w: iw, h: 0.28, fontSize: 12, color: "3A4060" });
const demo = [
  ["Controls", "40 cached users · λ and η sliders · choice of D · list length"],
  ["Explains itself", "each item shows R, S, D and a plain-language reason"],
  ["Instant on CPU", "25 MB precomputed cache; λ = 1 reproduces the normal list"],
];
demo.forEach(([h, d], i) => {
  const x = 0.5 + i * 3.05;
  card(s, x, 4.12, 2.9, 0.98, HEX.lt2, "demo" + i);
  tb(s, h, { x: x + 0.15, y: 4.19, w: 2.65, h: 0.28, fontSize: 13, bold: true, color: C.accent3 });
  tb(s, d, { x: x + 0.15, y: 4.47, w: 2.65, h: 0.58, fontSize: 12, color: "3A4060", valign: "top" });
});
s.addNotes("Dana: Aggregate metrics hide what the slider does for one person, so we built a Streamlit demo. You pick one of 40 cached users and set lambda, eta and the unexpectedness measure. The conventional and Explore lists appear side by side with four metrics: overlap, median popularity, distinct genres and genres new to the user. Every item shows its R, S and D scores and a reason. Scores are precomputed with the full-data backbone, so moving a slider only re-weights cached vectors and the app responds instantly on a CPU. It also revealed a caveat: embedding distance alone can recommend more popular films (median 801 to 8,039 at lambda 0.6), so the unpopularity boost is needed to reach the long tail. [Switch to live demo if time allows.]");

// =====================================================================
// 12. CONCLUSION
// =====================================================================
s = pres.addSlide({ masterName: "DARK", sectionTitle: "Dana: results, demo, conclusion" });
tb(s, "Conclusion: what we found and learned", { x: 0.5, y: 0.35, w: 9, h: 0.6, fontFace: "Arial", fontSize: 28, bold: true, color: C.background1 });
const cols = [
  ["What we found", HEX.accent1, ["Pretraining makes NeuMF competitive; tuned BPR is equally strong", "SerRec's ranking reproduces; its 0.627 does not", "Offline serendipity labels largely encode unpopularity", "Explore Mode reliably raises coverage, long tail and diversity"]],
  ["What we learned", HEX.accent3, ["Beat strong simple baselines first", "Leakage-free splits and CIs change conclusions", "Controls expose confounds", "Reproduction is research too"]],
  ["Ties to the course", HEX.accent2, ["Embeddings + MLPs (NCF), BCE with negative sampling", "Pretraining and transfer: frozen features, linear probe", "AdamW, L2, early stopping", "PyTorch on an A100 GPU cluster"]],
];
cols.forEach(([h, col, items], i) => {
  const x = 0.5 + i * 3.05;
  card(s, x, 1.15, 2.9, 3.45, HEX.dk2, "concl" + i);
  tb(s, h, { x: x + 0.2, y: 1.28, w: 2.5, h: 0.36, fontSize: 16, bold: true, color: col });
  tb(s, items.map((t, k) => ({ text: t, options: { bullet: { indent: 12 }, breakLine: k < items.length - 1 } })),
    { x: x + 0.15, y: 1.75, w: 2.62, h: 2.75, fontSize: 13, color: "E6E9F5", paraSpaceAfter: 7, valign: "top" });
});
tb(s, [
  { text: "Thank you — questions?", options: { bold: true, color: HEX.accent1 } },
  { text: "     Mohammad Taan Al Akoum  ·  Dana Saad", options: { color: "CADCFC" } },
], { x: 0.5, y: 4.85, w: 9, h: 0.4, fontSize: 16 });
s.addNotes("Dana: To conclude. Pretraining makes NeuMF competitive, but a tuned BPR is just as strong. SerRec's ranking reproduces but not its headline number. On the only public serendipity dataset the labels mostly reward unpopularity, and a small personal signal survives only under a stricter protocol. Explore Mode is a transparent, controllable way to raise coverage, long-tail exposure and diversity, and the demo makes that visible. What we learned: start from strong baselines, make the evaluation leakage-free with confidence intervals, and use controls before believing a signal. It ties directly to the course: embeddings and MLPs in NCF, pretraining and transfer learning with frozen features, regularisation and optimisation, and GPU training. Next steps would be popularity-controlled labels and an online user study. Thank you.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
