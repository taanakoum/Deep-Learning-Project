// Explore Mode — 12-slide presentation. Build: NODE_PATH=<dir with pptxgenjs>/node_modules node build_slides.js
// Speakers: slides 1-6 Mohammad, 7-12 Dana (cued in the speaker notes only).
const pptxgen = require("pptxgenjs");
const path = require("path");
const { applyTheme } = require("C:/Users/ali_a/.claude/skills/synced/bc0905a8-32e2-41c4-860e-814c85fad80c_16a44b74-1fde-4f70-aadb-bf5f296153de/pptx/scripts/apply_theme.js");

const PROJ = "C:/Users/ali_a/OneDrive/Desktop/Deep Learning Project";
const FIG = (f) => path.join(PROJ, "report/figs", f);
const OUT = process.env.DECK_OUT || path.join(PROJ, "presentation/ExploreMode_presentation.pptx");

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
const MUTED = "5B6275", BODY = "3A4060";

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.author = "Mohammad Taan Al Akoum, Dana Saad";
pres.title = "Explore Mode: Controllable Serendipitous Recommendation";
const C = pres.SchemeColor;

// ---------- layouts ----------
pres.defineSlideMaster({ title: "DARK", background: { color: HEX.dk1 }, objects: [] });
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: "FFFFFF" },
  margin: [0.3, 0.5, 0.45, 0.5],
  objects: [
    { placeholder: { options: { name: "kicker", type: "body", x: 0.5, y: 0.28, w: 9, h: 0.25, fontFace: "Calibri", fontSize: 11, bold: true, color: C.accent1, charSpacing: 2, align: "left", valign: "middle", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.52, w: 9, h: 0.58, fontFace: "Arial", fontSize: 24, bold: true, color: C.text1, align: "left", valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "Explore Mode: Controllable Serendipitous Recommendation", options: { x: 0.5, y: 5.25, w: 6, h: 0.25, fontSize: 9, color: MUTED, margin: 0 } } },
  ],
  slideNumber: { x: 9.1, y: 5.25, w: 0.4, h: 0.25, fontSize: 9, color: MUTED, align: "right" },
});

// ---------- helpers ----------
const tb = (slide, text, o) => slide.addText(text, { isTextBox: true, margin: 0, ...o });
function card(slide, x, y, w, h, fill, name, line) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: line || fill, width: line ? 1 : 0.75 }, rectRadius: 0.08, objectName: name });
}
function numCircle(slide, x, y, d, n, fill, fs = 14) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill } });
  tb(slide, String(n), { x, y, w: d, h: d, fontSize: fs, bold: true, color: C.background1, align: "center", valign: "middle" });
}
function seg(slide, x1, y1, x2, y2, color = HEX.dk2, head = false, width = 1.5) {
  const o = { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1), line: { color, width } };
  if (head) o.line.endArrowType = "triangle";
  if (y2 < y1) o.flipV = true;
  if (x2 < x1) o.flipH = true;
  slide.addShape(pres.shapes.LINE, o);
}
const arrow = (s, x1, y1, x2, y2, color) => seg(s, x1, y1, x2, y2, color, true);
function content(kicker, title) {
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText(kicker, { placeholder: "kicker" });
  s.addText(title, { placeholder: "title" });
  return s;
}
const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt",
  catAxisLabelColor: "4A5068", valAxisLabelColor: "4A5068", catAxisLabelFontSize: 11, valAxisLabelFontSize: 10, dataLabelFontSize: 10, legendFontSize: 11,
  valGridLine: { color: "E3E6EE", size: 0.75 }, catGridLine: { style: "none" }, titleFontSize: 13, titleColor: HEX.dk1 };

// =====================================================================
// 1. TITLE POSTER
// =====================================================================
let s = pres.addSlide({ masterName: "DARK" });
const layers = [[1.3, 2.3, 3.3, 4.3], [0.95, 1.8, 2.65, 3.5, 4.35], [1.6, 2.8, 4.0], [2.8]];
const lx = [6.15, 7.3, 8.45, 9.35];
const node = (i, j) => ({ x: lx[i], y: layers[i][j] });
const hotSet = new Set(["0-1", "1-2", "2-0", "3-0"]);
const isHot = (i, j) => hotSet.has(`${i}-${j}`);
for (let i = 0; i < layers.length - 1; i++)
  for (let j = 0; j < layers[i].length; j++)
    for (let k = 0; k < layers[i + 1].length; k++) {
      const a = node(i, j), b = node(i + 1, k), h = isHot(i, j) && isHot(i + 1, k);
      seg(s, a.x, a.y, b.x, b.y, h ? HEX.accent1 : "3D4670", false, h ? 2.25 : 0.75);
    }
for (let i = 0; i < layers.length; i++)
  for (let j = 0; j < layers[i].length; j++) {
    const { x, y } = node(i, j), d = 0.26, hot = isHot(i, j);
    s.addShape(pres.shapes.OVAL, { x: x - d / 2, y: y - d / 2, w: d, h: d, fill: { color: hot ? HEX.accent1 : HEX.dk2 }, line: { color: hot ? "FFB58A" : "5A6699", width: 1.25 } });
  }
tb(s, "COURSE PROJECT  ·  RECOMMENDER SYSTEMS", { x: 0.6, y: 0.6, w: 5.4, h: 0.3, fontSize: 11, bold: true, color: C.accent1, charSpacing: 3 });
tb(s, [{ text: "Explore ", options: { color: HEX.lt1 } }, { text: "Mode", options: { color: HEX.accent1 } }],
  { x: 0.55, y: 1.0, w: 5.6, h: 0.95, fontFace: "Arial", fontSize: 54, bold: true, valign: "middle" });
tb(s, "Controllable Serendipitous Recommendation", { x: 0.6, y: 1.98, w: 5.2, h: 0.85, fontSize: 22, bold: true, color: "CADCFC", valign: "top" });
tb(s, "and what offline serendipity labels can show", { x: 0.6, y: 2.85, w: 5.2, h: 0.35, fontSize: 15, italic: true, color: "9AA3C7" });
// slider motif
seg(s, 0.6, 3.75, 4.2, 3.75, "5A6699", false, 3);
seg(s, 0.6, 3.75, 2.9, 3.75, HEX.accent1, false, 3);
s.addShape(pres.shapes.OVAL, { x: 2.78, y: 3.63, w: 0.24, h: 0.24, fill: { color: "FFFFFF" }, line: { color: HEX.accent1, width: 2 } });
tb(s, "λ", { x: 4.35, y: 3.6, w: 0.3, h: 0.3, fontSize: 16, italic: true, bold: true, color: C.accent1 });
tb(s, "more of what I like", { x: 0.6, y: 3.92, w: 1.8, h: 0.22, fontSize: 10, color: "9AA3C7" });
tb(s, "surprise me", { x: 2.6, y: 3.92, w: 1.6, h: 0.22, fontSize: 10, color: "9AA3C7", align: "right" });
tb(s, [
  { text: "Mohammad Taan Al Akoum", options: { bold: true } },
  { text: "   ·   ", options: { color: HEX.accent1 } },
  { text: "Dana Saad", options: { bold: true } },
], { x: 0.6, y: 4.55, w: 5.6, h: 0.35, fontSize: 16, color: C.background1 });
tb(s, "MovieLens Serendipity-2018  ·  NeuMF  ·  PyTorch  ·  Streamlit", { x: 0.6, y: 4.92, w: 5.6, h: 0.28, fontSize: 11, color: "9AA3C7" });
s.addNotes(
`[Speaker: Mohammad]
Good morning. I'm Mohammad, this is Dana, and our project is Explore Mode: a movie recommender with a slider that lets each user trade "more of what I like" for "surprise me".
The picture on the right is the idea in one image: a neural network that can be asked to take a less obvious path, the orange one, instead of the most predictable one.
Plan of the talk: I explain the problem, the data, the model and how we evaluate it, and show our first result. Dana then presents the serendipity experiments, the live demo and our conclusions.
Transition: so why would anyone want a recommender that is deliberately less accurate?`);

// =====================================================================
// 2. GOAL
// =====================================================================
s = content("MOTIVATION", "The goal: a slider out of the filter bubble");
tb(s, [
  { text: "Accuracy-trained recommenders keep users inside their known tastes.", options: { breakLine: true } },
  { text: "Serendipity (relevant and unexpected) is the cure, but almost no dataset labels it.", options: { breakLine: true } },
  { text: "We let users dial it, and measure honestly whether it works.", options: { bold: true, color: HEX.dk1 } },
], { x: 0.5, y: 1.3, w: 4.4, h: 1.85, fontSize: 15, color: BODY, paraSpaceAfter: 8, valign: "top" });
card(s, 0.5, 3.3, 4.4, 1.55, HEX.dk1, "formula card");
tb(s, "EXPLORE SCORE", { x: 0.75, y: 3.45, w: 3.9, h: 0.25, fontSize: 11, bold: true, color: C.accent1, charSpacing: 2 });
tb(s, "F = λR + (1−λ)[ηS + (1−η)D]", { x: 0.75, y: 3.73, w: 3.95, h: 0.5, fontFace: "Cambria", fontSize: 22, color: C.background1 });
tb(s, "λ, η ∈ [0, 1] are user sliders;  λ = 1 is the normal recommender", { x: 0.75, y: 4.3, w: 3.95, h: 0.4, fontSize: 12, color: "CADCFC" });
const rqs = [
  ["RQ1  Relevance", "Does a pretrained NeuMF beat simple baselines on a leakage-free split?", HEX.accent2],
  ["RQ2  Transfer", "Do NeuMF representations predict serendipity beyond item popularity?", HEX.accent4],
  ["RQ3  Explore Mode", "Does re-ranking raise judged serendipity at an acceptable accuracy cost?", HEX.accent1],
];
rqs.forEach(([h, d, col], i) => {
  const y = 1.3 + i * 1.25;
  card(s, 5.2, y, 4.3, 1.05, HEX.lt2, "rq" + (i + 1));
  numCircle(s, 5.38, y + 0.3, 0.45, i + 1, col);
  tb(s, h, { x: 6.0, y: y + 0.12, w: 3.35, h: 0.3, fontSize: 15, bold: true, color: C.text1 });
  tb(s, d, { x: 6.0, y: y + 0.43, w: 3.35, h: 0.55, fontSize: 13, color: BODY, valign: "top" });
});
s.addNotes(
`[Speaker: Mohammad]
A recommender trained only for accuracy learns to show you more of what you already watch. That is good for clicks, but it narrows what people discover: the filter bubble.
The usual remedy is serendipity: recommending something that is both relevant and unexpected. The problem is measurement: almost no dataset says which recommendations users found serendipitous.
Our score F mixes three per-user scores: R, how relevant an item is; S, a learned prediction of serendipity; and D, how far the item is from the user's history. Lambda and eta are weights between 0 and 1 that the user controls: lambda = 1 gives the ordinary recommender, lowering it explores more; eta chooses between the learned S and the hand-designed D.
We ask three questions, one per stage: is the backbone a good recommender (RQ1), does what it learned transfer to serendipity (RQ2), and does the slider actually help users (RQ3)?
Transition: to answer any of them we need real serendipity labels, which brings us to the dataset.`);

// =====================================================================
// 3. DATASET + SPLIT
// =====================================================================
s = content("DATA", "Data: real serendipity judgements");
const stats = [["10M", "ratings (0.5–5 stars)"], ["104,661", "users · 49,151 movies"], ["481", "survey users"], ["2,150", "judged user–movie pairs"]];
stats.forEach(([n, l], i) => {
  const x = 0.5 + i * 2.3;
  card(s, x, 1.25, 2.1, 1.15, HEX.lt2, "stat" + i);
  tb(s, n, { x: x + 0.15, y: 1.32, w: 1.8, h: 0.62, fontFace: "Arial", fontSize: 30, bold: true, color: i < 2 ? C.accent2 : C.accent1 });
  tb(s, l, { x: x + 0.15, y: 1.93, w: 1.85, h: 0.35, fontSize: 13, color: BODY });
});
tb(s, [
  { text: "MovieLens Serendipity-2018: ", options: { bold: true, color: HEX.dk1 } },
  { text: "users rated how surprising, novel and relevant recommended movies were.", options: { breakLine: true } },
  { text: "Train (5-core): ", options: { bold: true, color: HEX.dk1 } },
  { text: "82,454 users · 23,590 movies · 8.2M interactions; rating ≥ 3.5 = positive.", options: { breakLine: true } },
  { text: "Labels: ", options: { bold: true, color: HEX.dk1 } },
  { text: "259 serendipitous of 1,885 usable pairs (13.7%), from 158 users.", options: { breakLine: true } },
  { text: "Catch: ", options: { bold: true, color: HEX.accent1 } },
  { text: "the survey asked about users' least popular liked movies.", options: {} },
], { x: 0.5, y: 2.65, w: 4.6, h: 2.4, fontSize: 14, color: BODY, paraSpaceAfter: 6, valign: "top" });
// timeline
tb(s, "Leakage-free global temporal split", { x: 5.4, y: 2.65, w: 4.1, h: 0.3, fontSize: 15, bold: true, color: C.text1 });
const tl = [["Train", 5.4, 2.0, HEX.accent2], ["Val", 7.45, 0.95, HEX.accent4], ["Test", 8.45, 1.05, HEX.accent1]];
tl.forEach(([t, x, w, col]) => {
  card(s, x, 3.1, w, 0.55, col, "split " + t);
  tb(s, t, { x, y: 3.1, w, h: 0.55, fontSize: 14, bold: true, color: C.background1, align: "center", valign: "middle" });
});
[[7.425, "2016-12-30"], [8.425, "2017-03-31"]].forEach(([x, d]) => {
  seg(s, x, 3.68, x, 3.8, MUTED, false, 1);
  tb(s, d, { x: x - 0.5, y: 3.82, w: 1.0, h: 0.25, fontSize: 10, color: MUTED, align: "center" });
});
tb(s, "Popularity and history come from train only · λ, η tuned on val · test evaluated once", { x: 5.4, y: 4.3, w: 4.1, h: 0.6, fontSize: 13, color: BODY, valign: "top" });
s.addNotes(
`[Speaker: Mohammad]
Serendipity-2018 is, to our knowledge, the only public dataset with real serendipity judgements. It has 10 million MovieLens ratings, on a 0.5 to 5 star scale, from 104,661 users on 49,151 movies. On top of that, 481 users answered a survey about 2,150 movies they had rated: was it surprising, was it novel, would they have found it alone.
We treat a rating of 3.5 stars or more as a positive interaction and keep users and movies with at least 5 interactions: 8.2 million interactions remain. After removing survey pairs the model could not score, 259 of 1,885 pairs (13.7%) are labelled serendipitous, from only 158 users, which is why we report confidence intervals everywhere.
The catch: the survey deliberately asked about each user's least popular liked movies, so popularity is built into the labels. Keep that in mind; it comes back in our results.
On the right, the split. We cut on a single global timeline (Ji et al., 2023): everything before 30 December 2016 is training, the next three months validation, the rest test. No model ever sees the future, and every statistic, such as popularity or a user's history, uses training data only.
Transition: now that we know what data we have, here is the model we built on it.`);

// =====================================================================
// 4. ARCHITECTURE (detailed)
// =====================================================================
s = content("ARCHITECTURE", "Architecture: one frozen backbone, three scores");
// backbone panel
card(s, 0.5, 1.25, 5.35, 2.95, "F3F6FC", "backbone panel", "C9D6EE");
tb(s, "NeuMF-pre backbone  ·  frozen after training", { x: 0.68, y: 1.33, w: 4.9, h: 0.28, fontSize: 12, bold: true, color: C.accent2 });
const nbox = (x, y, w, h, t, fill, tc = HEX.dk1, fs = 11, bold = false) => {
  card(s, x, y, w, h, fill, "n");
  tb(s, t, { x: x + 0.04, y, w: w - 0.08, h, fontSize: fs, bold, color: tc, align: "center", valign: "middle" });
};
nbox(0.68, 2.45, 0.92, 0.66, "user u\nitem i", "DDE1EA", HEX.dk1, 11, true);
nbox(1.85, 1.75, 1.15, 0.6, "Embeddings\n32-d", "CFE2FA");
nbox(1.85, 3.2, 1.15, 0.6, "Embeddings\n64-d", "CFE2FA");
nbox(3.25, 1.75, 1.15, 0.6, "pᵤ ⊙ qᵢ\n32-d", "CFE2FA");
nbox(3.2, 3.05, 1.25, 0.9, "MLP tower\n128→64→32→16\nReLU, dropout", "CFE2FA", HEX.dk1, 10);
nbox(4.65, 2.38, 1.05, 0.8, "z\n48-d", HEX.accent2, "FFFFFF", 13, true);
tb(s, "GMF branch", { x: 3.25, y: 2.38, w: 1.15, h: 0.22, fontSize: 10, italic: true, color: MUTED, align: "center" });
tb(s, "MLP branch", { x: 1.85, y: 3.82, w: 1.15, h: 0.22, fontSize: 10, italic: true, color: MUTED, align: "center" });
const ln = HEX.dk2;
seg(s, 1.6, 2.78, 1.72, 2.78, ln); seg(s, 1.72, 2.05, 1.72, 3.5, ln);
arrow(s, 1.72, 2.05, 1.85, 2.05, ln); arrow(s, 1.72, 3.5, 1.85, 3.5, ln);
arrow(s, 3.0, 2.05, 3.25, 2.05, ln); arrow(s, 3.0, 3.5, 3.2, 3.5, ln);
seg(s, 4.4, 2.05, 4.52, 2.05, ln); seg(s, 4.52, 2.05, 4.52, 2.6, ln); arrow(s, 4.52, 2.6, 4.65, 2.6, ln);
seg(s, 4.45, 3.5, 4.52, 3.5, ln); seg(s, 4.52, 2.96, 4.52, 3.5, ln); arrow(s, 4.52, 2.96, 4.65, 2.96, ln);
// three scores
const sc = [
  [1.25, "R  relevance", "σ(wᵀz): will u like i?", "FDE3D3"],
  [2.25, "S  serendipity", "logistic probe on z, 49 params", "E9E1FD"],
  [3.25, "D  unexpectedness", "distance of i from u's history", "D3F4EC"],
];
seg(s, 5.7, 2.78, 5.95, 2.78, ln); seg(s, 5.95, 1.62, 5.95, 3.62, ln);
sc.forEach(([y, h, d, fill]) => {
  card(s, 6.08, y, 1.62, 0.75, fill, h);
  tb(s, h, { x: 6.16, y: y + 0.07, w: 1.5, h: 0.27, fontSize: 12, bold: true, color: C.text1 });
  tb(s, d, { x: 6.16, y: y + 0.34, w: 1.5, h: 0.36, fontSize: 10, color: BODY, valign: "top" });
  arrow(s, 5.95, y + 0.375, 6.08, y + 0.375, ln);
  seg(s, 7.7, y + 0.375, 7.83, y + 0.375, ln);
});
seg(s, 7.83, 1.625, 7.83, 3.625, ln); arrow(s, 7.83, 2.625, 7.98, 2.625, ln);
tb(s, "user sliders λ, η", { x: 7.98, y: 1.5, w: 1.52, h: 0.28, fontSize: 12, bold: true, italic: true, color: C.accent1, align: "center" });
card(s, 7.98, 1.85, 1.52, 1.55, HEX.dk1, "mixer");
tb(s, [
  { text: "normalise per user", options: { fontSize: 10, color: "9AA3C7", breakLine: true } },
  { text: "F = λR + (1−λ)X", options: { breakLine: true } },
  { text: "X = ηS + (1−η)D" },
], { x: 8.02, y: 1.9, w: 1.44, h: 1.45, fontSize: 12, bold: true, color: C.background1, align: "center", valign: "middle", paraSpaceAfter: 4 });
arrow(s, 8.74, 3.4, 8.74, 3.6, ln);
card(s, 7.98, 3.6, 1.52, 0.6, HEX.accent1, "topk");
tb(s, "Top-10 list", { x: 7.98, y: 3.6, w: 1.52, h: 0.6, fontSize: 13, bold: true, color: C.background1, align: "center", valign: "middle" });
// training recipe
const steps = [
  ["Pretrain", "GMF and MLP trained separately: BCE loss, 4 sampled negatives per positive"],
  ["Fine-tune", "blend 0.5/0.5 into NeuMF, AdamW, early stop on validation NDCG@10"],
  ["Freeze & probe", "fit S on survey labels (L-BFGS, L2); D needs no training"],
];
steps.forEach(([h, d], i) => {
  const x = 0.5 + i * 3.05;
  card(s, x, 4.38, 2.9, 0.75, HEX.lt2, "step" + i);
  numCircle(s, x + 0.12, 4.54, 0.42, i + 1, i === 2 ? HEX.accent1 : HEX.accent2, 13);
  tb(s, [{ text: h + ": ", options: { bold: true, color: HEX.dk1 } }, { text: d }], { x: x + 0.65, y: 4.42, w: 2.18, h: 0.67, fontSize: 11, color: BODY, valign: "middle" });
});
s.addNotes(
`[Speaker: Mohammad]
The left panel is the backbone, Neural Collaborative Filtering, NeuMF. Each user and each movie is just an ID, mapped to learned embedding vectors.
Two branches see these embeddings. The GMF branch takes 32-dimensional user and item vectors and multiplies them element by element: a generalised matrix factorisation. The MLP branch concatenates 64-dimensional vectors into 128 numbers and passes them through a tower of ReLU layers, 64, 32, 16, with dropout, to learn non-linear interactions. Both outputs are concatenated into z, a 48-dimensional representation of the user-movie pair.
From z we read three scores. R is the original output, a sigmoid giving the probability that u likes i. S is our transfer-learning step: a logistic regression with 49 parameters (48 weights plus a bias) trained on the survey labels on top of the frozen z, a linear probe. D needs no training: it measures how far the movie is from the user's history, for example the cosine distance between its NeuMF embedding and the average of the user's liked movies (Dn), or co-occurrence surprisal (Dc).
All three are min-max normalised per user to [0, 1], mixed with the two sliders, and sorted into the top-10 list.
Training, bottom row: following the NCF paper we pretrain GMF and MLP separately with binary cross-entropy and 4 random negatives per positive, blend them 50/50, fine-tune with AdamW and early stopping on validation NDCG, then freeze everything. Freezing guarantees R is unchanged when we add S.
Transition: a model is only as credible as its evaluation, so before results, here is how we measure.`);

// =====================================================================
// 5. EVALUATION: metrics + protocols
// =====================================================================
s = content("EVALUATION", "How we measure: metrics and protocols");
const mets = [
  ["NDCG@10", "0–1", "relevance: held-out positives in the top 10, earlier ranks count more"],
  ["N@3", "0–1", "NDCG@3 on judged movies, with serendipitous = relevant"],
  ["Δrand", "± NDCG pts", "N@3 minus a random ranking: > 0 beats chance"],
  ["Coverage / Tail%", "share", "of the catalogue recommended / of picks from the 10% least popular"],
];
mets.forEach(([n, u, d], i) => {
  const y = 1.25 + i * 0.95;
  card(s, 0.5, y, 4.45, 0.82, HEX.lt2, "metric" + i);
  tb(s, n, { x: 0.68, y: y + 0.08, w: 2.3, h: 0.3, fontSize: 14, bold: true, color: C.text1 });
  card(s, 3.75, y + 0.1, 1.05, 0.26, "FFFFFF", "unit" + i, "C9D6EE");
  tb(s, u, { x: 3.75, y: y + 0.1, w: 1.05, h: 0.26, fontSize: 10, bold: true, color: C.accent2, align: "center", valign: "middle" });
  tb(s, d, { x: 0.68, y: y + 0.42, w: 4.15, h: 0.35, fontSize: 12, color: BODY });
});
const protos = [
  ["Strict protocol (ours)", "rank only the movies each user actually judged", HEX.accent2],
  ["SerRec-style protocol", "adds 5 \u201cassumed non-serendipitous\u201d movies per user, as in the original paper", HEX.accent4],
];
protos.forEach(([h, d, col], i) => {
  const y = 1.25 + i * 1.12;
  card(s, 5.2, y, 4.3, 0.98, HEX.lt2, "proto" + i);
  tb(s, h, { x: 5.38, y: y + 0.1, w: 4.0, h: 0.3, fontSize: 14, bold: true, color: col });
  tb(s, d, { x: 5.38, y: y + 0.42, w: 4.0, h: 0.5, fontSize: 12, color: BODY, valign: "top" });
});
card(s, 5.2, 3.5, 4.3, 1.52, HEX.dk1, "safeguards");
tb(s, "SAFEGUARDS ON EVERY NUMBER", { x: 5.38, y: 3.6, w: 4.0, h: 0.25, fontSize: 11, bold: true, color: C.accent1, charSpacing: 1 });
tb(s, [
  { text: "95% confidence intervals, bootstrapped over users", options: { bullet: { indent: 12 }, breakLine: true } },
  { text: "Learned heads cross-fitted over 5 user folds", options: { bullet: { indent: 12 }, breakLine: true } },
  { text: "Controls: random features, shuffled histories", options: { bullet: { indent: 12 }, breakLine: true } },
  { text: "λ, η chosen on validation within 5% NDCG", options: { bullet: { indent: 12 } } },
], { x: 5.38, y: 3.88, w: 4.0, h: 1.08, fontSize: 12, color: "E6E9F5", paraSpaceAfter: 2, valign: "top" });
s.addNotes(
`[Speaker: Mohammad]
Left, our metrics. All NDCG values are unitless, between 0 and 1.
NDCG@10 measures relevance: for each test user we rank the whole catalogue and check where their real future positives land in the top 10; a hit at rank 1 counts fully, lower ranks are discounted by 1/log2(1+rank), and we divide by the best achievable score so 1 is perfect.
N@3 measures serendipity: we rank only the movies a user judged in the survey and compute NDCG at 3, treating "serendipitous" as the relevant label.
Because users judged different numbers of movies, even random ranking scores well on N@3 (about 0.58 under the strict protocol). So we report Delta-rand: N@3 minus random, in NDCG points. Positive means better than chance, zero means no better than a coin flip.
Coverage@10 is the share of the catalogue that appears in anyone's top 10; Tail% is the share of recommendations from the 10% least popular movies. Both are fractions from 0 to 1.
Right, two protocols. Strict ranks only the judged movies. The SerRec-style protocol copies the original paper and adds five "assumed non-serendipitous" movies per user; as Dana will show, this choice rewards unpopular movies.
Safeguards: every number has a 95% confidence interval from resampling users; learned heads are trained and tested on different users; and controls, such as random features or shuffled histories, tell us whether a signal is real.
Transition: with this in place, our first question: how good is the backbone itself?`);

// =====================================================================
// 6. RQ1 RESULTS
// =====================================================================
s = content("RESULTS  ·  RQ1 RELEVANCE", "RQ1: pretraining helps NeuMF; baselines stay strong");
const rq1 = [["Popularity", .078], ["NeuMF (scratch)", .106], ["NeuMF-pre (ours)", .112], ["MLP", .113], ["GMF", .115], ["BPR-MF", .119], ["RecentPop", .147]];
s.addChart(pres.charts.BAR, [{ name: "Test NDCG@10", labels: rq1.map((r) => r[0]), values: rq1.map((r) => r[1]) }], {
  x: 0.4, y: 1.2, w: 5.2, h: 3.85, barDir: "bar", ...chartText,
  chartColors: ["9AA3B8", "9AA3B8", HEX.accent1, "9AA3B8", "9AA3B8", HEX.accent2, HEX.accent3],
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: ".000", dataLabelColor: BODY,
  valAxisMinVal: 0, valAxisMaxVal: 0.18, valAxisHidden: true, valGridLine: { style: "none" },
  showLegend: false, showTitle: true, title: "Test NDCG@10, full catalogue (0–1, higher is better)", barGapWidthPct: 45,
});
const rq1c = [
  ["+.006", "NeuMF-pre over NeuMF from scratch; with every model tuned it also beats BPR (+.007 to +.013)", HEX.accent1],
  [".119", "BPR-MF edges ahead when hyperparameters are transferred, not re-tuned", HEX.accent2],
  [".147", "RecentPop wins: on a temporal split, what is trending now matters most", HEX.accent3],
];
rq1c.forEach(([n, d, col], i) => {
  const y = 1.25 + i * 1.3;
  card(s, 5.85, y, 3.65, 1.15, HEX.lt2, "rq1c" + i);
  tb(s, n, { x: 6.0, y: y + 0.1, w: 1.05, h: 0.95, fontFace: "Arial", fontSize: 24, bold: true, color: col, valign: "middle" });
  tb(s, d, { x: 7.1, y: y + 0.1, w: 2.3, h: 0.95, fontSize: 12, color: BODY, valign: "middle" });
});
s.addNotes(
`[Speaker: Mohammad]
RQ1: is the backbone a good recommender? The chart shows test NDCG@10 on the full data, from 0 to 1. Values around 0.1 are normal for full-catalogue ranking over 23,000 movies.
Pretraining matters: NeuMF initialised from pretrained GMF and MLP (orange) beats the same NeuMF trained from scratch, 0.112 versus 0.106. On the smaller subsample, where we tuned every model and averaged 3 seeds, NeuMF-pre also beats BPR matrix factorisation by 0.007 to 0.013 NDCG, with confidence intervals excluding zero.
On the full data, where we reused the subsample hyperparameters, BPR-MF is slightly ahead (0.119). So the deep model's advantage is real but depends on tuning.
The strongest signal is recency: simply recommending what is popular right now (RecentPop, 0.147) beats every personalised model on a temporal split, a useful reminder to always include strong simple baselines.
Overall: the backbone is competitive, so its representation z is a reasonable thing to build serendipity on.
Transition: I'll hand over to Dana, who will test whether that representation can predict serendipity.`);

// =====================================================================
// 7. SERREC REPRODUCTION
// =====================================================================
s = content("RESULTS  ·  REPRODUCING THE STATE OF THE ART", "Reproducing SerRec: 0.627 does not hold");
card(s, 0.5, 1.25, 2.2, 1.05, HEX.lt2, "ours");
tb(s, "0.469", { x: 0.65, y: 1.3, w: 1.9, h: 0.6, fontFace: "Arial", fontSize: 30, bold: true, color: C.accent2 });
tb(s, "our SerRec N@3 (20 splits)", { x: 0.65, y: 1.9, w: 2.0, h: 0.3, fontSize: 12, color: BODY });
card(s, 2.9, 1.25, 2.2, 1.05, HEX.lt2, "paper");
tb(s, "0.627", { x: 3.05, y: 1.3, w: 1.9, h: 0.6, fontFace: "Arial", fontSize: 30, bold: true, color: C.accent1 });
tb(s, "reported in the paper", { x: 3.05, y: 1.9, w: 2.0, h: 0.3, fontSize: 12, color: BODY });
s.addImage({ path: FIG("repro_split_luck.png"), x: 0.5, y: 2.5, w: 4.6, h: 4.6 * 411 / 815, altText: "Histogram of SerRec and UNPOP N@3 over 200 user splits; the paper's 0.627 lies beyond all of them" });
tb(s, "We tested three explanations", { x: 5.5, y: 1.25, w: 4.0, h: 0.32, fontSize: 15, bold: true, color: C.text1 });
const expl = [
  ["Convergence", "trained 50–73 epochs to convergence: no gain"],
  ["Batch size", "the paper's batch of 256: .466"],
  ["Split luck", "200 random splits: best .612, none reach .627"],
];
expl.forEach(([h, d], i) => {
  const y = 1.72 + i * 0.72;
  numCircle(s, 5.5, y + 0.06, 0.4, "✕", HEX.accent6, 12);
  tb(s, h, { x: 6.05, y, w: 3.45, h: 0.27, fontSize: 14, bold: true, color: C.text1 });
  tb(s, d, { x: 6.05, y: y + 0.27, w: 3.45, h: 0.28, fontSize: 13, color: BODY });
});
card(s, 5.5, 3.9, 4.0, 0.92, HEX.dk1, "verdict");
tb(s, "Ordering reproduces (POP < random < UNPOP ≤ SerRec), but SerRec beats simply ranking unpopular films by only +.022", { x: 5.68, y: 3.9, w: 3.67, h: 0.92, fontSize: 12, color: C.background1, valign: "middle" });
s.addNotes(
`[Speaker: Dana]
Thanks, Mohammad. Our serendipity head S follows SerRec (Pandey et al., 2018), which reported 0.627 NDCG@3, against 0.502 for simply ranking unpopular movies first (UNPOP). Before building on it, we reproduced it with the paper's own architecture and protocol.
The ordering of methods reproduces: popularity is worst, then random, then UNPOP, then SerRec. But SerRec reaches 0.469, not 0.627 (NDCG@3, from 0 to 1).
We tested three explanations. Convergence: training until the loss stopped improving did not help. Batch size: the paper's batch of 256 gives 0.466. Split luck: with only about 39 test users per split, results are noisy, so we drew 200 random user splits. The histogram shows the spread: the paper's UNPOP value is typical, but its SerRec value lies beyond every one of our 200 splits; the best is 0.612.
More importantly, SerRec beats the trivial "rank unpopular movies first" by only 0.022.
Transition: that small margin suggests the labels mostly reward unpopularity, which RQ2 tests directly.`);

// =====================================================================
// 8. RQ2 TRANSFER
// =====================================================================
s = content("RESULTS  ·  RQ2 TRANSFER", "RQ2: the signal is mostly popularity");
const rq2lab = ["pretrained z", "random z", "explicit + pop.", "explicit, no pop.", "z + 8 features"];
s.addChart(pres.charts.BAR, [
  { name: "Strict Δrand", labels: rq2lab, values: [.053, -.016, .044, .046, .062] },
  { name: "SerRec-style Δrand", labels: rq2lab, values: [.138, .010, .148, .134, .132] },
], {
  x: 0.4, y: 1.2, w: 5.4, h: 3.85, barDir: "col", barGrouping: "clustered", ...chartText,
  chartColors: [HEX.accent2, HEX.accent4], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "+.000;-.000", dataLabelColor: BODY, dataLabelFontSize: 9,
  valAxisMinVal: -0.05, valAxisMaxVal: 0.2, valAxisMajorUnit: 0.05, valAxisLabelFormatCode: "0.00", catAxisLabelFontSize: 10,
  showLegend: true, legendPos: "t", showTitle: true, title: "Head S vs random ranking (Δrand, NDCG pts)",
});
const rq2c = [
  ["Under the paper's protocol", "explicit popularity features do as well as the NeuMF representation (+.148 vs +.138)"],
  ["Regression on the labels", "relevance rank looks predictive (−.22) until log-popularity is added: then +.09; popularity −.51"],
  ["Under the strict protocol", "a small genuine signal survives: pretrained z +.053 [.012, .102]; random z ≈ 0"],
];
rq2c.forEach(([h, d], i) => {
  const y = 1.25 + i * 1.28;
  card(s, 6.05, y, 3.45, 1.13, HEX.lt2, "rq2c" + i);
  tb(s, h, { x: 6.2, y: y + 0.1, w: 3.2, h: 0.28, fontSize: 13, bold: true, color: i === 2 ? C.accent3 : C.text1 });
  tb(s, d, { x: 6.2, y: y + 0.4, w: 3.2, h: 0.68, fontSize: 12, color: BODY, valign: "top" });
});
s.addNotes(
`[Speaker: Dana]
RQ2 asks whether the frozen NeuMF representation transfers to serendipity. Each bar is Delta-rand: how many NDCG points the learned head gains over random ranking. Blue is our strict protocol, purple the paper's protocol. Heads are scored with 5-fold cross-fitting, so each user is predicted by a model that never saw them.
Under the paper's protocol, the pretrained representation looks strong, +0.138. But a head on just three explicit features plus log-popularity does as well, +0.148, and random frozen features of the same size get nothing. The representation carries information, but nothing beyond what popularity already gives.
A regression on the labels explains why. Relevance rank alone seems to predict serendipity: highly ranked movies are rarely judged serendipitous, coefficient -0.22. Add log-popularity and that effect vanishes, while popularity carries the effect at -0.51. Highly ranked movies are simply popular ones.
Under the strict protocol, with no assumed negatives, the pretrained z is the only feature set whose 95% confidence interval excludes zero: +0.053, from 0.012 to 0.102. That is weak but genuine transfer beyond popularity.
Transition: S is one ingredient of Explore Mode; the other is unexpectedness D. Is D actually personal?`);

// =====================================================================
// 9. UNEXPECTEDNESS PERSONAL?
// =====================================================================
s = content("RESULTS  ·  ABLATION: SHUFFLED HISTORIES", "Is unexpectedness personal?");
const dlab = ["Dn (NeuMF)", "Dc (co-occ.)", "Dg (genre)", "Dk (kNN)"];
s.addChart(pres.charts.BAR, [
  { name: "User's own history", labels: dlab, values: [.061, .050, .016, .010] },
  { name: "Someone else's history", labels: dlab, values: [.011, .019, .023, -.010] },
], {
  x: 0.4, y: 1.2, w: 5.4, h: 3.85, barDir: "col", barGrouping: "clustered", ...chartText,
  chartColors: [HEX.accent3, "9AA3B8"], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "+.000;-.000", dataLabelColor: BODY,
  valAxisMinVal: -0.02, valAxisMaxVal: 0.08, valAxisMajorUnit: 0.02, valAxisLabelFormatCode: "0.00",
  showLegend: true, legendPos: "t", showTitle: true, title: "D vs random ranking (strict Δrand, NDCG pts)",
});
card(s, 6.05, 1.25, 3.45, 1.2, HEX.dk1, "idea");
tb(s, "If D is personal, computing it from someone else's history should hurt.", { x: 6.25, y: 1.25, w: 3.1, h: 1.2, fontSize: 14, color: C.background1, valign: "middle" });
tb(s, [
  { text: "NeuMF distance Dn: ", options: { bold: true, color: HEX.accent3 } },
  { text: "+.061 → +.011 when shuffled: personal", options: { breakLine: true } },
  { text: "Co-occurrence Dc: ", options: { bold: true, color: HEX.accent3 } },
  { text: "also drops (+.050 → +.019)", options: { breakLine: true } },
  { text: "Genre Dg: ", options: { bold: true, color: MUTED } },
  { text: "no drop: an item property, not personal", options: {} },
], { x: 6.05, y: 2.65, w: 3.45, h: 2.4, fontSize: 14, color: BODY, paraSpaceAfter: 9, valign: "top" });
s.addNotes(
`[Speaker: Dana]
Unexpectedness D needs no training; it measures how far a movie is from the user's history. We compare four versions: Dn, the cosine distance between the movie's NeuMF embedding and the average embedding of the user's liked movies; Dc, co-occurrence surprisal, how rarely this movie is liked together with the user's movies; Dg, genre distance; and Dk, distance to the 10 nearest liked movies.
The bars are again Delta-rand under the strict protocol, in NDCG points. The control is the key idea of this slide: we recompute D using a random other user's history. A truly personal measure should then collapse, because it no longer describes this user.
NeuMF distance does collapse, from +0.061 to +0.011, and co-occurrence surprisal drops from +0.050 to +0.019. Genre distance does not drop at all, so it measures something about the movie itself, essentially obscurity, rather than about the person.
This ablation gives us a principled choice: Dn is the personal unexpectedness signal to put into Explore Mode.
Transition: we now have R, S and D; the question is what happens when users actually move the slider.`);

// =====================================================================
// 10. RQ3 EXPLORE MODE
// =====================================================================
s = content("RESULTS  ·  RQ3 EXPLORE MODE", "RQ3: what the slider costs and buys");
const L = ["1.0", "0.9", "0.8", "0.7", "0.6", "0.5", "0.0"];
const SER = [["(S+Dn)/2", HEX.accent2], ["(S+Dc)/2", HEX.accent1], ["U (unpopularity)", HEX.accent3]];
const ndcg = [[.112, .103, .05, .018, .008, .004, 0], [.112, .108, .084, .023, .005, .001, 0], [.112, .087, .026, .008, .004, .002, 0]];
const gain = [[-.02, .006, .019, .048, .066, .077, .083], [-.02, -.004, .021, .034, .039, .008, .036], [-.02, -.009, 0, -.011, -.003, .024, .019]];
const lineOpts = (title, min, max, unit) => ({
  ...chartText, chartColors: SER.map((x) => x[1]), lineSize: 2, lineDataSymbol: "circle", lineDataSymbolSize: 6,
  showLegend: true, legendPos: "t", showTitle: true, title, valAxisMinVal: min, valAxisMaxVal: max, valAxisMajorUnit: unit, valAxisLabelFormatCode: "0.00",
  showCatAxisTitle: true, catAxisTitle: "λ (1 = conventional list)", catAxisTitleFontSize: 10, catAxisTitleColor: "4A5068", catAxisTitleFontFace: "+mn-lt",
});
s.addChart(pres.charts.LINE, SER.map(([n], i) => ({ name: n, labels: L, values: ndcg[i] })), { x: 0.4, y: 1.2, w: 4.55, h: 2.95, ...lineOpts("Cost: relevance, NDCG@10", 0, 0.12, 0.02) });
s.addChart(pres.charts.LINE, SER.map(([n], i) => ({ name: n, labels: L, values: gain[i] })), { x: 5.05, y: 1.2, w: 4.55, h: 2.95, ...lineOpts("Gain: serendipity, strict Δrand", -0.04, 0.1, 0.02) });
const rq3 = [["λ = 0.9", "chosen on validation at matched accuracy (Dn)"], ["−3%", "NDCG@10: .1120 → .1085"], ["3.7×", "catalogue coverage at moderate λ"], ["n.s.", "serendipity gain: CI includes zero"]];
rq3.forEach(([n, d], i) => {
  const x = 0.5 + i * 2.3;
  card(s, x, 4.25, 2.1, 0.88, i === 3 ? "FDE3D3" : HEX.lt2, "rq3s" + i);
  tb(s, n, { x: x + 0.12, y: 4.3, w: 1.9, h: 0.4, fontFace: "Arial", fontSize: 20, bold: true, color: i === 3 ? C.accent1 : C.text1 });
  tb(s, d, { x: x + 0.12, y: 4.7, w: 1.92, h: 0.4, fontSize: 11, color: BODY, valign: "top" });
});
s.addNotes(
`[Speaker: Dana]
RQ3 is the slider itself. In both charts lambda goes from 1, the conventional list, on the left, to 0, pure exploration, on the right. The three lines are three exploration terms: S plus NeuMF distance, S plus co-occurrence, and plain unpopularity U.
Left, the cost, in NDCG@10 from 0 to 1. Relevance barely moves at lambda 0.9, falls sharply by 0.7, and is gone by 0.5.
Right, the gain, in NDCG points over random ranking on the strict protocol. The conventional list starts slightly below chance (-0.02): the movies users found serendipitous are not the ones NeuMF ranks first. The NeuMF-distance term (blue) rises steadily, up to +0.083. The catch: most of that gain arrives after relevance is already gone.
So what should a practitioner pick? Allowing at most a 5% NDCG loss on validation, the selection picks lambda = 0.9 with Dn. On test, that costs 3% NDCG (0.1120 to 0.1085) and moves serendipity in the right direction, but the confidence interval includes zero: not significant with 158 labelled users.
Where Explore Mode clearly works is beyond accuracy: moderate lambda triples catalogue coverage (up to 3.7 times, from 10% to 37% of the catalogue), and the popularity-aware terms bring long-tail movies into the lists.
Transition: averages over thousands of users hide what this means for one person, so we built a demo.`);

// =====================================================================
// 11. STREAMLIT DEMO
// =====================================================================
s = content("DEMO", "Live demo: Explore Mode in Streamlit");
const iw = 4.4, ih = iw * 580 / 1045;
[["demo_default_crop.png", 0.5, "Streamlit demo at lambda 0.9: conventional and Explore lists side by side"],
 ["demo_longtail_crop.png", 5.1, "Streamlit demo at lambda 0.6 with unpopularity boost: long-tail list"]].forEach(([f, x, alt]) => {
  s.addImage({ path: FIG(f), x, y: 1.25, w: iw, h: ih, altText: alt });
  s.addShape(pres.shapes.RECTANGLE, { x, y: 1.25, w: iw, h: ih, fill: { type: "none" }, line: { color: "C9CED9", width: 0.75 } });
});
tb(s, [{ text: "λ = 0.9: ", options: { bold: true, color: HEX.dk1 } }, { text: "keeps 7 of 10 items, adds 3 new picks" }], { x: 0.5, y: 3.76, w: iw, h: 0.28, fontSize: 12, color: BODY });
tb(s, [{ text: "λ = 0.6 + unpopularity boost: ", options: { bold: true, color: HEX.dk1 } }, { text: "median likes 801 → 8" }], { x: 5.1, y: 3.76, w: iw, h: 0.28, fontSize: 12, color: BODY });
const demo = [
  ["Controls", "40 cached users · λ and η sliders · choice of D · list length"],
  ["Explains itself", "each item shows R, S, D and a plain-language reason"],
  ["Instant on CPU", "25 MB precomputed cache; λ = 1 reproduces the normal list"],
];
demo.forEach(([h, d], i) => {
  const x = 0.5 + i * 3.05;
  card(s, x, 4.2, 2.9, 0.92, HEX.lt2, "demo" + i);
  tb(s, h, { x: x + 0.15, y: 4.27, w: 2.65, h: 0.28, fontSize: 13, bold: true, color: C.accent3 });
  tb(s, d, { x: x + 0.15, y: 4.55, w: 2.65, h: 0.52, fontSize: 12, color: BODY, valign: "top" });
});
s.addNotes(
`[Speaker: Dana]
This is our Streamlit app, shown here for one Drama and Thriller fan. On the left of each screenshot is the conventional list (lambda = 1), on the right the Explore list; green rows are new.
The four numbers on top summarise the change: overlap with the conventional list (out of 10), median popularity of the recommended movies in "likes" (the number of positive ratings in training), the number of distinct genres, and the share of movies from a genre new to this user.
Left: at lambda 0.9 Explore Mode keeps 7 of the 10 movies and swaps in 3 new ones: a gentle nudge. Right: at lambda 0.6 with the unpopularity boost, the median popularity drops from 801 likes to 8: deep long-tail discoveries.
The sidebar picks one of 40 cached users and sets lambda, eta, the unexpectedness measure and the list length. Every item shows its R, S and D scores and a plain-language reason, for example that it belongs to a genre new to the user or that few people know it.
It is instant on a laptop CPU: the full-data model's scores are precomputed in a 25 MB cache, so moving a slider only re-weights stored vectors. Setting lambda to 1 reproduces the conventional list exactly; we test this.
It also revealed something the averages hid: with NeuMF distance alone, moderate exploration can recommend more popular films for some users (801 to 8,039 likes at lambda 0.6), because embedding distance ignores popularity. That is why the unpopularity boost exists.
[If time allows, switch to the live app here.]
Transition: let me close with what all of this adds up to.`);

// =====================================================================
// 12. CONCLUSION
// =====================================================================
s = pres.addSlide({ masterName: "DARK" });
tb(s, "CONCLUSION", { x: 0.5, y: 0.35, w: 9, h: 0.25, fontSize: 11, bold: true, color: C.accent1, charSpacing: 2 });
tb(s, "What we found, learned and would do next", { x: 0.5, y: 0.6, w: 9, h: 0.5, fontFace: "Arial", fontSize: 24, bold: true, color: C.background1 });
const cols = [
  ["What we found", HEX.accent1, ["Pretraining makes NeuMF competitive; a tuned BPR is equally strong", "SerRec's ranking reproduces; its 0.627 does not", "Offline serendipity labels largely encode unpopularity", "Explore Mode reliably raises coverage, long tail and diversity"]],
  ["What we learned", HEX.accent3, ["Frozen pretrained representations transfer, but weakly", "Strong simple baselines and tuning matter as much as depth", "Leakage-free splits, CIs and controls change conclusions", "Reproducing a paper is research in itself"]],
  ["What comes next", HEX.accent2, ["Popularity-controlled serendipity labels", "Popularity-aware unexpectedness measures", "Online user study through the demo", "Multiple seeds and tuning on the full data"]],
];
cols.forEach(([h, col, items], i) => {
  const x = 0.5 + i * 3.05;
  card(s, x, 1.3, 2.9, 3.35, HEX.dk2, "concl" + i);
  tb(s, h, { x: x + 0.2, y: 1.43, w: 2.5, h: 0.36, fontSize: 16, bold: true, color: col });
  tb(s, items.map((t, k) => ({ text: t, options: { bullet: { indent: 12 }, breakLine: k < items.length - 1 } })),
    { x: x + 0.15, y: 1.9, w: 2.62, h: 2.65, fontSize: 13, color: "E6E9F5", paraSpaceAfter: 7, valign: "top" });
});
tb(s, [
  { text: "Thank you — questions?", options: { bold: true, color: HEX.accent1 } },
  { text: "     Mohammad Taan Al Akoum  ·  Dana Saad", options: { color: "CADCFC" } },
], { x: 0.5, y: 4.88, w: 9, h: 0.4, fontSize: 16 });
s.addNotes(
`[Speaker: Dana]
To conclude, back to our three questions.
RQ1: pretraining makes NeuMF a competitive recommender, though a well-tuned BPR is just as strong and recency beats both on a temporal split.
RQ2: on the only public serendipity dataset, the labels mostly reward unpopularity. SerRec's ranking reproduces, but not its headline 0.627. A small personal signal survives under our stricter protocol, both in the frozen representation and in NeuMF-embedding distance.
RQ3: Explore Mode is a transparent, controllable way to raise coverage, long-tail exposure and diversity at a cost the user chooses. Its gain in judged serendipity at matched accuracy is in the right direction but not significant with 158 labelled users.
What we take away: representations learned for one task, relevance, do carry over to another, serendipity, through a simple frozen probe, but only weakly. Careful tuning and simple baselines matter as much as model depth. And honest evaluation (a split without future leakage, confidence intervals, controls) changed several of our conclusions along the way.
Next steps: serendipity labels that control for popularity, unexpectedness measures that account for it, and an online study in which users judge recommendations through the demo.
Thank you; we are happy to take questions.`);

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
