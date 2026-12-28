// Summary of the human assessment: node agreement.js annotator1 annotator2
// 1. Agreement between the two annotators (raw %, Cohen's kappa) per question.
// 2. Final labels: the shared answer where they agree, the adjudicated answer where they differ
//    (annotations/adjudication/<a>__<b>.json, written from /adjudicate). Written to results/final__<a>__<b>.json.
// 3. Distribution of final labels, overall and per corpus, and system accuracy by faithfulness (uses hidden _gold).
const fs = require("fs");
const path = require("path");
const [a1, a2] = process.argv.slice(2);
if (!a1 || !a2) throw new Error("usage: node agreement.js <annotator1> <annotator2>");
const ANN = path.join(__dirname, "annotations");
const items = JSON.parse(fs.readFileSync(path.join(__dirname, "data", "items.json"), "utf8"));
const read = (f) => (fs.existsSync(f) ? JSON.parse(fs.readFileSync(f, "utf8")) : {});
const A = read(path.join(ANN, `${a1}.json`)), B = read(path.join(ANN, `${a2}.json`));
const pairName = [a1, a2].sort().join("__");
const ADJ = read(path.join(ANN, "adjudication", `${pairName}.json`));
const QS = ["faithful", "intent_correct", "group_correct"];
const both = items.filter((it) => A[it.id] && B[it.id]);
console.log(`items annotated by both: ${both.length} / ${items.length}`);
if (!both.length) process.exit(0);

const pct = (n, d) => `${((100 * n) / d).toFixed(1)}%`;
function kappa(q) {
  const x = both.map((it) => A[it.id][q]), y = both.map((it) => B[it.id][q]);
  const cats = [...new Set([...x, ...y])];
  const po = x.filter((v, i) => v === y[i]).length / x.length;
  const pe = cats.reduce((s, c) => s + (x.filter((v) => v === c).length / x.length) * (y.filter((v) => v === c).length / y.length), 0);
  return { po, k: pe === 1 ? 1 : (po - pe) / (1 - pe) };
}
console.log("\n== Inter-annotator agreement (before adjudication)");
for (const q of QS) {
  const { po, k } = kappa(q);
  console.log(`${q.padEnd(15)} agreement ${(100 * po).toFixed(1)}%  Cohen's kappa ${k.toFixed(3)}`);
}

// Final labels.
const final = {}, pending = [];
for (const it of both) {
  const diff = QS.filter((q) => A[it.id][q] !== B[it.id][q]);
  if (!diff.length) final[it.id] = Object.fromEntries(QS.map((q) => [q, A[it.id][q]]));
  else if (ADJ[it.id]) final[it.id] = Object.fromEntries(QS.map((q) => [q, ADJ[it.id][q]]));
  else pending.push(it.id);
}
console.log(`\n== Adjudication: ${both.filter((it) => QS.some((q) => A[it.id][q] !== B[it.id][q])).length} items with a disagreement, ` +
  `${Object.keys(ADJ).filter((id) => A[id] && B[id]).length} adjudicated, ${pending.length} pending`);
if (pending.length) console.log(`pending ids: ${pending.slice(0, 20).join(", ")}${pending.length > 20 ? ", ..." : ""}`);

fs.mkdirSync(path.join(__dirname, "results"), { recursive: true });
const out = path.join(__dirname, "results", `final__${pairName}.json`);
fs.writeFileSync(out, JSON.stringify(final, null, 1));
console.log(`final labels written to ${path.relative(__dirname, out)} (${Object.keys(final).length} items)`);

const fin = items.filter((it) => final[it.id]);
const dist = (set, q) => {
  const m = {};
  for (const it of set) m[final[it.id][q]] = (m[final[it.id][q]] || 0) + 1;
  return Object.entries(m).map(([k, v]) => `${k} ${v} (${pct(v, set.length)})`).join(", ");
};
console.log(`\n== Final labels${pending.length ? " (excluding pending items)" : ""}`);
for (const [name, set] of [["all", fin], ["DH", fin.filter((it) => it.dataset === "DH")], ["PLEAD", fin.filter((it) => it.dataset === "PLEAD")]]) {
  if (!set.length) continue;
  console.log(`-- ${name} (n=${set.length})`);
  for (const q of QS) console.log(`   ${q.padEnd(15)} ${dist(set, q)}`);
}
const acc = (s) => (s.length ? (s.filter((it) => it._gold === it.predicted_intent).length / s.length).toFixed(3) : "n/a");
const byF = (v) => fin.filter((it) => final[it.id].faithful === v);
console.log("\n== System accuracy (gold == predicted intent) by final faithfulness");
for (const v of ["yes", "partly", "no"]) console.log(`   faithful=${v.padEnd(6)} n=${String(byF(v).length).padStart(3)}  accuracy ${acc(byF(v))}`);
