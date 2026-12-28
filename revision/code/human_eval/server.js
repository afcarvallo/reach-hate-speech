// Human assessment of REACH class-specific rationales (R1.1). No dependencies: node server.js [port]
// Items: data/items.json (fields starting with "_" are never sent to the browser).
// Annotations: annotations/<annotator>.json, one object per item id, rewritten atomically on every save.
const http = require("http");
const fs = require("fs");
const path = require("path");

const PORT = Number(process.argv[2] || process.env.PORT || 3000);
const PASSWORD = process.env.APP_PASSWORD || "";
const USER = process.env.APP_USER || "";
const ROOT = __dirname;
const ANN = path.join(ROOT, "annotations");
const ITEMS = JSON.parse(fs.readFileSync(path.join(ROOT, "data", "items.json"), "utf8"));
const PUBLIC = ITEMS.map((it) => Object.fromEntries(Object.entries(it).filter(([k]) => !k.startsWith("_"))));
const IDS = new Set(ITEMS.map((it) => it.id));
fs.mkdirSync(ANN, { recursive: true });

const readBody = (req, cb) => {
  let raw = "";
  req.on("data", (c) => {
    raw += c;
    if (raw.length > 1e5) req.destroy();
  });
  req.on("end", () => {
    try {
      cb(JSON.parse(raw));
    } catch {
      cb(null);
    }
  });
};
const okName = (s) => typeof s === "string" && /^[a-z0-9_-]{2,32}$/.test(s);
const file = (a) => path.join(ANN, `${a}.json`);
const load = (a) => (fs.existsSync(file(a)) ? JSON.parse(fs.readFileSync(file(a), "utf8")) : {});
// Adjudications for a pair of annotators: annotations/adjudication/<a>__<b>.json (pair in sorted order).
const ADJ = path.join(ANN, "adjudication");
fs.mkdirSync(ADJ, { recursive: true });
const pair = (a, b) => [a, b].sort().join("__");
const adjFile = (a, b) => path.join(ADJ, `${pair(a, b)}.json`);
const loadAdj = (a, b) => (fs.existsSync(adjFile(a, b)) ? JSON.parse(fs.readFileSync(adjFile(a, b), "utf8")) : {});
const annotators = () =>
  fs.readdirSync(ANN).filter((f) => f.endsWith(".json")).map((f) => f.slice(0, -5)).filter(okName);
const writeAtomic = (f, obj) => {
  fs.writeFileSync(`${f}.tmp`, JSON.stringify(obj, null, 1));
  fs.renameSync(`${f}.tmp`, f);
};
const QS = ["faithful", "intent_correct", "group_correct"];
// Items both annotators finished that differ on at least one question.
function disagreements(a, b) {
  const A = load(a), B = load(b), adj = loadAdj(a, b);
  const out = [];
  for (const it of PUBLIC) {
    if (!A[it.id] || !B[it.id]) continue;
    const diff = QS.filter((q) => A[it.id][q] !== B[it.id][q]);
    if (diff.length) out.push({ ...it, diff, answers: { [a]: A[it.id], [b]: B[it.id] }, adjudication: adj[it.id] || null });
  }
  const both = PUBLIC.filter((it) => A[it.id] && B[it.id]).length;
  return { both, total: PUBLIC.length, items: out };
}

// Deterministic per-annotator order (same order on every reload, different across annotators).
function order(a) {
  let h = 2166136261;
  for (const c of a) h = Math.imul(h ^ c.charCodeAt(0), 16777619) >>> 0;
  const rnd = () => ((h = Math.imul(h ^ (h >>> 15), 2246822507) >>> 0), h / 2 ** 32);
  const idx = PUBLIC.map((_, i) => i);
  for (let i = idx.length - 1; i > 0; i--) {
    const j = Math.floor(rnd() * (i + 1));
    [idx[i], idx[j]] = [idx[j], idx[i]];
  }
  return idx.map((i) => PUBLIC[i]);
}

const VALID = {
  faithful: ["yes", "partly", "no"],
  intent_correct: ["yes", "no", "unsure"],
  group_correct: ["yes", "partly", "no", "na"],
};

function send(res, code, body, type = "application/json") {
  res.writeHead(code, { "Content-Type": type, "Cache-Control": "no-store" });
  res.end(type === "application/json" ? JSON.stringify(body) : body);
}

http
  .createServer((req, res) => {
    // Optional login (APP_USER, APP_PASSWORD; e.g. when exposed through a tunnel): HTTP basic auth.
    if (PASSWORD) {
      const h = req.headers.authorization || "";
      const [u, ...rest] = h.startsWith("Basic ") ? Buffer.from(h.slice(6), "base64").toString().split(":") : [""];
      if (rest.join(":") !== PASSWORD || (USER && u !== USER)) {
        res.writeHead(401, { "WWW-Authenticate": 'Basic realm="Rationale assessment"', "Content-Type": "text/plain" });
        return res.end("Password required");
      }
    }
    const url = new URL(req.url, "http://x");
    if (req.method === "GET" && (url.pathname === "/" || url.pathname === "/index.html")) {
      return send(res, 200, fs.readFileSync(path.join(ROOT, "public", "index.html")), "text/html; charset=utf-8");
    }
    if (req.method === "GET" && url.pathname === "/adjudicate") {
      return send(res, 200, fs.readFileSync(path.join(ROOT, "public", "adjudicate.html")), "text/html; charset=utf-8");
    }
    if (req.method === "GET" && url.pathname === "/api/annotators") {
      const all = annotators();
      return send(res, 200, all.map((a) => ({ id: a, done: Object.keys(load(a)).length, total: PUBLIC.length })));
    }
    if (req.method === "GET" && url.pathname === "/api/disagreements") {
      const a = url.searchParams.get("a"), b = url.searchParams.get("b");
      if (!okName(a) || !okName(b) || a === b || !fs.existsSync(file(a)) || !fs.existsSync(file(b))) {
        return send(res, 400, { error: "choose two different existing annotators" });
      }
      return send(res, 200, disagreements(a, b));
    }
    if (req.method === "POST" && url.pathname === "/api/adjudicate") {
      return readBody(req, (b) => {
        if (!b || !okName(b.adjudicator) || !okName(b.a) || !okName(b.b) || b.a === b.b || !IDS.has(b.id)) {
          return send(res, 400, { error: "bad adjudicator, pair or id" });
        }
        if ([b.a, b.b].includes(b.adjudicator)) return send(res, 400, { error: "the adjudicator must not be one of the pair" });
        for (const [k, vals] of Object.entries(VALID)) {
          if (!vals.includes(b[k])) return send(res, 400, { error: `${k} must be one of ${vals.join("/")}` });
        }
        const all = loadAdj(b.a, b.b);
        all[b.id] = {
          faithful: b.faithful,
          intent_correct: b.intent_correct,
          group_correct: b.group_correct,
          comment: String(b.comment || "").slice(0, 2000),
          adjudicator: b.adjudicator,
        };
        writeAtomic(adjFile(b.a, b.b), all);
        send(res, 200, { ok: true, adjudicated: Object.keys(all).length });
      });
    }
    if (req.method === "GET" && url.pathname === "/api/items") {
      const a = url.searchParams.get("annotator");
      if (!okName(a)) return send(res, 400, { error: "annotator: 2-32 chars, a-z 0-9 _ -" });
      return send(res, 200, { items: order(a), annotations: load(a) });
    }
    if (req.method === "POST" && url.pathname === "/api/annotate") {
      let raw = "";
      req.on("data", (c) => {
        raw += c;
        if (raw.length > 1e5) req.destroy();
      });
      req.on("end", () => {
        let b;
        try {
          b = JSON.parse(raw);
        } catch {
          return send(res, 400, { error: "bad json" });
        }
        if (!okName(b.annotator) || !IDS.has(b.id)) return send(res, 400, { error: "bad annotator or id" });
        for (const [k, vals] of Object.entries(VALID)) {
          if (!vals.includes(b[k])) return send(res, 400, { error: `${k} must be one of ${vals.join("/")}` });
        }
        const all = load(b.annotator);
        all[b.id] = {
          faithful: b.faithful,
          intent_correct: b.intent_correct,
          group_correct: b.group_correct,
          comment: String(b.comment || "").slice(0, 2000),
        };
        const tmp = `${file(b.annotator)}.tmp`;
        fs.writeFileSync(tmp, JSON.stringify(all, null, 1));
        fs.renameSync(tmp, file(b.annotator));
        send(res, 200, { ok: true, done: Object.keys(all).length, total: ITEMS.length });
      });
      return;
    }
    send(res, 404, { error: "not found" });
  })
  .listen(PORT, () => console.log(`annotation app on http://localhost:${PORT} (${ITEMS.length} items)`));
