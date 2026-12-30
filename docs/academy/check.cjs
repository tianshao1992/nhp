// Run with Node 18+ from any directory. No npm installation or network access.
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const katex = require("./vendor/katex.min.js");
global.window = global;
global.COURSE = [];
global.STUDIES = [];
for (const name of [
  ..."abcdef",
  "symbols",
  "cases",
  "intro",
  "research",
  "papers",
  "frf",
  "labs",
  "fem-labs",
  "advanced",
])
  require("./" + name + ".js");
const root = path.resolve(__dirname, "../..");
const allFiles = new Set();
function check(p) {
  assert(!path.isAbsolute(p) && !p.includes(".."), p);
  assert(fs.statSync(path.join(root, p)).isFile(), p);
  allFiles.add(p);
}
const ids = new Set(COURSE.map((l) => l.id));
const cases = new Set(CASES.map((c) => c[0]));
assert.equal(ids.size, COURSE.length);
assert.equal(cases.size, 293);
assert.equal(STUDIES.length, cases.size);
assert.deepEqual(new Set(STUDIES.map((r) => r[0])), cases);
assert.equal(CASES.filter((r) => r[0].endsWith(".ipynb")).length, 60);
let formulas = 0,
  checks = 0;
const math = (x) => {
  katex.renderToString(x, { strict: "error", throwOnError: true, trust: false });
  formulas++;
};
const text = (s) => {
  assert(typeof s === "string" && s.trim());
  let parts = s.split("$");
  assert(parts.length % 2, s);
  parts.forEach((p, i) => {
    if (i % 2) math(p);
  });
};
for (const l of COURSE) {
  assert.match(l.id, /^[a-f]\d\d$/);
  assert(l.derive.length >= 3);
  assert(l.sources.length && l.refs.length);
  assert(cases.has(l.casePath), l.id);
  assert.equal(l.quiz.options.length, 3);
  assert(Number.isInteger(l.quiz.answer) && l.quiz.options[l.quiz.answer]);
  math(l.math);
  [
    l.title,
    l.question,
    l.intuition,
    ...l.derive,
    l.example,
    l.limit,
    l.cost,
    l.quiz.q,
    ...l.quiz.options,
    l.quiz.why,
  ].forEach(text);
  for (const p of [...l.sources, ...l.refs, l.test]) check(p);
  for (const p of l.sources) assert(Object.hasOwn(SYMBOLS, p));
}
for (const [p, l, ...notes] of STUDIES) {
  check(p);
  assert(ids.has(l), p + " " + l);
  assert.equal(notes.length, 3);
  notes.forEach((v) => assert(typeof v === "string" && v.length > 4));
}
const implementation = new Set();
function visit(dir) {
  for (const f of fs.readdirSync(path.join(root, dir), { withFileTypes: true })) {
    const p = dir + "/" + f.name;
    if (f.isDirectory() && f.name !== "__pycache__") visit(p);
    else if (f.name.endsWith(".py") && f.name !== "__init__.py") implementation.add(p);
  }
}
visit("nhp");
assert.deepEqual(implementation, new Set(Object.keys(SYMBOLS)));
assert.deepEqual(implementation, new Set(COURSE.flatMap((l) => l.sources)));
for (const [p, [, names]] of Object.entries(SYMBOLS)) {
  const lines = fs.readFileSync(path.join(root, p), "utf8").split("\n");
  for (const [n, start, end] of names) {
    assert(
      start <= end && end <= lines.length && lines[start - 1].includes(n.split(".").at(-1)),
      p + "#" + n,
    );
  }
}
for (const points of Object.values(FRF)) {
  assert(points[0][0] === 4 && points.at(-1)[0] === 8);
  points.forEach(([x, y], i) => assert(y >= 0 && (!i || points[i - 1][0] < x)));
}
assert.equal(new Set(LABS.map((l) => l.id)).size, LABS.length);
for (const l of LABS) {
  assert(ids.has(l.lesson), l.id);
  let grid = [[]];
  for (const [, min, max, step, init] of l.controls) {
    assert(min <= init && init <= max && step > 0);
    grid = grid.flatMap((r) => [...new Set([min, init, max])].map((v) => [...r, v]));
  }
  for (const v of grid) {
    const r = l.run(v);
    assert.equal(r.stats.length, 3);
    assert(r.series.length > 0 && r.series.length <= 5);
    for (const s of r.series) {
      assert(s.points.length > 0, l.id + " " + v);
      assert(
        s.points.every((p) => p.length === 2 && p.every(Number.isFinite)),
        l.id + " " + v,
      );
    }
    assert(!/NaN|Infinity|undefined/.test(JSON.stringify(r.stats)), l.id);
    checks++;
  }
}
function run(id, ...args) {
  return LABS.find((l) => l.id === id).run(args);
}
const near = (x, y, eps = 1e-8) => assert(Math.abs(x - y) < eps, [x, y].join(" vs "));
near(run("alias", 4, 0).stats[1][1], 1);
near(run("alias", 4, 22.5).stats[2][1], 0.25);
near(run("alias", 5, 0).stats[1][1], 0.75);
near(run("gap", 0.995, 16, 0).stats[1][1], 0);
near(run("duffing", 1, 0.12, 0.2).stats[2][1], 2);
near(run("friction", 1, 3, 3).stats[0][1], 0);
near(run("circle", 0.5, 2, 1.6, 45).stats[2][1], Math.SQRT2 - 1, 1e-5);
near(run("adjoint", 1, 1).stats[0][1], -0.08);
near(run("load", 0.04, 0.6, 5).stats[2][1], 1);
near(run("sum", 21, 17).stats[2][1], 21);
assert.equal(run("fold", 0.25, 0.57).stats[0][1], 3);
assert.equal(run("fold", 0.5, 0.57).stats[0][1], 1);
console.log(
  JSON.stringify({
    lessons: ids.size,
    modules: implementation.size,
    files: allFiles.size,
    formulas,
    studies: cases.size,
    labs: LABS.length,
    parameter_sets: checks,
  }),
);
