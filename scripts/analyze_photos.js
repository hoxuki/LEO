/* The app's photo analysis in Node, for the benchmark and the tests (nothing here ships):
 *   node scripts/analyze_photos.js <list.json> <out.json>
 * list: [{file: raw RGBA bytes, w, h, family?}]; with `family` the design is not guessed but given. out: per photo {pattern, confidence,
 * overall, error, recipe (its fit without the cup), foam: the re-pour's milk on a 192 x 192 grid over +-1.08 cup radii, base64}. */
"use strict";
const fs = require("fs"), path = require("path"), web = path.join(__dirname, "..", "web");
for (const [name, file] of Object.entries({ LeoNN: "ml/nn", LeoPre: "ml/preprocess", LeoFoam: "trainer/foam", LeoCV: "analyze/cvkit", LeoCoach: "analyze/coach", LeoReverse: "analyze/reverse", LeoRedraw: "analyze/redraw", LeoPipeline: "analyze/pipeline" }))
  globalThis[name] = require(path.join(web, file + ".js"));                   // the order worker.js loads them in
const M = {}, cal = JSON.parse(fs.readFileSync(path.join(web, "ml", "calibration.json"), "utf8"));
for (const n of ["grader", "segmenter", "inverse"]) M[n] = LeoNN.load(JSON.parse(fs.readFileSync(path.join(web, "ml", n + ".json"), "utf8")), new Uint8Array(fs.readFileSync(path.join(web, "ml", n + ".bin"))));
const [list, out] = process.argv.slice(2);
fs.writeFileSync(out, JSON.stringify(JSON.parse(fs.readFileSync(list, "utf8")).map(({ file, w, h, family }) => {
  const img = { data: new Uint8ClampedArray(fs.readFileSync(file)), width: w, height: h };
  let results = {}, recipe;
  if (family) {
    const seg = LeoPre.segment(M.segmenter, img), inp = LeoPre.inverseInput(seg), pred = inp && LeoPre.inverse(M.inverse, inp.x);
    recipe = LeoReverse.reverseEngineer({ x: inp && inp.x, A: inp && inp.A, pred, letterbox: seg.letterbox, pattern: family, policy: cal.policy, coverage: seg.ok ? seg.coverage : 0 });
  } else ({ results, recipe } = LeoPipeline.analyse(img, M, cal, { gate: false }));
  const { cup, ...fit } = (recipe && recipe.fit) || {};
  return { pattern: results.pattern_identified, confidence: results.pattern_confidence, overall: results.overall, error: results.error, recipe: recipe && { ...recipe, fit: cup ? fit : null },
    foam: cup && Buffer.from(new LeoFoam(cup.n).load(cup).small(192).map((v) => 255 * Math.min(Math.max(v, 0), 1))).toString("base64") };
})));
