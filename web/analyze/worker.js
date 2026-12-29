/* worker.js — Analyze off the UI thread (served pages only; Chrome cannot start a Worker from file://).
 *   post {cmd:"load", ml:"<url of web/ml/>"}                        -> {ok:true}
 *   post {cmd:"analyse", image:{data,width,height}, gate:true}       -> {bundle}   (before it: {progress:"text"} messages, and
 *                                                                      {graded: the bundle so far} once the score is ready)
 *   post {cmd:"crema", image:{data,width,height}}                   -> {bundle}   (LeoPipeline.crema's answer)
 * Every reply carries the request id; failures reply {error}. */
importScripts("../ml/nn.js", "../ml/preprocess.js", "../trainer/foam.js", "cvkit.js", "coach.js", "reverse.js", "redraw.js", "pipeline.js");
let M = null, CAL = null;
onmessage = async (e) => {
  const m = e.data, reply = { id: m.id };
  try {
    if (m.cmd === "load") {
      if (!M) {
        const base = m.ml.replace(/\/?$/, "/");
        M = {};
        for (const n of ["grader", "segmenter", "inverse"]) M[n] = await LeoNN.fetchModel(base + n);
        CAL = await (await fetch(base + "calibration.json")).json();
      }
      reply.ok = true;
    } else {
      const img = { data: new Uint8ClampedArray(m.image.data), width: m.image.width, height: m.image.height };
      reply.bundle = m.cmd === "crema" ? LeoPipeline.crema(img, M) : LeoPipeline.analyse(img, M, CAL, { gate: m.gate !== false, progress: (t) => postMessage({ id: m.id, progress: t }), graded: (b) => postMessage({ id: m.id, graded: b }) });
    }
  } catch (err) { reply.error = String(err && err.stack || err); }
  postMessage(reply);
};
