/* The journal: pours (with their photos) and drills in IndexedDB, all on this device.
   If IndexedDB is unavailable (some private windows) the journal lives in memory for the session.
   Export/import is a single JSON file (photos inline as data URLs). */
(function () {
  "use strict";
  var LEO = window.LEO, METRICS = LEO.D.metrics || ["contrast", "definition", "symmetry", "centering", "coverage", "texture", "sheen", "crema"];
  var db = null, mem = { pours: [], drills: [], seq: 1 };
  LEO.pours = []; LEO.drills = [];

  function open() {
    return new Promise(function (res) {
      try {
        var rq = indexedDB.open("leo", 1);
        rq.onupgradeneeded = function () {
          var d = rq.result;
          d.createObjectStore("pours", { keyPath: "id", autoIncrement: true });
          d.createObjectStore("drills", { keyPath: "id", autoIncrement: true });
        };
        rq.onsuccess = function () { db = rq.result; res(true); };
        rq.onerror = rq.onblocked = function () { res(false); };
      } catch (_) { res(false); }
    });
  }
  function all(store) {
    return new Promise(function (res) {
      if (!db) return res(mem[store].slice());
      var rq = db.transaction(store).objectStore(store).getAll();
      rq.onsuccess = function () { res(rq.result || []); };
      rq.onerror = function () { res([]); };
    });
  }
  function put(store, rec) {
    return new Promise(function (res, rej) {
      if (!db) { rec.id = rec.id || mem.seq++; mem[store].push(rec); return res(rec); }
      var tx = db.transaction(store, "readwrite"), rq = tx.objectStore(store).put(rec);
      rq.onsuccess = function () { rec.id = rq.result; };
      tx.oncomplete = function () { res(rec); };
      tx.onerror = tx.onabort = function () { rej(tx.error); };
    });
  }
  function del(store, id) {
    return new Promise(function (res) {
      if (!db) { mem[store] = mem[store].filter(function (r) { return r.id !== id; }); return res(); }
      var tx = db.transaction(store, "readwrite"); tx.objectStore(store).delete(id); tx.oncomplete = res; tx.onerror = res;
    });
  }
  function byTime(a, b) { return (a.timestamp || 0) - (b.timestamp || 0); }
  function changed() { LEO._snap = null; LEO.emit("change"); }

  LEO.store = {
    ready: false,
    load: function () {
      return open().then(function () { return Promise.all([all("pours"), all("drills")]); }).then(function (r) {
        LEO.pours = r[0].sort(byTime); LEO.drills = r[1].sort(byTime); LEO.store.ready = true; changed();
      });
    },
    persistent: function () { return !!db; },
    // a graded pour: scores keyed contrast..crema (result keys such as contrast_score are mapped)
    addPour: function (e) {
      var map = { contrast_score: "contrast", surface_coverage: "coverage", crema_quality: "crema" };
      var rec = { timestamp: Math.floor(e.timestamp || Date.now() / 1000), barista: e.barista != null ? e.barista : LEO.prefs.get("barista", ""),
                  design: e.design || e.pattern || "", pattern: e.pattern || e.design || "", rating: e.rating == null ? "" : e.rating,
                  overall: Number(e.overall) };
      METRICS.forEach(function (m) {
        var v = e[m];
        if (v == null) for (var k in map) if (map[k] === m && e[k] != null) v = e[k];
        rec[m] = v == null || v === "" ? null : Number(v);
      });
      rec.photo = e.photo instanceof Blob ? e.photo : null;
      if (typeof e.photo === "string" && e.photo.indexOf("data:") === 0) rec.photo = dataURLtoBlob(e.photo);
      if (!isFinite(rec.overall)) return Promise.reject(new Error("a pour needs an overall score"));
      return put("pours", rec).then(function (r) { LEO.pours.push(r); LEO.pours.sort(byTime); changed(); return r; });
    },
    addDrill: function (d) {
      var rec = Object.assign({}, d, { timestamp: Math.floor(d.timestamp || Date.now() / 1000) });
      return put("drills", rec).then(function (r) { LEO.drills.push(r); LEO.drills.sort(byTime); changed(); return r; });
    },
    deletePour: function (id) { return del("pours", id).then(function () { LEO.pours = LEO.pours.filter(function (p) { return p.id !== id; }); changed(); }); },
    deleteDrill: function (id) { return del("drills", id).then(function () { LEO.drills = LEO.drills.filter(function (p) { return p.id !== id; }); changed(); }); },
    clear: function () {
      return Promise.all(LEO.pours.map(function (p) { return del("pours", p.id); }).concat(LEO.drills.map(function (d) { return del("drills", d.id); })))
        .then(function () { LEO.pours = []; LEO.drills = []; changed(); });
    },
    // ── backup: one JSON file, photos inline ──
    exportJSON: function () {
      return Promise.all(LEO.pours.map(function (p) {
        var o = Object.assign({}, p); delete o.id; delete o.photo;
        return blobToDataURL(p.photo).then(function (u) { if (u) o.photo = u; return o; });
      })).then(function (pours) {
        return { app: "LEO", format: 1, exported: Math.floor(Date.now() / 1000), barista: LEO.prefs.get("barista", ""),
                 pours: pours, drills: LEO.drills.map(function (d) { var o = Object.assign({}, d); delete o.id; return o; }) };
      });
    },
    // merge: exact (timestamp, design, overall) pours / (timestamp, design, fidelity) drills are skipped, as journal.merge_entries does
    importJSON: function (obj) {
      if (!obj || obj.app !== "LEO" || !Array.isArray(obj.pours) || !Array.isArray(obj.drills)) return Promise.reject(new Error("not a LEO journal file"));
      var seenP = {}, seenD = {}, np = 0, nd = 0;
      LEO.pours.forEach(function (p) { seenP[[p.timestamp, p.design, p.overall].join("|")] = 1; });
      LEO.drills.forEach(function (d) { seenD[[d.timestamp, d.design, d.fidelity].join("|")] = 1; });
      var chain = Promise.resolve();
      obj.pours.forEach(function (p) {
        var k = [p.timestamp, p.design, p.overall].join("|");
        if (seenP[k] || !isFinite(Number(p.overall))) return;
        seenP[k] = 1; chain = chain.then(function () { np++; return LEO.store.addPour(p); });
      });
      obj.drills.forEach(function (d) {
        var k = [d.timestamp, d.design, d.fidelity].join("|");
        if (seenD[k]) return;
        seenD[k] = 1; chain = chain.then(function () { nd++; return LEO.store.addDrill(d); });
      });
      return chain.then(function () { return { pours: np, drills: nd }; });
    },
    // the Streamlit app's CSV backup (journal.entries_to_csv) imports as pours
    importCSV: function (text) {
      var rows = parseCSV(text), head = rows.shift() || [], pours = [];
      rows.forEach(function (r) {
        var o = {}; head.forEach(function (h, i) { o[h] = r[i]; });
        if (!o.timestamp || o.overall === "" || o.overall == null) return;
        pours.push(o);
      });
      return LEO.store.importJSON({ app: "LEO", pours: pours, drills: [] });
    }
  };

  function blobToDataURL(b) {
    return new Promise(function (res) {
      if (!b) return res(null);
      var fr = new FileReader(); fr.onload = function () { res(fr.result); }; fr.onerror = function () { res(null); }; fr.readAsDataURL(b);
    });
  }
  function dataURLtoBlob(u) {
    var m = /^data:([^;,]*)(;base64)?,(.*)$/.exec(u); if (!m) return null;
    var bin = m[2] ? atob(m[3]) : decodeURIComponent(m[3]), a = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) a[i] = bin.charCodeAt(i);
    return new Blob([a], { type: m[1] || "image/jpeg" });
  }
  function parseCSV(t) {
    var rows = [], row = [], f = "", q = false;
    for (var i = 0; i < t.length; i++) {
      var c = t[i];
      if (q) { if (c === '"') { if (t[i + 1] === '"') { f += '"'; i++; } else q = false; } else f += c; }
      else if (c === '"') q = true;
      else if (c === ",") { row.push(f); f = ""; }
      else if (c === "\n" || c === "\r") { if (c === "\r" && t[i + 1] === "\n") i++; row.push(f); f = ""; if (row.length > 1 || row[0] !== "") rows.push(row); row = []; }
      else f += c;
    }
    if (f !== "" || row.length) { row.push(f); rows.push(row); }
    return rows;
  }
})();
