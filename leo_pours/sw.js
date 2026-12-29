/* LEO Pours service worker: every app file is cached on install and served cache-first,
   refreshed in the background (so an update lands on the next load). Bump VERSION to
   drop old caches. */
var VERSION = "leo-pours-3";
var FILES = ["./", "index.html", "app.css", "app.js", "foam.js", "routes.js", "manifest.webmanifest",
  "wordmark.png", "wordmark-600.png", "favicon.png", "apple-touch-icon.png",
  "icon-192.png", "icon-512.png"];

self.addEventListener("install", function (e) {
  e.waitUntil(caches.open(VERSION).then(function (c) { return c.addAll(FILES); }).then(function () { return self.skipWaiting(); }));
});
self.addEventListener("activate", function (e) {      // only its own old caches: other sites on this address keep theirs
  e.waitUntil(caches.keys().then(function (ks) {
    return Promise.all(ks.filter(function (k) { return /^leo-pours-/.test(k) && k !== VERSION; }).map(function (k) { return caches.delete(k); }));
  }).then(function () { return self.clients.claim(); }));
});
self.addEventListener("fetch", function (e) {
  if (e.request.method !== "GET") return;
  e.respondWith(caches.open(VERSION).then(function (c) {
    return c.match(e.request, { ignoreSearch: true }).then(function (hit) {
      var net = fetch(e.request).then(function (r) { if (r && r.ok) c.put(e.request, r.clone()); return r; });
      if (hit) { net.catch(function () {}); return hit; }
      return net;
    });
  }));
});
