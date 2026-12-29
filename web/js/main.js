/* Boot: open the journal, load optional modules (data/modules.js), start the shell + router,
   register the service worker (http(s) only: file:// has no service workers). */
(function () {
  "use strict";
  var LEO = window.LEO;
  function loadScript(src) {
    return new Promise(function (res) {
      var s = document.createElement("script"); s.src = src; s.onload = s.onerror = function () { res(); }; document.head.appendChild(s);
    });
  }
  LEO.initShell();
  var mods = (window.LEO_MODULES || []).reduce(function (p, m) { return p.then(function () { return loadScript(m); }); }, Promise.resolve());
  Promise.all([LEO.store.load(), mods]).catch(function () {}).then(function () {
    if (!location.hash) history.replaceState(null, "", "#analyze");
    LEO.route();
    window.__leoReady = true;
  });
  if (/^https?:$/.test(location.protocol)) {
    var l = document.createElement("link"); l.rel = "manifest"; l.href = "manifest.webmanifest"; document.head.appendChild(l);
    if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js").catch(function () {});
  }
})();
