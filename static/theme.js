/* airmesh theme controller.
   Loaded synchronously in <head> so the chosen theme is on <html> before first
   paint (no flash). Explicit choice wins and persists; without one the OS
   preference is followed live. */
(function () {
  "use strict";

  var KEY = "airmesh.theme";
  var root = document.documentElement;
  var mq = window.matchMedia ? window.matchMedia("(prefers-color-scheme: light)") : null;
  var current = "dark";

  function stored() {
    try {
      var v = window.localStorage.getItem(KEY);
      return v === "light" || v === "dark" ? v : null;
    } catch (e) {
      return null; /* private mode / blocked storage: session-only theme */
    }
  }

  function systemTheme() {
    return mq && mq.matches ? "light" : "dark";
  }

  function paint(theme) {
    current = theme;
    root.setAttribute("data-theme", theme);
    var light = theme === "light";
    var btn = document.getElementById("themeToggle");
    if (btn) {
      btn.setAttribute("aria-checked", light ? "true" : "false");
      btn.setAttribute("aria-label", light
        ? "Light theme on. Switch to dark theme"
        : "Dark theme on. Switch to light theme");
      btn.title = light ? "Switch to dark theme" : "Switch to light theme";
    }
    var meta = document.getElementById("themeColor");
    if (meta) meta.setAttribute("content", light ? "#f5f7fa" : "#0d1117");
  }

  function remember(theme) {
    try { window.localStorage.setItem(KEY, theme); } catch (e) { /* ignore */ }
  }

  paint(stored() || systemTheme());

  function onToggle() {
    paint(current === "light" ? "dark" : "light");
    remember(current);
  }

  function wire() {
    var btn = document.getElementById("themeToggle");
    if (btn) btn.addEventListener("click", onToggle);
    paint(current); /* sync aria state once the button exists */
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", wire, { once: true });
  } else {
    wire();
  }

  /* follow the OS only while the user has not made an explicit choice */
  if (mq) {
    var onSystem = function (e) {
      if (!stored()) paint(e.matches ? "light" : "dark");
    };
    if (mq.addEventListener) mq.addEventListener("change", onSystem);
    else if (mq.addListener) mq.addListener(onSystem);
  }

  /* keep other open tabs in step with the stored choice */
  window.addEventListener("storage", function (e) {
    if (e.key === KEY && (e.newValue === "light" || e.newValue === "dark")) {
      paint(e.newValue);
    }
  });

  /* small escape hatch for tests/debugging; not used by the page */
  window.airmeshTheme = {
    get: function () { return current; },
    set: function (t) {
      if (t === "light" || t === "dark") { paint(t); remember(t); }
    }
  };
})();
