/* Tilts the main panel toward the pointer and moves its light reflection. */
(function () {
  var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var coarse = window.matchMedia && window.matchMedia("(pointer: coarse)").matches;
  var panel = document.querySelector("[data-tilt]");
  if (!panel || reduce || coarse) return;
  panel.addEventListener("pointermove", function (e) {
    var r = panel.getBoundingClientRect();
    var x = (e.clientX - r.left) / r.width, y = (e.clientY - r.top) / r.height;
    panel.style.setProperty("--ry", ((x - 0.5) * 7).toFixed(2) + "deg");
    panel.style.setProperty("--rx", ((0.5 - y) * 6).toFixed(2) + "deg");
    panel.style.setProperty("--mx", (x * 100).toFixed(1) + "%");
    panel.style.setProperty("--my", (y * 100).toFixed(1) + "%");
  });
  panel.addEventListener("pointerleave", function () {
    panel.style.setProperty("--ry", "0deg"); panel.style.setProperty("--rx", "0deg");
  });
})();
