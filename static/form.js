/* Predict page: lights input neurons as fields are filled, and fills an example. */
(function () {
  var form = document.getElementById("predict-form");
  if (!form) return;
  var inputs = Array.prototype.slice.call(form.querySelectorAll("input[type=text]"));
  function announce() {
    window.dispatchEvent(new CustomEvent("fields", { detail: inputs.map(function (i) { return i.value.trim() !== ""; }) }));
  }
  inputs.forEach(function (i) { i.addEventListener("input", announce); });
  var ex = document.getElementById("fill-example");
  if (ex) ex.addEventListener("click", function () {
    inputs.forEach(function (i) { if (window.EXAMPLE && window.EXAMPLE[i.name] !== undefined) i.value = window.EXAMPLE[i.name]; });
    announce();
  });
  setTimeout(announce, 50);
})();
