(function () {
  var form = document.querySelector("form.search");
  if (!form) return;

  var modelField = document.getElementById("model-field");
  var model = document.getElementById("model");
  var blurb = document.getElementById("model-blurb");
  var modes = form.querySelectorAll('input[name="mode"]');
  var box = document.getElementById("q");
  var clear = document.getElementById("clear-query");

  function selectedBlurb() {
    if (!model || !model.selectedOptions.length) return "";
    return model.selectedOptions[0].getAttribute("data-blurb") || "";
  }

  function syncMode() {
    var booleanMode = false;
    for (var i = 0; i < modes.length; i++) {
      if (modes[i].checked && modes[i].value === "boolean") booleanMode = true;
    }
    if (modelField) modelField.classList.toggle("is-off", booleanMode);
    if (model) {
      model.disabled = booleanMode;
      model.setAttribute("aria-disabled", booleanMode ? "true" : "false");
    }
    if (blurb) {
      blurb.textContent = booleanMode
        ? "Boolean mode keeps documents that match the expression. AND, OR, NOT, brackets and quotes are available."
        : selectedBlurb();
    }
  }

  function syncClear() {
    if (!clear || !box) return;
    clear.hidden = box.value.length === 0;
  }

  for (var i = 0; i < modes.length; i++) {
    modes[i].addEventListener("change", syncMode);
  }
  if (model) model.addEventListener("change", syncMode);
  syncMode();
  syncClear();

  if (box) box.addEventListener("input", syncClear);
  if (clear && box) {
    clear.addEventListener("click", function () {
      box.value = "";
      syncClear();
      box.focus();
    });
  }

  form.addEventListener("submit", function () {
    if (model) model.disabled = false;
    form.classList.add("is-loading");
    form.setAttribute("aria-busy", "true");
  });

  document.addEventListener("keydown", function (event) {
    if (event.key !== "/" || event.metaKey || event.ctrlKey || event.altKey) return;
    var tag = document.activeElement && document.activeElement.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    event.preventDefault();
    if (box) box.focus();
  });
})();
