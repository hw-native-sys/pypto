// On small screens each stage scrolls independently. Keep the controls in
// sync after a swipe, keyboard focus change or viewport resize.
for (const row of document.querySelectorAll(".pt-map .pt-modules")) {
  const zh = document.documentElement.lang.startsWith("zh");
  const label = row.previousElementSibling;
  const controls = document.createElement("span");
  controls.className = "pt-switch";
  const position = document.createElement("span");
  const unit = () => row.querySelector(".pt-group, .pt-lane").getBoundingClientRect().width;
  function button(direction, name) {
    const control = document.createElement("button");
    control.type = "button";
    control.setAttribute("aria-label", label.querySelector("strong").textContent + " " + name);
    control.addEventListener("click", () => row.scrollBy({ left: direction * unit() }));
    return control;
  }
  const previous = button(-1, zh ? "上一组" : "Previous group");
  const next = button(1, zh ? "下一组" : "Next group");
  controls.append(previous, position, next);
  label.append(controls);
  function update() {
    if (!row.clientWidth) return;
    const end = row.scrollWidth - row.clientWidth;
    const width = unit();
    previous.disabled = row.scrollLeft < 1;
    next.disabled = row.scrollLeft >= end - 1;
    position.textContent = (Math.round(row.scrollLeft / width) + 1) + "/" + (Math.round(end / width) + 1);
  }
  row.addEventListener("scroll", update);
  new ResizeObserver(update).observe(row);
}

// One document can contain several map topics. Keep the exact heading selected
// when following an anchor, reloading, or traversing browser history.
(() => {
  const nav = document.getElementById("chapter-nav");
  if (!nav) return;

  // Following a heading on the current page doesn't reload the mobile drawer.
  nav.addEventListener("click", event => {
    const drawer = document.getElementById("__drawer");
    if (drawer?.checked && event.target.closest("a")) drawer.click();
  });

  const links = [...nav.querySelectorAll("a")];
  function selectTopic() {
    const route = location.pathname + location.hash;
    const current = links.find(a => a.pathname + a.hash === route)
      || links.find(a => route.startsWith(a.pathname + a.hash + "#"))
      || links.find(a => a.pathname === location.pathname);
    if (!current) return;

    // A deep link can point into a page listed under More. Close its
    // server-selected group when an explicit map topic takes precedence.
    const previous = nav.querySelector("[aria-current]");
    const previousGroup = previous?.closest("details");
    if (previousGroup && !previousGroup.contains(current)) previousGroup.open = false;
    previous?.removeAttribute("aria-current");
    current.setAttribute("aria-current", "page");
    const chapter = current.closest(".pt-part");
    if (!chapter.classList.contains("is-open")) {
      nav.querySelector(".is-open")?.classList.remove("is-open");
      chapter.classList.add("is-open");
    }
    const group = current.closest("details");
    if (group) group.open = true;

    const list = chapter.querySelector(".pt-topics");
    if (!list) return;
    if (!list.contains(current)) {
      list.scrollTop = 0;
      return;
    }
    const item = current.getBoundingClientRect();
    const panel = list.getBoundingClientRect();
    if (item.top < panel.top || item.bottom > panel.bottom) {
      list.scrollTop += item.top - panel.top - panel.height / 2;
    }
  }
  window.addEventListener("hashchange", selectTopic);
  window.addEventListener("pageshow", selectTopic);
  selectTopic();
})();
