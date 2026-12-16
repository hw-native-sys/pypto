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
