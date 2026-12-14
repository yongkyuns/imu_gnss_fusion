// Keep walkthroughs still until the reader chooses to play them.
document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".demo-animation img[data-animation-src]").forEach((image) => {
    const caption = image.closest("figure").querySelector("figcaption");
    if (!caption) return;

    const poster = image.getAttribute("src");
    const animation = image.dataset.animationSrc;
    const button = document.createElement("button");
    button.type = "button";
    button.className = "animation-toggle";
    button.setAttribute("aria-pressed", "false");
    let playing = false;

    function setPlaying(next) {
      playing = next;
      image.src = playing ? animation : poster;
      button.textContent = playing ? "Stop animation" : "Play animation";
      button.setAttribute("aria-pressed", String(playing));
    }

    button.addEventListener("click", () => setPlaying(!playing));
    image.addEventListener("error", () => {
      if (playing) setPlaying(false);
    });
    const preference = window.matchMedia("(prefers-reduced-motion: reduce)");
    preference.addEventListener("change", () => {
      if (preference.matches) setPlaying(false);
    });
    setPlaying(false);
    caption.append(document.createTextNode(" "), button);
  });
});
