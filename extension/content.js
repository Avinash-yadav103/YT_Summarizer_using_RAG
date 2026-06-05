/**
 * Content script - injected into YouTube watch pages.
 *
 * Adds a small "Ask YT" button next to the Subscribe button that
 * opens the extension popup. The popup itself does the heavy lifting.
 */

(function () {
  "use strict";

  function injectButton() {
    if (document.getElementById("yt-rag-btn")) return;

    const btn = document.createElement("button");
    btn.id = "yt-rag-btn";
    btn.textContent = "YT RAG";
    btn.title = "Open YT RAG Summarizer";
    btn.addEventListener("click", () => {
      // The popup is opened from the toolbar; this button is just a hint.
      // We just visually indicate that the user should click the extension icon.
      btn.textContent = "Click the extension icon!";
      setTimeout(() => (btn.textContent = "YT RAG"), 2000);
    });

    // Try to find a good place to inject (next to like / share buttons).
    const actions = document.querySelector("#actions-inner") ||
                    document.querySelector("ytd-menu-renderer #top-level-buttons") ||
                    document.querySelector("#info #menu-container");
    if (actions) {
      const wrapper = document.createElement("div");
      wrapper.id = "yt-rag-btn-wrapper";
      wrapper.style.display = "inline-block";
      wrapper.style.marginLeft = "8px";
      wrapper.appendChild(btn);
      actions.prepend(wrapper);
    }
  }

  // Watch for SPA navigation on YouTube
  const observer = new MutationObserver(() => injectButton());
  observer.observe(document.body, { childList: true, subtree: true });
  injectButton();
})();
