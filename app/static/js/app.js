/* Application shell behaviours: navigation, clock, live FL status */

(function () {
  const sidebar = document.getElementById("sidebar");
  const overlay = document.getElementById("sidebarOverlay");
  const menuBtn = document.getElementById("menuBtn");

  function toggleSidebar(force) {
    if (!sidebar) return;
    const open = typeof force === "boolean" ? force : !sidebar.classList.contains("open");
    sidebar.classList.toggle("open", open);
    if (overlay) overlay.classList.toggle("show", open);
  }

  if (menuBtn) menuBtn.addEventListener("click", () => toggleSidebar());
  if (overlay) overlay.addEventListener("click", () => toggleSidebar(false));
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") toggleSidebar(false);
  });

  // Sidebar closes after navigating on small screens.
  document.querySelectorAll(".side-nav .nav-item").forEach((link) => {
    link.addEventListener("click", () => {
      if (window.innerWidth < 992) toggleSidebar(false);
    });
  });

  function tickClock() {
    const el = document.getElementById("liveClock");
    if (!el) return;
    const now = new Date();
    el.textContent = now.toISOString().slice(11, 19);
  }
  tickClock();
  setInterval(tickClock, 1000);

  const statusEl = document.getElementById("flStatus");
  const statusLabel = statusEl ? statusEl.querySelector(".label") : null;

  async function refreshFlStatus() {
    if (!statusEl || !statusLabel) return;
    try {
      const data = await API.get("/api/training/active");
      if (data.active) {
        statusEl.classList.add("is-running");
        const stage = (data.stage || "running").replaceAll("-", " ");
        statusLabel.textContent = `FL ${stage}`;
      } else {
        statusEl.classList.remove("is-running");
        statusLabel.textContent = "System online";
      }
    } catch (_) {
      statusEl.classList.remove("is-running");
      statusLabel.textContent = "API offline";
    }
  }

  refreshFlStatus();
  setInterval(refreshFlStatus, 6000);

  window.FED = { refreshFlStatus, toggleSidebar };
})();
