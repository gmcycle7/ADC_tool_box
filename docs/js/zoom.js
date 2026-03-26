/**
 * Image Zoom / Lightbox for documentation figures.
 *
 * Features:
 *  - Click any .zoomable image to open the lightbox
 *  - Mouse-wheel zoom (step = 20 %)
 *  - Pan by dragging
 *  - Zoom-in / Zoom-out / Reset / Fit buttons
 *  - Keyboard: +/-/0 for zoom, Escape to close, arrow keys to pan
 *  - Touch: pinch-to-zoom and one-finger pan
 *  - Double-click to toggle 100 % vs fit
 *  - Zoom percentage indicator
 */

(function () {
  "use strict";

  /* ── State ─────────────────────────────────────────────── */
  let scale     = 1;
  let panX      = 0;
  let panY      = 0;
  let dragging   = false;
  let dragStartX = 0;
  let dragStartY = 0;
  let panStartX  = 0;
  let panStartY  = 0;
  let naturalW   = 0;
  let naturalH   = 0;

  const MIN_SCALE = 0.1;
  const MAX_SCALE = 20;
  const STEP      = 0.2;   // 20 % per wheel tick

  /* ── DOM ───────────────────────────────────────────────── */
  const overlay  = document.getElementById("zoom-overlay");
  const wrapper  = document.getElementById("zoom-img-wrapper");
  const img      = document.getElementById("zoom-img");
  const info     = document.getElementById("zoom-info");
  const btnIn    = document.getElementById("zoom-btn-in");
  const btnOut   = document.getElementById("zoom-btn-out");
  const btnReset = document.getElementById("zoom-btn-reset");
  const btnFit   = document.getElementById("zoom-btn-fit");
  const btnClose = document.getElementById("zoom-btn-close");

  if (!overlay) return;                  // safety – page has no lightbox markup

  /* ── Helpers ───────────────────────────────────────────── */
  function applyTransform() {
    wrapper.style.transform =
      `translate(${panX}px, ${panY}px) scale(${scale})`;
    info.textContent = `${Math.round(scale * 100)} %`;
  }

  function fitScale() {
    const vw = window.innerWidth  * 0.92;
    const vh = window.innerHeight * 0.88;
    return Math.min(vw / naturalW, vh / naturalH, 1);
  }

  function resetView() {
    scale = fitScale();
    panX = 0;
    panY = 0;
    applyTransform();
  }

  /* ── Open / Close ──────────────────────────────────────── */
  function openZoom(src) {
    img.src = src;
    overlay.classList.add("active");
    document.body.style.overflow = "hidden";

    img.onload = function () {
      naturalW = img.naturalWidth;
      naturalH = img.naturalHeight;
      resetView();
    };
    // If already cached
    if (img.complete && img.naturalWidth) {
      naturalW = img.naturalWidth;
      naturalH = img.naturalHeight;
      resetView();
    }
  }

  function closeZoom() {
    overlay.classList.remove("active");
    document.body.style.overflow = "";
  }

  /* ── Zoom around centre of viewport ────────────────────── */
  function zoomBy(delta, cx, cy) {
    if (cx === undefined) cx = window.innerWidth  / 2;
    if (cy === undefined) cy = window.innerHeight / 2;

    const prev = scale;
    scale = Math.min(MAX_SCALE, Math.max(MIN_SCALE, scale + delta));

    // Adjust pan so the point under the cursor stays fixed
    const factor = scale / prev;
    panX = cx - factor * (cx - panX);
    panY = cy - factor * (cy - panY);

    applyTransform();
  }

  /* ── Wheel ─────────────────────────────────────────────── */
  overlay.addEventListener("wheel", function (e) {
    e.preventDefault();
    const delta = e.deltaY < 0 ? scale * STEP : -scale * STEP;
    zoomBy(delta, e.clientX, e.clientY);
  }, { passive: false });

  /* ── Mouse drag ────────────────────────────────────────── */
  overlay.addEventListener("mousedown", function (e) {
    if (e.target.tagName === "BUTTON") return;
    dragging   = true;
    dragStartX = e.clientX;
    dragStartY = e.clientY;
    panStartX  = panX;
    panStartY  = panY;
    overlay.classList.add("dragging");
  });

  window.addEventListener("mousemove", function (e) {
    if (!dragging) return;
    panX = panStartX + (e.clientX - dragStartX);
    panY = panStartY + (e.clientY - dragStartY);
    applyTransform();
  });

  window.addEventListener("mouseup", function () {
    dragging = false;
    overlay.classList.remove("dragging");
  });

  /* ── Double-click: toggle 100 % vs fit ─────────────────── */
  overlay.addEventListener("dblclick", function (e) {
    if (e.target.tagName === "BUTTON") return;
    const fit = fitScale();
    if (Math.abs(scale - 1) < 0.05) {
      // Currently ~100 %, go to fit
      scale = fit; panX = 0; panY = 0;
    } else {
      // Go to 100 %, centre on click point
      const prev = scale;
      scale = 1;
      panX = e.clientX - (scale / prev) * (e.clientX - panX);
      panY = e.clientY - (scale / prev) * (e.clientY - panY);
    }
    applyTransform();
  });

  /* ── Touch: pinch + pan ────────────────────────────────── */
  let lastTouchDist = 0;
  let lastTouchCX   = 0;
  let lastTouchCY   = 0;

  overlay.addEventListener("touchstart", function (e) {
    if (e.touches.length === 1) {
      dragging   = true;
      dragStartX = e.touches[0].clientX;
      dragStartY = e.touches[0].clientY;
      panStartX  = panX;
      panStartY  = panY;
    } else if (e.touches.length === 2) {
      dragging = false;
      const dx = e.touches[0].clientX - e.touches[1].clientX;
      const dy = e.touches[0].clientY - e.touches[1].clientY;
      lastTouchDist = Math.hypot(dx, dy);
      lastTouchCX = (e.touches[0].clientX + e.touches[1].clientX) / 2;
      lastTouchCY = (e.touches[0].clientY + e.touches[1].clientY) / 2;
    }
  }, { passive: true });

  overlay.addEventListener("touchmove", function (e) {
    e.preventDefault();
    if (e.touches.length === 1 && dragging) {
      panX = panStartX + (e.touches[0].clientX - dragStartX);
      panY = panStartY + (e.touches[0].clientY - dragStartY);
      applyTransform();
    } else if (e.touches.length === 2) {
      const dx   = e.touches[0].clientX - e.touches[1].clientX;
      const dy   = e.touches[0].clientY - e.touches[1].clientY;
      const dist = Math.hypot(dx, dy);
      const cx   = (e.touches[0].clientX + e.touches[1].clientX) / 2;
      const cy   = (e.touches[0].clientY + e.touches[1].clientY) / 2;

      if (lastTouchDist > 0) {
        const delta = (dist / lastTouchDist - 1) * scale;
        zoomBy(delta, cx, cy);
      }
      lastTouchDist = dist;
      lastTouchCX   = cx;
      lastTouchCY   = cy;
    }
  }, { passive: false });

  overlay.addEventListener("touchend", function () {
    dragging = false;
    lastTouchDist = 0;
  });

  /* ── Keyboard ──────────────────────────────────────────── */
  document.addEventListener("keydown", function (e) {
    if (!overlay.classList.contains("active")) return;

    switch (e.key) {
      case "Escape":    closeZoom(); break;
      case "+": case "=": zoomBy(scale * STEP); break;
      case "-": case "_": zoomBy(-scale * STEP); break;
      case "0":           resetView(); break;
      case "ArrowUp":    panY += 60; applyTransform(); e.preventDefault(); break;
      case "ArrowDown":  panY -= 60; applyTransform(); e.preventDefault(); break;
      case "ArrowLeft":  panX += 60; applyTransform(); e.preventDefault(); break;
      case "ArrowRight": panX -= 60; applyTransform(); e.preventDefault(); break;
    }
  });

  /* ── Buttons ───────────────────────────────────────────── */
  btnIn.addEventListener("click",    function () { zoomBy(scale * STEP); });
  btnOut.addEventListener("click",   function () { zoomBy(-scale * STEP); });
  btnReset.addEventListener("click", function () { scale = 1; panX = 0; panY = 0; applyTransform(); });
  btnFit.addEventListener("click",   resetView);
  btnClose.addEventListener("click", closeZoom);

  // Click overlay background to close (but not on image or buttons)
  overlay.addEventListener("click", function (e) {
    if (e.target === overlay) closeZoom();
  });

  /* ── Bind all .zoomable images ─────────────────────────── */
  document.querySelectorAll("img.zoomable").forEach(function (el) {
    el.addEventListener("click", function () {
      openZoom(el.src);
    });
  });

})();
