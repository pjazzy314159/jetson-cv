/* ROI annotator front end (Phase 4.6C).
 *
 * Pure vanilla JS: no framework, no build step, no external requests.
 *
 * Coordinate rules:
 *  - all stored polygon vertices are normalized [0,1] against the ORIGINAL
 *    reference image dimensions reported by the backend;
 *  - screen <-> image conversion goes through the current view transform
 *    (scale + offset) only, so zoom/pan/CSS/DPR never leak into stored data;
 *  - the axis-aligned bounding box and the crop preview are always taken from
 *    the backend, which calls jetson_cv.runtime.cropping. Nothing here
 *    re-implements bounding boxes or cropping.
 */
(function () {
  "use strict";

  var META = window.ROI_METADATA || {};
  var Guard = window.RoiRequestGuard || { createGuard: null };
  if (typeof Guard.createGuard !== "function") {
    throw new Error("request_guard.js must be loaded before annotator.js");
  }

  var state = {
    image: null,
    width: META.width || 0,
    height: META.height || 0,
    scale: 1,
    offsetX: 0,
    offsetY: 0,
    slots: [],
    selectedId: null,
    draft: null,
    drag: null,
    pan: null,
    preview: null,
    previewError: null,
    problems: [],
    valid: null,
    cropGuard: Guard.createGuard(),
    validateGuard: Guard.createGuard()
  };

  var el = {};
  ["canvas", "canvasHost", "loading", "slotList", "slotEmpty", "slotCount",
   "selectedInfo", "renameInput", "btnRename", "btnDelete", "geometry",
   "cropImage", "cropMeta", "cropError", "validity", "problems",
   "btnNew", "btnFinish", "btnUndo", "btnCancel", "btnZoomIn", "btnZoomOut",
   "btnFit", "modeLabel", "btnValidate", "btnExport", "btnImport",
   "importFile", "importStatus", "cameraId", "filename", "resolution"
  ].forEach(function (id) { el[id] = document.getElementById(id); });

  var ctx = el.canvas.getContext("2d");

  /* ---------------------------------------------------------------- api */

  function postJson(url, body) {
    return fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body)
    }).then(function (res) {
      return res.json().catch(function () { return null; }).then(function (data) {
        if (!res.ok) {
          var err = new Error((data && data.error) || ("HTTP " + res.status));
          err.problems = (data && data.problems) || [];
          throw err;
        }
        return data;
      });
    });
  }

  function buildConfig() {
    return {
      schema_version: 1,
      camera_id: (el.cameraId.value || "").trim(),
      reference_frame: { width: state.width, height: state.height },
      coordinate_convention: "normalized_topleft_xy",
      slots: state.slots.map(function (slot) {
        return {
          slot_id: slot.slot_id,
          polygon: slot.polygon.map(function (p) {
            return [round6(p[0]), round6(p[1])];
          })
        };
      })
    };
  }

  function round6(v) { return Math.round(v * 1e6) / 1e6; }

  /* -------------------------------------------------------------- view */

  function resizeCanvas() {
    var dpr = window.devicePixelRatio || 1;
    var w = el.canvasHost.clientWidth;
    var h = el.canvasHost.clientHeight;
    el.canvas.width = Math.max(1, Math.round(w * dpr));
    el.canvas.height = Math.max(1, Math.round(h * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    render();
  }

  function fitView() {
    if (!state.image) { return; }
    var vw = el.canvasHost.clientWidth;
    var vh = el.canvasHost.clientHeight;
    var s = Math.min(vw / state.width, vh / state.height) * 0.96;
    state.scale = s;
    state.offsetX = (vw - state.width * s) / 2;
    state.offsetY = (vh - state.height * s) / 2;
    render();
  }

  function screenToImage(sx, sy) {
    return {
      x: (sx - state.offsetX) / state.scale,
      y: (sy - state.offsetY) / state.scale
    };
  }

  function toNorm(point) {
    return [
      clamp01(point.x / state.width),
      clamp01(point.y / state.height)
    ];
  }

  function clamp01(v) { return v < 0 ? 0 : (v > 1 ? 1 : v); }

  function toScreen(nx, ny) {
    return {
      x: nx * state.width * state.scale + state.offsetX,
      y: ny * state.height * state.scale + state.offsetY
    };
  }

  function pointer(e) {
    var r = el.canvas.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  }

  /* ------------------------------------------------------------ render */

  function render() {
    if (!state.image) { return; }
    var vw = el.canvasHost.clientWidth;
    var vh = el.canvasHost.clientHeight;
    ctx.clearRect(0, 0, vw, vh);

    ctx.imageSmoothingEnabled = state.scale < 1;
    ctx.drawImage(state.image, state.offsetX, state.offsetY,
                  state.width * state.scale, state.height * state.scale);

    // selected-slot axis-aligned bbox, supplied by the backend crop engine
    if (state.preview && state.preview.bbox) {
      var b = state.preview.bbox;
      ctx.save();
      ctx.strokeStyle = "#ffd166";
      ctx.setLineDash([6, 4]);
      ctx.lineWidth = 1.5;
      ctx.strokeRect(state.offsetX + b[0] * state.scale,
                     state.offsetY + b[1] * state.scale,
                     (b[2] - b[0]) * state.scale,
                     (b[3] - b[1]) * state.scale);
      ctx.restore();
    }

    state.slots.forEach(function (slot) {
      var selected = slot.slot_id === state.selectedId;
      drawPolygon(slot.polygon, selected);
      drawLabel(slot.polygon, slot.slot_id, selected);
    });

    if (state.draft) { drawDraft(); }
  }

  function drawPolygon(polygon, selected) {
    if (polygon.length < 2) { return; }
    ctx.save();
    ctx.beginPath();
    var p0 = toScreen(polygon[0][0], polygon[0][1]);
    ctx.moveTo(p0.x, p0.y);
    for (var i = 1; i < polygon.length; i++) {
      var p = toScreen(polygon[i][0], polygon[i][1]);
      ctx.lineTo(p.x, p.y);
    }
    if (polygon.length > 2) { ctx.closePath(); }
    ctx.lineWidth = selected ? 2.5 : 1.6;
    ctx.strokeStyle = selected ? "#4ea1ff" : "#8fd694";
    ctx.stroke();
    if (selected) {
      ctx.fillStyle = "rgba(78,161,255,0.14)";
      ctx.fill();
    }
    ctx.restore();

    if (selected) {
      polygon.forEach(function (pt) {
        var s = toScreen(pt[0], pt[1]);
        ctx.save();
        ctx.beginPath();
        ctx.arc(s.x, s.y, 4.5, 0, Math.PI * 2);
        ctx.fillStyle = "#ffd166";
        ctx.fill();
        ctx.strokeStyle = "#1a222b";
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.restore();
      });
    }
  }

  function drawLabel(polygon, text, selected) {
    var s = toScreen(polygon[0][0], polygon[0][1]);
    ctx.save();
    ctx.font = "12px Segoe UI, sans-serif";
    var w = ctx.measureText(text).width;
    ctx.fillStyle = selected ? "rgba(78,161,255,0.9)" : "rgba(17,22,28,0.75)";
    ctx.fillRect(s.x, s.y - 18, w + 10, 16);
    ctx.fillStyle = selected ? "#0b0f14" : "#e6edf3";
    ctx.fillText(text, s.x + 5, s.y - 6);
    ctx.restore();
  }

  function drawDraft() {
    var poly = state.draft;
    // A freshly started draft has no vertices yet: drawing it would dereference
    // poly[0] and throw before the first click is placed.
    if (!poly || !poly.length) { return; }
    ctx.save();
    ctx.beginPath();
    var p0 = toScreen(poly[0][0], poly[0][1]);
    ctx.moveTo(p0.x, p0.y);
    for (var i = 1; i < poly.length; i++) {
      var p = toScreen(poly[i][0], poly[i][1]);
      ctx.lineTo(p.x, p.y);
    }
    ctx.strokeStyle = "#ffd166";
    ctx.lineWidth = 2;
    ctx.stroke();
    poly.forEach(function (pt) {
      var s = toScreen(pt[0], pt[1]);
      ctx.beginPath();
      ctx.arc(s.x, s.y, 4, 0, Math.PI * 2);
      ctx.fillStyle = "#ffd166";
      ctx.fill();
    });
    if (state.draftCursor) {
      var c = toScreen(state.draftCursor[0], state.draftCursor[1]);
      ctx.beginPath();
      ctx.setLineDash([4, 4]);
      ctx.moveTo(p0.x, p0.y);
      ctx.lineTo(c.x, c.y);
      ctx.strokeStyle = "rgba(255,209,102,0.6)";
      ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.restore();
  }

  /* ----------------------------------------------------------- editing */

  function nextSlotId() {
    var used = {};
    state.slots.forEach(function (s) { used[s.slot_id] = true; });
    var n = 1;
    while (true) {
      var id = "S" + (n < 10 ? "0" + n : String(n));
      if (!used[id]) { return id; }
      n += 1;
    }
  }

  function selectedSlot() {
    for (var i = 0; i < state.slots.length; i++) {
      if (state.slots[i].slot_id === state.selectedId) { return state.slots[i]; }
    }
    return null;
  }

  function setDraftMode(on) {
    el.btnFinish.disabled = !on;
    el.btnUndo.disabled = !on || !(state.draft && state.draft.length);
    el.btnCancel.disabled = !on;
    el.modeLabel.textContent = "mode: " + (on ? "drawing" : "idle");
  }

  function startDraft() {
    state.draft = [];
    state.draftCursor = null;
    setDraftMode(true);
    render();
  }

  function cancelDraft() {
    state.draft = null;
    state.draftCursor = null;
    setDraftMode(false);
    render();
  }

  function finishDraft() {
    if (!state.draft || state.draft.length < 3) { return; }
    var id = nextSlotId();
    state.slots.push({ slot_id: id, polygon: state.draft.slice() });
    state.selectedId = id;
    cancelDraft();
    invalidateCrop();
    refresh();
  }

  function undoVertex() {
    if (!state.draft || !state.draft.length) { return; }
    state.draft.pop();
    setDraftMode(true);
    render();
  }

  function deleteSelected() {
    var slot = selectedSlot();
    if (!slot) { return; }
    if (!window.confirm("Delete slot " + slot.slot_id + "?")) { return; }
    state.slots = state.slots.filter(function (s) { return s.slot_id !== slot.slot_id; });
    state.selectedId = null;
    // Cancels any pending crop request and clears the stale crop/bbox.
    invalidateCrop();
    renderAll();
    // The configuration changed: re-validate so the status/slot count reflect
    // it (deleting the last slot makes the config invalid, not "valid").
    scheduleValidate();
  }

  function renameSelected() {
    var slot = selectedSlot();
    if (!slot) { return; }
    var proposed = (el.renameInput.value || "").trim();
    if (!proposed) { window.alert("Slot ID must not be empty."); return; }
    if (proposed !== slot.slot_id) {
      if (state.slots.some(function (s) { return s.slot_id === proposed; })) {
        window.alert("Slot ID '" + proposed + "' is already in use.");
        return;
      }
      slot.slot_id = proposed;
      state.selectedId = proposed;
      invalidateCrop();
    }
    refresh();
  }

  /* ------------------------------------------------------- interaction */

  function nearestVertex(sx, sy, slot) {
    if (!slot) { return -1; }
    var best = -1;
    var bestD = 10;
    slot.polygon.forEach(function (pt, i) {
      var s = toScreen(pt[0], pt[1]);
      var d = Math.hypot(s.x - sx, s.y - sy);
      if (d <= bestD) { bestD = d; best = i; }
    });
    return best;
  }

  function hitTestSlot(sx, sy) {
    var img = screenToImage(sx, sy);
    var nx = img.x / state.width;
    var ny = img.y / state.height;
    for (var i = state.slots.length - 1; i >= 0; i--) {
      if (pointInPolygon(nx, ny, state.slots[i].polygon)) { return state.slots[i]; }
    }
    return null;
  }

  function pointInPolygon(x, y, poly) {
    var inside = false;
    for (var i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      var xi = poly[i][0], yi = poly[i][1];
      var xj = poly[j][0], yj = poly[j][1];
      var intersect = ((yi > y) !== (yj > y)) &&
        (x < (xj - xi) * (y - yi) / ((yj - yi) || 1e-12) + xi);
      if (intersect) { inside = !inside; }
    }
    return inside;
  }

  function onPointerDown(e) {
    var p = pointer(e);
    if (e.button === 1 || e.button === 2) {
      state.pan = { x: p.x, y: p.y, ox: state.offsetX, oy: state.offsetY };
      e.preventDefault();
      return;
    }
    if (e.button !== 0) { return; }

    if (state.draft) {
      if (state.draft.length >= 3) {
        var first = toScreen(state.draft[0][0], state.draft[0][1]);
        if (Math.hypot(first.x - p.x, first.y - p.y) <= 10) { finishDraft(); return; }
      }
      var img = screenToImage(p.x, p.y);
      state.draft.push(toNorm(img));
      setDraftMode(true);
      render();
      return;
    }

    var slot = selectedSlot();
    var vIndex = nearestVertex(p.x, p.y, slot);
    if (vIndex >= 0) {
      // Editing geometry: the previous crop no longer describes this slot.
      invalidateCrop();
      state.drag = { slot: slot, index: vIndex };
      return;
    }

    var hit = hitTestSlot(p.x, p.y);
    if (hit) {
      selectSlot(hit.slot_id);
    } else {
      selectSlot(null);
    }
  }

  function onPointerMove(e) {
    var p = pointer(e);
    if (state.pan) {
      state.offsetX = state.pan.ox + (p.x - state.pan.x);
      state.offsetY = state.pan.oy + (p.y - state.pan.y);
      render();
      return;
    }
    if (state.drag) {
      var img = screenToImage(p.x, p.y);
      state.drag.slot.polygon[state.drag.index] = toNorm(img);
      render();
      return;
    }
    if (state.draft) {
      var di = screenToImage(p.x, p.y);
      state.draftCursor = toNorm(di);
      render();
    }
  }

  function onPointerUp() {
    if (state.pan) { state.pan = null; return; }
    if (state.drag) { state.drag = null; refresh(); }
  }

  function onWheel(e) {
    e.preventDefault();
    var p = pointer(e);
    var before = screenToImage(p.x, p.y);
    var factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    var next = state.scale * factor;
    if (next < 0.05 || next > 40) { return; }
    state.scale = next;
    state.offsetX = p.x - before.x * next;
    state.offsetY = p.y - before.y * next;
    render();
  }

  /* ------------------------------------------------------------ refresh */

  var validateTimer = null;
  var cropTimer = null;

  function refresh() {
    renderAll();
    scheduleValidate();
    scheduleCrop();
  }

  /* Snapshot used to decide whether an in-flight crop response is still
   * relevant: the exact slot plus the exact configuration that was sent. */
  function cropSnapshot(slot) {
    return JSON.stringify({
      slot_id: slot ? slot.slot_id : null,
      config: buildConfig()
    });
  }

  /* Stale every in-flight crop request AND drop the visible preview
   * immediately, so a crop for old geometry/selection is never shown.
   * Also cancels a debounced crop that has not fired yet. */
  function invalidateCrop() {
    invalidateCropRequests();
    cancelScheduledCrop();
    state.preview = null;
    state.previewError = null;
    renderAll();
  }

  /* Stale in-flight crop requests without discarding a still-valid preview
   * (used when only non-geometric configuration changes, e.g. camera ID). */
  function invalidateCropRequests() {
    state.cropGuard.invalidate();
  }

  function cancelScheduledCrop() {
    if (cropTimer) {
      clearTimeout(cropTimer);
      cropTimer = null;
    }
  }

  function scheduleValidate() {
    if (validateTimer) { clearTimeout(validateTimer); }
    validateTimer = setTimeout(runValidate, 220);
  }

  function scheduleCrop() {
    cancelScheduledCrop();
    cropTimer = setTimeout(function () {
      cropTimer = null;
      runCropPreview();
    }, 320);
  }

  function runValidate() {
    var config = buildConfig();
    var payload = JSON.stringify(config);
    var req = state.validateGuard.begin(payload);
    return postJson("/api/validate", { config: config })
      .then(function (data) {
        // Ignore obsolete successes: another request superseded us, or the
        // configuration has changed since this request was issued.
        if (!state.validateGuard.isCurrent(req, JSON.stringify(buildConfig()))) {
          return;
        }
        state.valid = true;
        state.problems = [];
        showValidity("valid · " + data.slot_count + " slot(s)", true);
      })
      .catch(function (err) {
        if (!state.validateGuard.isCurrent(req, JSON.stringify(buildConfig()))) {
          return;
        }
        state.valid = false;
        state.problems = err.problems || [err.message];
        showValidity("invalid", false, state.problems);
      });
  }

  function runCropPreview() {
    // Never request a crop from intermediate geometry while a vertex drag is
    // in progress; the release handler issues the request for final geometry.
    if (state.drag) {
      cancelScheduledCrop();
      return Promise.resolve();
    }
    var slot = selectedSlot();
    if (!slot) {
      invalidateCrop();
      return Promise.resolve();
    }
    var req = state.cropGuard.begin(cropSnapshot(slot));
    return postJson("/api/crop-preview", {
      config: buildConfig(),
      slot_id: slot.slot_id
    }).then(function (data) {
      var current = selectedSlot();
      // Obsolete success must not restore a deleted/deselected slot's crop.
      if (!state.cropGuard.isCurrent(req, cropSnapshot(current))) { return; }
      if (!current || current.slot_id !== data.slot_id) { return; }
      state.preview = data;
      state.previewError = null;
      renderAll();
    }).catch(function (err) {
      var current = selectedSlot();
      // Obsolete error must not clear a newer valid preview.
      if (!state.cropGuard.isCurrent(req, cropSnapshot(current))) { return; }
      if (!current) { return; }
      state.preview = null;
      state.previewError = err.message +
        (err.problems && err.problems.length ? " (" + err.problems.join("; ") + ")" : "");
      renderAll();
    });
  }

  function showValidity(text, ok, problems) {
    el.validity.textContent = text;
    el.validity.className = ok ? "ok" : "error";
    el.problems.innerHTML = "";
    (problems || []).forEach(function (p) {
      var li = document.createElement("li");
      li.textContent = p;
      el.problems.appendChild(li);
    });
  }

  /* --------------------------------------------------------------- ui */

  function selectSlot(id) {
    state.selectedId = id;
    invalidateCrop();
    if (id) { scheduleCrop(); }
  }

  function renderAll() {
    renderSlotList();
    renderSelected();
    renderCrop();
    render();
  }

  function renderSlotList() {
    el.slotList.innerHTML = "";
    el.slotCount.textContent = String(state.slots.length);
    el.slotEmpty.style.display = state.slots.length ? "none" : "block";
    state.slots.forEach(function (slot) {
      var li = document.createElement("li");
      if (slot.slot_id === state.selectedId) { li.className = "selected"; }
      var name = document.createElement("span");
      name.textContent = slot.slot_id;
      var verts = document.createElement("span");
      verts.className = "verts";
      verts.textContent = slot.polygon.length + " pts";
      li.appendChild(name);
      li.appendChild(verts);
      li.addEventListener("click", function () { selectSlot(slot.slot_id); });
      el.slotList.appendChild(li);
    });
  }

  function renderSelected() {
    var slot = selectedSlot();
    var has = !!slot;
    el.renameInput.disabled = !has;
    el.btnRename.disabled = !has;
    el.btnDelete.disabled = !has;
    el.selectedInfo.textContent = has ? slot.slot_id : "none selected";
    el.renameInput.value = has ? slot.slot_id : "";

    el.geometry.innerHTML = "";
    if (has) {
      addKv(el.geometry, "vertices", String(slot.polygon.length));
      if (state.preview) {
        addKv(el.geometry, "bbox px", state.preview.bbox.join(", "));
        addKv(el.geometry, "bbox size", state.preview.bbox_size.join(" × "));
      }
    }
  }

  function renderCrop() {
    el.cropMeta.innerHTML = "";
    if (state.previewError) {
      el.cropError.textContent = state.previewError;
      el.cropError.classList.remove("hidden");
      el.cropImage.removeAttribute("src");
      return;
    }
    el.cropError.classList.add("hidden");
    el.cropError.textContent = "";
    if (!state.preview) {
      el.cropImage.removeAttribute("src");
      return;
    }
    el.cropImage.src = state.preview.image;
    addKv(el.cropMeta, "slot", state.preview.slot_id);
    addKv(el.cropMeta, "crop px", state.preview.crop_size.join(" × "));
    addKv(el.cropMeta, "aspect", String(state.preview.crop_aspect));
    addKv(el.cropMeta, "max side", String(state.preview.max_crop_side));
  }

  function addKv(target, k, v) {
    var dt = document.createElement("dt");
    dt.textContent = k;
    var dd = document.createElement("dd");
    dd.textContent = v;
    target.appendChild(dt);
    target.appendChild(dd);
  }

  /* -------------------------------------------------------- import/export */

  function exportJson() {
    postJson("/api/export", { config: buildConfig() })
      .then(function (data) {
        var blob = new Blob([JSON.stringify(data.config, null, 2) + "\n"],
                            { type: "application/json" });
        var url = URL.createObjectURL(blob);
        var a = document.createElement("a");
        a.href = url;
        a.download = "roi_config.json";
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        // Revoking synchronously can cancel the download in Chromium, so the
        // object URL is released only after the browser has consumed it.
        setTimeout(function () { URL.revokeObjectURL(url); }, 20000);
        el.importStatus.textContent = "exported configuration";
      })
      .catch(function (err) {
        el.importStatus.textContent = "export refused: " + err.message;
        showValidity("invalid", false, err.problems || [err.message]);
      });
  }

  function importJson(file) {
    var reader = new FileReader();
    reader.onerror = function () {
      el.importStatus.textContent = "import failed: could not read the selected file";
    };
    reader.onload = function () {
      postJson("/api/import", { text: String(reader.result) })
        .then(function (data) {
          var cfg = data.config;
          state.slots = cfg.slots.map(function (s) {
            return { slot_id: s.slot_id, polygon: s.polygon.map(function (p) { return [p[0], p[1]]; }) };
          });
          el.cameraId.value = cfg.camera_id;
          state.selectedId = null;
          invalidateCrop();
          el.importStatus.textContent = "imported " + state.slots.length + " slot(s)";
          refresh();
        })
        .catch(function (err) {
          // Import failure must not destroy the current annotation state.
          el.importStatus.textContent = "import failed: " + err.message;
          showValidity("invalid", false, err.problems || [err.message]);
        });
    };
    reader.readAsText(file);
  }

  /* ------------------------------------------------------------- wiring */

  function bind() {
    window.addEventListener("resize", resizeCanvas);
    el.btnNew.addEventListener("click", startDraft);
    el.btnFinish.addEventListener("click", finishDraft);
    el.btnUndo.addEventListener("click", undoVertex);
    el.btnCancel.addEventListener("click", cancelDraft);
    el.btnZoomIn.addEventListener("click", function () { zoom(1.2); });
    el.btnZoomOut.addEventListener("click", function () { zoom(1 / 1.2); });
    el.btnFit.addEventListener("click", fitView);
    el.btnValidate.addEventListener("click", runValidate);
    el.btnExport.addEventListener("click", exportJson);
    el.btnImport.addEventListener("click", function () { el.importFile.click(); });
    el.btnRename.addEventListener("click", renameSelected);
    el.btnDelete.addEventListener("click", deleteSelected);
    el.importFile.addEventListener("change", function () {
      if (el.importFile.files && el.importFile.files[0]) {
        importJson(el.importFile.files[0]);
      }
      el.importFile.value = "";
    });
    el.cameraId.addEventListener("change", function () {
      // Configuration changed: drop in-flight crop/validation responses.
      invalidateCropRequests();
      refresh();
    });

    // Pointer movement is tracked at the window level so a vertex drag or a
    // pan keeps working after the pointer leaves the canvas. Coordinates stay
    // canvas-relative (the canvas rect is fixed), so the transform is intact.
    el.canvas.addEventListener("mousedown", onPointerDown);
    window.addEventListener("mousemove", onPointerMove);
    window.addEventListener("mouseup", onPointerUp);
    el.canvas.addEventListener("wheel", onWheel, { passive: false });
    el.canvas.addEventListener("contextmenu", function (e) { e.preventDefault(); });

    document.addEventListener("keydown", function (e) {
      if (e.target && /^(INPUT|TEXTAREA)$/.test(e.target.tagName)) { return; }
      if (e.key === "n" || e.key === "N") { startDraft(); }
      else if (e.key === "Enter" && state.draft) { finishDraft(); }
      else if (e.key === "Backspace" && state.draft) { e.preventDefault(); undoVertex(); }
      else if (e.key === "Escape") { if (state.draft) { cancelDraft(); } else { selectSlot(null); } }
    });
  }

  function zoom(factor) {
    var vw = el.canvasHost.clientWidth;
    var vh = el.canvasHost.clientHeight;
    var cx = vw / 2;
    var cy = vh / 2;
    var before = screenToImage(cx, cy);
    var next = state.scale * factor;
    if (next < 0.05 || next > 40) { return; }
    state.scale = next;
    state.offsetX = cx - before.x * next;
    state.offsetY = cy - before.y * next;
    render();
  }

  function boot() {
    bind();
    fetch("/api/frame")
      .then(function (r) { return r.json(); })
      .then(function (data) {
        state.width = data.width;
        state.height = data.height;
        el.filename.textContent = data.filename;
        el.resolution.textContent = data.width + " × " + data.height;
        var img = new Image();
        img.onload = function () {
          state.image = img;
          el.loading.classList.add("hidden");
          resizeCanvas();
          fitView();
          renderAll();
        };
        img.onerror = function () {
          el.loading.textContent = "failed to decode reference frame";
        };
        img.src = data.image;
      })
      .catch(function () {
        el.loading.textContent = "could not load reference frame";
      });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
