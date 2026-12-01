/* Minimal DOM/fetch shim for exercising the real annotator.js in Node.
 *
 * Dependency-free on purpose: no jsdom, no browser, no build step. It provides
 * only the surface that tools/roi_annotator/static/annotator.js touches, plus
 * a fake clock so the 220 ms / 320 ms debounces are deterministic.
 *
 * The module never modifies the tool: it loads the same script files the
 * browser loads, in the same order (request_guard.js, then annotator.js).
 */
"use strict";

const fs = require("fs");
const path = require("path");
const vm = require("vm");

const TOOL_STATIC = path.join(__dirname, "..", "..", "..", "tools", "roi_annotator", "static");

const IDS = [
  "canvas", "canvasHost", "loading", "slotList", "slotEmpty", "slotCount",
  "selectedInfo", "renameInput", "btnRename", "btnDelete", "geometry",
  "cropImage", "cropMeta", "cropError", "validity", "problems",
  "btnNew", "btnFinish", "btnUndo", "btnCancel", "btnZoomIn", "btnZoomOut",
  "btnFit", "modeLabel", "btnValidate", "btnExport", "btnImport",
  "importFile", "importStatus", "cameraId", "filename", "resolution"
];

const FRAME_W = 640;
const FRAME_H = 480;
const VIEW_W = 800;
const VIEW_H = 600;

function makeClassList(el) {
  const set = new Set();
  return {
    add: function (c) { set.add(c); },
    remove: function (c) { set.delete(c); },
    contains: function (c) { return set.has(c); }
  };
}

function makeElement(id, tagName) {
  const el = {
    id: id || "",
    tagName: (tagName || "div").toUpperCase(),
    listeners: {},
    children: [],
    style: {},
    textContent: "",
    innerHTML: "",
    value: "",
    className: "",
    disabled: false,
    files: null,
    attrs: {},
    addEventListener: function (type, fn) {
      (el.listeners[type] = el.listeners[type] || []).push(fn);
    },
    dispatch: function (type, event) {
      (el.listeners[type] || []).forEach(function (fn) { fn(event || {}); });
    },
    appendChild: function (child) { el.children.push(child); return child; },
    removeChild: function (child) {
      el.children = el.children.filter(function (c) { return c !== child; });
      return child;
    },
    setAttribute: function (k, v) { el.attrs[k] = v; if (k === "src") el.src = v; },
    removeAttribute: function (k) { delete el.attrs[k]; if (k === "src") delete el.src; },
    click: function () { el.dispatch("click"); },
    focus: function () {},
    getBoundingClientRect: function () {
      return { left: 0, top: 0, width: VIEW_W, height: VIEW_H,
               right: VIEW_W, bottom: VIEW_H };
    }
  };
  el.classList = makeClassList(el);
  // clear innerHTML must also clear children, as in the DOM
  let innerHTMLStore = "";
  Object.defineProperty(el, "innerHTML", {
    get: function () { return innerHTMLStore; },
    set: function (v) { innerHTMLStore = v; if (v === "") { el.children = []; } }
  });
  return el;
}

function makeCanvasContext() {
  const noop = function () {};
  return {
    setTransform: noop, clearRect: noop, drawImage: noop, save: noop,
    restore: noop, beginPath: noop, moveTo: noop, lineTo: noop,
    closePath: noop, stroke: noop, fill: noop, arc: noop, fillRect: noop,
    fillText: noop, strokeRect: noop, setLineDash: noop,
    measureText: function (t) { return { width: String(t).length * 6 }; },
    imageSmoothingEnabled: true
  };
}

function createHarness(options) {
  const opts = options || {};
  const timers = [];
  let timerId = 1;

  const setTimeoutFake = function (fn, ms) {
    const entry = { id: timerId++, fn: fn, ms: ms };
    timers.push(entry);
    return entry.id;
  };
  const clearTimeoutFake = function (id) {
    for (let i = 0; i < timers.length; i++) {
      if (timers[i].id === id) { timers.splice(i, 1); return; }
    }
  };

  const els = {};
  IDS.forEach(function (id) { els[id] = makeElement(id); });
  els.canvas.getContext = function () { return makeCanvasContext(); };
  els.canvasHost.clientWidth = VIEW_W;
  els.canvasHost.clientHeight = VIEW_H;

  const calls = { crop: [], validate: [], export: [], other: [] };
  let slotCountInFlight = 0;

  function jsonResponse(status, body) {
    return Promise.resolve({
      ok: status >= 200 && status < 300,
      status: status,
      json: function () { return Promise.resolve(body); }
    });
  }

  function fakeFetch(url, init) {
    const body = init && init.body ? JSON.parse(init.body) : {};
    if (url === "/api/frame") {
      return jsonResponse(200, {
        filename: "reference.png", width: FRAME_W, height: FRAME_H,
        image: "data:image/png;base64,FRAME"
      });
    }
    if (url === "/api/crop-preview") {
      calls.crop.push({ slot_id: body.slot_id, config: body.config });
      return jsonResponse(200, {
        slot_id: body.slot_id,
        bbox: [10, 10, 110, 110],
        bbox_size: [100, 100],
        crop_size: [150, 150],
        crop_aspect: 1.0,
        max_crop_side: 150,
        pipeline: "jetson_cv.runtime.cropping.roi_to_classifier_crop",
        image: "data:image/png;base64,CROP-" + body.slot_id
      });
    }
    if (url === "/api/validate") {
      const slots = (body.config && body.config.slots) || [];
      calls.validate.push({ slots: slots.length, config: body.config });
      if (!slots.length) {
        return jsonResponse(400, {
          error: "ROI configuration is invalid",
          problems: ["config: slots must contain at least one slot"]
        });
      }
      return jsonResponse(200, {
        valid: true,
        slot_count: slots.length,
        slot_ids: slots.map(function (s) { return s.slot_id; })
      });
    }
    if (url === "/api/export") {
      calls.export.push(body);
      return jsonResponse(200, { valid: true, config: body.config });
    }
    calls.other.push(url);
    return jsonResponse(404, { error: "unknown endpoint" });
  }

  class FakeImage {
    constructor() { this.onload = null; this.onerror = null; }
    set src(value) {
      this._src = value;
      const self = this;
      Promise.resolve().then(function () { if (self.onload) { self.onload(); } });
    }
    get src() { return this._src; }
  }

  const windowListeners = {};
  const fakeWindow = {
    ROI_METADATA: { width: FRAME_W, height: FRAME_H },
    devicePixelRatio: 1,
    addEventListener: function (type, fn) {
      (windowListeners[type] = windowListeners[type] || []).push(fn);
    },
    confirm: function () { return opts.confirm === undefined ? true : opts.confirm; },
    alert: function () {}
  };

  const documentListeners = {};
  const fakeDocument = {
    readyState: "complete",
    body: makeElement("body", "body"),
    getElementById: function (id) { return els[id] || null; },
    createElement: function (tag) { return makeElement("", tag); },
    addEventListener: function (type, fn) {
      (documentListeners[type] = documentListeners[type] || []).push(fn);
    }
  };

  const previous = {
    window: global.window, self: global.self, document: global.document,
    fetch: global.fetch, Image: global.Image,
    setTimeout: global.setTimeout, clearTimeout: global.clearTimeout
  };

  global.window = fakeWindow;
  global.self = fakeWindow;
  global.document = fakeDocument;
  global.fetch = fakeFetch;
  global.Image = FakeImage;
  global.setTimeout = setTimeoutFake;
  global.clearTimeout = clearTimeoutFake;

  function load(file) {
    const source = fs.readFileSync(path.join(TOOL_STATIC, file), "utf8");
    vm.runInThisContext(source, { filename: file });
  }
  load("request_guard.js");
  load("annotator.js");

  function restore() {
    Object.keys(previous).forEach(function (key) {
      if (previous[key] === undefined) { delete global[key]; }
      else { global[key] = previous[key]; }
    });
  }

  async function settle(rounds) {
    const n = rounds || 8;
    for (let i = 0; i < n; i++) {
      await new Promise(function (resolve) { setImmediate(resolve); });
    }
  }

  function runTimers() {
    let guard = 0;
    while (timers.length && guard < 20) {
      const due = timers.splice(0, timers.length);
      due.forEach(function (entry) { entry.fn(); });
      guard += 1;
    }
  }

  function pendingTimers() { return timers.length; }

  // Image-pixel -> client-pixel, using the fit view (1.2x, offset 16/12).
  function toClient(imgX, imgY) {
    return { clientX: 16 + 1.2 * imgX, clientY: 12 + 1.2 * imgY };
  }

  function canvasDown(imgX, imgY, button) {
    const e = toClient(imgX, imgY);
    e.button = button === undefined ? 0 : button;
    e.preventDefault = function () {};
    els.canvas.dispatch("mousedown", e);
  }

  function windowMove(imgX, imgY) {
    const e = toClient(imgX, imgY);
    (windowListeners.mousemove || []).forEach(function (fn) { fn(e); });
  }

  function windowUp() {
    (windowListeners.mouseup || []).forEach(function (fn) { fn({}); });
  }

  function click(id) { els[id].dispatch("click"); }

  function slotLabels() {
    return els.slotList.children.map(function (li) {
      return li.children.length ? li.children[0].textContent : "";
    });
  }

  return {
    els: els,
    calls: calls,
    windowListeners: windowListeners,
    settle: settle,
    runTimers: runTimers,
    pendingTimers: pendingTimers,
    canvasDown: canvasDown,
    windowMove: windowMove,
    windowUp: windowUp,
    click: click,
    slotLabels: slotLabels,
    cropSrc: function () { return els.cropImage.src || ""; },
    validityText: function () { return els.validity.textContent; },
    problemTexts: function () {
      return els.problems.children.map(function (li) { return li.textContent; });
    },
    cropMetaText: function () {
      return els.cropMeta.children.map(function (c) { return c.textContent; }).join("|");
    },
    restore: restore
  };
}

module.exports = { createHarness: createHarness, FRAME_W: FRAME_W, FRAME_H: FRAME_H };
