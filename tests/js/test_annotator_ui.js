/* UI-state regression tests for the ROI annotator (Phase 4.6C.2).
 *
 * The real tools/roi_annotator/static/annotator.js runs against a minimal DOM
 * shim (tests/js/support/annotator_harness.js) with a fake clock, so debounced
 * behaviour is deterministic. No browser, no jsdom, no network.
 *
 * Run:  node tests/js/test_annotator_ui.js
 */
"use strict";

const assert = require("assert");
const { createHarness } = require("./support/annotator_harness.js");

let passed = 0;
const tests = [];

function test(name, fn) { tests.push({ name: name, fn: fn }); }

/* Helpers ------------------------------------------------------------- */

function drawSquare(h, x0, y0, x1, y1) {
  h.click("btnNew");
  h.canvasDown(x0, y0);
  h.canvasDown(x1, y0);
  h.canvasDown(x1, y1);
  h.canvasDown(x0, y1);
  h.click("btnFinish");
}

async function boot() {
  const h = createHarness();
  await h.settle();
  return h;
}

async function selectFirstSlot(h) {
  h.els.slotList.children[0].dispatch("click");
  await h.settle();
}

function countCrops(h) { return h.calls.crop.length; }

/* Tests --------------------------------------------------------------- */

test("deleting one slot of two keeps a valid config and refreshes validation",
  async function () {
    const h = await boot();
    drawSquare(h, 100, 100, 200, 200);
    drawSquare(h, 300, 100, 400, 200);
    h.runTimers();
    await h.settle();
    assert.deepStrictEqual(h.slotLabels(), ["S01", "S02"]);

    const validateCallsBefore = h.calls.validate.length;
    await selectFirstSlot(h);
    h.click("btnDelete");
    h.runTimers();
    await h.settle();

    assert.deepStrictEqual(h.slotLabels(), ["S02"]);
    assert.ok(h.calls.validate.length > validateCallsBefore,
      "deletion must schedule a new validation request");
    const last = h.calls.validate[h.calls.validate.length - 1];
    assert.strictEqual(last.slots, 1);
    assert.match(h.validityText(), /valid/);
    h.restore();
  });

test("deleting the final slot refreshes validation and reports invalid",
  async function () {
    const h = await boot();
    drawSquare(h, 100, 100, 200, 200);
    h.runTimers();
    await h.settle();
    assert.match(h.validityText(), /valid/);

    await selectFirstSlot(h);
    h.click("btnDelete");
    h.runTimers();
    await h.settle();

    assert.deepStrictEqual(h.slotLabels(), []);
    const last = h.calls.validate[h.calls.validate.length - 1];
    assert.strictEqual(last.slots, 0, "empty config must be re-validated");
    assert.ok(!/^valid/.test(h.validityText()),
      "status must not still claim valid after deleting the last slot");
    assert.ok(h.problemTexts().some(function (p) {
      return /at least one slot/.test(p);
    }), "the empty-config problem must be shown");
    assert.strictEqual(h.cropSrc(), "", "no crop for an empty selection");
    h.restore();
  });

test("a pending debounced crop is cancelled when a vertex drag starts",
  async function () {
    const h = await boot();
    drawSquare(h, 100, 100, 200, 200);
    h.runTimers();
    await h.settle();
    await selectFirstSlot(h);          // schedules a crop (320 ms debounce)
    assert.ok(h.pendingTimers() > 0, "a crop should be pending");

    const before = countCrops(h);
    h.canvasDown(100, 100);            // grab vertex 0 -> drag starts
    h.runTimers();                     // would have fired the crop
    await h.settle();

    assert.strictEqual(countCrops(h), before,
      "no crop request may be issued for intermediate drag geometry");
    assert.strictEqual(h.cropSrc(), "", "the old crop must be cleared");
    h.windowUp();
    h.restore();
  });

test("no crop is requested while the pointer stays pressed during a drag",
  async function () {
    const h = await boot();
    drawSquare(h, 100, 100, 200, 200);
    h.runTimers();
    await h.settle();
    await selectFirstSlot(h);
    h.runTimers();
    await h.settle();

    const before = countCrops(h);
    h.canvasDown(100, 100);
    h.windowMove(120, 120);            // pause, then keep moving
    h.runTimers();
    await h.settle();
    h.windowMove(150, 140);
    h.runTimers();
    await h.settle();

    assert.strictEqual(countCrops(h), before,
      "dragging must never trigger a crop request");
    assert.strictEqual(h.cropSrc(), "", "no intermediate crop may be shown");
    h.windowUp();
    h.restore();
  });

test("pointer release requests exactly one crop for the final geometry",
  async function () {
    const h = await boot();
    drawSquare(h, 100, 100, 200, 200);
    h.runTimers();
    await h.settle();
    await selectFirstSlot(h);
    h.runTimers();
    await h.settle();

    const before = countCrops(h);
    h.canvasDown(100, 100);
    h.windowMove(140, 130);
    h.windowMove(150, 140);
    h.windowUp();
    h.runTimers();
    await h.settle();

    assert.strictEqual(countCrops(h), before + 1,
      "release must schedule exactly one replacement crop");
    const sent = h.calls.crop[h.calls.crop.length - 1];
    const polygon = sent.config.slots[0].polygon;
    // Vertex 0 was dragged to image (150,140) -> normalized ~0.2344/0.2917.
    assert.ok(Math.abs(polygon[0][0] - 150 / 640) < 0.01,
      "the request must carry the final vertex position");
    assert.ok(Math.abs(polygon[0][1] - 140 / 480) < 0.01);
    assert.ok(/CROP-S01/.test(h.cropSrc()), "final crop is displayed");
    h.restore();
  });

test("panning does not invalidate a valid crop", async function () {
  const h = await boot();
  drawSquare(h, 100, 100, 200, 200);
  h.runTimers();
  await h.settle();
  await selectFirstSlot(h);
  h.runTimers();
  await h.settle();
  const shown = h.cropSrc();
  assert.ok(/CROP-S01/.test(shown));

  const before = countCrops(h);
  h.canvasDown(400, 400, 2);         // right-button pan
  h.windowMove(450, 430);
  h.windowUp();
  h.runTimers();
  await h.settle();

  assert.strictEqual(h.cropSrc(), shown, "panning must keep the crop");
  assert.strictEqual(countCrops(h), before,
    "panning must not request a new crop");
  h.restore();
});

test("validation status reflects the newest configuration only", async function () {
  const h = await boot();
  drawSquare(h, 100, 100, 200, 200);
  h.runTimers();
  await h.settle();
  assert.match(h.validityText(), /valid · 1 slot/);

  drawSquare(h, 300, 100, 400, 200);
  h.runTimers();
  await h.settle();
  assert.match(h.validityText(), /valid · 2 slot/);
  h.restore();
});

test("deleting the selected slot clears its crop immediately", async function () {
  const h = await boot();
  drawSquare(h, 100, 100, 200, 200);
  h.runTimers();
  await h.settle();
  await selectFirstSlot(h);
  h.runTimers();
  await h.settle();
  assert.ok(/CROP-S01/.test(h.cropSrc()));

  h.click("btnDelete");
  assert.strictEqual(h.cropSrc(), "",
    "the deleted slot's crop must not remain visible");
  h.runTimers();
  await h.settle();
  assert.strictEqual(h.cropSrc(), "",
    "a stale response must not repopulate the deleted slot's crop");
  h.restore();
});

/* Runner -------------------------------------------------------------- */

(async function main() {
  for (const item of tests) {
    await item.fn();
    passed += 1;
    process.stdout.write("ok - " + item.name + "\n");
  }
  process.stdout.write("\n" + passed + " annotator UI tests passed\n");
})().catch(function (err) {
  process.stderr.write("FAIL: " + (err && err.stack ? err.stack : err) + "\n");
  process.exit(1);
});
