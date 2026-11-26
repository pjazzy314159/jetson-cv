/* Regression tests for the ROI annotator stale-response guard.
 *
 * Run with:  node tests/js/test_request_guard.js
 * No dependencies, no build step, no browser required.
 */
"use strict";

const assert = require("assert");
const path = require("path");

const guardModule = require(
  path.join(__dirname, "..", "..", "tools", "roi_annotator", "static", "request_guard.js")
);
const createGuard = guardModule.createGuard;

let passed = 0;

function test(name, fn) {
  fn();
  passed += 1;
  process.stdout.write("ok - " + name + "\n");
}

test("a fresh request is current for its own payload", function () {
  const g = createGuard();
  const req = g.begin("A");
  assert.strictEqual(g.isCurrent(req, "A"), true);
});

test("an older success is obsolete once a newer request is issued", function () {
  const g = createGuard();
  const first = g.begin("A");
  const second = g.begin("B");
  assert.strictEqual(g.isCurrent(first, "B"), false);
  assert.strictEqual(g.isCurrent(second, "B"), true);
});

test("an older error is obsolete and cannot clear a newer preview", function () {
  const g = createGuard();
  const first = g.begin("slot-1");
  const second = g.begin("slot-2");
  // response for `first` arrives late
  assert.strictEqual(g.isCurrent(first, "slot-2"), false);
  // the newer preview stands
  assert.strictEqual(g.isCurrent(second, "slot-2"), true);
});

test("a response for different geometry is rejected even when newest", function () {
  const g = createGuard();
  const req = g.begin(JSON.stringify({ slot_id: "S01", config: "v1" }));
  const edited = JSON.stringify({ slot_id: "S01", config: "v2" });
  assert.strictEqual(g.isCurrent(req, edited), false);
});

test("invalidate makes every in-flight request obsolete immediately", function () {
  const g = createGuard();
  const inflight = g.begin("A");
  g.invalidate();
  assert.strictEqual(g.isCurrent(inflight, "A"), false);
});

test("invalidate cannot be undone by a later matching payload", function () {
  const g = createGuard();
  const inflight = g.begin("A");
  g.invalidate();
  // A brand new request is required to become current again.
  assert.strictEqual(g.isCurrent(inflight, "A"), false);
  const fresh = g.begin("A");
  assert.strictEqual(g.isCurrent(fresh, "A"), true);
});

test("a deleted slot's response cannot be applied", function () {
  const g = createGuard();
  const req = g.begin(JSON.stringify({ slot_id: "S01", config: "c" }));
  g.invalidate(); // selection cleared by deletion
  const nowSelected = JSON.stringify({ slot_id: null, config: "c" });
  assert.strictEqual(g.isCurrent(req, nowSelected), false);
});

test("tokens increase monotonically across begin and invalidate", function () {
  const g = createGuard();
  const t0 = g.token();
  const r1 = g.begin("A");
  const t1 = g.token();
  g.invalidate();
  const t2 = g.token();
  const r2 = g.begin("A");
  assert.ok(t1 > t0 && t2 > t1 && r2.token > t2);
  assert.strictEqual(r1.token, t1);
});

test("malformed requests are never current", function () {
  const g = createGuard();
  g.begin("A");
  assert.strictEqual(g.isCurrent(null, "A"), false);
  assert.strictEqual(g.isCurrent({}, "A"), false);
  assert.strictEqual(g.isCurrent({ token: "1", payload: "A" }, "A"), false);
});

test("two independent guards do not interfere", function () {
  const crop = createGuard();
  const validate = createGuard();
  const cropReq = crop.begin("c");
  const valReq = validate.begin("v");
  validate.invalidate();
  assert.strictEqual(crop.isCurrent(cropReq, "c"), true);
  assert.strictEqual(validate.isCurrent(valReq, "v"), false);
});

process.stdout.write("\n" + passed + " request-guard tests passed\n");
