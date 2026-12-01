/* Request-generation guard for the ROI annotator (Phase 4.6C.1).
 *
 * Prevents stale asynchronous responses from overwriting current UI state.
 *
 * Usage in the browser:
 *     var guard = RoiRequestGuard.createGuard();
 *     var req = guard.begin("payload-snapshot");   // an in-flight request
 *     guard.isCurrent(req, currentPayloadSnapshot) // true only if still latest
 *     guard.invalidate();                          // forget everything in flight
 *
 * A response is applicable only when its token is still the newest token AND
 * the payload it was issued for still equals the caller's current payload.
 * `begin` and `invalidate` both advance the token, so an older in-flight
 * request can never be applied after any newer request or invalidation.
 *
 * Deliberately dependency-free and DOM-free so it can be unit tested with
 * plain Node (see tests/js/test_request_guard.js).
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.RoiRequestGuard = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  function createGuard() {
    var issued = 0;
    var latest = 0;

    return {
      /* Issue a new request token for `payload`; older requests go stale. */
      begin: function (payload) {
        issued += 1;
        latest = issued;
        return { token: issued, payload: payload };
      },

      /* Immediately stale every in-flight request (e.g. state changed). */
      invalidate: function () {
        issued += 1;
        latest = issued;
        return latest;
      },

      /* True only when `req` is the newest token and still relevant. */
      isCurrent: function (req, currentPayload) {
        if (!req || typeof req.token !== "number") {
          return false;
        }
        if (req.token !== latest) {
          return false;
        }
        if (arguments.length > 1 && req.payload !== currentPayload) {
          return false;
        }
        return true;
      },

      /* Current token (diagnostics/tests only). */
      token: function () {
        return latest;
      }
    };
  }

  return { createGuard: createGuard };
});
