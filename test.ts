// Sanity checks for the autograd engine.
// Run with: npm test

import assert from "node:assert";
import { Value } from "./engine";

// 1) The lecture's manual-backprop example: L = ((a*b) + c) * f
//    Verified values: L.data = -8, and a.grad=6, b.grad=-4, c.grad=-2, f.grad=4.
const a = new Value(2.0);
const b = new Value(-3.0);
const c = new Value(10.0);
const f = new Value(-2.0);
const e = a.multiply(b); // -6
const d = e.add(c); //  4
const L = d.multiply(f); // -8
L.backward();

assert.strictEqual(L.data, -8, "L.data should be -8");
assert.strictEqual(a.gradient, 6, "a.gradient should be 6");
assert.strictEqual(b.gradient, -4, "b.gradient should be -4");
assert.strictEqual(c.gradient, -2, "c.gradient should be -2");
assert.strictEqual(f.gradient, 4, "f.gradient should be 4");
assert.strictEqual(d.gradient, -2, "d.gradient should be -2");
assert.strictEqual(e.gradient, -2, "e.gradient should be -2");
console.log("ok: gradients match the lecture's manual backprop");

// 2) Gradient check: analytical tanh gradient vs a numerical estimate.
const x = new Value(0.7);
const y = x.tanh();
y.backward();
const tinyStep = 1e-6;
const numericalGradient =
  (Math.tanh(0.7 + tinyStep) - Math.tanh(0.7 - tinyStep)) / (2 * tinyStep);
assert.ok(
  Math.abs(x.gradient - numericalGradient) < 1e-4,
  `tanh gradient ${x.gradient} should match numerical ${numericalGradient}`
);
console.log(
  `ok: tanh gradient ${x.gradient.toFixed(6)} matches numerical ${numericalGradient.toFixed(6)}`
);

// 3) A reused node must accumulate its gradient (+=, not =): b = a + a -> db/da = 2.
const node = new Value(3.0);
const doubled = node.add(node);
doubled.backward();
assert.strictEqual(node.gradient, 2, "reused node gradient should accumulate to 2");
console.log("ok: reused-node gradient accumulates correctly");

console.log("All tests passed.");
