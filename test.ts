// 자동 미분 엔진의 정상 동작 확인 테스트예요.
// 실행: npm test

import assert from "node:assert";
import { Value } from "./engine";

// 1) 강의의 손 역전파 예제: L = ((a*b) + c) * f
//    검증된 값: L.data = -8, 그리고 a.grad=6, b.grad=-4, c.grad=-2, f.grad=4.
const a = new Value(2.0);
const b = new Value(-3.0);
const c = new Value(10.0);
const f = new Value(-2.0);
const e = a.multiply(b); // -6
const d = e.add(c); //  4
const L = d.multiply(f); // -8
L.backward();

assert.strictEqual(L.data, -8, "L.data 는 -8 이어야 함");
assert.strictEqual(a.gradient, 6, "a.gradient 는 6 이어야 함");
assert.strictEqual(b.gradient, -4, "b.gradient 는 -4 이어야 함");
assert.strictEqual(c.gradient, -2, "c.gradient 는 -2 이어야 함");
assert.strictEqual(f.gradient, 4, "f.gradient 는 4 이어야 함");
assert.strictEqual(d.gradient, -2, "d.gradient 는 -2 이어야 함");
assert.strictEqual(e.gradient, -2, "e.gradient 는 -2 이어야 함");
console.log("ok: 기울기가 강의의 손 역전파 값과 일치");

// 2) 기울기 검증(gradient check): tanh 의 해석적 기울기 vs 수치적 추정값.
const x = new Value(0.7);
const y = x.tanh();
y.backward();
const tinyStep = 1e-6;
const numericalGradient =
  (Math.tanh(0.7 + tinyStep) - Math.tanh(0.7 - tinyStep)) / (2 * tinyStep);
assert.ok(
  Math.abs(x.gradient - numericalGradient) < 1e-4,
  `tanh 기울기 ${x.gradient} 는 수치값 ${numericalGradient} 와 일치해야 함`
);
console.log(
  `ok: tanh 기울기 ${x.gradient.toFixed(6)} 가 수치값 ${numericalGradient.toFixed(6)} 와 일치`
);

// 3) 한 노드를 여러 번 쓰면 기울기를 누적(+=)해야 함: b = a + a 면 db/da = 2.
const node = new Value(3.0);
const doubled = node.add(node);
doubled.backward();
assert.strictEqual(node.gradient, 2, "재사용된 노드의 기울기는 2 로 누적되어야 함");
console.log("ok: 재사용 노드의 기울기가 올바르게 누적됨");

console.log("All tests passed.");
