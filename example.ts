// 학습 데모: 강의의 4개짜리 데이터셋으로 작은 다층 퍼셉트론(MLP)을 훈련시켜요.

import { Value } from "./engine";
import { MultiLayerPerceptron } from "./nn";

// 입력 3개 → 4 → 4 → 1, 은닉 레이어는 tanh (강의의 선택이고, 부드럽게 수렴해요).
const model = new MultiLayerPerceptron(3, [4, 4, 1], "tanh");
console.log(model.toString(), "| parameter count:", model.parameters().length);

const trainingInputs = [
  [2.0, 3.0, -1.0],
  [3.0, -1.0, 0.5],
  [0.5, 1.0, 1.0],
  [1.0, 1.0, -1.0],
];
const desiredOutputs = [1.0, -1.0, -1.0, 1.0];

const learningRate = 0.05;
for (let step = 0; step < 100; step++) {
  // forward pass: 각 학습 예제에 대한 예측.
  const predictions = trainingInputs.map((input) => model.forward(input) as Value);

  // 평균제곱오차(mean squared error) loss: 예측이 얼마나 틀렸는지를 숫자 하나로.
  let loss = new Value(0);
  for (let index = 0; index < desiredOutputs.length; index++) {
    loss = loss.add(predictions[index].subtract(desiredOutputs[index]).power(2));
  }

  // backward pass.
  model.zeroGradients();
  loss.backward();

  // 경사하강법(gradient descent) 업데이트: 각 parameter 를 기울기 반대 방향으로 살짝 밀어요.
  for (const parameter of model.parameters()) {
    parameter.data -= learningRate * parameter.gradient;
  }

  if (step % 10 === 0) console.log(`step ${step}  loss ${loss.data.toFixed(6)}`);
}

console.log(
  "final predictions:",
  trainingInputs.map((input) => (model.forward(input) as Value).data.toFixed(3))
);
