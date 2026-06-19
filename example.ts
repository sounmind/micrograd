// Training demo: a tiny multi-layer perceptron on the lecture's 4-example dataset.

import { Value } from "./engine";
import { MultiLayerPerceptron } from "./nn";

// 3 inputs -> 4 -> 4 -> 1, with tanh hidden layers (the lecture's choice; converges smoothly).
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
  // Forward pass: a prediction for every training example.
  const predictions = trainingInputs.map((input) => model.forward(input) as Value);

  // Mean-squared-error loss (how wrong the predictions are, as one number).
  let loss = new Value(0);
  for (let index = 0; index < desiredOutputs.length; index++) {
    loss = loss.add(predictions[index].subtract(desiredOutputs[index]).power(2));
  }

  // Backward pass.
  model.zeroGradients();
  loss.backward();

  // Gradient-descent update: nudge every parameter opposite its slope.
  for (const parameter of model.parameters()) {
    parameter.data -= learningRate * parameter.gradient;
  }

  if (step % 10 === 0) console.log(`step ${step}  loss ${loss.data.toFixed(6)}`);
}

console.log(
  "final predictions:",
  trainingInputs.map((input) => (model.forward(input) as Value).data.toFixed(3))
);
