// A tiny neural-net library on top of the Value engine.
// Ported from karpathy/micrograd. Names are spelled out (no abbreviations).

import { Value } from "./engine";

// Which activation function a neuron uses.
// "relu" and "tanh" squash the output; "linear" means no squashing.
export type Activation = "relu" | "tanh" | "linear";

/** A `Module` is anything that has trainable numbers (parameters). */
export abstract class Module {
  /** Reset every parameter's slope to 0 (do this before each backward pass). */
  zeroGradients(): void {
    for (const parameter of this.parameters()) parameter.gradient = 0;
  }
  abstract parameters(): Value[];
}

/**
 * A `Neuron` takes several inputs, gives each one a weight (how much it matters), adds
 * them up together with a bias (a baseline offset), and finally runs the total through
 * an activation function. The activation is what lets a network bend, not just draw
 * straight lines.
 */
export class Neuron extends Module {
  weights: Value[];
  bias: Value;
  activation: Activation;

  constructor(numberOfInputs: number, activation: Activation = "relu") {
    super();
    // Each weight starts as a random number between -1 and 1.
    this.weights = Array.from(
      { length: numberOfInputs },
      () => new Value(Math.random() * 2 - 1)
    );
    this.bias = new Value(0);
    this.activation = activation;
  }

  forward(inputs: (number | Value)[]): Value {
    // Weighted sum: (weight * input) added up, starting from the bias.
    let weightedSum = this.bias;
    for (let index = 0; index < this.weights.length; index++) {
      weightedSum = weightedSum.add(this.weights[index].multiply(inputs[index]));
    }
    // Then the activation (the original repo uses ReLU; the lecture uses tanh).
    if (this.activation === "relu") return weightedSum.relu();
    if (this.activation === "tanh") return weightedSum.tanh();
    return weightedSum; // "linear": no activation, return the sum as-is
  }

  parameters(): Value[] {
    return [...this.weights, this.bias];
  }

  toString(): string {
    return `Neuron(inputs=${this.weights.length}, activation=${this.activation})`;
  }
}

/** A `Layer` is simply several neurons side by side, all reading the same inputs. */
export class Layer extends Module {
  neurons: Neuron[];

  constructor(numberOfInputs: number, numberOfNeurons: number, activation: Activation = "relu") {
    super();
    this.neurons = Array.from(
      { length: numberOfNeurons },
      () => new Neuron(numberOfInputs, activation)
    );
  }

  forward(inputs: (number | Value)[]): Value[] {
    return this.neurons.map((neuron) => neuron.forward(inputs));
  }

  parameters(): Value[] {
    return this.neurons.flatMap((neuron) => neuron.parameters());
  }

  toString(): string {
    return `Layer of [${this.neurons.map((neuron) => neuron.toString()).join(", ")}]`;
  }
}

/**
 * A `MultiLayerPerceptron` (often shortened to "MLP") is layers stacked in a row: the
 * output of one layer becomes the input of the next. It is the simplest kind of neural
 * network. Hidden layers use `hiddenActivation`; the last (output) layer is linear,
 * matching the original repo.
 */
export class MultiLayerPerceptron extends Module {
  layers: Layer[];

  constructor(
    numberOfInputs: number,
    neuronsPerLayer: number[],
    hiddenActivation: Activation = "relu"
  ) {
    super();
    const layerSizes = [numberOfInputs, ...neuronsPerLayer];
    this.layers = neuronsPerLayer.map((_, layerIndex) => {
      const isOutputLayer = layerIndex === neuronsPerLayer.length - 1;
      return new Layer(
        layerSizes[layerIndex],
        layerSizes[layerIndex + 1],
        isOutputLayer ? "linear" : hiddenActivation
      );
    });
  }

  forward(inputs: (number | Value)[]): Value | Value[] {
    // After the first layer everything is a Value, so type the running value as Value[].
    let currentValues: Value[] = this.layers[0].forward(inputs);
    for (let layerIndex = 1; layerIndex < this.layers.length; layerIndex++) {
      currentValues = this.layers[layerIndex].forward(currentValues);
    }
    // Return a single Value when the final layer has just one neuron.
    return currentValues.length === 1 ? currentValues[0] : currentValues;
  }

  parameters(): Value[] {
    return this.layers.flatMap((layer) => layer.parameters());
  }

  toString(): string {
    return `MultiLayerPerceptron of [${this.layers.map((layer) => layer.toString()).join(", ")}]`;
  }
}
