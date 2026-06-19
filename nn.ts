// Value 엔진 위에 올린 작은 신경망 라이브러리예요.
// karpathy/micrograd 를 옮긴 거고, 이름은 줄임말 없이 풀어 썼어요.

import { Value } from "./engine";

// 뉴런이 어떤 활성화 함수를 쓰는지.
// "relu" 와 "tanh" 는 출력을 눌러 담고, "linear" 는 누르지 않고 그대로 둬요.
export type Activation = "relu" | "tanh" | "linear";

/** `Module` 은 학습으로 조정되는 숫자(parameters)를 가진 모든 것이에요. */
export abstract class Module {
  /** 모든 parameter 의 기울기를 0 으로 리셋해요 (매 backward 전에 해줘요). */
  zeroGradients(): void {
    for (const parameter of this.parameters()) parameter.gradient = 0;
  }
  abstract parameters(): Value[];
}

/**
 * `Neuron`(뉴런)은 입력 여러 개를 받아서, 각 입력에 weight(가중치, 얼마나 중요한지)를 곱하고,
 * bias(편향, 기본 보정값)와 함께 모두 더한 다음, 그 합을 활성화 함수에 통과시켜요. 활성화 함수가
 * 바로 신경망이 직선이 아니라 곡선을 배우게 해주는 부분이에요.
 */
export class Neuron extends Module {
  weights: Value[];
  bias: Value;
  activation: Activation;

  constructor(numberOfInputs: number, activation: Activation = "relu") {
    super();
    // 각 weight 는 -1 과 1 사이의 무작위 숫자로 시작해요.
    this.weights = Array.from(
      { length: numberOfInputs },
      () => new Value(Math.random() * 2 - 1)
    );
    this.bias = new Value(0);
    this.activation = activation;
  }

  forward(inputs: (number | Value)[]): Value {
    // 가중합: (weight * input) 을 모두 더하는데, bias 에서 시작해요.
    let weightedSum = this.bias;
    for (let index = 0; index < this.weights.length; index++) {
      weightedSum = weightedSum.add(this.weights[index].multiply(inputs[index]));
    }
    // 그다음 활성화 함수 (원본 repo 는 ReLU, 강의는 tanh 를 써요).
    if (this.activation === "relu") return weightedSum.relu();
    if (this.activation === "tanh") return weightedSum.tanh();
    return weightedSum; // "linear": 활성화 없이 합을 그대로 반환
  }

  parameters(): Value[] {
    return [...this.weights, this.bias];
  }

  toString(): string {
    return `Neuron(inputs=${this.weights.length}, activation=${this.activation})`;
  }
}

/** `Layer`(레이어)는 같은 입력을 받는 뉴런 여러 개를 나란히 둔 거예요. */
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
 * `MultiLayerPerceptron`(다층 퍼셉트론, 흔히 "MLP" 라고 줄여 불러요)은 레이어를 한 줄로 쌓은
 * 거예요. 한 레이어의 출력이 다음 레이어의 입력이 돼요. 가장 기본적인 신경망이에요. 은닉 레이어는
 * `hiddenActivation` 을 쓰고, 마지막(출력) 레이어는 활성화 없는 linear 예요 (원본 repo 와 동일).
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
    // 첫 레이어를 지나면 전부 Value 라서, 흐르는 값을 Value[] 로 타입을 좁혀요.
    let currentValues: Value[] = this.layers[0].forward(inputs);
    for (let layerIndex = 1; layerIndex < this.layers.length; layerIndex++) {
      currentValues = this.layers[layerIndex].forward(currentValues);
    }
    // 마지막 레이어에 뉴런이 하나뿐이면 Value 하나로 풀어서 반환해요.
    return currentValues.length === 1 ? currentValues[0] : currentValues;
  }

  parameters(): Value[] {
    return this.layers.flatMap((layer) => layer.parameters());
  }

  toString(): string {
    return `MultiLayerPerceptron of [${this.layers.map((layer) => layer.toString()).join(", ")}]`;
  }
}
