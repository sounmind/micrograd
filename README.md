# micrograd (TypeScript)

A TypeScript version of **micrograd**: a tiny scalar-valued autograd engine and a small
neural-net library built on top of it.

> **Original:** this is a port of Andrej Karpathy's Python **micrograd** —
> <https://github.com/karpathy/micrograd>. The Python source lives there; this repo
> holds the TypeScript version.

## How it differs from the Python original

- **No operator overloading.** Python writes `a + b`, `a * b`; TypeScript cannot overload
  operators, so this port uses explicit methods: `a.add(b)`, `a.multiply(b)`, `a.power(2)`,
  `a.subtract(b)`, `a.divide(b)`, `a.negate()`.
- **Spelled-out names (no abbreviations).** `gradient` not `grad`, `numberOfInputs` not
  `nin`, `weights` not `w`, `MultiLayerPerceptron` not `MLP`. (Standard names like `ReLU`
  and `tanh` are kept, with a plain-English comment above each method.)
- **Activation.** Neurons default to **ReLU** (the original's choice; an MLP's output
  layer is linear). Choose per model: `new MultiLayerPerceptron(3, [4, 4, 1], "tanh")`.

## Run

```
npm install
npm test        # checks gradients against the lecture's verified values
npm run example # trains a tiny MLP on a 4-example dataset
```

## Files

- `engine.ts` — the `Value` autograd class (forward graph + `backward()`).
- `nn.ts` — `Neuron`, `Layer`, `MultiLayerPerceptron`.
- `example.ts` — training demo.
- `test.ts` — gradient sanity checks.
