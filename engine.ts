/**
 * A `Value` holds one number AND remembers how it was made, so the program can later
 * work out how to nudge the inputs to get a better result. That "work out the slopes
 * for us" part is called automatic differentiation (autograd).
 *
 * Ported from karpathy/micrograd (Python). Python can write `a + b`; TypeScript has no
 * operator overloading, so we use methods like `a.add(b)`, `a.multiply(b)`.
 */
export class Value {
  /** The plain number this node holds. */
  data: number;

  /**
   * The gradient (slope): how much the final result changes when you nudge this number
   * a tiny bit. PyTorch and the lecture call this `.grad`. It starts at 0.
   */
  gradient = 0;

  // Internal autograd-graph bookkeeping.
  private propagateGradient: () => void = () => {};
  private previousNodes: Set<Value>;
  private operation: string;

  constructor(data: number, children: Value[] = [], operation = "") {
    this.data = data;
    this.previousNodes = new Set(children);
    this.operation = operation;
  }

  private static toValue(other: number | Value): Value {
    return other instanceof Value ? other : new Value(other);
  }

  /**
   * Add two values (this + other).
   * Backward rule: a "+" node just passes the slope straight back to both inputs,
   * unchanged. Nudge either input a little and the sum moves by the same little.
   */
  add(other: number | Value): Value {
    const otherValue = Value.toValue(other);
    const output = new Value(this.data + otherValue.data, [this, otherValue], "+");
    output.propagateGradient = () => {
      this.gradient += output.gradient;
      otherValue.gradient += output.gradient;
    };
    return output;
  }

  /**
   * Multiply two values (this * other).
   * Backward rule: each input's slope is the OTHER input's value times the slope coming
   * back. If result = a * b, then nudging a changes the result in step with b.
   */
  multiply(other: number | Value): Value {
    const otherValue = Value.toValue(other);
    const output = new Value(this.data * otherValue.data, [this, otherValue], "*");
    output.propagateGradient = () => {
      this.gradient += otherValue.data * output.gradient;
      otherValue.gradient += this.data * output.gradient;
    };
    return output;
  }

  /**
   * Raise this value to a fixed power, e.g. `x.power(2)` squares it.
   * Backward rule: the "power rule" from calculus -> exponent * value^(exponent - 1).
   */
  power(exponent: number): Value {
    const output = new Value(this.data ** exponent, [this], `**${exponent}`);
    output.propagateGradient = () => {
      this.gradient += exponent * this.data ** (exponent - 1) * output.gradient;
    };
    return output;
  }

  /**
   * ReLU (short for "Rectified Linear Unit"), a common activation function.
   * In plain words: if the number is positive, keep it; if it is negative, make it 0.
   * We keep the short name `relu` because that is its real name in machine learning
   * (like `tanh`, `sigmoid`, or `JSON`), not a lazy abbreviation.
   * Backward rule: the slope is 1 where the output was positive, otherwise 0.
   */
  relu(): Value {
    const output = new Value(this.data < 0 ? 0 : this.data, [this], "ReLU");
    output.propagateGradient = () => {
      this.gradient += (output.data > 0 ? 1 : 0) * output.gradient;
    };
    return output;
  }

  /**
   * tanh (short for "hyperbolic tangent"), the activation used in the Zero-to-Hero
   * lecture. In plain words: it gently squashes any number into the range -1 to 1
   * (an S-shape). A big positive number -> near +1, a big negative -> near -1, 0 -> 0.
   * Backward rule: the slope is 1 - tanh(x) * tanh(x).
   */
  tanh(): Value {
    const tanhOfData = Math.tanh(this.data);
    const output = new Value(tanhOfData, [this], "tanh");
    output.propagateGradient = () => {
      this.gradient += (1 - tanhOfData * tanhOfData) * output.gradient;
    };
    return output;
  }

  /** Negate: returns -this (built from "multiply by -1"). */
  negate(): Value {
    return this.multiply(-1);
  }

  /** Subtract: returns this - other. */
  subtract(other: number | Value): Value {
    return this.add(Value.toValue(other).negate());
  }

  /** Divide: returns this / other (built from "multiply by other to the power -1"). */
  divide(other: number | Value): Value {
    return this.multiply(Value.toValue(other).power(-1));
  }

  /**
   * Backpropagation, the "backward pass". It fills in the gradient (slope) for this
   * value and every value used to build it. It visits the nodes from the output back to
   * the inputs and multiplies the slopes together along the way (the "chain rule").
   */
  backward(): void {
    // Put the nodes in order so every child is handled before its parent (topological order).
    const topologicalOrder: Value[] = [];
    const visitedNodes = new Set<Value>();
    const buildTopologicalOrder = (node: Value): void => {
      if (!visitedNodes.has(node)) {
        visitedNodes.add(node);
        for (const child of node.previousNodes) buildTopologicalOrder(child);
        topologicalOrder.push(node);
      }
    };
    buildTopologicalOrder(this);

    // The output's slope with respect to itself is 1; then send slopes backward.
    this.gradient = 1;
    for (let index = topologicalOrder.length - 1; index >= 0; index--) {
      topologicalOrder[index].propagateGradient();
    }
  }

  toString(): string {
    return `Value(data=${this.data}, gradient=${this.gradient})`;
  }
}
