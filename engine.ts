/**
 * `Value` 는 숫자 하나를 담으면서, 그 숫자가 "어떻게 만들어졌는지"도 함께 기억해요. 그래야 나중에
 * 입력을 어느 쪽으로 살짝 밀어야 결과가 좋아지는지 거꾸로 계산할 수 있어요. 이렇게 "기울기를
 * 자동으로 구해주는 것" 을 자동 미분(automatic differentiation, autograd)이라고 해요.
 *
 * karpathy/micrograd (Python) 를 옮긴 거예요. Python 은 `a + b` 라고 쓸 수 있지만 TypeScript 는
 * 연산자 오버로딩이 없어서, `a.add(b)`, `a.multiply(b)` 처럼 메서드로 써요.
 */
export class Value {
  /** 이 노드가 담고 있는 실제 숫자. */
  data: number;

  /**
   * gradient(기울기): 이 숫자를 아주 조금 밀었을 때 최종 결과가 얼마나 변하는가. (PyTorch 와 강의는
   * 이걸 `.grad` 라고 불러요.) 처음엔 0 이에요.
   */
  gradient = 0;

  // 자동 미분 그래프를 만들기 위한 내부 정보.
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
   * 두 값을 더해요 (this + other).
   * 역방향 규칙: 덧셈(+) 노드는 뒤에서 온 기울기를 두 입력에 **그대로** 흘려보내요. 한 입력을 조금
   * 밀면 합도 딱 그만큼 움직이니까요.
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
   * 두 값을 곱해요 (this * other).
   * 역방향 규칙: 각 입력의 기울기는 **상대편 입력값** 곱하기 뒤에서 온 기울기예요. 결과 = a * b 라면,
   * a 를 밀었을 때 결과는 b 에 비례해 움직여요.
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
   * 이 값을 고정된 거듭제곱으로 올려요. 예를 들어 `x.power(2)` 는 제곱이에요.
   * 역방향 규칙: 미적분의 "거듭제곱 법칙(power rule)" → exponent * value^(exponent - 1).
   */
  power(exponent: number): Value {
    const output = new Value(this.data ** exponent, [this], `**${exponent}`);
    output.propagateGradient = () => {
      this.gradient += exponent * this.data ** (exponent - 1) * output.gradient;
    };
    return output;
  }

  /**
   * ReLU (Rectified Linear Unit 의 약자), 자주 쓰는 활성화 함수예요.
   * 쉽게 말하면: 숫자가 양수면 그대로 두고, 음수면 0 으로 만들어요.
   * `relu` 라는 짧은 이름을 그대로 쓰는 건, 그게 머신러닝에서 이 함수의 진짜 이름이기 때문이에요
   * (`tanh`, `sigmoid`, `JSON` 처럼요). 게으른 줄임말이 아니라 고유명사예요.
   * 역방향 규칙: 출력이 양수였으면 기울기 1, 아니면 0.
   */
  relu(): Value {
    const output = new Value(this.data < 0 ? 0 : this.data, [this], "ReLU");
    output.propagateGradient = () => {
      this.gradient += (output.data > 0 ? 1 : 0) * output.gradient;
    };
    return output;
  }

  /**
   * tanh (hyperbolic tangent, 쌍곡탄젠트 의 약자), Zero-to-Hero 강의가 쓰는 활성화 함수예요.
   * 쉽게 말하면: 어떤 숫자든 -1 과 1 사이로 부드럽게 눌러 담아요 (S자 모양). 큰 양수 → +1 근처,
   * 큰 음수 → -1 근처, 0 → 0.
   * 역방향 규칙: 기울기는 1 - tanh(x) * tanh(x).
   */
  tanh(): Value {
    const tanhOfData = Math.tanh(this.data);
    const output = new Value(tanhOfData, [this], "tanh");
    output.propagateGradient = () => {
      this.gradient += (1 - tanhOfData * tanhOfData) * output.gradient;
    };
    return output;
  }

  /** 부호 반전: -this 를 반환해요 ("-1 곱하기" 로 만들었어요). */
  negate(): Value {
    return this.multiply(-1);
  }

  /** 뺄셈: this - other 를 반환해요. */
  subtract(other: number | Value): Value {
    return this.add(Value.toValue(other).negate());
  }

  /** 나눗셈: this / other 를 반환해요 ("other 의 -1 제곱을 곱하기" 로 만들었어요). */
  divide(other: number | Value): Value {
    return this.multiply(Value.toValue(other).power(-1));
  }

  /**
   * 역전파(backpropagation), 즉 "backward pass" 예요. 이 값과 이 값을 만드는 데 쓰인 모든 값의
   * gradient(기울기)를 채워요. 출력에서 입력 방향으로 노드를 훑으며, 가는 길에 기울기들을 곱해
   * 나가요 (연쇄 법칙, chain rule).
   */
  backward(): void {
    // 모든 자식이 부모보다 먼저 처리되도록 노드를 순서대로 늘어놓아요 (위상 정렬, topological order).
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

    // 출력의 자기 자신에 대한 기울기는 1 이에요. 그다음 기울기를 거꾸로 흘려보내요.
    this.gradient = 1;
    for (let index = topologicalOrder.length - 1; index >= 0; index--) {
      topologicalOrder[index].propagateGradient();
    }
  }

  toString(): string {
    return `Value(data=${this.data}, gradient=${this.gradient})`;
  }
}
