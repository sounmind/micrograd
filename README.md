# micrograd (TypeScript)

**micrograd** 의 TypeScript 버전이에요. 스칼라(숫자 하나) 단위의 자동 미분(autograd) 엔진과, 그 위에
올린 작은 신경망 라이브러리예요.

> **원본:** 이건 Andrej Karpathy 의 Python **micrograd** 를 옮긴 거예요 —
> <https://github.com/karpathy/micrograd>. Python 소스는 거기에 있고, 이 repo 는 TypeScript 버전이에요.

## Python 원본과 다른 점

- **연산자 오버로딩이 없어요.** Python 은 `a + b`, `a * b` 라고 쓰지만 TypeScript 는 연산자를
  오버로딩할 수 없어서, 명시적인 메서드를 써요: `a.add(b)`, `a.multiply(b)`, `a.power(2)`,
  `a.subtract(b)`, `a.divide(b)`, `a.negate()`.
- **이름을 풀어 썼어요 (줄임말 없이).** `grad` 가 아니라 `gradient`, `nin` 이 아니라
  `numberOfInputs`, `w` 가 아니라 `weights`, `MLP` 가 아니라 `MultiLayerPerceptron`.
  (`ReLU`, `tanh` 같은 표준 이름은 그대로 두고, 각 메서드 위에 쉬운 설명 주석을 달았어요.)
- **활성화 함수.** 뉴런은 기본이 **ReLU** 예요 (원본의 선택이고, MLP 의 출력 레이어는 linear).
  모델마다 고를 수 있어요: `new MultiLayerPerceptron(3, [4, 4, 1], "tanh")`.

## 실행

```
npm install
npm test        # 강의의 검증된 값과 기울기를 대조
npm run example # 4개짜리 데이터셋으로 작은 MLP 를 훈련
```

## 파일

- `engine.ts` — `Value` 자동 미분 클래스 (forward 그래프 + `backward()`).
- `nn.ts` — `Neuron`, `Layer`, `MultiLayerPerceptron`.
- `example.ts` — 학습 데모.
- `test.ts` — 기울기 정상 동작 확인.
