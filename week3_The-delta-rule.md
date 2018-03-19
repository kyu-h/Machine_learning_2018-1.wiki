Perceptron training rule은 가중치 변경의 대상 및 출력의 일부분에 의해 가장 잘 결정된 아이디어를 기반으로 한다.

Delta rule은 gradient descent(기울기 하강)를 기반으로 하며, 이 어려운 수학적 개념은 긍정적인 부분이 존재한다.

한 예로, 남쪽 길은 동쪽보다 가파라서, 동쪽으로 갈 때는 절벽으로 데려갈 것이며, 남쪽으로 걸을 때만 부드럽게 경사진 가장자리를 따라 걸을 수 있다. 반대로 서쪽은 가파른 언덕으로 안내할 것이고, 북쪽은 평평한 지면으로 갈 것이다.

사람들은 평평하게 걷는 것을 원하기 때문에 가파른 부분을 최소화 할 수 있는 근거를 찾아야한다. <br>
마찬가지로 체중 수정에서 신경망은 오류를 최소화 하여 체중 분배를 할 수 있다.

![](https://github.com/kyu-h/Machine_learning_2018-1/blob/master/images/finding_the_average_error.JPG)

Delta rule은 오류 정의에 따라 정의된다. 오류는 모든 벡터의 측면에서 설명되기 때문에 delta rule은 특정 가중치와 특정 벡터 집합을 취하는 알고리즘이며 <i>경로상의 신경망을 최소 오류로 가져오는 체중 변화를 발생시킨다.</i><br><br>
any Wi = Â alpha * s'(a(p,n)) * (t(p,n) - y(p,n)) * X(p,i,n)
<br>

X (p, i, n)는 노드 n에 입력되는 p의 i 번째 요소이며, alpha는 학습률이다.<br>
 s '(a (p, n))는 n 번째 노드의 활성화에 대한 스쿼시 함수의 변화율 (미분)이다. <br>
이것은 델타 규칙이며 알파가 충분히 작 으면 가중치 벡터가 오류를 최소화하는 벡터에 접근 함을 보여준다. 가중치 수정을위한 델타 규칙 기반 알고리즘은 다음과 같다.

![](https://github.com/kyu-h/Machine_learning_2018-1/blob/master/images/Downward_slope.JPG)

Delta rule은 항상 가중치를 변경하며, 출력 값에 기반을 둔다.<br>

<h4>Delta rule의 사용 목적은 어떤 신경세포의 활성이 다른 신경세포가 잘못 된 출력을 내는데 공헌을 했다면, 두 신경세포 간의 연결 가중치를 그것에 비례하여 조절해주는 역할이다.</h4><br>

<hr>
<h3>Back-propagation</h3>Backpropagation 은 요약하면, Delta Rule을 Multi Layer Perceptron 즉, 여러 계층을 가진 Neural Network 에 적용하기위해 고안된 알고리즘이다. (improved delta rule이라고 함)
<br><br>
간단히 설명하면, 앞쪽 레이어에서부터 각층의 Output 들을 계산해나가다가, 맨 마지막 레이어에 도달하면 Target 패턴과 비교하여 Error를 구하고, 이를 거꾸로 내려오면서 각 노드마다의 Partial Error를 계산한다. 이 부분 에러를 인풋만큼 곱해서 차곡차곡 역순으로 Error를 학습하는 것이다.(Feed forward 하듯 역방향으로 Partial error를 Feed backward)
<br><br>
핵심 : 각 노드에 대한 partial error를 feed backward 한다.

<br><br>
Back-propagation은 숨은 node가 있는 신경망으로 확장 분석하는 알고리즘으로 다음 예를 통해 알아보겠다.

![](https://github.com/kyu-h/Machine_learning_2018-1/blob/master/images/Back-propagation_ex.JPG)

제일 왼쪽에 있는 여학생이 남학생에게 A라는 단어를 전달하였고, 해당 단어를 제일 오른쪽에 있는 여학생에게 전달해달라고 하였다.
그러나 남학생이 오른쪽 여학생에게 A가 아닌 B라는 단어를 전달하였고, 최종적으로 왼쪽 여학생이 오른쪽 여학생에게 잘 받았는지 확인한 결과 제대로 전달이 되지 않았음을 알 수 있었다. 
이를 해결하고자 중간 전달 단계에서 얼마만큼의 오류를 전달하였는지 결정하는 알고리즘이 필요했고, 해당 알고리즘의 structure는 아래와 같다.

![](https://github.com/kyu-h/Machine_learning_2018-1/blob/master/images/Back-propagation_neural_network.JPG)
<hr>
Back-propagation 또한 gradient descent 개념에 의존하기 때문에, 가중치 변경 만이 t(p, n)와 y(p, n)의 차이에 관련된다. 
일반적으로 Wi의 변경은 다음과 같다. <br><br>

Wi = Â alpha * s'(a(p,n)) * d(n) * X(p,i,n)

<br>
(1) 숨겨진 노드 n에 대한 d(n)은 주어진 출력 노드에 얼마나 많은 n이 영향을 주는지<br>
(2) 그 출력 노드 자체가 그물의 전체적인 오류에 얼마나 영향을 미치는지. 한편으로 출력 노드에 영향을 미칠수록 n이 그물의 전반적인 오차에 영향을 미친다. 반면, 출력 노드가 전체 에러에 덜 영향을 준다면, n의 영향은 그에 따라 감소한다. <br>

W (n, j)는 n이 j에 미치는 영향, d (j) * W (n, j)는이 두 가지 영향의 조합이다. 그러나 n은 거의 항상 하나의 출력 노드에 영향을 미치며 모든 출력 노드에 영향을 줄 수 있다. 그래서, d (n)은 다음과 같다.<br>
<br>
Â SUM (d (j) * W (n, j)) <br><br>
모든 j에 대해 여기서 j는 n에서 입력을받는 출력 노드입니다.이것을 합치면 훈련 규칙이 생긴다. <br>
First part : 숨겨진 노드와 출력 노드 사이의 가중치 변화, n과 j는 다음과 같다.<br>
<br> Wi = Â alpha * s'(a(p,n))*(t(p,n) - y(p,n)) * X(p,n,j)<br>
<br>
Second part : 입력 노드와 출력 노드 사이의 가중치 변경, i와 n은 다음과 같다.<br>
<br> Wi = Â alpha * s'(a(p,n)) * sum(d(j) * W(n,j)) * X(p,i,n)<br>
<br>
여기서 j는 n으로부터 입력을 수신하는 모든 출력 노드에 대해 변한다. 또한, back-propagation 알고리즘의 기본 개요는 이와 같이 실행된다. 최초의 Wi는 작은 random values 다.<br>

Steps to follow until error is suitably small <br>
1 단계 : Input training vector. <br>
2 단계 : Hidden nodes calculate their outputs.<br>
3 단계 : Output nodes calculate their outputs on the basis of Step2.<br>
4 단계 : Calculate the differences between the results of Step 3 and targets.<br>
5 단계 : Apply the first part of the training rule using the results of Step 4.<br>
6 단계 : For each hidden node, n, calculate d(n).<br>
7 단계 : Apply the second part of the training rule using the results of Step 6.<br><br>

1 ~ 3 단계는 종종 순방향 전달이라고하며 4 ~ 7 단계는 종종 역방향 통과라고합니다. 따라서 이를 back-propagation라 칭함.

<h3>Back-propagation algorithm을 사용하면 소스 코드 샘플 언어를 식별할 수 있다.</h3>

<hr>

<h2>Reference</h2>
1. Blais, Andrew, and David Mertz. "An Introduction to Neural Networks–Pattern Learning with Back Propagation Algorithm." Gnosis Software, Inc (2001).


