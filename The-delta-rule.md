Perceptron training rule은 가중치 변경의 대상 및 출력의 일부분에 의해 가장 잘 결정된 아이디어를 기반으로 한다.

Delta rule은 gradient descent(기울기 하강)를 기반으로 하며, 이 어려운 수학적 개념은 긍정적인 부분이 존재한다.

한 예로, 남쪽 길은 동쪽보다 가파르며, 동쪽으로 갈 때는 절벽으로 데려갈 것이며, 남쪽으로 걸을 때만 부드럽게 경사진 가장자리를 따라 걸을 수 있다. 서쪽은 가파른 언덕으로 안내할 것이고, 북쪽은 평평한 지면으로 갈 것이다.

사람들은 평평하게 걷는 것을 원하기 때문에 가파른 부분을 최소화 할 수 있는 근거를 찾아야한다. 마찬가지로 체중 수정에서 신경망은 오류를 최소화 하여 체중 분배를 할 수 있다.

![](https://github.com/kyu-h/Machine_learning_2018-1/blob/master/images/finding_the_average_error.JPG)

Delta rule은 오류 정의에 따라 정의된다. 오류는 모든 벡터의 측면에서 설명되기 때문에 delta rule은 특정 가중치와 특정 벡터 집합을 취하는 알고맂므이며 경로상의 신경망을 최소 오류로 가져오는 체중 변화를 발생시킨다.

![](https://github.com/kyu-h/Machine_learning_2018-1/blob/master/images/formula_01.JPG)

X (p, i, n)는 노드 n에 입력되는 p의 i 번째 요소이며, alpha는 학습률이다. 마지막으로, s '(a (p, n))는 n 번째 노드의 활성화에 대한 스쿼시 함수의 변화율 (미분)이다. 이것은 델타 규칙이며 알파가 충분히 작 으면 가중치 벡터가 오류를 최소화하는 벡터에 접근 함을 보여준다. 가중치 수정을위한 델타 규칙 기반 알고리즘은 다음과 같다.

![](https://github.com/kyu-h/Machine_learning_2018-1/blob/master/images/Downward_slope.JPG)

Delta rule은 항상 가중치를 변경하며, 출력 값에 기반을 둔다. 마지막으로 해당 프로그램이 숨겨진 node로 어떻게 연결되는지는 분명하지 않다. 

Back-propagation
Back-propagation은 숨은 node가 있는 신경망으로 확장 분석하는 알고리즘으로 다음 예를 통해 알아보겠다.

![](https://github.com/kyu-h/Machine_learning_2018-1/blob/master/images/Back-propagation_ex.JPG)

제일 왼쪽에 있는 여학생이 남학생에게 A라는 단어를 전달하였고, 해당 단어를 제일 오른쪽에 있는 여학생에게 전달해달라고 하였다.
그러나 남학생이 오른쪽 여학생에게 A가 아닌 B라는 단어를 전달하였고, 최종적으로 왼쪽 여학생이 오른쪽 여학생에게 잘 받았는지 확인한 결과 제대로 전달이 되지 않았음을 알 수 있었다. 
이를 해결하고자 중간 전달 단계에서 얼마만큼의 오류를 전달하였는지 결정하는 알고리즘이 필요했고, 해당 알고리즘의 structure는 아래와 같다.

![](https://github.com/kyu-h/Machine_learning_2018-1/blob/master/images/Back-propagation_neural_network.JPG)





