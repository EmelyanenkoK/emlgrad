from module import MLP
from value import Value
import random
import time
import math


random.seed(5) # make test vectors reproducible
in_dim = 3
out_dim = 1

test_vectors=[]
for _ in range(20):
  test_vectors.append([[random.uniform(-1, 1) for i in range(in_dim)],
                       random.uniform(-1, 1)])

random.seed(time.time()) # "random" seed to make model initialization different each time

model = MLP([in_dim, 4, 1])

learning_rate = 0.03

for x in range(100):
  model.zero_grad()
  loss = None
  for vector in test_vectors:
    _, l = model(vector[0], vector[1])
    loss = l if not loss else loss + l
  print(f"Loss value: {loss.value}")
  loss.backward()
  for p in model.parameters():
    p.value -= p.grad * learning_rate

