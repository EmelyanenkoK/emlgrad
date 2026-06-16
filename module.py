import random
from value import Value

class Module:
  def parameters(self):
    return []
  def zero_grad(self):
    for p in self.parameters():
      p.grad = 0

class Neuron(Module):
  def __init__(self, in_features, bias = True, nonlinear=True):
    self.weights = [ Value(random.uniform(-1, 1), label=f"w_{w}") for w in range(in_features)]
    # it is not very accurate, because if bias accidentally become zero it will be removed forever, but ok
    self.bias = 0
    if bias:
      self.bias = Value(random.uniform(-1, 1))
    self.nonlinear = nonlinear
  def __call__(self, x):
    sm = sum( (t[1]*t[0] for t in zip(x, self.weights)), self.bias)
    if self.nonlinear:
      return sm.tanh()
    return sm
  def parameters(self):
    return self.weights + ([self.bias] if self.bias else [])

class Layer(Module):
  def __init__(self, in_features, out_features, bias = True, nonlinear=True):
    self.neurons = [Neuron(in_features, bias=bias, nonlinear=nonlinear) for n in range(out_features)]
  def __call__(self, x):
    return [neuron(x) for neuron in self.neurons]
  def parameters(self):
    return sum([neuron.parameters() for neuron in self.neurons], [])

class MLP(Module):
  def __init__(self, layer_sizes):
    self.layers = []
    for in_features, out_features in zip(layer_sizes[:-1], layer_sizes[1:]):
      # all layers currently non-linear
      self.layers.append(Layer(in_features, out_features))  
  def __call__(self, x, target=None):
    for l in self.layers:
      x = l(x)
    if target is None::
      return x
    loss = (x[0]-target).sqr()
    return x,loss
  def parameters(self):
    return sum([layer.parameters() for layer in self.layers], [])
