import math, cmath

def eml(x,y):
  return cmath.exp(x) - cmath.log(y)

class Value:
  def __init__(self, value, label="nameless", parents = None):
    self.grad = 0
    
    self.value = value
    self.label = label
    self.parents = parents

  def wrap(self, x):
    if not type(x) == type(self):
      return Value(x, label=x)
    else:
      return x
      
  def eml(self, another):
    another = self.wrap(another)
    res =   Value(eml(self.value, another.value),
                 label=f"eml({self.label},{another.label})",
                 parents = [self,another])      
    def _backprop():
        self.grad += res.grad * cmath.exp(self.value)
        another.grad += -res.grad / another.value
    res._backprop = _backprop
    return res

  def One():
    return Value(1, label="1")
  
  def exp(self):
    return self.eml(1)
  
  def log(self):
    return Value.One().eml( Value.One().eml(self).eml(1))
  
  def Zero():
    return Value.One().log()
  
  def __sub__(self, another):
    another = self.wrap(another)
    return self.log().eml(another.exp())
  
  def __neg__(self):
    c = self.exp()
    return (c - self) - c
  
  def __add__(self, another):
    another = self.wrap(another)
    return self - (-another)

  def Two():
    return Value.One() + Value.One()

  def i():
    return ((-Value.One()).log()/Value.Two()).exp()
  
  def __mul__(self, another):
    another = self.wrap(another)
    return (self.log()+another.log()).exp()
  
  def __truediv__(self, another):
    another = self.wrap(another)
    return (self.log()-another.log()).exp()
  
  def tan(self): # forgot that we need tanh, not tan
    T = (Value.Two() * Value.i() * self).exp()
    return (-Value.i()) * (T-Value.One()) / (T+Value.One())

  def tanh(self):
    return Value.One() - Value.Two() / ((self*Value.Two()).exp() + Value.One())
    
  def sqr(self):
    return self*self

  
  def backward(self):
    self.grad = 1
    order = []
    visited = set()
    def add_node(x):
      if not x in visited:
        visited.add(x)
        if x.parents:
          for y in x.parents:
            add_node(y)
        order.append(x)
    add_node(self)
    for x in order[::-1]:
      if hasattr(x, "_backprop"):
        x._backprop()

  def __repr__(self):
    return f"{self.label+':' if self.label else ''}{self.value}"




