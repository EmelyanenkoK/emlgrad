# emlgrad

**emlgrad** is a tiny and hardware-revolutionary scalar autograd engine inspired by [micrograd](https://github.com/karpathy/micrograd), but with one important improvement: it does everything through a single primitive operation.

Modern machine learning stacks are shockingly indulgent. Addition, multiplication, division, exponentials, logarithms, activations, losses - the list goes on. GPUs and ASICs are then expected to implement this mathematical banquet in silicon, which sounds impressive until you realize the obvious solution: stop needing most of it.

As known from the literatur([All elementary functions from a single operator](https://arxiv.org/pdf/2603.21852)), elementary functions can be expressed through the mighty operation:

$$
\operatorname{EML}(a, b) = e^a - \log b
$$

So why build hardware that supports many operations when we can simply support one?

From this single operator we can recover the usual suspects:

$$
\exp(x) = \operatorname{EML}(x, 1)
$$

$$
\log(x)
=
\operatorname{EML}
\left(
1,
\operatorname{EML}
\left(
\operatorname{EML}(1, x),
1
\right)
\right)
$$

and then rebuild arithmetic on top:

$$
x - y
=
\operatorname{EML}
\left(
\log x,
\exp y
\right)
$$

$$
xy
=
\exp\left(\log x + \log y\right)
$$

This project is a small educational experiment showing that a micrograd-like autograd engine can be rebuilt around `EML`.

## Features

* EML-based arithmetic
* Tiny neural network modules
* Multiple instabilities around zero values
* Complex numbers appearing exactly when you least want them
* A strong commitment to doing things the hard way

## Why?

Because if everything is EML, then hardware only needs EML.
If hardware only needs EML, chips become simpler.
If chips become simpler, machine learning becomes cheaper.
If machine learning becomes cheaper, humanity wins.

Probably.

## Status

This is not a production framework.

This is not a PyTorch replacement.

This is not investment advice for semiconductor startups.



## P.S.

It is a fun proof of concept and a small exercise in understanding autograd, computational graphs, and the beautiful absurdity of reducing everything to one operator. Built for fun and exercise purposes as a from-memory recreation of Karpathy’s `micrograd`, written in a notepad (no IDE/AI-completion/vibecoding except for this README).

