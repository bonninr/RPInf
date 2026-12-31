"""The transformer layers of D-FINE (detection) for convert.py, which reads the convolutions of such an export itself.

Usage: convert.py dfine.onnx out.rpy [--queries 100] [--wide], then quantize.py like for any other network.
--queries: the best ones by their class score, of the 300 of the network, go through the decoder
--wide: weights of these layers in fp32 instead of fp16. Such a file is only a reference for replay.py and tests/precision.cpp

Besides the operations that detr.py describes the file has
    27 topk       k maps x and k maps y (0: one), tensors that follow each other. A width of 0 in the table: this pixel is never chosen
    28 move       k = 2: 1 / (1 + e^-(d + log(b / (1 - b)))) for each number b of a box
    29 position   k = 1: the box itself in fp16, then 4 zeros
    30 sample     extra = points on each of up to 4 maps y, 8 bits each, tensors that follow each other (0: one map with all points)
    32 gate       x = two maps side by side, a and b: out = n(g a + h b), [g h] = 1 / (1 + e^-(W x + b)); n = a norm
    33 sides      x = 4 distributions of s logits, y = boxes: the left, top, right and lower side moves outwards by so many widths or
                  heights of the box: the mean of table [s] over the distribution
    34 quality    x = 4 distributions: of each the k largest shares and their mean, then zeros up to a multiple of 8 channels
Attention among the pixels of a map takes them in raster order.
"""
import re

import numpy as np

if __package__:
    from .detr import ATTEND, CONSTANT, FEED, GATE, GELU, LINEAR, MOVE, NONE, NORM, POSITION, QUALITY, RELU, SAMPLE, SIDES, TOPK, Layer, Parameters, parts
else:
    from detr import ATTEND, CONSTANT, FEED, GATE, GELU, LINEAR, MOVE, NONE, NORM, POSITION, QUALITY, RELU, SAMPLE, SIDES, TOPK, Layer, Parameters, parts


def is_dfine(g):
    names = [i.name for i in g.initializer]
    return any("pre_bbox_head" in n for n in names) and any("lqe_layers" in n for n in names)


class Network:
    """const: all values of the graph that do not depend on the picture. T: the class of convert.py for maps. store: puts values into the file and returns their offset."""

    def __init__(self, g, const, T, store, queries, wide):
        self.const, self.T, self.store, self.queries, self.wide, self.ops, self.at = const, T, store, queries, wide, [], {}
        self.p = Parameters(g)
        self.names = {n.name: n for n in g.node}
        number = {o: i for i, n in enumerate(g.node) for o in n.output}
        made, users = self.p.made, self.p.users

        def back(name, *kinds):             # to the value in front of operations of these kinds
            while made[name].op_type in kinds:
                name = next(i for i in made[name].input if i not in const)
            return name

        def between(first, last):           # the operations that lead from some values to others
            found, todo = set(), list(last)
            while todo:
                name = todo.pop()
                if name not in first and name in made and name not in const and number[name] not in found:
                    found.add(number[name])
                    todo += made[name].input
            return found
        # the attention over the smallest map
        self.encoder = "encoder.encoder.0."
        self.steps = self.p.count(re.escape(f"model.{self.encoder}layers.") + r"(\d+)\.")
        shapes = "Reshape", "Transpose", "Flatten"
        first = self.node(self.encoder + "layers.0.", "Add")
        self.source = back(next(i for i in first.input if i not in const), *shapes)
        self.result = users[f"model.{self.encoder}layers.{self.steps - 1}.norm2.weight"][0].output[0]
        while users[self.result][0].op_type in shapes:
            self.result = users[self.result][0].output[0]
        # the maps that the decoder reads
        product = next(made[i] for i in users["model.decoder.enc_output.proj.bias"][0].input if i in made)
        whole = back(product.input[0], "Mul", "Transpose")
        self.levels = [back(i, *shapes) for i in made[whole].input]
        self.nodes = between([self.source], [self.result]) | between(self.levels, [o.name for o in g.output])

    def node(self, p, name):
        """The operation of a layer with this path of parameters and name in the graph."""
        return self.names["/model/" + re.sub(r"\.(?!\d)", "/", p) + name]

    def factor(self, n):
        """The constant that an operation multiplies with or adds: all values, and the first one."""
        v = next(self.const[i] for i in n.input if i in self.const).astype(np.float64)
        return v, float(v.ravel()[0])

    def add(self, kind, x, out, *a, points=(), like=None, **k):
        """like: the output of another layer with the same weights."""
        l = Layer(kind, x, out, *a, **k)
        at = self.at[id(out)] = self.at[id(like)] if like else self.store(*parts(l, self.wide))
        extra = sum(n << 8 * i for i, n in enumerate(points)) if points else int(np.float32(l.extra).view(np.uint32))
        self.ops.append([kind, l.x, l.y, out, l.k, l.s, 0, l.act, at, extra, 1 if self.wide else NONE, l.z])
        return out

    def like(self, t, c=None):
        return self.T(c or t.c, t.h, t.w)

    def mlp(self, name, x, before=None, after=None):
        """Products with ReLU in between; before is added to what goes in, after to what comes out."""
        steps = self.p.count(re.escape(f"model.{name}.layers.") + r"(\d+)\.")
        for i in range(steps):
            w, b = self.p.linear(f"{name}.layers.{i}")
            w, last = np.pad(w, ((0, 0), (0, x.c - w.shape[1]))), i == steps - 1
            y = before if i == 0 else None
            x = self.add(LINEAR, x, self.like(x, len(w)), y, after if last else None, k=2 if y else 0, act=0 if last else RELU, scale=np.ones(len(w)) if last and after else None, products=[(w, b)])
        return x

    def attend(self, x, place, p, out):
        """norm(x + attention among the tokens of x), whose places are added to queries and keys."""
        D, ones = x.c, np.ones(x.c)
        q, k, v = (self.p.product(self.node(p, "self_attn/" + n)) for n in ("Add", "Add_1", "Add_2"))
        scale = self.factor(self.node(p, "self_attn/Mul_1"))[1]
        heads, both = round(D * scale ** 2), self.like(x, 2 * D)
        self.add(LINEAR, x, both, place, k=2, products=[(np.concatenate([q[0], k[0]]), np.concatenate([q[1], k[1]]))])
        values = self.add(LINEAR, x, self.like(x), products=[v])
        y = self.add(ATTEND, self.T(D, x.h, x.w, both, 0), self.like(x), self.T(D, x.h, x.w, both, D), values, k=heads, s=x.h * x.w, extra=scale)
        y = self.add(LINEAR, y, self.like(x), z=x, scale=ones, products=[self.p.linear(p + "self_attn.out_proj")])
        return self.add(NORM, y, out, norm=self.p.norm(p + "norm1"))

    def feed(self, x, p, norm):
        a, b = self.p.linear(p + "linear1"), self.p.linear(p + "linear2")
        act = RELU if self.p.users[self.p.users[f"model.{p}linear1.bias"][0].output[0]][0].op_type == "Relu" else GELU
        y = self.add(FEED, x, self.like(x), s=len(a[0]), act=act, scale=np.ones(x.c), products=[a, b])
        return self.add(NORM, y, self.like(x), norm=self.p.norm(p + norm))

    def reach(self, name):
        """The largest number that a small network of products makes of boxes."""
        x = np.concatenate([np.stack(np.meshgrid(*[[0, 0.5, 1]] * 4), -1).reshape(-1, 4), np.random.default_rng(0).random((20000, 4))])
        for i in range(self.p.count(re.escape(f"model.{name}.layers.") + r"(\d+)\.")):
            w, b = self.p.linear(f"{name}.layers.{i}")
            x = (np.maximum(x, 0) if i else x) @ w.T + b
        return np.abs(x).max()

    def attention(self, x):
        """The layers between self.source and self.result."""
        for i in range(self.steps):
            p = f"{self.encoder}layers.{i}."
            table = self.factor(self.node(p, "Add"))[0][0]
            assert len(table) == x.h * x.w, "the export has places for another size of the picture"
            place = place if i else self.add(CONSTANT, x, self.like(x), table=table)
            x = self.feed(self.attend(x, place, p, self.like(x)), p, "norm2")
        return x

    def decoder(self, levels):
        """The layers behind the maps, class logits and boxes."""
        D, Q, d, T = levels[0].c, self.queries, "decoder.", self.T
        assert self.reach(d + "query_pos_head") < 10, "position codes above 10, where the network cuts them off"
        # the best positions become queries
        first, norm, classes = self.p.linear(d + "enc_output.proj"), self.p.norm(d + "enc_output.norm"), self.p.linear(d + "enc_score_head")
        features, logits, y = [], [], None
        for t in levels:
            y = self.add(LINEAR, t, self.like(t), products=[first], like=y)
            features.append(self.add(NORM, y, self.like(t), norm=norm, like=features[-1] if features else None))
            logits.append(self.add(LINEAR, features[-1], self.like(t, len(classes[0])), products=[classes], like=logits[-1] if logits else None))
        # the places of all positions as logits; those that are never chosen are infinite, in other exports 10000
        table = self.const.get("model.decoder.anchors")
        if table is None:
            table = next(self.const[i] for n in self.names.values() if n.op_type in ("GatherElements", "Add") for i in n.input if i in self.const and self.const[i].shape == (1, sum(t.h * t.w for t in levels), 4))
        table = table.reshape(-1, 4).astype(np.float64)
        seen = (np.abs(table) < 1000).all(1)
        assert len(table) == sum(t.h * t.w for t in levels), "the export has anchors for another size of the picture"
        table = np.where(seen[:, None], 1 / (1 + np.exp(-np.where(seen[:, None], table, 0))), 0)
        best = self.add(TOPK, logits, T(D + 8, Q, 1), features, k=len(levels), table=table)
        x = T(D, Q, 1, best, 0)
        box = self.add(MOVE, self.mlp(d + "enc_bbox_head", x), T(8, Q, 1), T(8, Q, 1, best, D), k=2)
        # The network moves a side by (scale / 2 + mean of ways) sizes / scale away from the centre
        n = self.node(d + "decoder.", "integral/MatMul")
        ways = self.const[n.input[1]].ravel().astype(np.float64)
        while n.op_type != "Add":
            n = next(q for q in self.p.users[n.output[0]] if q.op_type != "Shape")
        ways = ways / (2 * self.factor(n)[1])
        steps, before, corners = self.p.count(r"model\.decoder\.decoder\.layers\.(\d+)\."), None, None
        for i in range(steps):
            p = f"{d}decoder.layers.{i}."
            place = self.mlp(d + "query_pos_head", self.add(POSITION, box, T(8, Q, 1), k=1))
            both = T(2 * D, Q, 1)
            x = self.attend(x, place, p, T(D, Q, 1, both, 0))
            # every head looks at a few points of each map. The network measures their ways in its own unit, the file has one for all
            points = [int(n) for n in self.const[self.node(p, "cross_attn/Split").input[1]]]
            unit = self.factor(self.node(p, "cross_attn/Mul"))[0].ravel() * self.factor(self.node(p, "cross_attn/Mul_2"))[1] * 2 * sum(points)
            (w, b), a = self.p.linear(p + "cross_attn.sampling_offsets"), self.p.linear(p + "cross_attn.attention_weights")
            heads = len(a[0]) // sum(points)
            unit = np.tile(np.repeat(unit, 2), heads)
            how = self.add(LINEAR, x, T(3 * len(a[0]), Q, 1), place, k=2, products=[(np.concatenate([w * unit[:, None], a[0]]), np.concatenate([b * unit, a[1]]))])
            self.add(SAMPLE, how, T(D, Q, 1, both, D), levels, box, k=heads, s=sum(points), points=points)
            x = self.add(GATE, both, T(D, Q, 1), norm=self.p.norm(p + "gateway.norm"), products=[self.p.linear(p + "gateway.gate")])
            x = self.feed(x, p, "norm3")
            if i == 0:
                start = self.add(MOVE, self.mlp(d + "pre_bbox_head", x), T(8, Q, 1), box, k=2)
            corners, before = self.mlp(f"{d}dec_bbox_head.{i}", x, before, corners), x
            box = self.add(SIDES, corners, T(8, Q, 1), start, s=len(ways), table=ways)
        w, b = self.p.linear(f"{d}dec_score_head.{steps - 1}")
        raw = self.add(LINEAR, x, T(len(w), Q, 1), products=[(w, b)])
        # how sure the distributions are goes into all scores of a query
        q = f"{d}decoder.lqe_layers.{steps - 1}.reg_conf.layers."
        (a, c), (v, e) = self.p.linear(q + "0"), self.p.linear(q + "1")
        inputs = -(-a.shape[1] // 8) * 8
        y = self.add(QUALITY, corners, T(inputs, Q, 1), k=a.shape[1] // 4 - 1)
        y = self.add(LINEAR, y, T(len(a), Q, 1), act=RELU, products=[(np.pad(a, ((0, 0), (0, inputs - a.shape[1]))), c)])
        return self.add(LINEAR, y, T(len(w), Q, 1), z=raw, scale=np.ones(len(w)), products=[(np.repeat(v, len(w), 0), np.repeat(e, len(w)))]), box
