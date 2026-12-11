"""Null baseline: random scores (seeded by date). Its IC should be ~0; used to check the scorer."""
import random


class Model:
    def predict(self, view):
        rng = random.Random(view.asof.toordinal())
        return {sid: rng.random() for sid in view.universe()}
