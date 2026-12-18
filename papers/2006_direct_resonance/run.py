"""Run the seven oscillator figures in article order."""

from . import constant, cubic, friction, gap, overlay, separation


def main():
    constant.constant_load()
    friction.variable_load()
    friction.corner_check()
    separation.solve()
    gap.run()
    cubic.run()
    overlay.plot()


if __name__ == "__main__":
    main()
