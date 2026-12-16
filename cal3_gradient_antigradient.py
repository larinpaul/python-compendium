import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


def f(x, y):
    return x**2 - y**2


def grad(x, y):
    """GRADIENT (+grad f): points UPHILL (steepest ascent)."""
    return 2.0 * x, -2.0 * y


def antigrad(x, y):
    """ANTIGRADIENT (-grad f): points DOWNHILL (steepest descent / gravity)."""
    gx, gy = grad(x, y)
    return -gx, -gy


def simulate_descent(x0, y0, lr=0.04, steps=75):
    xs, ys, zs = [x0], [y0], [f(x0, y0)]
    x, y = x0, y0
    for _ in range(steps):
        dx, dy = antigrad(x, y)  # Step along ANTIGRADIENT to roll downhill
        x, y = x + lr * dx, y + lr * dy
        if abs(x) > 2.45 or abs(y) > 2.45:
            break
        xs.append(x); ys.append(y); zs.append(f(x, y))
    return np.array(xs), np.array(ys), np.array(zs)


def main():
    # Coarser 35x35 mesh for fast 3D rendering (4x fewer polygons than 70x70)
    X, Y = np.meshgrid(np.linspace(-2.5, 2.5, 35), np.linspace(-2.5, 2.5, 35))
    Z = f(X, Y)
    XQ, YQ = np.meshgrid(np.linspace(-2.0, 2.0, 9), np.linspace(-2.0, 2.0, 9))

    U_grad, V_grad = grad(XQ, YQ)      # GRADIENT (uphill)
    U_anti, V_anti = antigrad(XQ, YQ)  # ANTIGRADIENT (downhill)
    px, py, pz = simulate_descent(-2.2, 0.18)

    fig = plt.figure(figsize=(14, 4.8))
    fig.suptitle(r"$f(x, y) = x^2 - y^2$: Gradient ($\nabla f$) vs. Antigradient ($-\nabla f$)", fontweight="bold")

    # 1. Shared 3D Surface + Animated Downhill Ball
    ax3d = fig.add_subplot(1, 3, 1, projection="3d")
    ax3d.plot_surface(X, Y, Z, cmap="coolwarm", alpha=0.8, rstride=1, cstride=1, antialiased=False)
    ax3d.contour(X, Y, Z, zdir="z", offset=-6.5, levels=10, cmap="coolwarm")
    ax3d.scatter([0], [0], [0], color="black", s=40)
    line3d, = ax3d.plot([], [], [], color="gold", lw=2.5, animated=True)
    dot3d, = ax3d.plot([], [], [], "o", color="gold", mec="black", ms=8, animated=True)
    ax3d.set(title="3D Surface & Downhill Roll", zlim=(-6.5, 6.5))

    # 2. 2D Contour + GRADIENT (Uphill)
    ax_up = fig.add_subplot(1, 3, 2)
    ax_up.contourf(X, Y, Z, levels=14, cmap="coolwarm", alpha=0.75)
    ax_up.quiver(XQ, YQ, U_grad, V_grad, color="black")
    ax_up.scatter([0], [0], color="black", s=40)
    ax_up.set(title=r"GRADIENT $\nabla f = \langle 2x, -2y \rangle$ (Uphill)", aspect="equal")

    # 3. 2D Contour + ANTIGRADIENT (Downhill) + Animated Ball
    ax_dn = fig.add_subplot(1, 3, 3)
    ax_dn.contourf(X, Y, Z, levels=14, cmap="coolwarm", alpha=0.75)
    ax_dn.quiver(XQ, YQ, U_anti, V_anti, color="black")
    ax_dn.scatter([0], [0], color="black", s=40)
    line2d, = ax_dn.plot([], [], color="gold", lw=2.5, animated=True)
    dot2d, = ax_dn.plot([], [], "o", color="gold", mec="black", ms=8, animated=True)
    ax_dn.set(title=r"ANTIGRADIENT $-\nabla f = \langle -2x, 2y \rangle$ (Downhill)", aspect="equal")

    def update(i):
        line3d.set_data(px[:i+1], py[:i+1]); line3d.set_3d_properties(pz[:i+1])
        dot3d.set_data([px[i]], [py[i]]); dot3d.set_3d_properties([pz[i]])
        line2d.set_data(px[:i+1], py[:i+1])
        dot2d.set_data([px[i]], [py[i]])
        return line3d, dot3d, line2d, dot2d

    # blit=True caches the static backgrounds and only redraws the moving ball/line
    anim = FuncAnimation(fig, update, frames=len(px), interval=30, blit=True, repeat=True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
