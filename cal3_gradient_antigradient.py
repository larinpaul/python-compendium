import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


def f(x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray | float:
    return x**2 - y**2


def neg_grad(x: float, y: float) -> tuple[float, float]:
    """Negative gradient: -grad(f) = <-2x, 2y> (direction of steepest descent)."""
    return -2.0 * x, 2.0 * y


def simulate_descent(x0: float, y0: float, lr: float = 0.04, steps: int = 75) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate a ball rolling downhill using fixed-step gradient descent."""
    xs, ys, zs = [x0], [y0], [float(f(x0, y0))]
    x, y = x0, y0

    for _ in range(steps):
        dx, dy = neg_grad(x, y)
        x += lr * dx
        y += lr * dy
        # Stop before flying off the plot boundary
        if abs(x) > 2.45 or abs(y) > 2.45:
            break
        xs.append(x)
        ys.append(y)
        zs.append(float(f(x, y)))

    return np.array(xs), np.array(ys), np.array(zs)


def main() -> None:
    # Surface grid
    grid = np.linspace(-2.5, 2.5, 80)
    X, Y = np.meshgrid(grid, grid)
    Z = f(X, Y)

    # Downhill vector field (-grad f)
    q_grid = np.linspace(-2.0, 2.0, 11)
    XQ, YQ = np.meshgrid(q_grid, q_grid)
    U, V = -2.0 * XQ, 2.0 * YQ

    # Two trajectories starting high on the red hill, slightly off-center
    path1 = simulate_descent(x0=-2.2, y0=0.18)
    path2 = simulate_descent(x0=2.2, y0=-0.18)
    max_frames = max(len(path1[0]), len(path2[0]))

    fig = plt.figure(figsize=(13, 5.5))
    fig.suptitle(
        r"Gradient Descent ($-\nabla f = \langle -2x, 2y \rangle$) Rolling Down $f(x, y) = x^2 - y^2$",
        fontsize=13,
        fontweight="bold",
    )

    # --- Left Plot: 3D Surface & Rolling Balls ---
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.plot_surface(X, Y, Z, cmap="coolwarm", alpha=0.75, edgecolor="none")
    ax1.scatter([0], [0], [0], color="black", s=50, label="Saddle Point (0, 0, 0)")

    line1_3d, = ax1.plot([], [], [], color="gold", linewidth=2.5, label="Ball 1 Path")
    dot1_3d, = ax1.plot([], [], [], "o", color="gold", markeredgecolor="black", markersize=8)

    line2_3d, = ax1.plot([], [], [], color="lime", linewidth=2.5, label="Ball 2 Path")
    dot2_3d, = ax1.plot([], [], [], "o", color="lime", markeredgecolor="black", markersize=8)

    ax1.set_title("3D Descent (Drag to Rotate During Animation)")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.set_zlabel("z = f(x, y)")
    ax1.set_zlim(-6.5, 6.5)
    ax1.legend(loc="upper left", fontsize=8)

    # --- Right Plot: Top-Down Contour Map & -grad(f) Arrows ---
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.contourf(X, Y, Z, levels=16, cmap="coolwarm", alpha=0.75)
    ax2.contour(X, Y, Z, levels=16, colors="black", linewidths=0.5, alpha=0.45)
    ax2.quiver(XQ, YQ, U, V, color="black", alpha=0.8, label=r"$-\nabla f = \langle -2x, 2y \rangle$")
    ax2.scatter([0], [0], color="black", s=50, zorder=5)

    line1_2d, = ax2.plot([], [], color="gold", linewidth=2.5)
    dot1_2d, = ax2.plot([], [], "o", color="gold", markeredgecolor="black", markersize=8)

    line2_2d, = ax2.plot([], [], color="lime", linewidth=2.5)
    dot2_2d, = ax2.plot([], [], "o", color="lime", markeredgecolor="black", markersize=8)

    ax2.set_title("Top-Down Flow Along Negative Gradient")
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    ax2.set_xlim(-2.5, 2.5)
    ax2.set_ylim(-2.5, 2.5)
    ax2.set_aspect("equal")
    ax2.legend(loc="upper right", fontsize=8)

    def update(frame: int):
        i1 = min(frame, len(path1[0]) - 1)
        i2 = min(frame, len(path2[0]) - 1)

        # Update 3D paths & balls
        line1_3d.set_data(path1[0][: i1 + 1], path1[1][: i1 + 1])
        line1_3d.set_3d_properties(path1[2][: i1 + 1])
        dot1_3d.set_data([path1[0][i1]], [path1[1][i1]])
        dot1_3d.set_3d_properties([path1[2][i1]])

        line2_3d.set_data(path2[0][: i2 + 1], path2[1][: i2 + 1])
        line2_3d.set_3d_properties(path2[2][: i2 + 1])
        dot2_3d.set_data([path2[0][i2]], [path2[1][i2]])
        dot2_3d.set_3d_properties([path2[2][i2]])

        # Update 2D paths & balls
        line1_2d.set_data(path1[0][: i1 + 1], path1[1][: i1 + 1])
        dot1_2d.set_data([path1[0][i1]], [path1[1][i1]])

        line2_2d.set_data(path2[0][: i2 + 1], path2[1][: i2 + 1])
        dot2_2d.set_data([path2[0][i2]], [path2[1][i2]])

        return line1_3d, dot1_3d, line2_3d, dot2_3d, line1_2d, dot1_2d, line2_2d, dot2_2d

    anim = FuncAnimation(fig, update, frames=max_frames, interval=60, repeat=True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
