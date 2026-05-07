import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Parameters
# -----------------------------
r = 67.5
L = 315.0
h = 75.5

xmin = -500
xmax = 700

# -----------------------------
# Wheel-center path
# -----------------------------
x_path = np.linspace(xmin, xmax, 5000)

y_flat = np.full_like(x_path, r)
y_slope = x_path + np.sqrt(2) * r

# define wheel-center line
y_path = np.maximum(y_flat, y_slope)

path = np.column_stack([x_path, y_path])


# -----------------------------
# Find rear wheel center
# -----------------------------
def find_rear_point(path, front_index, L):

    Pf = path[front_index]

    previous_path = path[: front_index + 1]

    d = np.linalg.norm(previous_path - Pf, axis=1)

    f = d - L

    candidates = np.where(f[:-1] * f[1:] <= 0)[0]

    if len(candidates) == 0:
        return None

    i = candidates[-1]

    p1 = previous_path[i]
    p2 = previous_path[i + 1]

    f1 = f[i]
    f2 = f[i + 1]

    if abs(f2 - f1) < 1e-12:
        return p1

    t = -f1 / (f2 - f1)

    Pr = p1 + t * (p2 - p1)

    return Pr


# -----------------------------
# Calculate
# -----------------------------
front_points = []
rear_points = []
theta_list = []
center_points = []
suspension_points = []

for i in range(len(path)):
    Pf = path[i]

    Pr = find_rear_point(path, i, L)

    if Pr is None:
        continue

    theta = np.arctan2(Pf[1] - Pr[1], Pf[0] - Pr[0])
    Pc = (Pf + Pr) / 2
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    p_rel = np.array([0, h])

    Ps = Pc + R @ p_rel

    front_points.append(Pf)
    rear_points.append(Pr)
    center_points.append(Pc)
    theta_list.append(theta)
    suspension_points.append(Ps)

front_points = np.array(front_points)
rear_points = np.array(rear_points)
center_points = np.array(center_points)
theta_list = np.array(theta_list)
suspension_points = np.array(suspension_points)

# -----------------------------
# Ground
# -----------------------------
xg1 = np.linspace(xmin, 0, 300)
yg1 = np.zeros_like(xg1)

xg2 = np.linspace(0, xmax, 300)
yg2 = xg2

# -----------------------------
# Plot
# -----------------------------
plt.figure(figsize=(10, 5))

plt.plot(xg1, yg1, "k", linewidth=2, label="ground y=0")
plt.plot(xg2, yg2, "k", linewidth=2, label="ground y=x")

plt.plot(x_path, y_path, linewidth=2, label="wheel-center path")

plt.plot(front_points[:, 0], front_points[:, 1], label="front wheel center")
plt.plot(rear_points[:, 0], rear_points[:, 1], label="rear wheel center")
plt.plot(center_points[:, 0], center_points[:, 1], label="center point")
plt.plot(suspension_points[:, 0], suspension_points[:, 1], label="suspension point")
plt.plot(rear_points[:, 0], rear_points[:, 1], label="rear wheel center")

plt.axis("equal")
plt.grid(True)

plt.xlabel("x [mm]")
plt.ylabel("y [mm]")

plt.legend()

plt.show()

# -----------------------------
# Pitch angle
# -----------------------------
""" plt.figure(figsize=(8, 4))

plt.plot(front_points[:, 0], np.rad2deg(theta_list))

plt.grid(True)

plt.xlabel("front wheel x [mm]")
plt.ylabel("crawler pitch angle [deg]")

plt.show() """
