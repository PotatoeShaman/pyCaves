import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

global rng 
rng = np.random.default_rng()

def get_perpendicular_vector(v):
    """Finds an arbitrary unit vector perpendicular to vector v."""
    if abs(v[0]) < 0.9:
        other = np.array([1.0, 0.0, 0.0])
    else:
        other = np.array([0.0, 1.0, 0.0])
    perp = np.cross(v, other)
    return perp / np.linalg.norm(perp)


def rotate_vector(v, axis, angle_rad):
    """Rotates vector v around a unit axis by angle_rad using Rodrigues' formula."""
    axis = axis / np.linalg.norm(axis)
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)
    return (
        v * cos_a
        + np.cross(axis, v) * sin_a
        + axis * np.dot(axis, v) * (1.0 - cos_a)
    )

def generate_tree(
    start_pos,
    direction,
    length,
    radius,
    depth,
    max_depth,
    branches_per_node=3,
    length_decay=0.75,
    radius_decay=0.80,
    spread_angle_deg=32.0,
    segments=None,
):
    """Recursively generates 3D line segments representing a tree skeleton."""
    if segments is None:
        segments = []

    if depth > max_depth:
        return segments

    # Calculate the end point of the current branch
    end_pos = start_pos + direction * length
    segments.append((start_pos, end_pos, radius, depth))

    if depth == max_depth:
        return segments

    # Create a local coordinate frame around the current branch direction
    perp_axis = get_perpendicular_vector(direction)
    spread_rad = np.radians(spread_angle_deg)

    # Random base roll so branches don't align rigidly across levels
    base_roll = np.random.uniform(0, 2 * np.pi)

    for i in range(np.random.randint(1, branches_per_node+1)):
        # 1. Pitch outward from parent direction (with slight randomness)
        pitch_angle = spread_rad * np.random.uniform(0.4, 1.6)
        child_dir = rotate_vector(direction, perp_axis, pitch_angle)

        # 2. Roll evenly around the parent branch axis (with organic jitter)
        roll_angle = (
            base_roll
            + (2 * np.pi * i / branches_per_node)
            + np.random.uniform(-0.3, 0.3)
        )
        child_dir = rotate_vector(child_dir, direction, roll_angle)

        # Normalize to prevent floating-point drift
        child_dir = child_dir / np.linalg.norm(child_dir)

        child_start_pos = end_pos - ((direction*length) * np.random.beta(1.0, 2.0) * i/(i+1))

        # Recurse for the child branch
        generate_tree(
            start_pos=child_start_pos,
            direction=child_dir,
            length=length * length_decay * np.random.uniform(0.85, 1.15),
            radius=radius * radius_decay,
            depth=depth + 1,
            max_depth=max_depth,
            branches_per_node=branches_per_node,
            length_decay=length_decay,
            radius_decay=radius_decay,
            spread_angle_deg=spread_angle_deg,
            segments=segments,
        )

    return segments


def plot_tree(segments):
    """Renders the 3D tree skeleton using Matplotlib."""
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    # Dark background for contrast
    ax.set_facecolor("#121212")
    fig.patch.set_facecolor("#121212")

    colors = hex_gradient("#0000FF", "#FF0000", segments[-1][3]+1)

    for start, end, radius, depth in segments:
        xs = [start[0], end[0]]
        ys = [start[1], end[1]]
        zs = [start[2], end[2]]

        # Transition color from dark bark brown to leafy tip green
        ax.plot(xs, ys, zs, color=colors[depth], linewidth=radius, solid_capstyle="round")

    # Enforce equal aspect ratio so the tree isn't stretched
    all_points = np.array([pt for seg in segments for pt in (seg[0], seg[1])])
    max_range = (
        np.array([
            all_points[:, 0].max() - all_points[:, 0].min(),
            all_points[:, 1].max() - all_points[:, 1].min(),
            all_points[:, 2].max() - all_points[:, 2].min(),
        ]).max()
        / 2.0
    )

    mid_x = (all_points[:, 0].max() + all_points[:, 0].min()) * 0.5
    mid_y = (all_points[:, 1].max() + all_points[:, 1].min()) * 0.5
    mid_z = (all_points[:, 2].max() + all_points[:, 2].min()) * 0.5

    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(0, mid_z + max_range)

    ax.set_axis_off()
    plt.title("3D Procedural Tree Skeleton", color="white", pad=10)
    plt.tight_layout()
    plt.show()

def hex_gradient(start_hex: str, end_hex: str, steps: int) -> np.ndarray:
    """Generate a 1D NumPy array of hex color strings."""
    s = np.array([int(start_hex.lstrip("#")[i:i+2], 16) for i in (0, 2, 4)])
    e = np.array([int(end_hex.lstrip("#")[i:i+2], 16) for i in (0, 2, 4)])

    # Interpolate each RGB channel across `steps` (shape: steps x 3)
    rgb = np.rint(np.linspace(s, e, steps)).astype(int)

    # Format each row back into a hex string in a 1D array
    return np.array([f"#{r:02x}{g:02x}{b:02x}" for r, g, b in rgb])

if __name__ == "__main__":
    # Optional: Set a seed for reproducible trees
    np.random.seed(42)

    tree_segments = generate_tree(
        start_pos=np.array([0.0, 0.0, 10.0]),
        direction=np.array([0.0, 0.0, -1.0]),
        length=3.0,
        radius=8.0,
        depth=0,
        max_depth=10,
        branches_per_node=2,
        spread_angle_deg=32.0,
        length_decay=0.8,
        radius_decay=0.9,
    )

    plot_tree(tree_segments)
