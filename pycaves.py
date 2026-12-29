import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from mpl_toolkits.mplot3d import Axes3D
import hashlib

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

def stateless_rng(*coords):
    # Coords can be any combination of integers (e.g., seed, row, col)
    ss = np.random.SeedSequence(coords)
    return np.random.default_rng(ss)

def set_stateless_seed(*vals):
    np.random.seed(int(abs(stateless_rng(vals).normal(size=1, scale=1e3)[0])))

def generate_tree(
    start_pos,
    direction,
    length,
    radius,
    depth,
    max_depth,
    seed,
    branches_per_node=3,
    length_decay=0.75,
    radius_decay=0.80,
    spread_angle_deg=32.0,
    segments=None,
    local_id=0,
):
    """Recursively generates 3D line segments representing a tree skeleton."""
    if segments is None:
        segments = []

    if depth > max_depth:
        return segments
    
    set_stateless_seed(seed, depth, local_id) # set the seed before using any rng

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
    local_id = 0
    for i in range((np.random.randint(low=1, high=branches_per_node+1))):
        set_stateless_seed(seed, depth, local_id) # set the seed per-child
        # 1. Pitch outward from parent direction (with slight randomness)
        pitch_angle = spread_rad * np.random.uniform(0.4, 1.6)
        child_dir = rotate_vector(direction, perp_axis, pitch_angle)

        # 2. Roll evenly around the parent branch axis (with organic jitter)
        roll_angle = (
            base_roll
            + (2 * np.pi * i / (local_id+1))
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
            length=length * length_decay * np.random.uniform(0.7, 1.6),
            radius=radius * radius_decay,
            depth=depth + 1,
            max_depth=max_depth,
            branches_per_node=branches_per_node,
            length_decay=length_decay,
            radius_decay=radius_decay,
            segments=segments,
            spread_angle_deg=spread_angle_deg + np.random.uniform(-2, 2),
            local_id=local_id,
            seed=seed,
        )
        local_id += 1

    return segments


def init_tree_plot():
    """Creates the pyplot objects"""
    #plt.ion()
    fig = plt.figure(figsize=(20, 8))
    ax = fig.add_subplot(111, projection="3d")
    plt.title("3D Procedural Tree Skeleton", color="white", pad=10)

    ax.set_xlim(-20, 20)
    ax.set_ylim(-20, 20)
    ax.set_zlim(-20, 20)
    # Dark background for contrast
    ax.set_facecolor("#121212")
    fig.patch.set_facecolor("#121212")
    lines = []

    return fig, ax, lines

def ion_tree_plot(fig, ax, lines, segments):
    """Renders the 3D tree skeleton using Matplotlib."""
    colors = hex_gradient("#0000FF", "#FF0000", segments[-1][3]+1)
    try:
        #while plt.fignum_exists(fig.number):
        for line in lines:
            line.remove()
        lines.clear()

        for start, end, radius, depth in segments:
            xs = [start[0], end[0]]
            ys = [start[1], end[1]]
            zs = [start[2], end[2]]

            (line,) = ax.plot(xs, ys, zs, color=colors[depth], linewidth=radius, solid_capstyle="round")
            lines.append(line)

        

        ax.set_axis_off()
        plt.tight_layout()
        fig.subplots_adjust(left=-0.5)
    except KeyboardInterrupt:
        pass
    finally:
        plt.ioff()
        plt.show()

def reset_view(fig, ax, segments):
    # Enforce equal aspect ratio so the tree isn't stretched
    all_points = np.array([pt for seg in segments for pt in (seg[0], seg[1])])
    max_range = (
        np.array([
            all_points[:, 0].max() - all_points[:, 0].min(),
            all_points[:, 1].max() - all_points[:, 1].min(),
            all_points[:, 2].max() - all_points[:, 2].min(),
        ]).max()
        / 4.0
    )

    mid_x = (all_points[:, 0].max() + all_points[:, 0].min()) * 0.5
    mid_y = (all_points[:, 1].max() + all_points[:, 1].min()) * 0.5
    mid_z = (all_points[:, 2].max() + all_points[:, 2].min()) * 0.5

    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

def hex_gradient(start_hex: str, end_hex: str, steps: int) -> np.ndarray:
    """Generate a 1D NumPy array of hex color strings."""
    s = np.array([int(start_hex.lstrip("#")[i:i+2], 16) for i in (0, 2, 4)])
    e = np.array([int(end_hex.lstrip("#")[i:i+2], 16) for i in (0, 2, 4)])

    rgb = np.rint(np.linspace(s, e, steps)).astype(int)

    # Format each row back into a hex string in a 1D array
    return np.array([f"#{r:02x}{g:02x}{b:02x}" for r, g, b in rgb])

def main():
    fig, ax, lines = init_tree_plot()

    sliders = {}
    left = 0.97
    def add_slider(key, label, valmin, valmax, valinit, valstep=None):
        nonlocal sliders, left
        slider_ax = plt.axes([left, 0.15, 0.02, 0.7])
        slider = Slider(
            ax=slider_ax,
            label=label,
            valmin=valmin,
            valmax=valmax,
            valinit=valinit,
            valstep=valstep,
            orientation="vertical",
        )
        slider.label.set_color('white')
        slider.valtext.set_color('white')
        
        left -= 0.05
        sliders[key] = {
            'ax' : slider_ax,
            'slider' : slider,
        }

    add_slider('seed', 'Seed', 1, 1000, 1)
    add_slider('angle', 'Angle', -90, 90, 32)
    add_slider('branches', 'Branches', 1, 5, 2, 1)
    add_slider('depth', 'Depth', 1, 10, 5, 1)
    add_slider('length', 'Length', 1, 10, 3)
    add_slider('len_dec', 'Length\nDecay', 0.01, 0.95, 0.8)
    add_slider('radius', 'Radius', 1, 10, 8)
    add_slider('rad_dec', 'Radius\nDecay', 0.01, 0.95, 0.9)

    rst_view_ax = fig.add_axes([0.7, 0.05, 0.2, 0.075])
    rst_view_btn = Button(rst_view_ax, "Reset View", color="lightgray", hovercolor="gray")
    rst_view_flag = False

    def update(val):
        nonlocal rst_view_flag
        #np.random.seed(int(sliders['seed']['slider'].val))
        tree_segments = generate_tree(
            seed=int(sliders['seed']['slider'].val),
            start_pos=np.array([0.0, 0.0, 10.0]),
            direction=np.array([0.0, 0.0, -1.0]),
            length=sliders['length']['slider'].val,
            radius=sliders['radius']['slider'].val,
            depth=0,
            max_depth=sliders['depth']['slider'].val,
            branches_per_node=sliders['branches']['slider'].val,
            spread_angle_deg=sliders['angle']['slider'].val,
            length_decay=sliders['len_dec']['slider'].val,
            radius_decay=sliders['rad_dec']['slider'].val,
        )
        ion_tree_plot(fig, ax, lines, tree_segments)
        if rst_view_flag:
            reset_view(fig, ax, tree_segments)
            rst_view_flag = False
        fig.canvas.draw_idle()

    for key, value in sliders.items():
        value['slider'].on_changed(update)
        
    def rst_view_btn_callback(event):
        nonlocal rst_view_flag
        rst_view_flag = True
        update(None)
    rst_view_btn.on_clicked(rst_view_btn_callback)

    update(None)

    plt.show()


if __name__ == "__main__":
    main()
    pass



# import cProfile
# import pstats

# with cProfile.Profile() as pr:
#     # Run the code you want to profile
#     main()

# with open("profile_output.txt", "w") as f:
#     stats = pstats.Stats(pr, stream=f)
#     stats.strip_dirs()           # Optional: removes long directory paths
#     stats.sort_stats("cumtime")  # Sort by cumulative time (or "tottime", "ncalls")
#     stats.print_stats()          # Pass an integer like print_stats(20) to limit rows
