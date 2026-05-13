import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from scipy import ndimage

from numba import njit, prange

import time

# ---------------------------------------------------------------------- #
# Returns the hexafoil lattice, with prescribed values for pet and tri.
# ---------------------------------------------------------------------- #
# *** n_rows and n_cols refers to the rows/cols of centers of circles 
#     whose intersections give the hexafoil (i.e. not Tej's def.)
#     To convert Tej's output, pass it to print_obs_on_hexafoil()
# *** The petals and triangles are ordered (separately) left to right
#     then top to bottom. The colors passed should be floats
#     (in which case they are colored according to colormap)
#     and must match exactly the number of petals and triangles.
#     Otherwise if there's a mismatch or None is passed, it
#     alternates between three default colors for the pet and tri.
# *** Outputs: an RGB bitmap with each pet/tri assigned its value
def make_hexafoil_lattice(
        n_rows=5, n_cols=7,
        resolution=120,
        petal_colors=None,         # petal colors
        triangle_colors=None,      # triangle colors
        use_default_colors=False,
        colormap=cm.viridis,
        outline_color='black', # outline and background color
        bg_color='white'):      

    R   = 1.0 # i.e. == resolution
    dx  = R    # spacing in x and y directions
    dy  = R * np.sqrt(3) / 2
    eps = 0.022 * R # size of outline
    
    time1= time.time()
    print("Start first part")
    
    # This one helps create a grid of centers for circles
    def hex_centers(rows, cols):
        return [(i * dx + (j % 2) * dx / 2, j * dy)
                for j in rows for i in cols]

    # Ghost rings for borders
    pad = 2

    centers_all  = hex_centers(range(-pad, n_rows + pad),
                               range(-pad, n_cols + pad))
    centers_orig = hex_centers(range(n_rows), range(n_cols))

    xs = [c[0] for c in centers_orig]
    ys = [c[1] for c in centers_orig]
    x_min, x_max = min(xs) - R, max(xs) + R/2
    y_min, y_max = min(ys) - R, max(ys) + R

    # number of pixels in the x and y direction
    px = int((x_max - x_min) * resolution)
    py = int((y_max - y_min) * resolution)
    X, Y = np.meshgrid(np.linspace(x_min, x_max, px),
                       np.linspace(y_min, y_max, py))
    
    time_sub1= time.time()
    print(f"First subpart took: {time_sub1-time1:.2f}")

    # Counts how many circles overlap at each point
    # Get three circles overlapping on each triangle and
    # four circles overlapping on each petal
    # Morally this is what we want but this is slow,
    # so we do a numba version below
    """
    count        = np.zeros((py, px), dtype=np.int32)
    outline_mask = np.zeros((py, px), dtype=bool)
    for cx, cy in centers_all:
        d = np.hypot(X - cx, Y - cy)
        count        += (d < R).astype(np.int32)
        outline_mask |= np.abs(d - R) < eps
    """
    
    # Optimized numba version of the above pseudocode
    # Note that some conversions are necessary
    @njit(parallel=True)
    def compute_counts_and_outline_optimized(X, Y, cx_arr, cy_arr, R, eps):
        py, px = X.shape
        N = py * px
        nc = cx_arr.shape[0]

        count = np.zeros(N, dtype=np.int32)
        outline_mask = np.zeros(N, dtype=np.uint8)

        R2 = R * R
        tol = 2 * R * eps 

        for idx in prange(N):
            y = idx // px
            x = idx % px

            px_val = X[y, x]
            py_val = Y[y, x]

            c = 0
            outline = 0

            for i in range(nc):
                dx = px_val - cx_arr[i]
                dy = py_val - cy_arr[i]

                d2 = dx * dx + dy * dy

                if d2 < R2:
                    c += 1

                # only check outline if not already found
                if outline == 0:
                    if abs(d2 - R2) < tol:
                        outline = 1

            count[idx] = c
            outline_mask[idx] = outline

        return count.reshape(py, px), outline_mask.reshape(py, px)
    
    Xf = X.astype(np.float32)
    Yf = Y.astype(np.float32)

    centers_arr = np.asarray(centers_all, dtype=np.float32)
    cx_arr = centers_arr[:, 0]
    cy_arr = centers_arr[:, 1]

    R = np.float32(R)
    eps = np.float32(eps)

    count, outline_mask = compute_counts_and_outline_optimized(
        Xf, Yf, cx_arr, cy_arr, R, eps
        )

    # Put back in python units
    outline_mask = outline_mask.astype(bool)
    
    time_sub2= time.time()
    print(f"Second subpart took: {time_sub2-time_sub1:.2f}")
    
    # Now morally, we want to cut out the border petals/triangles
    # that we don't want. So we would do:
    # inside mask removes unwanted border regions
    #inside = np.zeros((py, px), dtype=bool)
    
    #topmask = np.zeros((py, px), dtype=bool)
    centers_top = hex_centers([-pad],range(n_cols+pad))
    #for cx, cy in centers_top:
    #    topmask |= np.hypot(X - cx, Y - cy) < R
    
    #leftmask = np.zeros((py, px), dtype=bool)
    centers_left = hex_centers(range(-pad, n_rows+pad),[-pad])
    #for cx, cy in centers_left:
    #    leftmask |= np.hypot(X - cx, Y - cy) < R
    
    #rightmask = np.zeros((py, px), dtype=bool)
    centers_right = hex_centers(range(-pad-1, n_rows+1,2),[n_cols])
    #for cx, cy in centers_right:
    #    rightmask |= np.hypot(X - cx, Y - cy) < R
    
    #inside = ~(topmask | leftmask | rightmask)
    
    # But since this is slow, we do it with Numba instead:
    # Note again the need to convert
    @njit(parallel=True)
    def compute_inside_mask_optimized(
            X, Y,
            top_cx, top_cy,
            left_cx, left_cy,
            right_cx, right_cy,
            R):
        py, px = X.shape
        N = py * px

        inside = np.ones(N, dtype=np.uint8)  # start as True (1)
        
        R2 = R * R

        nt = top_cx.shape[0]
        nl = left_cx.shape[0]
        nr = right_cx.shape[0]
    
        for idx in prange(N):
            y = idx // px
            x = idx % px

            px_val = X[y, x]
            py_val = Y[y, x]

            masked = 0  # becomes 1 if pixel is excluded

            # --- top mask ---
            for i in range(nt):
                dx = px_val - top_cx[i]
                dy = py_val - top_cy[i]
                if dx*dx + dy*dy < R2:
                    masked = 1
                    break

            # --- left mask ---
            if masked == 0:
                for i in range(nl):
                    dx = px_val - left_cx[i]
                    dy = py_val - left_cy[i]
                    if dx*dx + dy*dy < R2:
                        masked = 1
                        break

            # --- right mask ---
            if masked == 0:
                for i in range(nr):
                    dx = px_val - right_cx[i]
                    dy = py_val - right_cy[i]
                    if dx*dx + dy*dy < R2:
                        masked = 1
                        break

            inside[idx] = 1 - masked  # invert (inside = not masked)

        return inside.reshape(py, px).astype(np.bool_)
    
    centers_top_arr = np.asarray(centers_top, dtype=np.float32)
    top_cx = centers_top_arr[:, 0]
    top_cy = centers_top_arr[:, 1]

    centers_left_arr = np.asarray(centers_left, dtype=np.float32)
    left_cx = centers_left_arr[:, 0]
    left_cy = centers_left_arr[:, 1]

    centers_right_arr = np.asarray(centers_right, dtype=np.float32)
    right_cx = centers_right_arr[:, 0]
    right_cy = centers_right_arr[:, 1]
    
    inside = compute_inside_mask_optimized(
        Xf, Yf,
        top_cx, top_cy,
        left_cx, left_cy,
        right_cx, right_cy,
        np.float32(R)
        )
    
    time_sub3= time.time()
    print(f"Third subpart took: {time_sub3-time_sub2:.2f}")
        
    # Now we can finally define petal and triangle pixels
    # Basically, petals have four 
    not_outline = ~outline_mask
    petal_px = inside & (count % 2 == 0) & not_outline
    tri_px   = inside & (count % 2 == 1) & not_outline
    
    # Now label regions to find individual petals and triangles
    # Note: It works because outline is excluded
    # so regions are cleanly separated. Can this be removed?
    
    # Ensures the labels are order left to right, top to bottom
    # tolerance to decide if on the same row    
    def reorder_labels_fast(labels, tol):
        unique_labels = np.unique(labels)

        # Compute centers of mass of labels (i.e. of petals/triangles)
        coms = ndimage.center_of_mass(
            np.ones_like(labels), labels, index=unique_labels
            )
        coms = np.array(coms)

        # Force label 0 to top-left
        zero_idx = np.where(unique_labels == 0)[0]
        if zero_idx.size > 0:
            coms[zero_idx[0]] = [-1e9, -1e9]

        rows = coms[:, 0]
        cols = coms[:, 1]

        # First we sort by row, then we group based on tolerance tol
        order = np.argsort(rows)
        sorted_labels = unique_labels[order]
        sorted_rows = rows[order]
        sorted_cols = cols[order]

        # Then group elements together if on the same row within tol
        row_groups = []
        current_group = [0]

        for i in range(1, len(sorted_rows)):
            ref_idx = current_group[0]
            if abs(sorted_rows[i] - sorted_rows[ref_idx]) < tol:
                current_group.append(i)
            else:
                row_groups.append(current_group)
                current_group = [i]

        row_groups.append(current_group)

        # Now sort each row by column
        final_order = []
        for group in row_groups:
            group = np.array(group)
            cols_in_group = sorted_cols[group]
            sorted_in_group = group[np.argsort(cols_in_group)]
            final_order.extend(sorted_in_group)

        sorted_labels = sorted_labels[final_order]

        # Relabel
        label_map = np.zeros(unique_labels.max() + 1, dtype=int)
        for new_id, lab in enumerate(sorted_labels):
            label_map[lab] = new_id

        return label_map[labels]
            
    # Finds regions (i.e. petals and triangles) and gives each a unique no.
    def find_features_fast(px, tol):
        # Label features
        labels, n = ndimage.label(px)

        if n == 0:
            return labels, 0

        # Compute sizes of each label (ignore label 0)
        sizes = ndimage.sum(px, labels, index=range(1, n + 1))

        # Average size of regions
        avg_size = np.mean(sizes)

        # Keep only sufficiently large regions
        keep = sizes >= (0.5 * avg_size)

        # Map labels to keep/remove
        mask = np.zeros(n + 1, dtype=bool)
        mask[1:] = keep

        # Apply mask
        filtered = mask[labels]

        # Relabel cleanly
        new_labels, new_n = ndimage.label(filtered)
        
        # Reorder the labels 
        newer_labels = reorder_labels_fast(new_labels, tol)

        return newer_labels, np.max(newer_labels)
    
    time2= time.time()
    print(f"End first part: time elapsed {time2-time1:.2f}")
    
    print("Labelling:")
        
    # Should set tol based on size of petals/triangles in pixels
    # Basically if vertical distance within tol = same row
    petal_labels,    n_petals    = find_features_fast(petal_px, tol=0.20*resolution) #tol=20
    triangle_labels, n_triangles = find_features_fast(tri_px, tol=0.5*resolution) # tol=50
    print(f"  Found {n_petals} petals and {n_triangles} triangles")
    
    time3= time.time()
    print(f"End labelling: time elapsed {time3-time2:.2f}")
    
    # Converts color name or hex to rgb
    def parse_color(c):
        return np.array(mcolors.to_rgb(c), dtype=np.float32)
    
    # Takes as input pet/tri values and their number
    # and assigns colors (i.e. rgb) to values 
    def values_to_colors(values, n, default_colors, normalizer):
        # If no input or mismatched input 
        if(use_default_colors or n != len(values)):
            print("Use default colors or number mismatch. Going default")
            # Parse color name and cycle
            base = [parse_color(c) for c in default_colors]
            base_cycled = [base[k % len(base)] for k in range(n)]
            # Add color of label "0", just so that petal_rgb[i]
            # corresponds to label i
            base_cycled.insert(0, parse_color(outline_color))
            return np.array(base_cycled)
        # Otherwise convert values to rgb using colormap

        # Map to RGBA colors
        colors_rgba = colormap(normalizer(values))
        # Drop alpha channel
        colors_rgb = colors_rgba[:, :3]
        # Insert color of label "0"
        colors_rgb = np.insert(colors_rgb, 0, parse_color(outline_color), axis=0)
        return colors_rgb
    
    
    default_petal_colors=['#FF0000','#FFEE00','#0055FF']
    default_triangle_colors=['#00FF00','#AAAAAA','#555555']
    
    # Need to normalize the values between zero and one
    # (needed for matplotlib input)
    vmin = min(petal_colors.min(), triangle_colors.min())
    vmax = max(petal_colors.max(), triangle_colors.max())
    
    normalizer = plt.Normalize(vmin=vmin, vmax=vmax)
    
    petal_rgb    = values_to_colors(petal_colors,
                                    n_petals,
                                    default_petal_colors,
                                    normalizer)
    triangle_rgb = values_to_colors(triangle_colors,
                                  n_triangles,
                                    default_triangle_colors,
                                    normalizer)
    
    # Add color of label "0", just so that petal_rgb[i]
    # corresponds to label i
    #petal_rgb.insert(0, parse_color(outline_color))
    #triangle_rgb.insert(0, parse_color(outline_color))
    
    #petal_rgb = np.array(petal_rgb)
    #triangle_rgb = np.array(triangle_rgb)

    img = np.empty((py, px, 3), dtype=np.float32)
    img[:] = parse_color(bg_color)

    img[petal_px] = petal_rgb[petal_labels[petal_px]]
    img[tri_px]   = triangle_rgb[triangle_labels[tri_px]]

    # outlines on top
    img[outline_mask & inside] = parse_color(outline_color)
    
    time4= time.time()
    print(f"Final part: time elapsed {time4-time3:.2f}")

    return img, vmin, vmax

# NOTE ISSUE:
# Currently color normalization done separately for 
# petals and triangles... Perhaps should be joined?
# Also should show colormap

# input number of rows and column as in Tej's QMC code
# Expects that obs are nan where they are not defined
def print_obs_on_hexafoil(n_rows_tej, n_cols_tej, pet_obs_tej, tri_obs_tej, filename):
    
    def process_obs_array(obs_tej):
        # Add extra column periodically (annoying to remove)
        # Also flatten the array
        new_obs_tej = np.column_stack((obs_tej, obs_tej[:,0])).flatten()
        # Now remove the nans
        new_obs_tej = new_obs_tej[np.isfinite(new_obs_tej)]
        return new_obs_tej

                
    new_pet_obs_tej = process_obs_array(pet_obs_tej)
    new_tri_obs_tej = process_obs_array(tri_obs_tej)
    
    #print(len(new_pet_obs_tej))
    #print(len(new_tri_obs_tej))
    
    # Slight mismatch in definitions
    n_rows = n_rows_tej - 1
    n_cols = n_cols_tej
    
    plt.figure(figsize=(16, 11))
    
    cmap = cm.viridis

    img, vmin, vmax = make_hexafoil_lattice(n_rows=n_rows, n_cols=n_cols, resolution=100,
                                       petal_colors=new_pet_obs_tej,
                                       triangle_colors=new_tri_obs_tej,
                                       colormap=cmap)
    plt.imshow(img, interpolation='bilinear', cmap=cmap, vmin=vmin, vmax=vmax)
    plt.colorbar()
    plt.title(filename)
    plt.tight_layout()
    plt.savefig(filename)
    plt.show()

def plot_example():

    plt.figure(figsize=(16, 11))

    img, _, _ = make_hexafoil_lattice(n_rows=48, n_cols=48, resolution=100,
                                       use_default_colors=True)
    plt.imshow(img, interpolation='bilinear')

    plt.tight_layout()
    plt.show()
    