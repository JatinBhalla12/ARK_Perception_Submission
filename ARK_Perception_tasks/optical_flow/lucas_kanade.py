import cv2
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------
# 1. Core Lucas-Kanade Optical Flow (From Scratch)
# ---------------------------------------------------------
def compute_gradients(prev_gray, curr_gray):
    """Compute spatial (Ix, Iy) and temporal (It) gradients."""
    prev = prev_gray.astype(np.float32)
    curr = curr_gray.astype(np.float32)

    Ix = cv2.Sobel(prev, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    Iy = cv2.Sobel(prev, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    It = curr - prev
    return Ix, Iy, It


def lucas_kanade_step(
    prev_gray,
    curr_gray,
    pts,
    win_size=15,
    eig_thresh=1e-2,
    max_step_px=12.0,
):
    """Track a set of (x, y) points from prev_gray to curr_gray."""
    Ix, Iy, It = compute_gradients(prev_gray, curr_gray)
    half_w = win_size // 2
    h, w = prev_gray.shape

    new_pts = []
    velocities = []
    status = []

    for x, y in pts:
        xi, yi = int(round(x)), int(round(y))

        if xi - half_w < 0 or xi + half_w >= w or yi - half_w < 0 or yi + half_w >= h:
            new_pts.append([x, y])
            velocities.append([0.0, 0.0])
            status.append(0)
            continue

        ix_w = Ix[yi - half_w : yi + half_w + 1, xi - half_w : xi + half_w + 1].flatten()
        iy_w = Iy[yi - half_w : yi + half_w + 1, xi - half_w : xi + half_w + 1].flatten()
        it_w = It[yi - half_w : yi + half_w + 1, xi - half_w : xi + half_w + 1].flatten()

        A = np.column_stack((ix_w, iy_w))
        b = -it_w

        AtA = A.T @ A
        eigenvalues = np.linalg.eigvalsh(AtA)

        if np.min(eigenvalues) < eig_thresh:
            new_pts.append([x, y])
            velocities.append([0.0, 0.0])
            status.append(0)
            continue

       
        u, v = np.linalg.solve(AtA, A.T @ b)
        u, v = -u, -v  # Flip sign so flow tracks forward with the moving subjects

        # Tighter outlier rejection to avoid wild single-frame jumps
        if np.hypot(u, v) > max_step_px:
            new_pts.append([x, y])
            velocities.append([0.0, 0.0])
            status.append(0)
            continue

        new_pts.append([x + u, y + v])
        velocities.append([u, v])
        status.append(1)

    return (
        np.array(new_pts, dtype=np.float32),
        np.array(velocities, dtype=np.float32),
        np.array(status, dtype=np.uint8),
    )


def pick_features_in_roi(gray_frame, roi, max_corners=25):
    """Use cv2.goodFeaturesToTrack inside the selected ROI to get strong corners."""
    x, y, w, h = [int(v) for v in roi]
    mask = np.zeros_like(gray_frame, dtype=np.uint8)
    mask[y : y + h, x : x + w] = 255

    corners = cv2.goodFeaturesToTrack(
        gray_frame,
        maxCorners=max_corners,
        qualityLevel=0.05,
        minDistance=4,
        mask=mask,
    )
    if corners is None:
        return np.array([[x + w / 2.0, y + h / 2.0]], dtype=np.float32)
    return corners.reshape(-1, 2).astype(np.float32)


# ---------------------------------------------------------
# 2. Interactive Start-Frame Picker
# ---------------------------------------------------------
def choose_start_frame(cap, fps, total_frames, initial_sec=5.0):
    """
    Step through frames to pick the exact start of the wide shot.
    Controls:
      d / Right arrow : forward 1 frame
      a / Left arrow  : backward 1 frame
      f               : forward 10 frames
      b               : backward 10 frames
      ENTER / SPACE   : confirm start frame
    """
    idx = min(max(int(initial_sec * fps), 0), max(total_frames - 1, 0))
    win_name = "Pick Start Frame (a/d step, b/f jump 10, ENTER confirm)"

    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            break

        preview = frame.copy()
        t_sec = idx / fps
        cv2.putText(
            preview,
            f"Frame {idx}/{total_frames - 1}  ({t_sec:.2f}s)  |  a/d: -1/+1  b/f: -10/+10  ENTER: Start",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
        )
        cv2.imshow(win_name, preview)
        key = cv2.waitKey(0) & 0xFF

        if key in (13, 32):  # ENTER or SPACE
            cv2.destroyWindow(win_name)
            return idx, frame
        elif key == ord("d"):
            idx = min(idx + 1, total_frames - 1)
        elif key == ord("a"):
            idx = max(idx - 1, 0)
        elif key == ord("f"):
            idx = min(idx + 10, total_frames - 1)
        elif key == ord("b"):
            idx = max(idx - 10, 0)
        elif key == ord("q"):
            cv2.destroyWindow(win_name)
            raise SystemExit("Cancelled by user.")

    cv2.destroyWindow(win_name)
    raise RuntimeError("Could not read a valid start frame.")


# ---------------------------------------------------------
# 3. Collision Prediction Helper
# ---------------------------------------------------------
def predict_collision(p1, v1, p2, v2, collision_radius=40.0, max_horizon_frames=120):
    dp = p2 - p1
    dv = v2 - v1

    dv_sq = float(np.dot(dv, dv))
    if dv_sq < 1e-6:
        return False, None, float(np.linalg.norm(dp)), None, None

    t_star = -float(np.dot(dp, dv)) / dv_sq
    if t_star < 0 or t_star > max_horizon_frames:
        return False, None, float(np.linalg.norm(dp)), None, None

    p1_future = p1 + v1 * t_star
    p2_future = p2 + v2 * t_star
    min_dist = float(np.linalg.norm(p2_future - p1_future))

    return min_dist <= collision_radius, t_star, min_dist, p1_future, p2_future


# ---------------------------------------------------------
# 4. Main Video Loop + Trajectory Plot Export
# ---------------------------------------------------------
def run_tracking(
    video_source,
    output_video_path,
    output_plot_path,
    initial_start_sec=5.0,
    end_time_sec=None,
    win_size=15,
    eig_thresh=1e-2,
    max_step_px=12.0,
    min_good_pts=3,
    collision_radius=40.0,
):
    Path(output_video_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_plot_path).parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_source))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {video_source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    curr_frame_idx, prev_frame = choose_start_frame(
        cap, fps, total_frames, initial_sec=initial_start_sec
    )
    end_frame_idx = int(end_time_sec * fps) if end_time_sec is not None else None

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))

    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

    print("Draw box around Subject 1 (left) and press ENTER.")
    roi1 = cv2.selectROI("Select Subjects", prev_frame, fromCenter=False, showCrosshair=True)
    print("Draw box around Subject 2 (right) and press ENTER.")
    roi2 = cv2.selectROI("Select Subjects", prev_frame, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow("Select Subjects")

    subject_pts = [
        pick_features_in_roi(prev_gray, roi1, max_corners=25),
        pick_features_in_roi(prev_gray, roi2, max_corners=25),
    ]

    trajectories = [[], []]
    vel_history = [deque(maxlen=6), deque(maxlen=6)]
    colors = [(0, 255, 255), (0, 0, 255)]  # Yellow & Red

    for i in range(2):
        c = np.median(subject_pts[i], axis=0)
        trajectories[i].append((float(c[0]), float(c[1])))

    last_collision_point = None

    while True:
        if end_frame_idx is not None and curr_frame_idx >= end_frame_idx:
            break

        ret, curr_frame = cap.read()
        if not ret:
            break
        curr_frame_idx += 1

        curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
        vis = curr_frame.copy()

        centroids = []
        avg_vels = []

        for i in range(2):
            pts = subject_pts[i]
            if len(pts) == 0:
                centroids.append(np.array(trajectories[i][-1], dtype=np.float32))
                avg_vels.append(np.array([0.0, 0.0], dtype=np.float32))
                continue

            new_pts, vels, status = lucas_kanade_step(
                prev_gray,
                curr_gray,
                pts,
                win_size=win_size,
                eig_thresh=eig_thresh,
                max_step_px=max_step_px,
            )

            good = status == 1
            if np.sum(good) >= min_good_pts:
                good_old = pts[good]
                good_new = new_pts[good]
                good_vel = vels[good]

                # Draw flow vector arrows for each surviving feature
                for (ox, oy), (nx, ny) in zip(good_old, good_new):
                    dx, dy = nx - ox, ny - oy
                    tip = (int(round(ox + dx * 3.0)), int(round(oy + dy * 3.0)))
                    cv2.arrowedLine(
                        vis,
                        (int(round(ox)), int(round(oy))),
                        tip,
                        colors[i],
                        2,
                        tipLength=0.35,
                    )
                    cv2.circle(vis, (int(round(nx)), int(round(ny))), 2, colors[i], -1)

                # Smooth centroid update using median displacement
                med_vel = np.median(good_vel, axis=0)
                centroid = np.array(trajectories[i][-1], dtype=np.float32) + med_vel

                subject_pts[i] = good_new
                vel_history[i].append(med_vel)
                trajectories[i].append((float(centroid[0]), float(centroid[1])))
            else:
                centroid = np.array(trajectories[i][-1], dtype=np.float32)

            centroids.append(centroid)
            avg_vels.append(
                np.mean(vel_history[i], axis=0)
                if vel_history[i]
                else np.array([0.0, 0.0], dtype=np.float32)
            )

            # Draw centroid trail
            trail = trajectories[i]
            for j in range(1, len(trail)):
                p_prev = (int(round(trail[j - 1][0])), int(round(trail[j - 1][1])))
                p_curr = (int(round(trail[j][0])), int(round(trail[j][1])))
                cv2.line(vis, p_prev, p_curr, colors[i], 2)

            cv2.circle(vis, (int(centroid[0]), int(centroid[1])), 6, colors[i], -1)

        # Predict collision using smoothed centroid velocities
        will_collide, t_frames, min_dist, p1_f, p2_f = predict_collision(
            centroids[0],
            avg_vels[0],
            centroids[1],
            avg_vels[1],
            collision_radius=collision_radius,
            max_horizon_frames=int(fps * 3),
        )

        if will_collide and p1_f is not None and p2_f is not None:
            mid = (int((p1_f[0] + p2_f[0]) / 2), int((p1_f[1] + p2_f[1]) / 2))
            last_collision_point = (
                (p1_f[0] + p2_f[0]) / 2.0,
                (p1_f[1] + p2_f[1]) / 2.0,
            )
            cv2.line(vis, (int(centroids[0][0]), int(centroids[0][1])), mid, (255, 255, 255), 1)
            cv2.line(vis, (int(centroids[1][0]), int(centroids[1][1])), mid, (255, 255, 255), 1)
            cv2.circle(vis, mid, 12, (0, 0, 255), 2)
            cv2.putText(
                vis,
                f"COLLISION in {t_frames / fps:.2f}s",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )

        out.write(vis)
        cv2.imshow("Lucas-Kanade Optical Flow", vis)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        prev_gray = curr_gray

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Saved video to: {output_video_path}")

   # Save Deliverable 3: Individual trajectory plot with linear-fit collision point
    plt.figure(figsize=(10, 5))

    s1 = np.array(trajectories[0])
    s2 = np.array(trajectories[1])

    plt.plot(s1[:, 0], s1[:, 1], "-o", markersize=3, label="Subject 1")
    plt.scatter(s1[0, 0], s1[0, 1], s=80, marker="s", label="Subject 1 Start")

    plt.plot(s2[:, 0], s2[:, 1], "-o", markersize=3, label="Subject 2")
    plt.scatter(s2[0, 0], s2[0, 1], s=80, marker="s", label="Subject 2 Start")

    # Fit straight lines y = m*x + c to each trajectory and find their intersection
    if len(s1) >= 2 and len(s2) >= 2:
      m1, c1 = np.polyfit(s1[:, 0], s1[:, 1], 1)
      m2, c2 = np.polyfit(s2[:, 0], s2[:, 1], 1)

      if abs(m1 - m2) > 1e-4:
        col_x = (c2 - c1) / (m1 - m2)
        col_y = m1 * col_x + c1

        # Draw dashed extrapolated paths to the intersection
        plt.plot([s1[0, 0], col_x], [m1 * s1[0, 0] + c1, col_y], "--", color="tab:blue", alpha=0.6)
        plt.plot([s2[0, 0], col_x], [m2 * s2[0, 0] + c2, col_y], "--", color="tab:orange", alpha=0.6)

        plt.scatter(
            col_x,
            col_y,
            s=180,
            c="red",
            marker="X",
            zorder=5,
            label=f"Predicted Collision ({col_x:.0f}, {col_y:.0f})",
        )
        print(f"Predicted collision point (linear fit): ({col_x:.1f}, {col_y:.1f})")

    plt.gca().invert_yaxis()
    plt.xlim(0, width)
    plt.ylim(height, 0)
    plt.xlabel("X (pixels)")
    plt.ylabel("Y (pixels)")
    plt.title("Subject Trajectories & Predicted Collision Point")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(output_plot_path), dpi=150)
    plt.close()
    print(f"Saved trajectory plot to: {output_plot_path}")

if __name__ == "__main__":
    run_tracking(
        video_source=BASE_DIR / "inputs" / "test_video.mp4",
        output_video_path=BASE_DIR / "outputs" / "lk_demo.mp4",
        output_plot_path=BASE_DIR / "outputs" / "trajectories_collision.png",
        initial_start_sec=5.0,
        end_time_sec=7.8,
        win_size=15,
        eig_thresh=1e-2,
        max_step_px=12.0,
        min_good_pts=3,
        collision_radius=40.0,
    )