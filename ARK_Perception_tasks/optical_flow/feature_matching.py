import cv2
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def match_features(
    img1_path_or_frame,
    img2_path_or_frame,
    output_path,
    max_features=500,
    ratio_thresh=0.75,
):
    img1 = (
        cv2.imread(str(img1_path_or_frame))
        if isinstance(img1_path_or_frame, (str, Path))
        else img1_path_or_frame
    )
    img2 = (
        cv2.imread(str(img2_path_or_frame))
        if isinstance(img2_path_or_frame, (str, Path))
        else img2_path_or_frame
    )

    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # Detect ORB keypoints and compute binary descriptors
    orb = cv2.ORB_create(nfeatures=max_features)
    kp1, des1 = orb.detectAndCompute(gray1, None)
    kp2, des2 = orb.detectAndCompute(gray2, None)

    # Brute-Force matcher with Hamming distance (best for binary ORB descriptors)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn_matches = bf.knnMatch(des1, des2, k=2)

    # Lowe's ratio test to keep only distinctive, reliable matches
    good_matches = []
    for m, n in knn_matches:
        if m.distance < ratio_thresh * n.distance:
            good_matches.append(m)

    good_matches = sorted(good_matches, key=lambda x: x.distance)

    vis = cv2.drawMatches(
        img1, kp1, img2, kp2, good_matches[:50], None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), vis)
    print(f"Found {len(good_matches)} good matches. Saved top 50 to: {output_path}")


if __name__ == "__main__":
    # Pull two frames from the wide shot of test_video.mp4 (e.g., 10 frames apart)
    cap = cv2.VideoCapture(str(BASE_DIR / "inputs" / "test_video.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    start_frame = int(6.5 * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    _, frame1 = cap.read()

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame + 10)
    _, frame2 = cap.read()
    cap.release()

    match_features(frame1, frame2, BASE_DIR / "outputs" / "feature_matches.png")