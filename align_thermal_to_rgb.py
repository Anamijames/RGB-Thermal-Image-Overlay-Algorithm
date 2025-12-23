#!/usr/bin/env python3
"""
Align thermal images (_T.JPG) to their corresponding RGB images (_Z.JPG)
and save the aligned thermal images with suffix _AT.JPG in an output folder.

This script looks for pairs named:
  XXXX_T.JPG  (thermal)
  XXXX_Z.JPG  (rgb)

Requirements:
  pip install -r requirements.txt

Usage:
  python align_thermal_to_rgb.py --input-dir "input-images" --output-dir "aligned-output"

Algorithm:
  - Resize thermal to match RGB size
  - Use OpenCV ECC (Enhanced Correlation Coefficient) image alignment
    with a homography motion model. If that fails, fallback to affine.
  - Warp the thermal image to RGB coordinate frame and save.

"""
from __future__ import annotations

import argparse
import os
import re
from typing import List, Tuple

import cv2
import numpy as np
import shutil


def find_pairs(input_dir: str) -> List[Tuple[str, str, str]]:
    """Find matching image pairs in the input directory.

    Returns a list of tuples: (identifier, thermal_path, rgb_path)
    """
    files = os.listdir(input_dir)
    pairs: List[Tuple[str, str, str]] = []
    # find thermal files (case-insensitive) and look for matching rgb files
    t_pattern = re.compile(r"^(.+)_T\.(jpg|jpeg)$", flags=re.IGNORECASE)
    z_pattern = re.compile(r"^(.+)_Z\.(jpg|jpeg)$", flags=re.IGNORECASE)

    # Build a map of identifiers to rgb filenames for quick lookup
    rgb_map = {}
    for f in files:
        mz = z_pattern.match(f)
        if mz:
            ident_z = mz.group(1)
            # store original filename
            rgb_map[ident_z.lower()] = f

    for f in files:
        m = t_pattern.match(f)
        if not m:
            continue
        ident = m.group(1)
        thermal = f
        rgb_entry = rgb_map.get(ident.lower())
        if rgb_entry:
            pairs.append((ident, os.path.join(input_dir, thermal), os.path.join(input_dir, rgb_entry)))

    pairs.sort()
    return pairs


def preprocess_for_ecc(img_gray: np.ndarray) -> np.ndarray:
    """Preprocess grayscale image to improve ECC matching: resize already done by caller.
    - Apply CLAHE (adaptive histogram equalization)
    - Convert to float32
    """
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    img_eq = clahe.apply(img_gray)
    return img_eq.astype(np.float32)


def _ncc_score(a: np.ndarray, b: np.ndarray) -> float:
    """Normalized cross-correlation score between two single-channel images.
    Both must be same shape and dtype float32 or convertible.
    Returns correlation in [-1,1]."""
    a_f = a.flatten().astype(np.float32)
    b_f = b.flatten().astype(np.float32)
    # subtract mean
    a_f -= a_f.mean()
    b_f -= b_f.mean()
    denom = (np.linalg.norm(a_f) * np.linalg.norm(b_f))
    if denom == 0:
        return -1.0
    return float(np.dot(a_f, b_f) / denom)


def try_ecc(template: np.ndarray, input_img: np.ndarray, warp_mode: int, init_warp: np.ndarray | None = None) -> Tuple[bool, np.ndarray, float]:
    """Attempt ECC alignment on given preprocessed template and input images.
    Returns (success, warp_matrix, correlation)
    """
    # initialize warp matrix
    if init_warp is not None:
        try:
            warp_matrix = init_warp.astype(np.float32).copy()
        except Exception:
            warp_matrix = None
    else:
        warp_matrix = None
    if warp_matrix is None:
        if warp_mode == cv2.MOTION_HOMOGRAPHY:
            warp_matrix = np.eye(3, 3, dtype=np.float32)
        else:
            warp_matrix = np.eye(2, 3, dtype=np.float32)

    number_of_iterations = 5000
    termination_eps = 1e-6
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, number_of_iterations, termination_eps)
    try:
        # If an initial warp is provided, pass it to ECC to refine (works for homography and affine)
        cc, warp_matrix = cv2.findTransformECC(template, input_img, warp_matrix, warp_mode, criteria)
        return True, warp_matrix, float(cc)
    except cv2.error:
        return False, warp_matrix, -1.0


def align_thermal_to_rgb(thermal_path: str, rgb_path: str, warp_mode=cv2.MOTION_HOMOGRAPHY) -> Tuple[np.ndarray, str, float]:
    """Align the thermal image to the RGB image coordinate frame.

    This routine performs multiple alignment attempts and selects the best result using
    a normalized cross-correlation score on grayscale images. Attempts include:
      - ECC on grayscale
      - ECC on edge images (Canny)
      - Feature-based homography (ORB + RANSAC)

    Returns the warped thermal image (BGR) with same size as RGB.
    """
    rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
    thermal = cv2.imread(thermal_path, cv2.IMREAD_COLOR)
    if rgb is None:
        raise FileNotFoundError(f"Could not read RGB image: {rgb_path}")
    if thermal is None:
        raise FileNotFoundError(f"Could not read thermal image: {thermal_path}")

    h, w = rgb.shape[:2]
    thermal_resized = cv2.resize(thermal, (w, h), interpolation=cv2.INTER_LINEAR)

    rgb_gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    thermal_gray = cv2.cvtColor(thermal_resized, cv2.COLOR_BGR2GRAY)

    # Preprocess for ECC
    template_ecc = preprocess_for_ecc(rgb_gray)
    input_ecc = preprocess_for_ecc(thermal_gray)

    # Evaluate candidate methods and pick the best valid result
    candidates = []  # tuples (method_name, warped_image, score, extra_info)

    # ECC homography on grayscale
    ok, warp_matrix, cc = try_ecc(template_ecc, input_ecc, cv2.MOTION_HOMOGRAPHY)
    if ok:
        try:
            warped = cv2.warpPerspective(thermal_resized, warp_matrix, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
            score = _ncc_score(rgb_gray.astype(np.float32), cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY).astype(np.float32))
            valid = True
            # If warp_matrix looks degenerate, mark invalid
            if warp_matrix is None:
                valid = False
            candidates.append(("ecc_homography", warped, score, {"cc": cc, "valid": valid, "warp": warp_matrix}))
        except Exception:
            pass

    # ECC on edge images
    try:
        rgb_edges = cv2.Canny(rgb_gray, 50, 150)
        th_edges = cv2.Canny(thermal_gray, 50, 150)
        rgb_edges_f = preprocess_for_ecc(rgb_edges)
        th_edges_f = preprocess_for_ecc(th_edges)
        ok2, warp_matrix2, cc2 = try_ecc(rgb_edges_f, th_edges_f, cv2.MOTION_HOMOGRAPHY)
        if ok2:
            warped2 = cv2.warpPerspective(thermal_resized, warp_matrix2, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
            score2 = _ncc_score(rgb_gray.astype(np.float32), cv2.cvtColor(warped2, cv2.COLOR_BGR2GRAY).astype(np.float32))
            candidates.append(("ecc_edges", warped2, score2, {"cc": cc2, "warp": warp_matrix2}))
    except Exception:
        pass

    # Feature-based homography, then refine with ECC if possible
    feat_res = feature_based_homography(thermal_gray, rgb_gray)
    if feat_res is not None:
        try:
            H, mask, kp1, kp2, good = feat_res
            if H is not None and is_reasonable_homography(H):
                # preliminary warp
                warped3 = cv2.warpPerspective(thermal_resized, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                score3 = _ncc_score(rgb_gray.astype(np.float32), cv2.cvtColor(warped3, cv2.COLOR_BGR2GRAY).astype(np.float32))
                # attempt to refine homography using ECC (starts from H)
                try:
                    ok_refine, warp_refined, cc_ref = try_ecc(template_ecc, input_ecc, cv2.MOTION_HOMOGRAPHY, init_warp=H)
                    if ok_refine:
                        warped_refined = cv2.warpPerspective(thermal_resized, warp_refined, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                        score_ref = _ncc_score(rgb_gray.astype(np.float32), cv2.cvtColor(warped_refined, cv2.COLOR_BGR2GRAY).astype(np.float32))
                        if score_ref >= score3 - 1e-6:
                            candidates.append(("features_homography_ecc_refined", warped_refined, score_ref, {"cc": cc_ref, "H_inliers": int(mask.sum()), "kp1": kp1, "kp2": kp2, "good_matches": good, "H": H, "mask": mask}))
                        else:
                            candidates.append(("features_homography", warped3, score3, {"H_score": score3, "H_inliers": int(mask.sum()), "kp1": kp1, "kp2": kp2, "good_matches": good, "H": H, "mask": mask}))
                    else:
                        candidates.append(("features_homography", warped3, score3, {"H_score": score3, "H_inliers": int(mask.sum()), "kp1": kp1, "kp2": kp2, "good_matches": good, "H": H, "mask": mask}))
                except Exception:
                    candidates.append(("features_homography", warped3, score3, {"H_score": score3, "H_inliers": int(mask.sum()), "kp1": kp1, "kp2": kp2, "good_matches": good, "H": H, "mask": mask}))
        except Exception:
            pass

    # ECC affine fallback
    ok_aff, warp_aff, cc_aff = try_ecc(template_ecc, input_ecc, cv2.MOTION_AFFINE)
    if ok_aff:
        try:
            warped_aff = cv2.warpAffine(thermal_resized, warp_aff, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
            score_aff = _ncc_score(rgb_gray.astype(np.float32), cv2.cvtColor(warped_aff, cv2.COLOR_BGR2GRAY).astype(np.float32))
            candidates.append(("ecc_affine", warped_aff, score_aff, {"cc": cc_aff, "warp": warp_aff}))
        except Exception:
            pass

    # Always include the direct resized thermal as a baseline
    baseline_score = _ncc_score(rgb_gray.astype(np.float32), thermal_gray.astype(np.float32))
    candidates.append(("resized_baseline", thermal_resized, baseline_score, {}))

    # Choose candidate with highest score but prefer affine/resized if a homography is extreme
    candidates_sorted = sorted(candidates, key=lambda x: x[2], reverse=True)
    # If top candidate is a homography but fails sanity, try next
    chosen = None
    for method, warped_img, score, info in candidates_sorted:
        if method in ("ecc_homography", "ecc_edges", "features_homography", "features_homography_ecc_refined"):
            # if we have warp matrix, check sanity if available
            warp = info.get("warp") if info.get("warp") is not None else info.get("H")
            if method.startswith("ecc") and info.get("warp") is not None:
                # ECC warp is allowed only if we get reasonable NCC and warp is not degenerate
                if score < baseline_score - 0.02:
                    # don't accept homography if it's worse than baseline by margin
                    continue
            # features homography already validated earlier (and refined H also)
        # accept this candidate
        chosen = (method, warped_img, score, info)
        break

    if chosen is None:
        # fallback to baseline
        return thermal_resized

    # return warped image, method name and score
    method = chosen[0]
    warped_img = chosen[1]
    score = float(chosen[2])
    info = chosen[3] if len(chosen) > 3 else {}
    return warped_img, method, score, info


def feature_based_homography(thermal_gray: np.ndarray, rgb_gray: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, list, list, list]]:
    """Try feature matching (ORB) and compute homography. Returns H or None on failure.

    Inputs should be single-channel uint8 images of same size.
    """
    try:
        # Create ORB detector
        orb = cv2.ORB_create(2000)
        kp1, des1 = orb.detectAndCompute(thermal_gray, None)
        kp2, des2 = orb.detectAndCompute(rgb_gray, None)
        if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
            return None

        # Match with Hamming
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        matches = matcher.knnMatch(des1, des2, k=2)

        # Lowe's ratio test
        good = []
        for m_n in matches:
            if len(m_n) != 2:
                continue
            m, n = m_n
            if m.distance < 0.75 * n.distance:
                good.append(m)

        if len(good) < 8:
            # try AKAZE as alternative (better cross-domain robustness sometimes)
            try:
                ak = cv2.AKAZE_create()
                ak_kp1, ak_des1 = ak.detectAndCompute(thermal_gray, None)
                ak_kp2, ak_des2 = ak.detectAndCompute(rgb_gray, None)
                if ak_des1 is not None and ak_des2 is not None and len(ak_kp1) >= 8 and len(ak_kp2) >= 8:
                    matcher2 = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
                    matches2 = matcher2.knnMatch(ak_des1, ak_des2, k=2)
                    good2 = []
                    for m_n in matches2:
                        if len(m_n) != 2:
                            continue
                        m, n = m_n
                        if m.distance < 0.75 * n.distance:
                            good2.append(m)
                    if len(good2) >= 8:
                        # use akaze results
                        src_pts = np.float32([ak_kp1[m.queryIdx].pt for m in good2]).reshape(-1, 1, 2)
                        dst_pts = np.float32([ak_kp2[m.trainIdx].pt for m in good2]).reshape(-1, 1, 2)
                        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
                        if mask is None:
                            return None
                        inliers = int(mask.sum())
                        if inliers < 8:
                            return None
                        return H, mask.ravel(), ak_kp1, ak_kp2, good2
            except Exception:
                pass
            return None

        src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        # require sufficient inliers
        if mask is None:
            return None
        inliers = int(mask.sum())
        if inliers < 8:
            return None
        # return homography, inlier mask, keypoints and good matches for diagnostics
        return H, mask.ravel(), kp1, kp2, good
    except Exception:
        return None


def is_reasonable_homography(H: np.ndarray) -> bool:
    """Basic sanity checks on a homography matrix to avoid extreme warps.
    Returns True if H appears reasonable.
    """
    try:
        H = H.astype(np.float64)
        if H.shape != (3, 3):
            return False
        # normalize
        if abs(H[2, 2]) < 1e-8:
            return False
        H = H / H[2, 2]
        A = H[0:2, 0:2]
        # singular values of linear part
        s = np.linalg.svd(A, compute_uv=False)
        if s is None or len(s) < 2:
            return False
        s1, s2 = s[0], s[1]
        # avoid degenerate or extreme scale changes
        if s2 <= 0:
            return False
        scale_ratio = s1 / s2 if s2 > 0 else 1e9
        if scale_ratio > 10 or s1 > 10 or s2 < 0.05:
            return False
        # perspective components shouldn't be huge for near-planar scenes
        p = np.abs(H[2, 0:2])
        if np.max(p) > 0.05:
            # allow moderate perspective but reject huge values
            return False
        return True
    except Exception:
        return False


def draw_feature_matches(rgb_img: np.ndarray, thermal_img: np.ndarray, kp1, kp2, good_matches, mask, out_path: str):
    """Draw matched keypoints and save to out_path. Inliers (mask==1) are drawn in green; others in red."""
    try:
        # convert keypoints lists if necessary
        if kp1 is None or kp2 is None:
            return
        # create color image showing matches
        # drawMatches expects list of DMatch objects and keypoints
        # use mask to highlight inliers
        matchesMask = None
        if mask is not None:
            # mask corresponds to good_matches order
            matchesMask = [[int(m)] for m in mask]
        # draw with flags
        vis = cv2.drawMatches(thermal_img, kp1, rgb_img, kp2, good_matches, None,
                              matchColor=(0,255,0), singlePointColor=(0,0,255), matchesMask=None, flags=2)
        cv2.imwrite(out_path, vis)
    except Exception:
        pass


def save_aligned(ident: str, warped: np.ndarray, output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    out_name = f"{ident}_AT.JPG"
    out_path = os.path.join(output_dir, out_name)
    # Write with reasonable JPEG quality
    cv2.imwrite(out_path, warped, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return out_path


def create_overlay(rgb_path: str, warped_thermal: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Create a quick visual overlay: apply a colormap to the thermal and blend onto RGB.
    This file is for visualization only and is NOT required by the primary output.
    """
    # read rgb fresh so we don't modify or rely on in-memory variants
    rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(warped_thermal, cv2.COLOR_BGR2GRAY)
    # Normalize then apply colormap
    norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    colored = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(rgb, 1.0 - alpha, colored, alpha, 0)
    return overlay


def main():
    parser = argparse.ArgumentParser(description="Align thermal images to RGB images and save aligned thermal images")
    parser.add_argument("--input-dir", default="input-images", help="Directory with input images")
    parser.add_argument("--output-dir", default="aligned-output", help="Directory to write aligned thermal images")
    parser.add_argument("--write-overlay", action="store_true", help="Also write a colored overlay image for visual checking")
    parser.add_argument("--force-feature", action="store_true", help="Force using feature-based alignment instead of ECC (useful for difficult spectral pairs)")
    args = parser.parse_args()

    parser.add_argument("--control-file", default=None, help="Optional CSV with manual control points: identifier,x_rgb,y_rgb,x_thermal,y_thermal (one or more rows per identifier)")
    args = parser.parse_args()

    # load control points if provided
    control_map = {}
    if args.control_file:
        try:
            import csv
            with open(args.control_file, newline="", encoding="utf-8") as fh:
                reader = csv.reader(fh)
                for row in reader:
                    if len(row) < 5:
                        continue
                    ident = row[0].strip()
                    x_r = float(row[1]); y_r = float(row[2]); x_t = float(row[3]); y_t = float(row[4])
                    control_map.setdefault(ident, []).append((x_t, y_t, x_r, y_r))
            print(f"Loaded control points for {len(control_map)} identifiers from {args.control_file}")
        except Exception as e:
            print(f"Failed to read control file: {e}")

    pairs = find_pairs(args.input_dir)
    if not pairs:
        print(f"No image pairs found in {args.input_dir}. Looking for files like XXXX_T.JPG and XXXX_Z.JPG")
        return

    print(f"Found {len(pairs)} pairs. Processing...")
    # If overlays are not requested, remove any existing overlay files in the output dir
    if not args.write_overlay and os.path.isdir(args.output_dir):
        try:
            for fn in os.listdir(args.output_dir):
                if re.search(r"_overlay\.(jpg|jpeg)$", fn, flags=re.IGNORECASE):
                    try:
                        os.remove(os.path.join(args.output_dir, fn))
                    except Exception:
                        pass
        except Exception:
            pass
    # prepare CSV report
    report_rows = []

    for ident, tpath, zpath in pairs:
        try:
            if ident in control_map:
                # use manual control points for this identifier
                pts = control_map[ident]
                src = np.float32([[p[0], p[1]] for p in pts])
                dst = np.float32([[p[2], p[3]] for p in pts])
                if len(pts) >= 4:
                    H_manual, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
                elif len(pts) >= 3:
                    # affine estimation from 3 points
                    H_manual = None
                    try:
                        M = cv2.getAffineTransform(src[:3], dst[:3])
                        # convert to homography 3x3
                        H_manual = np.vstack([M, [0,0,1.0]])
                    except Exception:
                        H_manual = None
                else:
                    H_manual = None

                if H_manual is not None and is_reasonable_homography(H_manual):
                    rgb = cv2.imread(zpath, cv2.IMREAD_COLOR)
                    thermal = cv2.imread(tpath, cv2.IMREAD_COLOR)
                    h, w = rgb.shape[:2]
                    thermal_resized = cv2.resize(thermal, (w, h), interpolation=cv2.INTER_LINEAR)
                    warped = cv2.warpPerspective(thermal_resized, H_manual, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    method_used = 'manual_homography'
                    score_used = _ncc_score(cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY).astype(np.float32), cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY).astype(np.float32))
                else:
                    print(f"Insufficient/invalid control points for {ident}; falling back to automatic methods.")
                    # proceed to automatic
                    pass
            if args.force_feature:
                # load images and run feature-based only
                rgb = cv2.imread(zpath, cv2.IMREAD_COLOR)
                thermal = cv2.imread(tpath, cv2.IMREAD_COLOR)
                if rgb is None or thermal is None:
                    raise FileNotFoundError("Could not read images for feature-based alignment")
                # resize thermal
                h, w = rgb.shape[:2]
                thermal_resized = cv2.resize(thermal, (w, h), interpolation=cv2.INTER_LINEAR)
                feat_res = feature_based_homography(cv2.cvtColor(thermal_resized, cv2.COLOR_BGR2GRAY), cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY))
                if feat_res is not None:
                    H, mask, kp1, kp2, good = feat_res
                else:
                    H = None
                    mask = None
                    kp1 = kp2 = good = None
                if H is not None and is_reasonable_homography(H):
                    warped = cv2.warpPerspective(thermal_resized, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    method_used = 'features_homography'
                    score_used = _ncc_score(cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY).astype(np.float32), cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY).astype(np.float32))
                    info_used = {"H_inliers": int(mask.sum()) if mask is not None else 0, "kp1": kp1, "kp2": kp2, "good_matches": good, "H": H, "mask": mask}
                else:
                    warped = thermal_resized
                    method_used = 'baseline_resized'
                    score_used = _ncc_score(cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY).astype(np.float32), cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY).astype(np.float32))
                    info_used = {}
            else:
                warped, method_used, score_used, info_used = align_thermal_to_rgb(tpath, zpath)
            out = save_aligned(ident, warped, args.output_dir)
            # Copy the original RGB into output folder so the output folder contains both aligned thermal and the RGB (unchanged)
            try:
                rgb_out_name = os.path.basename(zpath)
                rgb_out_path = os.path.join(args.output_dir, rgb_out_name)
                shutil.copy2(zpath, rgb_out_path)
            except Exception:
                rgb_out_path = None

            print(f"Saved aligned thermal: {out}")
            if rgb_out_path:
                print(f"Copied RGB file to output (unchanged): {rgb_out_path}")
            if args.write_overlay:
                overlay = create_overlay(zpath, warped, alpha=0.45)
                ov_name = f"{ident}_overlay.JPG"
                ov_path = os.path.join(args.output_dir, ov_name)
                cv2.imwrite(ov_path, overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                print(f"Saved overlay: {ov_path}")
            report_rows.append((ident, method_used, out, score_used))
            # diagnostics: if feature matches exist, write match visualization and side-by-side comparison
            try:
                diag_dir = os.path.join(args.output_dir, "diagnostics")
                os.makedirs(diag_dir, exist_ok=True)
                if info_used and info_used.get("good_matches"):
                    # draw matches
                    rgb_img = cv2.imread(zpath, cv2.IMREAD_COLOR)
                    thermal_img = cv2.imread(tpath, cv2.IMREAD_COLOR)
                    # resize thermal to rgb size for visualization
                    if rgb_img is not None and thermal_img is not None:
                        h, w = rgb_img.shape[:2]
                        thermal_resized_vis = cv2.resize(thermal_img, (w, h), interpolation=cv2.INTER_LINEAR)
                        match_vis_path = os.path.join(diag_dir, f"{ident}_matches.jpg")
                        draw_feature_matches(rgb_img, thermal_resized_vis, info_used.get("kp2"), info_used.get("kp1"), info_used.get("good_matches"), info_used.get("mask"), match_vis_path)
                        # side-by-side comparison (RGB | aligned thermal)
                        aligned_img = cv2.imread(out)
                        if aligned_img is not None:
                            side = cv2.hconcat([rgb_img, aligned_img])
                            cv2.imwrite(os.path.join(diag_dir, f"{ident}_compare.jpg"), side)
            except Exception:
                pass
        except Exception as e:
            print(f"Failed to process {ident}: {e}")
            report_rows.append((ident, 'failed', '', 0.0))

    # write CSV report
    try:
        import csv
        rpt_path = os.path.join(args.output_dir, "alignment_report.csv")
        with open(rpt_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["identifier", "method", "aligned_path", "score"])
            for r in report_rows:
                writer.writerow(r)
        print(f"Wrote report: {rpt_path}")
    except Exception:
        pass


def interactive_collect_points(rgb_path: str, thermal_path: str, out_csv: str):
    """Simple OpenCV GUI to collect matching control points.

    Usage:
      - Click a point on the RGB image, then click the corresponding point on the thermal image.
      - Repeat for several points (3+ recommended).
      - Press 's' to save and exit, 'q' to quit without saving.
    """
    rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
    thermal = cv2.imread(thermal_path, cv2.IMREAD_COLOR)
    if rgb is None or thermal is None:
        print("Could not load images for interactive point collection")
        return
    h, w = rgb.shape[:2]
    thermal_resized = cv2.resize(thermal, (w, h), interpolation=cv2.INTER_LINEAR)

    pts = []  # list of tuples (x_t, y_t, x_r, y_r)
    mode = 'rgb'  # expect rgb click first
    last_rgb = None

    display = cv2.hconcat([rgb.copy(), thermal_resized.copy()])

    def on_mouse(event, x, y, flags, param):
        nonlocal mode, last_rgb, display
        if event == cv2.EVENT_LBUTTONDOWN:
            if x < w:
                # clicked on rgb
                if mode != 'rgb':
                    print('Expecting thermal click; click on thermal side (right)')
                    return
                last_rgb = (x, y)
                cv2.circle(display, (x, y), 4, (0, 255, 0), -1)
                mode = 'thermal'
            else:
                # clicked on thermal
                if mode != 'thermal':
                    print('Expecting RGB click first; click on left image')
                    return
                tx = x - w
                ty = y
                cv2.circle(display, (x, y), 4, (0, 0, 255), -1)
                if last_rgb is not None:
                    pts.append((tx, ty, last_rgb[0], last_rgb[1]))
                    print(f'Added pair: rgb={last_rgb} thermal={(tx,ty)}')
                last_rgb = None
                mode = 'rgb'

    cv2.namedWindow('collect')
    cv2.setMouseCallback('collect', on_mouse)

    while True:
        cv2.imshow('collect', display)
        k = cv2.waitKey(10) & 0xFF
        if k == ord('s'):
            # save
            try:
                import csv
                with open(out_csv, 'a', newline='', encoding='utf-8') as fh:
                    writer = csv.writer(fh)
                    for r in pts:
                        writer.writerow([os.path.basename(thermal_path).rsplit('_',1)[0]] + list(r))
                print(f'Saved {len(pts)} points to {out_csv}')
            except Exception as e:
                print('Failed to save control points:', e)
            break
        if k == ord('q'):
            break

    cv2.destroyWindow('collect')


if __name__ == "__main__":
    main()
