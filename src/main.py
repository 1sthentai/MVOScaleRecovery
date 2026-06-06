'''
this code is modified from monovo
the processure is as follows:
1. read image (supports KITTI auto-discovery or image list file)
2. initial the camera parameter
3. feature detection and tracking
4. calculate the camera motion and 3d coordinates of the tracked feature points
5. figure out which points is on the road and calculation the road model based on the points
6. got the scale parameter, and smooth it

# 3+4 is done by vo.update
# 5+6 is done by scale_estimator

Usage:
    # KITTI auto-discovery mode (recommended):
    python main.py --kitti-root /path/to/KITTI --seq 00
    python main.py --kitti-root /path/to/KITTI --seq 00 --use-gt-scale

    # Old image-list mode (backward compatible):
    python main.py dataset/kitti_image_00.txt [tag]
'''
import sys
import os
import argparse
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from thirdparty.MonocularVO.visual_odometry import PinholeCamera, VisualOdometry
from rescale import ScaleEstimator
import param


# ---------------------------------------------------------------------------
# KITTI data loading utilities
# ---------------------------------------------------------------------------

def load_calib_from_kitti(calib_path):
    """Load camera intrinsics from KITTI calib.txt (P2 = left color camera).

    KITTI calib.txt P2 format after split:
      P2: fx 0 cx -fx*bx 0 fy cy 0 0 0 1 0
    Returns (fx, fy, cx, cy).
    """
    with open(calib_path, 'r') as f:
        for line in f:
            if line.startswith('P2:'):
                parts = line.strip().split()
                return (float(parts[1]), float(parts[6]),
                        float(parts[3]), float(parts[7]))
    raise ValueError(f"P2 projection matrix not found in {calib_path}")


def load_gt_poses(pose_path):
    """Load KITTI ground truth poses as Nx12 array (3x4 matrices flattened)."""
    poses = []
    with open(pose_path, 'r') as f:
        for line in f:
            tokens = line.strip().split()
            poses.append([float(t) for t in tokens])
    return np.array(poses)


def get_gt_scale(gt_poses, frame_id):
    """Compute inter-frame scale from KITTI ground truth poses.

    Returns the Euclidean distance between consecutive GT positions.
    Reference: ScaleRecovery/visual_odometry.py _gt_scale() method.
    """
    if gt_poses is None or frame_id < 1 or frame_id >= len(gt_poses):
        return None
    prev = gt_poses[frame_id - 1]
    curr = gt_poses[frame_id]
    dx = curr[3] - prev[3]
    dy = curr[7] - prev[7]
    dz = curr[11] - prev[11]
    return np.sqrt(dx * dx + dy * dy + dz * dz)


def get_gt_positions(gt_poses):
    """Extract absolute (x, y, z) positions from KITTI pose matrices."""
    return np.stack([gt_poses[:, 3], gt_poses[:, 7], gt_poses[:, 11]], axis=1)


def discover_kitti_images(kitti_root, seq):
    """Find images in KITTI default directory structure.

    Checks {kitti_root}/sequences/{seq}/image_2/ first (color),
    then falls back to image_0/ (grayscale left).
    """
    seq_dir = os.path.join(kitti_root, 'sequences', seq)
    for img_subdir in ['image_2', 'image_0']:
        img_dir = os.path.join(seq_dir, img_subdir)
        if os.path.isdir(img_dir):
            images = sorted([
                os.path.join(img_dir, f)
                for f in os.listdir(img_dir)
                if f.lower().endswith(('.png', '.jpg', '.jpeg'))
            ])
            if images:
                return images
    raise FileNotFoundError(
        f"No images found in {seq_dir}/image_2/ or image_0/")


def discover_kitti_calib(kitti_root, seq):
    """Find calib.txt in KITTI default structure."""
    calib_path = os.path.join(kitti_root, 'sequences', seq, 'calib.txt')
    if not os.path.isfile(calib_path):
        raise FileNotFoundError(f"calib.txt not found at {calib_path}")
    return calib_path


def discover_kitti_poses(kitti_root, seq):
    """Find ground truth poses in KITTI default structure, or None."""
    pose_path = os.path.join(kitti_root, 'poses', f'{seq}.txt')
    if os.path.isfile(pose_path):
        return pose_path
    return None


# ---------------------------------------------------------------------------
# Trajectory plotting
# ---------------------------------------------------------------------------

def plot_trajectory(est_path, gt_poses, save_path):
    """Plot 2D top-down trajectory: estimated (green) vs ground truth (blue)."""
    est = np.array(est_path)
    plt.figure(figsize=(10, 10))
    plt.plot(est[:, 3], est[:, 11], 'g-', label='Estimated', linewidth=0.8)

    if gt_poses is not None:
        gt_positions = get_gt_positions(gt_poses)
        n = min(len(est), len(gt_positions))
        plt.plot(gt_positions[:n, 0], gt_positions[:n, 2], 'b-',
                 label='Ground Truth', linewidth=0.8, alpha=0.7)

    plt.xlabel('x (m)')
    plt.ylabel('z (m)')
    plt.title('Trajectory Comparison')
    plt.legend()
    plt.axis('equal')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Trajectory plot saved to {save_path}")


# ---------------------------------------------------------------------------
# Core VO pipeline (algorithm unchanged from original)
# ---------------------------------------------------------------------------

def run_vo(image_names, fx, fy, cx, cy,
           gt_poses=None, use_gt_scale=False,
           begin_id=0, end_id=None):
    """Core VO pipeline. Same algorithm as original main.py."""

    h, w = cv2.imread(image_names[0]).shape[:2]
    print(f"Camera: fx={fx} fy={fy} cx={cx} cy={cy}")
    print(f"Image: {w}x{h}")

    cam = PinholeCamera(w, h, fx, fy, cx, cy)
    vo = VisualOdometry(cam)
    scale_estimator = ScaleEstimator(absolute_reference=param.camera_h,
                                     window_size=5)

    image_id = 0
    path = [[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]]
    scales = [0]
    error = [100]
    pitchs = []
    motions = []
    feature2ds = []
    feature3ds = []
    move_flags = []
    scale = 1

    img_last = []

    for image_name in image_names:
        if image_id < begin_id:
            image_id += 1
            continue
        if end_id is not None and image_id > end_id:
            break

        print(image_name)
        if len(image_name) == 0:
            break

        img = cv2.imread(image_name, 0)
        img = cv2.resize(img, (cam.width, cam.height))
        img_bgr = cv2.imread(image_name)

        move_flag = vo.update(img, image_id)
        print(move_flag)

        if (not move_flag) and image_id > 1:
            path.append(path[-1])
            motions.append([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0])
            scales.append(0)
            error.append(0)
            feature2ds.append([])
            feature3ds.append([])
            image_id += 1
            move_flags.append(move_flag)
            continue

        if image_id > begin_id:
            feature2d = vo.feature3d[:, 0:2].copy()
            feature2d[:, 0] = feature2d[:, 0] * cam.fx / vo.feature3d[:, 2] + cam.cx
            feature2d[:, 1] = feature2d[:, 1] * cam.fx / vo.feature3d[:, 2] + cam.cy
            feature3ds.append(vo.feature3d.copy())
            feature2ds.append(feature2d.copy())
            move_flags.append(True)

            print('feature number', vo.feature3d.shape)

            if vo.feature3d.shape[0] > param.minimum_feature_for_scale:
                pitch = scale_estimator.initial_estimation(
                    vo.motion_t.reshape(-1))
                pitchs.append(pitch)

                if use_gt_scale and gt_poses is not None:
                    gt_s = get_gt_scale(gt_poses, image_id)
                    if gt_s is not None and gt_s > 0.01:
                        scale = gt_s
                        std = 0
                    else:
                        scale, std = scale_estimator.scale_calculation(
                            vo.feature3d, feature2d, img_bgr)
                else:
                    scale, std = scale_estimator.scale_calculation(
                        vo.feature3d, feature2d, img_bgr)

                R, t = vo.get_current_state(scale)
                M = np.zeros((3, 4))
                M[:, 0:3] = R
                M[:, 3] = t.reshape(-1)
                M = M.reshape(-1)
                motion = np.zeros((3, 4))
                motion[:, 0:3] = vo.motion_R
                motion[:, 3] = vo.motion_t.reshape(-1)
                motion = motion.reshape(-1)
                path.append(M)
                motions.append(motion)
                scales.append(scale)
                error.append(std)
            else:
                path.append(path[-1])
                motions.append(motions[-1])
                scales.append(scales[-1])
                error.append(error[-1])

            print('id  ', image_id, ' scale ', scale)

        img_last = img_bgr.copy()
        image_id += 1

    return {
        'path': path,
        'motions': motions,
        'scales': scales,
        'error': error,
        'pitchs': pitchs,
        'feature3ds': feature3ds,
        'feature2ds': feature2ds,
        'move_flags': move_flags,
    }


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main():
    # ---- Parse arguments: detect KITTI vs old mode ----
    if len(sys.argv) > 1 and sys.argv[1].startswith('--'):
        # ================================================
        # New KITTI auto-discovery mode
        # ================================================
        parser = argparse.ArgumentParser(
            description='Monocular VO with Scale Recovery (KITTI)')
        parser.add_argument('--kitti-root', required=True,
                            help='KITTI dataset root directory')
        parser.add_argument('--seq', default='00',
                            help='Sequence number (default: 00)')
        parser.add_argument('--use-gt-scale', action='store_true',
                            help='Use GT inter-frame scale from pose file')
        parser.add_argument('--tag', default='.test_001',
                            help='Output filename tag')
        parser.add_argument('--output-dir', default='result',
                            help='Output directory')
        parser.add_argument('--begin', type=int, default=0)
        parser.add_argument('--end', type=int, default=None)
        parser.add_argument('--no-plot', action='store_true',
                            help='Skip trajectory plotting')
        args = parser.parse_args()

        kitti_root = args.kitti_root
        seq = args.seq
        tag = args.tag
        use_gt_scale = args.use_gt_scale
        output_dir = args.output_dir
        begin_id = args.begin
        end_id = args.end
        do_plot = not args.no_plot

        # Auto-discover files from KITTI structure
        calib_path = discover_kitti_calib(kitti_root, seq)
        fx, fy, cx, cy = load_calib_from_kitti(calib_path)
        print(f"Calib loaded from: {calib_path}")

        image_names = discover_kitti_images(kitti_root, seq)
        print(f"Found {len(image_names)} images")

        pose_path = discover_kitti_poses(kitti_root, seq)
        gt_poses = None
        if pose_path:
            gt_poses = load_gt_poses(pose_path)
            print(f"Loaded {len(gt_poses)} GT poses from: {pose_path}")
        else:
            print(f"No GT poses found at "
                  f"{os.path.join(kitti_root, 'poses', f'{seq}.txt')}")

        if use_gt_scale and gt_poses is None:
            print("Warning: --use-gt-scale set but no pose file found, "
                  "falling back to geometry-based scale")

        seq_name = seq
        res_addr = os.path.join(output_dir, f'kitti_{seq}_')

    else:
        # ================================================
        # Old image-list mode (backward compatible)
        # ================================================
        if len(sys.argv) < 2:
            print("Usage:")
            print("  KITTI mode:  python main.py --kitti-root <dir> --seq XX")
            print("  Old mode:    python main.py <image_list.txt> [tag]")
            sys.exit(1)

        images_path = sys.argv[1]
        print(images_path)
        seq = os.path.basename(images_path).split('_')[-1][:2]
        print(f"Sequence: {seq}")

        tag = sys.argv[2] if len(sys.argv) > 2 else '.test_001'
        use_gt_scale = False
        gt_poses = None
        begin_id = 0
        end_id = None
        output_dir = 'result'
        do_plot = True

        # Load calib (old custom format: flat space-separated file)
        calib_path = os.path.join('dataset', f'{seq}_calib.txt')
        with open(calib_path) as f:
            calib = f.read().split(' ')
        fx = float(calib[1])
        cx = float(calib[3])
        fy = float(calib[1])  # old format uses single focal length
        cy = float(calib[7])

        seq_name = seq
        base = os.path.basename(images_path)
        base_no_ext = base.rsplit('.', 1)[0] if '.' in base else base
        res_addr = os.path.join(output_dir, base_no_ext + '_')

        # Read image list
        with open(images_path) as f:
            f.readline()  # skip first line (directory path)
            image_names = [l for l in f.read().split('\n') if l]

    print(f"Output prefix: {res_addr}, tag: {tag}")

    # ---- Run VO pipeline (algorithm unchanged) ----
    results = run_vo(image_names, fx, fy, cx, cy,
                     gt_poses=gt_poses, use_gt_scale=use_gt_scale,
                     begin_id=begin_id, end_id=end_id)

    # ---- Save results ----
    os.makedirs(output_dir, exist_ok=True)

    data_to_save = {
        'motions': results['motions'],
        'feature3ds': results['feature3ds'],
        'feature2ds': results['feature2ds'],
        'move_flags': results['move_flags'],
    }
    np.save(res_addr + 'result.npy' + tag, data_to_save)
    np.savetxt(res_addr + 'path.txt' + tag, results['path'])
    np.savetxt(res_addr + 'motions.txt' + tag, results['motions'])
    np.savetxt(res_addr + 'scales.txt' + tag, results['scales'][1:])
    np.savetxt(res_addr + 'error.txt' + tag, results['error'])
    np.savetxt(res_addr + 'pitch.txt' + tag, results['pitchs'])

    print(f"Results saved to {output_dir}/")

    # ---- Plot trajectory ----
    if do_plot:
        plot_path = res_addr + 'trajectory.png'
        plot_trajectory(results['path'], gt_poses, plot_path)


if __name__ == '__main__':
    main()
