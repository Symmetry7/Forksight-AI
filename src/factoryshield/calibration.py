"""Validated floor-plane mapping with explicit synthetic or user-measured-unverified provenance."""

from dataclasses import dataclass

import cv2
import numpy as np


class CalibrationError(ValueError):
    """A calibration or requested metric estimate is invalid; never substitute zero metres."""


@dataclass(frozen=True)
class FloorPosition:
    """An accepted floor-plane estimate with explicit provenance, not certified real-world accuracy."""

    x_m: float
    y_m: float
    camera_id: str
    units: str = "m"
    provenance: str = "synthetic_calibration"


def points_array(points, minimum: int = 1) -> np.ndarray:
    """Require an explicit finite Nx2 coordinate array rather than silently reshaping malformed data."""
    try:
        array = np.asarray(points, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise CalibrationError("Coordinates must be finite numeric Nx2 points.") from error
    if array.ndim != 2 or array.shape[1] != 2 or len(array) < minimum or not np.isfinite(array).all():
        raise CalibrationError(f"Require at least {minimum} finite Nx2 points.")
    return array.copy()


def normalized_points(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Center and scale coordinates for dimensionless geometry/conditioning checks, not camera undistortion."""
    center = points.mean(axis=0)
    distance = float(np.sqrt(np.mean(np.sum((points - center) ** 2, axis=1))))
    if not np.isfinite(distance) or distance < 1e-12:
        raise CalibrationError("Coincident control points cannot define a plane mapping.")
    scale = np.sqrt(2) / distance
    transform = np.array([[scale, 0, -scale * center[0]], [0, scale, -scale * center[1]], [0, 0, 1]])
    return (points - center) * scale, transform


def geometry_condition(source: np.ndarray, destination: np.ndarray) -> float:
    """Reject rank-deficient or nearly degenerate correspondences using the normalized DLT design matrix."""
    source, _ = normalized_points(source)
    destination, _ = normalized_points(destination)
    rows = []
    for (horizontal, vertical), (image_horizontal, image_vertical) in zip(source, destination):
        rows.extend([[horizontal, vertical, 1, 0, 0, 0,
                      -image_horizontal * horizontal, -image_horizontal * vertical, -image_horizontal],
                     [0, 0, 0, horizontal, vertical, 1,
                      -image_vertical * horizontal, -image_vertical * vertical, -image_vertical]])
    singular = np.linalg.svd(np.asarray(rows), compute_uv=False)
    condition = float(singular[0] / max(singular[7], np.finfo(float).tiny))
    if not np.isfinite(condition) or condition > 100_000:
        raise CalibrationError("Control-point geometry is collinear, degenerate or poorly conditioned.")
    return condition


def transform_points(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply OpenCV perspectiveTransform after rejecting points at a projective horizon or nonfinite outputs."""
    homogeneous = np.column_stack([points, np.ones(len(points))])
    denominator = homogeneous @ matrix[2]
    tolerance = 1e-10 * np.linalg.norm(matrix[2]) * np.linalg.norm(homogeneous, axis=1)
    if np.any(np.abs(denominator) <= tolerance):
        raise CalibrationError("Point lies at or too close to the projective horizon.")
    result = cv2.perspectiveTransform(points.reshape(-1, 1, 2), matrix).reshape(-1, 2)
    if not np.isfinite(result).all():
        raise CalibrationError("Projection produced invalid coordinates.")
    return result


def box_bottom_center(box) -> tuple[float, float]:
    """Return an ASSUMED box-foot pixel; a detector box alone does not verify contact with the floor."""
    try:
        array = np.asarray(box, dtype=float)
    except (TypeError, ValueError) as error:
        raise CalibrationError("Expected a finite positive-area xyxy box.") from error
    if array.shape != (4,) or not np.isfinite(array).all() or array[2] <= array[0] or array[3] <= array[1]:
        raise CalibrationError("Expected a finite positive-area xyxy box.")
    return float((array[0] + array[2]) / 2), float(array[3])


class FloorCalibration:
    """Fail-closed mapping for one fixed camera and supported floor region; calibration is not safety validation."""

    def __init__(self) -> None:
        """Start explicitly uncalibrated; only fit() creates a usable mapping."""
        self._image_to_floor = None
        self._floor_to_image = None
        self._pixel_hull = None
        self._floor_hull = None
        self._camera_id = None
        self._image_size = None
        self._diagnostics = None
        self._provenance = "synthetic_calibration"

    @property
    def is_calibrated(self) -> bool:
        """Report calibration state without treating an identity matrix as a real calibration."""
        return self._image_to_floor is not None

    @classmethod
    def fit(cls, pixel_points, floor_points_m, *, image_size: tuple[int, int], camera_id: str,
            ransac_threshold_px: float = 3.0, max_rms_px: float = 2.0, seed: int = 42,
            provenance: str = "synthetic_calibration") -> "FloorCalibration":
        """Fit floor-to-image with OpenCV RANSAC in pixels, validate it, then invert to image-to-metres."""
        pixels, floor = points_array(pixel_points, 4), points_array(floor_points_m, 4)
        if provenance not in ("synthetic_calibration", "user_measured_unverified"):
            raise CalibrationError("Calibration provenance must be explicit and supported.")
        if (len(pixels) != len(floor) or len(set(map(tuple, pixels))) != len(pixels)
                or len(set(map(tuple, floor))) != len(floor)):
            raise CalibrationError("Require equally sized, unique pixel/metric correspondences.")
        if (not isinstance(image_size, tuple) or len(image_size) != 2
                or any(type(value) is not int or value < 2 for value in image_size)
                or not isinstance(camera_id, str) or not camera_id.strip()):
            raise CalibrationError("Require a camera ID and (width, height) integer image size.")
        if (not np.isfinite([ransac_threshold_px, max_rms_px]).all()
                or ransac_threshold_px <= 0 or max_rms_px <= 0
                or type(seed) is not int or not 0 <= seed < 2 ** 31):
            raise CalibrationError("Require positive finite pixel tolerances and a nonnegative 32-bit seed.")
        if np.any(pixels < 0) or np.any(pixels > np.array(image_size) - 1):
            raise CalibrationError("Calibration points must be inside the specified image.")
        geometry_condition(floor, pixels)
        cv2.setRNGSeed(seed)
        matrix, mask = cv2.findHomography(floor, pixels, cv2.RANSAC, ransac_threshold_px,
                                           maxIters=2000, confidence=0.995)
        if matrix is None or mask is None or not np.isfinite(matrix).all():
            raise CalibrationError("OpenCV could not fit a finite homography.")
        inliers = mask.ravel().astype(bool)
        if inliers.sum() < 4 or inliers.mean() < 0.75:
            raise CalibrationError("Calibration needs at least four inliers and 75% correspondence agreement.")
        condition = geometry_condition(floor[inliers], pixels[inliers])
        _, floor_normalizer = normalized_points(floor[inliers])
        _, pixel_normalizer = normalized_points(pixels[inliers])
        normalized_matrix = pixel_normalizer @ matrix @ np.linalg.inv(floor_normalizer)
        if np.linalg.cond(normalized_matrix) > 100_000:
            raise CalibrationError("Homography is singular or ill-conditioned after coordinate normalization.")
        try:
            inverse = np.linalg.inv(matrix)
        except np.linalg.LinAlgError as error:
            raise CalibrationError("Homography cannot be inverted.") from error
        pixel_hull = cv2.convexHull(pixels[inliers].astype(np.float32))
        floor_hull = cv2.convexHull(floor[inliers].astype(np.float32))
        if cv2.contourArea(pixel_hull) / (image_size[0] * image_size[1]) < 0.001:
            raise CalibrationError("Control-point support covers less than 0.1% of the image.")
        for mapping, hull in ((matrix, floor_hull), (inverse, pixel_hull)):
            homogeneous = np.column_stack([hull.reshape(-1, 2), np.ones(len(hull))])
            denominators = homogeneous @ mapping[2]
            if not (np.all(denominators > 0) or np.all(denominators < 0)):
                raise CalibrationError("A projective horizon crosses the supported floor region.")
        residuals = np.linalg.norm(transform_points(matrix, floor) - pixels, axis=1)
        rms = float(np.sqrt(np.mean(residuals[inliers] ** 2)))
        if rms > max_rms_px:
            raise CalibrationError("Inlier pixel reprojection RMS exceeds the calibration tolerance.")
        calibrated = cls()
        calibrated._image_to_floor, calibrated._floor_to_image = inverse, matrix
        calibrated._pixel_hull, calibrated._floor_hull = pixel_hull, floor_hull
        calibrated._camera_id, calibrated._image_size = camera_id, image_size
        calibrated._provenance = provenance
        calibrated._diagnostics = {"inlier_mask": inliers.tolist(), "inliers": int(inliers.sum()),
                                   "control_points": len(floor), "inlier_rms_px": rms,
                                   "all_control_rms_px": float(np.sqrt(np.mean(residuals ** 2))),
                                   "normalized_design_condition": condition,
                                   "ransac_threshold_px": ransac_threshold_px, "max_rms_px": max_rms_px,
                                   "minimum_inlier_fraction": 0.75, "seed": seed}
        return calibrated

    def describe(self) -> dict:
        """Return detached metric mapping/support/fit diagnostics without erasing the calibration's provenance."""
        if not self.is_calibrated:
            raise CalibrationError("Camera has not been calibrated.")
        return {"camera_id": self._camera_id, "image_size": list(self._image_size), "units": "m",
                "provenance": self._provenance, "plane": "z=0; ground-contact points only",
                "image_to_floor": self._image_to_floor.tolist(), "floor_to_image": self._floor_to_image.tolist(),
                "pixel_support_hull": self._pixel_hull.reshape(-1, 2).tolist(),
                "floor_support_hull_m": self._floor_hull.reshape(-1, 2).tolist(),
                "fit": {**self._diagnostics, "inlier_mask": list(self._diagnostics["inlier_mask"])}}

    def _validate_context(self, camera_id: str, image_size: tuple[int, int]) -> None:
        """Reject missing calibration and mismatched camera/resolution instead of reusing another mapping."""
        if not self.is_calibrated:
            raise CalibrationError("Camera has not been calibrated.")
        if camera_id != self._camera_id or image_size != self._image_size:
            raise CalibrationError("Camera ID or image size differs from calibration; recalibration is required.")

    def project_ground_contact(self, pixel, *, camera_id: str, image_size: tuple[int, int],
                               plane_confirmed: bool = False) -> FloorPosition:
        """Convert one verified floor-contact pixel to metres, rejecting unsupported/extrapolated metric outputs."""
        self._validate_context(camera_id, image_size)
        if plane_confirmed is not True:
            raise CalibrationError("Caller must confirm this pixel represents contact with the calibrated floor plane.")
        point = points_array([pixel])[0]
        if (np.any(point < 0) or np.any(point > np.array(self._image_size) - 1)
                or cv2.pointPolygonTest(self._pixel_hull, tuple(point), True) < -1e-4):
            raise CalibrationError("Contact pixel is outside the calibrated image/floor support.")
        position = transform_points(self._image_to_floor, point.reshape(1, 2))[0]
        if cv2.pointPolygonTest(self._floor_hull, tuple(position), True) < -1e-6:
            raise CalibrationError("Estimated point falls outside the calibrated metric floor support.")
        return FloorPosition(float(position[0]), float(position[1]), self._camera_id, provenance=self._provenance)

    def project_floor_point(self, floor_point_m, *, camera_id: str,
                            image_size: tuple[int, int]) -> tuple[float, float]:
        """Project a supported metric floor point back to pixels for independent reprojection validation."""
        self._validate_context(camera_id, image_size)
        point = points_array([floor_point_m])[0]
        if cv2.pointPolygonTest(self._floor_hull, tuple(point), True) < -1e-6:
            raise CalibrationError("Metric point is outside calibration support.")
        pixel = transform_points(self._floor_to_image, point.reshape(1, 2))[0]
        if np.any(pixel < 0) or np.any(pixel > np.array(self._image_size) - 1):
            raise CalibrationError("Floor point projects outside the image.")
        return float(pixel[0]), float(pixel[1])
