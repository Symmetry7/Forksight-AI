"""Analytic pinhole-camera ground truth and schematic warehouse visualization; no learned models."""

import math

import cv2
import numpy as np

from factoryshield.calibration import points_array


FLOOR_SIZE_M = (12.0, 18.0)
CONTROL_POINTS_M = np.array([(horizontal, vertical) for vertical in (0.5, 6, 12, 17.5)
                             for horizontal in (0.5, 6, 11.5)], dtype=float)
VALIDATION_POINTS_M = np.array([(horizontal + 0.25, vertical + 0.25)
                                for vertical in range(1, 17) for horizontal in range(1, 11)], dtype=float)


class VirtualCamera:
    """Fixed zero-distortion pinhole camera looking at a known horizontal metric warehouse floor."""

    def __init__(self, elevation_degrees: float = 40.0) -> None:
        """Place a camera 22 m from the floor center; elevation changes height and perspective, not focal length."""
        if not math.isfinite(elevation_degrees) or not 5 <= elevation_degrees <= 85:
            raise ValueError("Virtual camera elevation must be between 5 and 85 degrees.")
        self.elevation_degrees = float(elevation_degrees)
        self.image_size = (1280, 720)
        self.camera_id = f"synthetic_warehouse_elevation_{elevation_degrees:g}"
        radians = math.radians(elevation_degrees)
        self.position_m = np.array([6.0, 9.0 - 22 * math.cos(radians), 22 * math.sin(radians)])
        target = np.array([6.0, 9.0, 0.0])
        forward = (target - self.position_m) / np.linalg.norm(target - self.position_m)
        right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        self.rotation = np.stack([right, down, forward])
        self.intrinsics = np.array([[700.0, 0, 640.0], [0, 700.0, 360.0], [0, 0, 1.0]])

    def project(self, world_points_m) -> np.ndarray:
        """Generate independent pixel GT from 3D camera coordinates, rejecting nonfinite/behind-camera points."""
        points = np.asarray(world_points_m, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("Expected finite Nx3 metric world points.")
        camera_points = (points - self.position_m) @ self.rotation.T
        if np.any(camera_points[:, 2] <= 1e-9):
            raise ValueError("Cannot project points at or behind the camera.")
        homogeneous = camera_points @ self.intrinsics.T
        return homogeneous[:, :2] / homogeneous[:, 2, None]

    def project_floor(self, floor_points_m) -> np.ndarray:
        """Project z=0 metric floor coordinates analytically, without using the fitted homography."""
        points = points_array(floor_points_m)
        return self.project(np.column_stack([points, np.zeros(len(points))]))

    def describe(self) -> dict:
        """Expose exact synthetic camera geometry so the experiment can be audited and reproduced."""
        return {"camera_id": self.camera_id, "elevation_degrees_from_floor": self.elevation_degrees,
                "image_size": list(self.image_size), "position_m": self.position_m.tolist(),
                "world_to_camera_rotation": self.rotation.tolist(), "intrinsics": self.intrinsics.tolist(),
                "distortion": "none", "provenance": "analytic synthetic pinhole camera"}


def image_point(point) -> tuple[int, int]:
    """Round a finite projected pair only for display, never for ground-truth metric calculations."""
    return tuple(int(round(value)) for value in point)


def render_warehouse(camera: VirtualCamera, controls_px: np.ndarray, objects: list[dict]) -> np.ndarray:
    """Draw a metric grid, floor bay footprints, calibration marks and known synthetic object contact points."""
    canvas = np.full((camera.image_size[1], camera.image_size[0], 3), (35, 32, 28), np.uint8)
    corners = camera.project_floor([[0, 0], [12, 0], [12, 18], [0, 18]])
    cv2.fillConvexPoly(canvas, np.round(corners).astype(np.int32), (100, 100, 95))
    for horizontal in range(13):
        endpoints = camera.project_floor([[horizontal, 0], [horizontal, 18]])
        cv2.line(canvas, image_point(endpoints[0]), image_point(endpoints[1]), (135, 135, 130), 1, cv2.LINE_AA)
    for vertical in range(19):
        endpoints = camera.project_floor([[0, vertical], [12, vertical]])
        cv2.line(canvas, image_point(endpoints[0]), image_point(endpoints[1]), (135, 135, 130), 1, cv2.LINE_AA)
    for horizontal in (0, 10.75):
        for vertical in (2, 7, 12):
            footprint = camera.project_floor([[horizontal, vertical], [horizontal + 1.25, vertical],
                                             [horizontal + 1.25, vertical + 3], [horizontal, vertical + 3]])
            cv2.fillConvexPoly(canvas, np.round(footprint).astype(np.int32), (75, 95, 125))
    for index, pixel in enumerate(controls_px, 1):
        cv2.drawMarker(canvas, image_point(pixel), (255, 200, 30), cv2.MARKER_CROSS, 12, 2)
        cv2.putText(canvas, f"C{index}", image_point(pixel + [5, -5]), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (255, 230, 120), 1, cv2.LINE_AA)
    for item in objects:
        location = item["ground_truth_m"]
        contact = camera.project_floor([location])[0]
        top = camera.project([[location[0], location[1], 1.7 if item["label"] == "person" else 1.2]])[0]
        color = (90, 230, 90) if item["label"] == "person" else (30, 190, 245)
        cv2.line(canvas, image_point(contact), image_point(top), color, 14, cv2.LINE_AA)
        cv2.circle(canvas, image_point(top), 9, color, -1)
        cv2.circle(canvas, image_point(contact), 5, (80, 255, 80), -1)
        cv2.drawMarker(canvas, image_point(item["observed_pixel"]), (70, 70, 255), cv2.MARKER_TILTED_CROSS, 15, 2)
        cv2.putText(canvas, f"{item['id']} {item['label']} GT {location[0]:g},{location[1]:g}m",
                    image_point(top + [12, -7]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    cv2.putText(canvas, "SYNTHETIC WAREHOUSE | floor 12 x 18 m | grid 1 m | no detection/tracking",
                (18, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"Camera elevation {camera.elevation_degrees:g} deg | green: true floor contact | red: noisy pixel",
                (18, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def render_birds_eye(objects: list[dict]) -> np.ndarray:
    """Draw an orthographic metric floor view with GT/estimated points and static error connectors, not motion trails."""
    canvas = np.full((800, 600, 3), (30, 35, 40), np.uint8)
    scale, left_margin, bottom = 35, 90, 710
    for horizontal in range(13):
        left = left_margin + horizontal * scale
        cv2.line(canvas, (left, bottom), (left, bottom - 18 * scale), (90, 90, 90), 1)
        if horizontal % 2 == 0:
            cv2.putText(canvas, str(horizontal), (left - 6, bottom + 25), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (230, 230, 230), 1)
    for vertical in range(19):
        top = bottom - vertical * scale
        cv2.line(canvas, (left_margin, top), (left_margin + 12 * scale, top), (90, 90, 90), 1)
        if vertical % 2 == 0:
            cv2.putText(canvas, str(vertical), (left_margin - 30, top + 5), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (230, 230, 230), 1)
    for item in objects:
        truth = np.array(item["ground_truth_m"])
        truth_pixel = image_point([left_margin + truth[0] * scale, bottom - truth[1] * scale])
        cv2.circle(canvas, truth_pixel, 5, (90, 240, 90), -1)
        if item["estimated_m"] is None:
            text = f"{item['id']} REJECTED"
        else:
            estimated = item["estimated_m"]
            estimated_pixel = image_point([left_margin + estimated[0] * scale, bottom - estimated[1] * scale])
            cv2.line(canvas, truth_pixel, estimated_pixel, (200, 200, 200), 1)
            cv2.drawMarker(canvas, estimated_pixel, (70, 70, 255), cv2.MARKER_TILTED_CROSS, 13, 2)
            text = f"{item['id']} {estimated[0]:.2f},{estimated[1]:.2f}m"
        cv2.putText(canvas, text, (truth_pixel[0] + 10, truth_pixel[1] - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.44, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(canvas, "SYNTHETIC BIRD'S-EYE VIEW", (85, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
    cv2.putText(canvas, "x (m)", (470, 765), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(canvas, "y (m)", (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(canvas, "Green: GT | red: estimate | connector: error, not motion", (15, 790),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1)
    return canvas
