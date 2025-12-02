# #!/usr/bin/env python3
# """
# count_pixels_between_red_lines.py
#
# Detect two prominent red lines (horizontal or vertical) in a PNG image and
# report the pixel distance between them as well as the number of pixels in the
# strip between them.
#
# Usage:
#     python count_pixels_between_red_lines.py input.png [--debug]
#
# Outputs to stdout:
#     - orientation (horizontal / vertical)
#     - y‑distance or x‑distance in pixels between the centre lines
#     - pixel count (area) of the region between the two lines
#
# Dependencies:
#     pip install opencv-python numpy
# """
#
# import cv2
# import numpy as np
# import argparse
# import sys
# from typing import Tuple, List
#
#
# RED1_LOWER = np.array([0, 120, 70])     # lower hue range for red (0‑10)
# RED1_UPPER = np.array([10, 255, 255])
# RED2_LOWER = np.array([170, 120, 70])   # upper hue range for red (170‑180)
# RED2_UPPER = np.array([180, 255, 255])
#
#
# def red_mask(bgr: np.ndarray) -> np.ndarray:
#     """Return a binary mask where red pixels are 255, else 0."""
#     hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
#     mask1 = cv2.inRange(hsv, RED1_LOWER, RED1_UPPER)
#     mask2 = cv2.inRange(hsv, RED2_LOWER, RED2_UPPER)
#     mask = cv2.bitwise_or(mask1, mask2)
#     # optional: morphological closing to join fragmented lines
#     kernel = np.ones((3, 3), np.uint8)
#     mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
#     return mask
#
#
# def find_two_largest_contours(mask: np.ndarray) -> List[np.ndarray]:
#     """Return the two largest contours by area in the mask."""
#     contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#     if len(contours) < 2:
#         raise ValueError("Less than two red line contours found.")
#     contours = sorted(contours, key=cv2.contourArea, reverse=True)
#     return contours[:2]
#
#
# def contour_orientation_and_center(contour: np.ndarray) -> Tuple[str, Tuple[int, int]]:
#     """Determine orientation ('h' or 'v') and return center point (x, y)."""
#     x, y, w, h = cv2.boundingRect(contour)
#     orientation = 'h' if w >= h else 'v'
#     cx = x + w // 2
#     cy = y + h // 2
#     return orientation, (cx, cy)
#
#
# def main():
#     parser = argparse.ArgumentParser(description="Compute pixel distance between two red lines in an image.")
#     parser.add_argument("input", help="Path to PNG image containing two red lines")
#     parser.add_argument("--debug", action="store_true", help="Save debug overlay image as debug.png")
#     args = parser.parse_args()
#
#     img = cv2.imread(args.input, cv2.IMREAD_COLOR)
#     if img is None:
#         print("Error: cannot load image.", file=sys.stderr)
#         sys.exit(1)
#
#     mask = red_mask(img)
#     try:
#         c1, c2 = find_two_largest_contours(mask)
#     except ValueError as e:
#         print(e, file=sys.stderr)
#         sys.exit(1)
#
#     o1, center1 = contour_orientation_and_center(c1)
#     o2, center2 = contour_orientation_and_center(c2)
#
#     # Sanity: orientations should match
#     if o1 != o2:
#         print("Error: the two red lines have different orientations.", file=sys.stderr)
#         sys.exit(1)
#
#     orientation = 'horizontal' if o1 == 'h' else 'vertical'
#
#     if orientation == 'horizontal':
#         y1, y2 = center1[1], center2[1]
#         # strip mask: rows between y1 and y2
#         top = min(y1, y2)
#         bottom = max(y1, y2)
#         strip_mask = (np.arange(img.shape[0])[:, None] > top) & (np.arange(img.shape[0])[:, None] < bottom)
#         pixel_count = int(strip_mask.sum()) * img.shape[1]
#         distance = bottom - top - 1  # exclude the lines themselves
#     else:  # vertical
#         x1, x2 = center1[0], center2[0]
#         left = min(x1, x2)
#         right = max(x1, x2)
#         strip_mask = (np.arange(img.shape[1])[None, :] > left) & (np.arange(img.shape[1])[None, :] < right)
#         pixel_count = int(strip_mask.sum()) * img.shape[0]
#         distance = right - left - 1
#
#     print(f"Orientation: {orientation}")
#     print(f"Pixel distance between center lines: {distance}")
#     print(f"Number of pixels in the region between the lines: {pixel_count}")
#
#     if args.debug:
#         overlay = img.copy()
#         cv2.drawContours(overlay, [c1, c2], -1, (0, 255, 0), 2)
#         cv2.imwrite("../debug.png", overlay)
#         print("Debug image saved as debug.png")
#
#
# if __name__ == "__main__":
#     main()
