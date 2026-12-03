"""SURF detector for CNN heat maps when OpenCV omits its nonfree module.

Implements the CPU fast-Hessian detector in OpenCV's surf.cpp, with the same
four octaves, three middle layers, box filters and quadratic interpolation.
Only location, size and response are needed by the heat-map renderer; no SURF
descriptors or orientation vectors are produced here.

Reference: https://github.com/opencv/opencv_contrib/blob/4.x/modules/xfeatures2d/src/surf.cpp

Copyright (c) 2008, Liu Liu. All rights reserved.
Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
1. Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.
3. The name of Contributor may not be used to endorse or promote products
   derived from this software without specific prior written permission.
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE CONTRIBUTORS BE LIABLE FOR ANY DIRECT,
INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""

import cv2
import numpy as np


DX = ((0, 2, 3, 7, 1), (3, 2, 6, 7, -2), (6, 2, 9, 7, 1))
DY = ((2, 0, 7, 3, 1), (2, 3, 7, 6, -2), (2, 6, 7, 9, 1))
DXY = ((1, 1, 4, 4, 1), (5, 1, 8, 4, -1), (1, 5, 4, 8, -1), (5, 5, 8, 8, 1))


def _filter(integral, pattern, size, step):
    height, width = np.array(integral.shape) - 1
    ys = np.arange(0, height - size + 1, step)[:, None]
    xs = np.arange(0, width - size + 1, step)[None, :]
    total = np.zeros((len(ys), xs.size), dtype=np.float64)
    ratio = np.float32(size / 9)
    for x1, y1, x2, y2, weight in pattern:
        x1, y1, x2, y2 = np.rint(np.array((x1, y1, x2, y2), np.float32) * ratio).astype(int)
        area = (integral[ys + y1, xs + x1] + integral[ys + y2, xs + x2]
                - integral[ys + y2, xs + x1] - integral[ys + y1, xs + x2])
        total += area.astype(np.float32) * np.float32(weight / ((x2 - x1) * (y2 - y1)))
    return total.astype(np.float32)


def _layer(integral, size, step):
    height, width = np.array(integral.shape) - 1
    determinant = np.zeros((height // step, width // step), np.float32)
    trace = np.zeros_like(determinant)
    if size > min(height, width):
        return determinant, trace
    dx, dy, dxy = (_filter(integral, pattern, size, step) for pattern in (DX, DY, DXY))
    margin = (size // 2) // step
    region = np.s_[margin:margin + dx.shape[0], margin:margin + dx.shape[1]]
    determinant[region] = dx * dy - np.float32(0.81) * dxy * dxy
    trace[region] = dx + dy
    return determinant, trace


def detect_keypoints(image, mask, threshold=400):
    """Return cv2.KeyPoints suitable for the existing SURF heat-map renderer."""
    if image.dtype != np.uint8 or image.ndim != 2 or mask.shape != image.shape:
        raise ValueError("SURF expects a grayscale uint8 image and matching mask.")
    integral = cv2.integral(image, sdepth=cv2.CV_32S)
    mask_integral = cv2.integral((mask > 0).astype(np.uint8), sdepth=cv2.CV_32S)
    points = []
    for octave in range(4):
        step = 1 << octave
        sizes = [(9 + 6 * layer) << octave for layer in range(5)]
        layers = [_layer(integral, size, step) for size in sizes]
        for middle in range(1, 4):
            size = sizes[middle]
            determinant, trace = layers[middle]
            margin = (sizes[middle + 1] // 2) // step + 1
            candidates = determinant > threshold
            candidates[:margin] = candidates[-margin:] = False
            candidates[:, :margin] = candidates[:, -margin:] = False
            for y, x in np.argwhere(candidates):
                value = determinant[y, x]
                neighbours = np.stack([layers[index][0][y - 1:y + 2, x - 1:x + 2]
                                       for index in (middle - 1, middle, middle + 1)])
                flat = neighbours.ravel().copy()
                flat[13] = -np.inf
                if value <= flat.max():
                    continue
                top = step * (y - (size // 2) // step)
                left = step * (x - (size // 2) // step)
                area = (mask_integral[top, left] + mask_integral[top + size, left + size]
                        - mask_integral[top, left + size] - mask_integral[top + size, left])
                if np.float32(area) * np.float32(1 / (size * size)) < 0.5:
                    continue
                n = neighbours.reshape(3, 9)
                b = -np.array((n[1, 5] - n[1, 3], n[1, 7] - n[1, 1], n[2, 4] - n[0, 4]), np.float32) / 2
                xy = (n[1, 8] - n[1, 6] - n[1, 2] + n[1, 0]) / 4
                xs = (n[2, 5] - n[2, 3] - n[0, 5] + n[0, 3]) / 4
                ys = (n[2, 7] - n[2, 1] - n[0, 7] + n[0, 1]) / 4
                a = np.array(((n[1, 3] - 2 * n[1, 4] + n[1, 5], xy, xs),
                              (xy, n[1, 1] - 2 * n[1, 4] + n[1, 7], ys),
                              (xs, ys, n[0, 4] - 2 * n[1, 4] + n[2, 4])), np.float32)
                ok, delta = cv2.solve(a, b, flags=cv2.DECOMP_LU)
                if not ok or not np.any(delta) or np.any(np.abs(delta) > 1):
                    continue
                delta = delta.ravel()
                px = float(np.float32(left + (size - 1) * 0.5) + delta[0] * step)
                py = float(np.float32(top + (size - 1) * 0.5) + delta[1] * step)
                diameter = float(np.rint(np.float32(size) + delta[2] * (size - sizes[middle - 1])))
                ix, iy = int(np.rint(px)), int(np.rint(py))
                if not (0 <= iy < image.shape[0] and 0 <= ix < image.shape[1]) or not mask[iy, ix]:
                    continue
                # OpenCV removes points with no valid orientation sampling window.
                scale = np.float32(diameter) * np.float32(1.2) / np.float32(9)
                wavelet = 2 * int(np.rint(np.float32(2) * scale))
                if wavelet >= min(integral.shape):
                    continue
                points.append(cv2.KeyPoint(px, py, diameter, -1, float(value), octave,
                                           int(trace[y, x] > 0) - int(trace[y, x] < 0)))
    return sorted(points, key=lambda kp: (-kp.response, -kp.size, -kp.octave, -kp.pt[1], kp.pt[0]))
