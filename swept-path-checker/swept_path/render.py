"""도면을 한 장의 이미지로 그리는 렌더러.

선 수만 개를 Tk 캔버스 객체로 만들면 확대·이동 때마다 모든 객체를 다시 계산해 느려진다.
여기서는 화면에 보이는 선만 골라 PIL 이미지 한 장에 그리고, 캔버스에는 그 이미지 하나만 올린다.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageChops, ImageDraw

from .drawing import Drawing

COLOR_BG = (255, 255, 255)
COLOR_OBSTACLE = (32, 32, 32)
COLOR_OTHER = (200, 200, 200)
CHUNK = 20000  # 한 번에 처리할 폴리라인 수
FILL_ALPHA_SOLID = 0.6  # 솔리드 해치: 선 색을 이만큼 진하게 칠한다 (나머지는 흰색)
FILL_ALPHA_PATTERN = 0.18  # 무늬 해치: 옅은 바탕색으로만 칠한다
FILL_MIN_PX = 2.0  # 이보다 작은 해치는 칠하지 않는다


class DrawingRenderer:
    def __init__(self, drawing: Drawing):
        self.d = drawing
        if drawing.bboxes is None:
            drawing.build_index()

    def _visible(self, width, height, s, tx, ty, include_removed: bool = False) -> np.ndarray:
        d = self.d
        k = s * d.unit_scale
        vx0, vx1 = (-2 - tx) / k, (width + 2 - tx) / k
        vy0, vy1 = (ty - height - 2) / k, (ty + 2) / k
        bb = d.bboxes
        vis = (bb[:, 2] >= vx0) & (bb[:, 0] <= vx1) & (bb[:, 3] >= vy0) & (bb[:, 1] <= vy1)
        removed = d.removed  # 한 번만 읽는다 (다른 스레드에서 교체될 수 있음)
        if not include_removed and removed is not None and len(removed) == len(vis):
            vis &= ~removed
        return vis

    def visible_count(self, width: int, height: int, s: float, tx: float, ty: float) -> int:
        if self.d.bboxes is None or len(self.d.bboxes) == 0:
            return 0
        return int(np.count_nonzero(self._visible(width, height, s, tx, ty)))

    def render(self, width: int, height: int, s: float, tx: float, ty: float,
               obstacle_layers: set[str], use_colors: bool = False,
               include_removed: bool = False) -> Image.Image:
        """화면 변환 canvas = (x*s + tx, -y*s + ty) [x, y 는 m] 로 width x height 이미지 생성.

        use_colors: 도면 색으로 그린다 (아니면 장애물 = 검정, 그 밖 = 회색).
        include_removed: 프로그램 안에서 지운 선도 원래대로 그린다 (보고서 그림용).
        """
        width, height = max(int(width), 1), max(int(height), 1)
        img = Image.new("RGB", (width, height), COLOR_BG)
        d = self.d
        if d.verts is None or len(d.verts) == 0:
            return img
        k = s * d.unit_scale  # 도면 단위 → 화면 px
        bb = d.bboxes
        idx = np.nonzero(self._visible(width, height, s, tx, ty, include_removed))[0]
        if len(idx) == 0:
            return img

        obst_flags = np.array([name in obstacle_layers for name in d.layer_names], dtype=bool)
        is_obst = obst_flags[d.layer_index[idx]] if len(obst_flags) else np.zeros(len(idx), bool)
        size_px = ((bb[idx, 2] - bb[idx, 0]) + (bb[idx, 3] - bb[idx, 1])) * k
        tiny = size_px < 1.0

        draw = ImageDraw.Draw(img)
        offsets = d.offsets
        # 보이는 폴리라인의 점만 변환
        starts = offsets[idx]
        ends = offsets[idx + 1]

        def draw_group(sel_all: np.ndarray, color) -> None:
            # 백그라운드에서 그릴 때 화면이 끊기지 않도록 조금씩 나눠 처리한다.
            ids = np.nonzero(sel_all)[0]
            for c0 in range(0, len(ids), CHUNK):
                sel = np.zeros(len(sel_all), bool)
                sel[ids[c0:c0 + CHUNK]] = True
                draw_chunk(sel, color)

        def draw_chunk(sel: np.ndarray, color) -> None:
            if not sel.any():
                return
            g_starts, g_ends = starts[sel], ends[sel]
            g_tiny = tiny[sel]
            # 1px 보다 작은 객체는 점 하나로
            if g_tiny.any():
                p = d.verts[g_starts[g_tiny]]
                xs = p[:, 0] * k + tx
                ys = -p[:, 1] * k + ty
                draw.point(list(zip(xs.tolist(), ys.tolist())), fill=color)
            big = ~g_tiny
            if not big.any():
                return
            b_starts, b_ends = g_starts[big], g_ends[big]
            lengths = b_ends - b_starts
            # 필요한 점들을 한 번에 모아 변환
            gather = np.repeat(b_starts - np.concatenate([[0], np.cumsum(lengths)[:-1]]), lengths) + \
                np.arange(lengths.sum())
            pts = d.verts[gather]
            flat = np.empty(len(pts) * 2)
            flat[0::2] = pts[:, 0] * k + tx
            flat[1::2] = -pts[:, 1] * k + ty
            np.clip(flat, -1e6, 1e6, out=flat)
            flat_list = flat.tolist()
            pos = 0
            for n in lengths.tolist():
                draw.line(flat_list[pos:pos + 2 * n], fill=color, width=1)
                pos += 2 * n

        if use_colors and d.colors is not None and len(d.colors) == len(d.layer_index):
            self._draw_fills(img, idx, k, tx, ty, obst_flags, include_removed)
            disp = display_colors(d.colors[idx], is_obst)
            # 장애물 아닌 선을 먼저, 장애물을 나중에 (위에 보이도록)
            for obst in (False, True):
                part = is_obst == obst
                for rgb in np.unique(disp[part]).tolist():
                    draw_group(part & (disp == rgb), ((rgb >> 16) & 255, (rgb >> 8) & 255, rgb & 255))
            return img
        draw_group(~is_obst, COLOR_OTHER)
        draw_group(is_obst, COLOR_OBSTACLE)
        return img

    def _draw_fills(self, img: Image.Image, idx: np.ndarray, k: float, tx: float, ty: float,
                    obst_flags: np.ndarray, include_removed: bool) -> None:
        """해치 내부를 칠한다 (선보다 먼저). 경계가 여러 개면 짝홀 규칙으로 구멍을 남긴다."""
        d = self.d
        fills = d.fills
        if fills is None or len(fills) != len(d.layer_index):
            return
        n = len(fills)
        vis_fill = idx[fills[idx] > 0]
        if len(vis_fill) == 0:
            return
        # 보이는 경계가 속한 해치의 첫 경계(머리) 찾기
        is_head = (fills == 1) | (fills == 2)
        head_pos = np.nonzero(is_head)[0]
        if len(head_pos) == 0:
            return
        hi = np.searchsorted(head_pos, vis_fill, side="right") - 1
        hi = hi[hi >= 0]
        heads = np.unique(head_pos[hi])
        # 해치의 끝 = 머리 다음에서 처음으로 '이어지는 경계'가 아닌 위치
        not_cont = np.nonzero(fills != 3)[0]
        ends = not_cont[np.minimum(np.searchsorted(not_cont, heads, side="right"), len(not_cont) - 1)]
        ends = np.where(ends > heads, ends, n)
        removed = d.removed
        if not include_removed and removed is not None and len(removed) == n:
            keep = ~removed[heads]
            heads, ends = heads[keep], ends[keep]
        if len(heads) == 0:
            return
        bb = d.bboxes
        size_px = np.maximum(bb[heads, 2] - bb[heads, 0], bb[heads, 3] - bb[heads, 1]) * k
        keep = size_px >= FILL_MIN_PX
        heads, ends = heads[keep], ends[keep]
        if len(heads) == 0:
            return
        if len(obst_flags):
            is_obst = obst_flags[d.layer_index[heads]]
        else:
            is_obst = np.zeros(len(heads), bool)
        line_rgb = display_colors(d.colors[heads], is_obst)
        c = np.stack([(line_rgb >> 16) & 255, (line_rgb >> 8) & 255, line_rgb & 255], axis=1).astype(float)
        alpha = np.where(fills[heads] == 1, FILL_ALPHA_SOLID, FILL_ALPHA_PATTERN)[:, None]
        c = np.clip(np.rint(c * alpha + 255.0 * (1 - alpha)), 0, 255).astype(int)
        W, H = img.size
        draw = ImageDraw.Draw(img)
        offsets, verts = d.offsets, d.verts

        def ring_xy(i: int) -> np.ndarray:
            p = verts[offsets[i]:offsets[i + 1]]
            xy = np.empty((len(p), 2))
            xy[:, 0] = p[:, 0] * k + tx
            xy[:, 1] = -p[:, 1] * k + ty
            return np.clip(xy, -1e6, 1e6)

        for h, e, col in zip(heads.tolist(), ends.tolist(), map(tuple, c.tolist())):
            rings = [ring_xy(i) for i in range(h, e) if offsets[i + 1] - offsets[i] >= 3]
            if not rings:
                continue
            if len(rings) == 1:
                draw.polygon(rings[0].ravel().tolist(), fill=col)
                continue
            # 여러 경계: 경계들의 화면 범위 안에서 짝홀 마스크를 만들어 붙인다
            allp = np.concatenate(rings)
            x0 = max(int(np.floor(allp[:, 0].min())), 0)
            y0 = max(int(np.floor(allp[:, 1].min())), 0)
            x1 = min(int(np.ceil(allp[:, 0].max())) + 1, W)
            y1 = min(int(np.ceil(allp[:, 1].max())) + 1, H)
            if x1 <= x0 or y1 <= y0:
                continue
            mask = Image.new("1", (x1 - x0, y1 - y0), 0)
            for r in rings:
                one = Image.new("1", mask.size, 0)
                ImageDraw.Draw(one).polygon((r - (x0, y0)).ravel().tolist(), fill=1)
                mask = ImageChops.logical_xor(mask, one)
            img.paste(col, (x0, y0, x1, y1), mask)


def display_colors(rgb: np.ndarray, is_obstacle: np.ndarray) -> np.ndarray:
    """CAD 색(검은 배경 기준) → 흰 배경 화면에서 쓸 색 (0xRRGGBB).

    - 흰색(7번)처럼 아주 밝은 색은 검정에 가깝게, 노랑·하늘색처럼 밝은 색은 조금 진하게 바꾼다.
    - 장애물이 아닌 선은 같은 색을 흐리게(흰색 쪽으로) 그려 장애물과 구분한다.
    """
    rgb = np.asarray(rgb, dtype=np.int64)
    c = np.stack([(rgb >> 16) & 255, (rgb >> 8) & 255, rgb & 255], axis=1).astype(float)
    lum = (0.299 * c[:, 0] + 0.587 * c[:, 1] + 0.114 * c[:, 2]) / 255.0
    sat = (c.max(axis=1) - c.min(axis=1)) / 255.0
    # 무채색에 가까운 밝은 색(흰색·밝은 회색) → 진한 회색/검정
    grayish = (sat < 0.15) & (lum > 0.6)
    c[grayish] = 32.0 + (lum[grayish, None] - 0.6) * 0.0
    # 밝은 유채색 → 밝기를 0.55 정도로 낮춤
    light = ~grayish & (lum > 0.55)
    if light.any():
        c[light] *= (0.55 / lum[light])[:, None]
    other = ~np.asarray(is_obstacle, dtype=bool)
    if other.any():
        c[other] = c[other] * 0.45 + 255.0 * 0.55
    c = np.clip(np.rint(c), 0, 255).astype(np.int64)
    return (c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]


def preview_transform(base: Image.Image, base_view: tuple[float, float, float],
                      view: tuple[float, float, float], size: tuple[int, int]) -> Image.Image:
    """이전에 그린 이미지를 새 화면 변환에 맞게 늘리거나 옮긴 미리보기 (다시 그리기 전 임시 표시)."""
    s0, tx0, ty0 = base_view
    s, tx, ty = view
    r = s0 / s
    # 출력 픽셀 (X, Y) → 원본 픽셀 (r*X + tx0 - tx*r, r*Y + ty0 - ty*r)
    data = (r, 0.0, tx0 - tx * r, 0.0, r, ty0 - ty * r)
    return base.transform(size, Image.Transform.AFFINE, data, resample=Image.Resampling.NEAREST,
                          fillcolor=COLOR_BG)
