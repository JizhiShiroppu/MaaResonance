"""整顿中心（监狱）Stage 3 实机标定坐标、像素安全护栏与子界面 OCR 解析器。"""
from __future__ import annotations

import re
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from maa_resonance.logic.planning.catalogs import load_prison_strategy_catalog
from maa_resonance.logic.planning.prison_scanner import (
    LOCKED_HINTS,
    ORDER_UI_STOPWORDS,
    REQUIREMENT_LABEL_HINTS,
    _clean_text,
    _entry_box,
    _entry_center,
    _filter_top_bar_icon_noise,
    _known_order_item_names,
    _merge_horizontal_adjacent,
    _parse_fraction,
    parse_cn_number,
)

# ---------------- 1280x720 实机标定坐标与 ROI ----------------

PRISON_DOCK_SHOP_FALLBACK: tuple[int, int] = (430, 616)
PRISON_DOCK_PURCHASE_FALLBACK: tuple[int, int] = (249, 621)

# 黑月订单站（2 跳：总览 -> 门面 -> 运输订单 / 每周订单）
ORDERS_FOYER_DAILY_POINT: tuple[int, int] = (950, 321)
ORDERS_FOYER_WEEKLY_POINT: tuple[int, int] = (947, 373)
ORDERS_DELIVER_BUTTON_ROI: tuple[int, int, int, int] = (775, 580, 285, 92)
ORDERS_DELIVER_POINT: tuple[int, int] = (955, 622)
ORDERS_SLOT_POINTS: tuple[tuple[int, int], ...] = (
    (1165, 115),
    (1165, 187),
    (1165, 260),
    (1165, 335),
    (1165, 408),
    (1165, 480),
)
ORDERS_RIGHT_SLOTS_ROI: tuple[int, int, int, int] = (1030, 90, 240, 560)
WEEKLY_ORDER_ACCEPTED_COUNT_ROI: tuple[int, int, int, int] = (1065, 85, 200, 100)
WEEKLY_ORDER_SLOT_POINTS: tuple[tuple[int, int], ...] = (
    (1165, 205),
    (1165, 278),
    (1165, 353),
    (1165, 427),
    (1165, 502),
)
WEEKLY_ORDER_ACTION_ROI: tuple[int, int, int, int] = (785, 465, 275, 80)
WEEKLY_ORDER_ACTION_POINT: tuple[int, int] = (955, 505)

# 仓库与双币扩容弹窗（严守左侧铁盟币页签、绝不触碰右侧桦石页签）
WAREHOUSE_RAW_EXPAND_POINT: tuple[int, int] = (1163, 323)
WAREHOUSE_FIN_EXPAND_POINT: tuple[int, int] = (1163, 654)
WAREHOUSE_BUY_CARD_POINT: tuple[int, int] = (490, 420)
WAREHOUSE_OVERLAY_EXIT_POINT: tuple[int, int] = (200, 360)
WAREHOUSE_MODAL_COIN_TAB_POINT: tuple[int, int] = (503, 443)
WAREHOUSE_MODAL_COIN_PATCH_ROI: tuple[int, int, int, int] = (372, 436, 40, 16)
WAREHOUSE_MODAL_HUASHI_PATCH_ROI: tuple[int, int, int, int] = (870, 436, 40, 16)
WAREHOUSE_MODAL_TABS_ROI: tuple[int, int, int, int] = (350, 415, 590, 130)
WAREHOUSE_MODAL_MIN_POINT: tuple[int, int] = (386, 378)
WAREHOUSE_MODAL_MINUS1_POINT: tuple[int, int] = (452, 378)
WAREHOUSE_MODAL_PLUS1_POINT: tuple[int, int] = (828, 381)
WAREHOUSE_MODAL_MAX_POINT: tuple[int, int] = (892, 378)
WAREHOUSE_MODAL_QTY_ROI: tuple[int, int, int, int] = (555, 342, 170, 42)
WAREHOUSE_MODAL_SLIDER_X_MIN: int = 507
WAREHOUSE_MODAL_SLIDER_X_MAX: int = 773
WAREHOUSE_MODAL_SLIDER_Y: int = 391
WAREHOUSE_MODAL_CANCEL_POINT: tuple[int, int] = (324, 591)
WAREHOUSE_MODAL_CONFIRM_POINT: tuple[int, int] = (958, 588)

# 整顿中心兑换商店（含精确工票 + 铁盟币顶栏）
SHOP_WORK_TICKETS_ROI: tuple[int, int, int, int] = (867, 8, 192, 52)
SHOP_COINS_ROI: tuple[int, int, int, int] = (1075, 8, 192, 52)
SHOP_TAB_RECIPES_POINT: tuple[int, int] = (931, 108)
SHOP_TAB_ITEMS_POINT: tuple[int, int] = (1130, 108)
SHOP_BODY_ROI: tuple[int, int, int, int] = (440, 128, 825, 580)
SHOP_CONFIRM_MODAL_ROI: tuple[int, int, int, int] = (220, 180, 840, 440)
SHOP_MODAL_CANCEL_POINT: tuple[int, int] = (322, 536)
SHOP_MODAL_CONFIRM_POINT: tuple[int, int] = (957, 536)

# 右翼房间缩放、建造升级（含电力中心严禁切换至安装电机页护栏）
PRISON_RIGHT_WING_PAN_SWIPE: tuple[tuple[int, int], tuple[int, int]] = ((960, 520), (420, 180))
PRISON_UPPER_WING_PAN_SWIPE: tuple[tuple[int, int], tuple[int, int]] = ((640, 220), (640, 560))
ROOM_BUBBLE_ROI: tuple[int, int, int, int] = (690, 210, 210, 230)
ROOM_BUBBLE_TOP_FALLBACK: tuple[int, int] = (792, 319)
ROOM_BUBBLE_BOTTOM_FALLBACK: tuple[int, int] = (792, 382)
POWER_BUBBLE_BUILD_FALLBACK: tuple[int, int] = (793, 349)
ROOM_UNZOOM_LEFT_COL_POINT: tuple[int, int] = (640, 200)
ROOM_UNZOOM_RIGHT_COL_POINT: tuple[int, int] = (1050, 360)
ROOM_ZOOMED_CLAIM_ROI: tuple[int, int, int, int] = (80, 270, 240, 170)
PRISON_CLAIM_REWARD_ROI: tuple[int, int, int, int] = (340, 100, 600, 260)
PRISON_WAREHOUSE_OVERFLOW_MODAL_ROI: tuple[int, int, int, int] = (240, 290, 800, 260)
PRISON_WAREHOUSE_OVERFLOW_CANCEL_POINT: tuple[int, int] = (322, 502)
PRISON_WAREHOUSE_OVERFLOW_CONFIRM_POINT: tuple[int, int] = (958, 502)
POWER_TAB_ROOM_UPGRADE_PATCH_ROI: tuple[int, int, int, int] = (805, 24, 40, 14)
POWER_TAB_MOTOR_PATCH_ROI: tuple[int, int, int, int] = (1180, 24, 40, 14)
POWER_TABS_OCR_ROI: tuple[int, int, int, int] = (770, 10, 480, 62)
ROOM_BUILD_PANEL_ROI: tuple[int, int, int, int] = (720, 60, 540, 580)
ROOM_BUILD_BUTTON_ROI: tuple[int, int, int, int] = (880, 570, 280, 85)
ROOM_BUILD_CONFIRM_POINT: tuple[int, int] = (1020, 612)
ROOM_BUILD_NEXT_NODE_POINT: tuple[int, int] = (1127, 133)

# 原料采购站（底部「采购」）
PURCHASE_HEADER_ROI: tuple[int, int, int, int] = (780, 10, 490, 62)
PURCHASE_CARDS_ROI: tuple[int, int, int, int] = (580, 75, 695, 620)
PURCHASE_CARDS_SCROLL_LEFT_SWIPE: tuple[tuple[int, int], tuple[int, int]] = ((1100, 340), (600, 340))

# 原料车间预存铁盟币弹窗（x=88 起排除左侧黄色金币图标防误拼首位 "1"）
RAW_PROD_CLAIM_ROI: tuple[int, int, int, int] = (150, 200, 240, 210)
RAW_PROD_WAREHOUSE_ROI: tuple[int, int, int, int] = (740, 10, 320, 65)
RAW_PREDEPOSIT_BAL_ROI: tuple[int, int, int, int] = (88, 405, 232, 65)
RAW_PREDEPOSIT_BTN_POINT: tuple[int, int] = (398, 438)
RAW_PREDEPOSIT_SLIDER_X_MIN: int = 506
RAW_PREDEPOSIT_SLIDER_X_MAX: int = 773
RAW_PREDEPOSIT_SLIDER_Y: int = 396
RAW_PREDEPOSIT_MODAL_QTY_ROI: tuple[int, int, int, int] = (485, 345, 310, 45)
RAW_PREDEPOSIT_CANCEL_POINT: tuple[int, int] = (322, 536)
RAW_PREDEPOSIT_CONFIRM_POINT: tuple[int, int] = (957, 536)

# 生产车间与一键排产面板
WORKSHOP_1_FALLBACK: tuple[int, int] = (950, 260)
WORKSHOP_2_FALLBACK: tuple[int, int] = (950, 150)
WORKSHOP_ENTER_PROD_POINT: tuple[int, int] = (1227, 634)
WORKSHOP_INTERIOR_CHECK_ROI: tuple[int, int, int, int] = (960, 585, 315, 115)
WORKSHOP_INTERIOR_EVENT_ROI: tuple[int, int, int, int] = (285, 585, 225, 120)
WORKSHOP_INTERIOR_EVENT_FALLBACK: tuple[int, int] = (347, 635)
DORM_HEAL_ALL_ROI: tuple[int, int, int, int] = (1020, 615, 250, 90)
DORM_HEAL_ALL_FALLBACK: tuple[int, int] = (1148, 656)
PRISON_LEFT_WING_PAN_SWIPE: tuple[tuple[int, int], tuple[int, int]] = ((360, 360), (960, 360))
INFIRMARY_REPORT_MODAL_ROI: tuple[int, int, int, int] = (320, 60, 640, 600)
INFIRMARY_REPORT_DISMISS_POINT: tuple[int, int] = (120, 360)
PROD_SELECT_ALL_ROI: tuple[int, int, int, int] = (1090, 465, 180, 125)
PROD_RECIPE_CARDS_ROI: tuple[int, int, int, int] = (10, 575, 760, 145)
PROD_CARDS_SCROLL_LEFT_SWIPE: tuple[tuple[int, int], tuple[int, int]] = ((660, 635), (180, 635))
PROD_READY_PANEL_ROI: tuple[int, int, int, int] = (775, 515, 495, 200)
PROD_READY_MAT_ROW_ROI: tuple[int, int, int, int] = (785, 616, 275, 24)
PROD_DUR_2H_POINT: tuple[int, int] = (834, 673)
PROD_DUR_4H_POINT: tuple[int, int] = (932, 673)
PROD_DUR_8H_POINT: tuple[int, int] = (1030, 673)
PROD_CONFIRM_START_POINT: tuple[int, int] = (1184, 673)
PROD_DURATION_ROW_ROI: tuple[int, int, int, int] = (775, 645, 315, 55)
PROD_EXPAND_BTN_ROI: tuple[int, int, int, int] = (630, 465, 150, 58)
PROD_EXPAND_BTN_POINT: tuple[int, int] = (703, 493)
PROD_COLLAPSE_BTN_ROI: tuple[int, int, int, int] = (1115, 95, 145, 58)
PROD_COLLAPSE_BTN_POINT: tuple[int, int] = (1187, 123)
PROD_EXPANDED_GRID_ROI: tuple[int, int, int, int] = (10, 165, 1260, 545)
PROD_WORKER_SLOT_CENTERS: tuple[tuple[int, int], ...] = tuple(
    (x, y)
    for y in (155, 275, 395)
    for x in (128, 333, 538, 743, 948, 1153)
)
WORKSHOP_NAV_INTERIOR_POINT: tuple[int, int] = (165, 633)
WORKSHOP_NAV_PROD_TOP_POINT: tuple[int, int] = (647, 33)
WORKSHOP_NAV_MODAL_ROI: tuple[int, int, int, int] = (180, 210, 920, 250)
WORKSHOP_NAV_SLOT_POINTS: tuple[tuple[int, int], ...] = (
    (287, 347),
    (420, 347),
    (553, 347),
    (687, 347),
    (820, 347),
    (953, 347),
)

# 事项一览领奖、囚犯名册入住、财务中心开关、黑月免费删单与兑换道具页签
PRISON_TODO_BTN_ROI: tuple[int, int, int, int] = (1075, 100, 200, 80)
PRISON_TODO_BTN_POINT: tuple[int, int, int] = (1180, 138)
PRISON_TODO_CLAIM_ROI: tuple[int, int, int, int] = (1110, 40, 165, 660)
PRISON_REWARD_DISMISS_POINT: tuple[int, int] = (640, 650)
PRISON_TOP_LEVEL_BADGE_POINT: tuple[int, int] = (455, 28)
PRISON_TOP_LEVEL_RED_DOT_ROI: tuple[int, int, int, int] = (466, 8, 28, 28)
PRISON_LEVEL_MODAL_HEADER_ROI: tuple[int, int, int, int] = (700, 35, 340, 55)
PRISON_LEVEL_MODAL_CLAIM_ROI: tuple[int, int, int, int] = (730, 625, 280, 65)
PRISON_LEVEL_MODAL_CLAIM_POINT: tuple[int, int] = (871, 657)

PRISON_TOP_PRISONER_BAR_POINT: tuple[int, int] = (910, 38)
PRISON_ROSTER_CHECKIN_BTN_ROI: tuple[int, int, int, int] = (1010, 645, 255, 70)
PRISON_ROSTER_CHECKIN_BTN_POINT: tuple[int, int] = (1152, 686)
PRISON_CHECKIN_STATUS_ROI: tuple[int, int, int, int] = (15, 650, 720, 65)
PRISON_CHECKIN_SELECT_ALL_POINT: tuple[int, int] = (935, 686)
PRISON_CHECKIN_CONFIRM_POINT: tuple[int, int] = (1152, 686)

FINANCE_MODAL_CHECK_ROI: tuple[int, int, int, int] = (560, 150, 560, 340)
FINANCE_TOGGLE_LEFT_ROI: tuple[int, int, int, int] = (1026, 415, 12, 11)
FINANCE_TOGGLE_MID_ROI: tuple[int, int, int, int] = (1044, 415, 14, 11)
FINANCE_TOGGLE_RIGHT_ROI: tuple[int, int, int, int] = (1058, 415, 12, 11)
FINANCE_TOGGLE_POINT: tuple[int, int] = (1050, 420)
FINANCE_DISMISS_POINT: tuple[int, int] = (120, 660)

ORDERS_DELETE_BTN_ROI: tuple[int, int, int, int] = (595, 585, 115, 95)
ORDERS_DELETE_BTN_POINT: tuple[int, int] = (645, 628)
SHOP_ITEMS_SCROLL_DOWN_SWIPE: tuple[tuple[int, int], tuple[int, int]] = ((820, 560), (820, 260))
SHOP_RECIPES_SCROLL_DOWN_SWIPE: tuple[tuple[int, int], tuple[int, int]] = ((820, 565), (820, 215))

# 原料车间选人开工与生产车间「车间编辑」（快速编队/设组长/机器升级）
RAW_PROD_ACTION_ROI: tuple[int, int, int, int] = (30, 635, 480, 75)
RAW_PROD_START_POINT: tuple[int, int] = (265, 672)
RAW_PROD_WORKERS_ROI: tuple[int, int, int, int] = (530, 260, 420, 55)
RAW_PROD_SELECT_PRISONER_POINT: tuple[int, int] = (885, 668)
RAW_PROD_PICKER_GRID_ROI: tuple[int, int, int, int] = (20, 80, 1240, 455)
RAW_PROD_PICKER_SCROLL_GRID_ROI: tuple[int, int, int, int] = (20, 80, 1240, 550)
PRISONER_PICKER_SCROLL_DOWN_SWIPE: tuple[tuple[int, int], tuple[int, int]] = ((640, 520), (640, 200))
PRISON_TOOLTIP_EXIT_ROI: tuple[int, int, int, int] = (450, 650, 380, 65)
RAW_PROD_PICKER_CARD_CENTERS: tuple[tuple[int, int], ...] = (
    (118, 190),
    (326, 190),
    (534, 190),
    (742, 190),
    (950, 190),
    (1158, 190),
    (118, 420),
    (326, 420),
    (534, 420),
    (742, 420),
    (950, 420),
    (1158, 420),
)
RAW_PROD_PICKER_COUNT_ROI: tuple[int, int, int, int] = (20, 645, 360, 65)
RAW_PROD_PICKER_QUICK_BTN_ROI: tuple[int, int, int, int] = (810, 640, 240, 70)
RAW_PROD_PICKER_QUICK_BTN_POINT: tuple[int, int] = (932, 672)
RAW_PROD_PICKER_CONFIRM_POINT: tuple[int, int] = (1152, 672)
PRISONER_PICKER_FILTER_BTN_ROI: tuple[int, int, int, int] = (1100, 12, 170, 58)
PRISONER_PICKER_FILTER_BTN_POINT: tuple[int, int] = (1185, 42)
PRISONER_PICKER_FILTER_MODAL_ROI: tuple[int, int, int, int] = (160, 140, 960, 460)
PRISONER_PICKER_FILTER_SPEC_ALL_POINT: tuple[int, int] = (361, 382)
PRISONER_PICKER_FILTER_SPEC_CUT_POINT: tuple[int, int] = (522, 382)
PRISONER_PICKER_FILTER_SPEC_WEAVE_POINT: tuple[int, int] = (685, 382)
PRISONER_PICKER_FILTER_CANCEL_POINT: tuple[int, int] = (320, 561)
PRISONER_PICKER_FILTER_CONFIRM_POINT: tuple[int, int] = (953, 561)

WORKSHOP_ENTER_EDIT_POINT: tuple[int, int] = (1134, 634)
WS_EDIT_PANEL_CHECK_ROI: tuple[int, int, int, int] = (30, 470, 380, 60)
WS_EDIT_QUICK_TEAM_POINT: tuple[int, int] = (120, 496)
WS_EDIT_APPLY_POINT: tuple[int, int] = (1180, 496)
WS_EDIT_LEADER_TOP_ROI: tuple[int, int, int, int] = (770, 8, 250, 62)
WS_EDIT_SET_LEADER_ROI: tuple[int, int, int, int] = (610, 620, 150, 85)
WS_EDIT_SET_LEADER_POINT: tuple[int, int] = (675, 656)
WS_EDIT_MACHINE_COST_ROI: tuple[int, int, int, int] = (945, 610, 185, 95)
WS_EDIT_MACHINE_UPGRADE_ROI: tuple[int, int, int, int] = (1120, 620, 150, 85)
WS_EDIT_MACHINE_UPGRADE_POINT: tuple[int, int] = (1192, 656)
WS_EDIT_MACHINE_SLOT_CENTERS: tuple[tuple[int, int], ...] = (
    (140, 155),
    (140, 275),
    (140, 395),
    (340, 155),
    (340, 275),
    (340, 395),
)
WS_EDIT_QUICK_SORT_EFF_POINT: tuple[int, int] = (885, 42)


# ---------------- 通道无关像素安全护栏 ----------------


def _safe_merge(
    entries: Sequence[Mapping[str, Any]],
    *,
    max_gap_x: int = 10,
    max_row_diff: float = 12.0,
) -> list[dict[str, Any]]:
    """合并同一行相近带框 OCR 条目，同时保留无坐标框条目以兼容轻量单元测试输入。"""
    boxed: list[Mapping[str, Any]] = []
    unboxed: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        if _entry_box(entry) is not None:
            boxed.append(entry)
        else:
            text = _clean_text(entry.get("text"))
            if text:
                unboxed.append({"text": text})
    merged = _merge_horizontal_adjacent(boxed, max_gap_x=max_gap_x, max_row_diff=max_row_diff)
    return merged + unboxed


def sample_roi_mean_brightness(
    image: Any,
    roi: tuple[int, int, int, int],
) -> Optional[float]:
    """按 1280x720 比例采样区域均值亮度（通道无关，空图或异常形状返回 None）。"""
    if image is None:
        return None
    try:
        arr = np.asarray(image)
    except Exception:
        return None
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        return None
    img_h, img_w = int(arr.shape[0]), int(arr.shape[1])
    rx, ry, rw, rh = roi
    x1 = max(0, min(img_w - 1, int(round(rx * img_w / 1280.0))))
    y1 = max(0, min(img_h - 1, int(round(ry * img_h / 720.0))))
    x2 = max(x1 + 1, min(img_w, int(round((rx + rw) * img_w / 1280.0))))
    y2 = max(y1 + 1, min(img_h, int(round((ry + rh) * img_h / 720.0))))
    patch = arr[y1:y2, x1:x2, :3]
    if patch.size == 0:
        return None
    return float(patch.mean())


def _verify_left_white_right_dark_tabs(
    image: Any,
    tab_ocr_entries: Sequence[Mapping[str, Any]],
    *,
    left_roi: tuple[int, int, int, int],
    right_roi: tuple[int, int, int, int],
    required_left_keyword: str,
    context_label: str,
) -> tuple[bool, str]:
    left_mean = sample_roi_mean_brightness(image, left_roi)
    right_mean = sample_roi_mean_brightness(image, right_roi)
    if left_mean is None or right_mean is None:
        return False, f"{context_label}：截图无效，无法完成双重像素校验。"
    joined_ocr = "".join(_clean_text(e.get("text")) for e in tab_ocr_entries if isinstance(e, Mapping))
    if required_left_keyword not in joined_ocr:
        return False, f"{context_label}：OCR 未检测到「{required_left_keyword}」安全页签（当前：{joined_ocr or '空'}）。"
    if left_mean < 215.0 or right_mean > 85.0:
        return (
            False,
            f"{context_label}：左右页签高亮异常（左均值={left_mean:.1f}，右均值={right_mean:.1f}），怀疑处于危险页签，已拦截。",
        )
    return True, "ok"


def has_warehouse_left_coin_price(
    tab_ocr_entries: Sequence[Mapping[str, Any]],
) -> bool:
    """判定弹窗左侧铁盟币页签区是否识别到合法铁盟币价格数字（实机通常为 >= 1000 整数如 10000）。"""
    for entry in _safe_merge(tab_ocr_entries, max_gap_x=6, max_row_diff=12.0):
        text = _clean_text(entry.get("text"))
        if not text or "/" in text:
            continue
        center = _entry_center(entry)
        if center is not None and not (center[0] < 640 and 410 <= center[1] <= 485):
            continue
        cleaned = text.replace(",", "").replace("，", "")
        for tok in re.findall(r"\d+", cleaned):
            val = int(tok)
            if 1000 <= val <= 1_000_000:
                return True
        if "剩余" not in text and any(unit in cleaned for unit in ("k", "K", "w", "W", "万")):
            parsed = parse_cn_number(cleaned)
            if parsed is not None and 1000 <= parsed <= 10_000_000:
                return True
            for abbr_tok in re.findall(r"\d+(?:\.\d+)?\s*[kKwW万]", cleaned):
                abbr_val = parse_cn_number(abbr_tok)
                if abbr_val is not None and 1000 <= abbr_val <= 10_000_000:
                    return True
    return False


def verify_warehouse_coins_tab_safe(
    image: Any,
    tab_ocr_entries: Sequence[Mapping[str, Any]],
) -> tuple[bool, str]:
    """仓库扩容确认前硬护栏：左侧「铁盟币」必须高亮白底（>=215）且右侧「桦石」必须暗灰（<=85）。"""
    left_mean = sample_roi_mean_brightness(image, WAREHOUSE_MODAL_COIN_PATCH_ROI)
    right_mean = sample_roi_mean_brightness(image, WAREHOUSE_MODAL_HUASHI_PATCH_ROI)
    if left_mean is None or right_mean is None:
        return False, "仓库扩容护栏：截图无效，无法完成双重像素校验。"
    entries = [e for e in tab_ocr_entries if isinstance(e, Mapping)]
    joined_ocr = "".join(_clean_text(e.get("text")) for e in entries)
    for entry in entries:
        text = _clean_text(entry.get("text"))
        center = _entry_center(entry)
        if "桦石" in text and (center is None or center[0] < 640) and "铁盟币" not in joined_ocr:
            return False, f"仓库扩容护栏：左侧页签疑似出现「桦石」（当前：{joined_ocr}），已拦截。"
    if "铁盟币" not in joined_ocr and not has_warehouse_left_coin_price(entries):
        return False, f"仓库扩容护栏：OCR 未检测到「铁盟币」或左侧合法铁盟币价格（当前：{joined_ocr or '空'}）。"
    if left_mean < 215.0 or right_mean > 85.0:
        return (
            False,
            f"仓库扩容护栏：左右页签高亮异常（左均值={left_mean:.1f}，右均值={right_mean:.1f}），怀疑处于危险页签，已拦截。",
        )
    return True, "ok"


def verify_power_room_upgrade_tab_safe(
    image: Any,
    tab_ocr_entries: Sequence[Mapping[str, Any]],
) -> tuple[bool, str]:
    """电力中心建造确认前硬护栏：左侧「房间升级」必须高亮白底（>=215）且右侧「安装电机」必须暗灰（<=85）。"""
    return _verify_left_white_right_dark_tabs(
        image,
        tab_ocr_entries,
        left_roi=POWER_TAB_ROOM_UPGRADE_PATCH_ROI,
        right_roi=POWER_TAB_MOTOR_PATCH_ROI,
        required_left_keyword="房间升级",
        context_label="电力中心护栏",
    )


# ---------------- 子界面 OCR 解析器 ----------------


def is_orders_foyer_entries(entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定是否位于黑月订单站门面页（需再点「运输订单」进入日单卡片页）。"""
    joined = "".join(_clean_text(e.get("text")) for e in entries if isinstance(e, Mapping))
    return (
        "运输订单" in joined
        and "需求物资" not in joined
        and "奖励物品" not in joined
    )


def parse_single_order_card(
    body_entries: Sequence[Mapping[str, Any]],
    btn_entries: Sequence[Mapping[str, Any]],
    *,
    order_type: str = "daily",
    catalog: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """从黑月「运输订单」单卡视图解析货物名、需求数量、现有库存与可交付状态。"""
    resolved_type = "weekly" if order_type == "weekly" else "daily"
    merged_body = _merge_horizontal_adjacent(body_entries, max_gap_x=22, max_row_diff=14.0)
    known_names = _known_order_item_names(catalog)

    item_name = ""
    best_name_y = 10_000
    demand_qty: Optional[int] = None

    for entry in merged_body:
        text = _clean_text(entry.get("text"))
        if not text:
            continue
        center = _entry_center(entry)
        cx = center[0] if center else 550
        cy = center[1] if center else 220

        # 过滤右侧栏与底部奖励栏，避免误读右侧订单列表或底部奖励金币
        if cx > 1030 or cy > 340 or cy < 150:
            continue

        matched_known = next((name for name in known_names if name in text), None)
        if matched_known and cy < best_name_y:
            item_name = matched_known
            best_name_y = cy
        elif (
            not item_name
            and 450 <= cx <= 880
            and 155 <= cy <= 325
            and re.fullmatch(r"[\u4e00-\u9fff]{2,8}", text)
            and text not in ORDER_UI_STOPWORDS
            and not text.endswith("锁")
        ):
            item_name = text
            best_name_y = cy

        # 需求数量单独位于数量框 (x=660..1030, y=215..325)
        if 660 <= cx <= 1030 and 215 <= cy <= 325 and "/" not in text:
            cleaned_num = text.replace(",", "").replace("，", "")
            if re.fullmatch(r"\d{1,5}", cleaned_num):
                val = int(cleaned_num)
                if 10 <= val <= 5000:
                    demand_qty = val

    if not item_name or demand_qty is None:
        return None

    merged_btn = _merge_horizontal_adjacent(btn_entries, max_gap_x=20, max_row_diff=14.0)
    btn_parts: list[str] = []
    stock_owned = 0
    for entry in merged_btn:
        text = _clean_text(entry.get("text"))
        if not text:
            continue
        btn_parts.append(text)
        center = _entry_center(entry)
        cx = center[0] if center else 750
        if 600 <= cx <= 930 and "/" not in text:
            cleaned_stock = text.replace(",", "").replace("，", "")
            if re.fullmatch(r"\d{1,6}", cleaned_stock):
                stock_owned = int(cleaned_stock)
            else:
                lead_num = re.match(r"^(\d{1,6})(?:[^\d]|$)", cleaned_stock)
                if lead_num:
                    stock_owned = int(lead_num.group(1))
                else:
                    parsed = parse_cn_number(cleaned_stock)
                    if parsed is not None and any(ch.isdigit() for ch in cleaned_stock):
                        stock_owned = parsed

    btn_text = "".join(btn_parts)
    deliverable = ("交付" in btn_text) and ("不足" not in btn_text)
    return {
        "item_name": item_name,
        "quantity": int(demand_qty),
        "stock_owned": int(stock_owned),
        "deliverable": deliverable,
        "button_text": btn_text,
        "order_type": resolved_type,
    }


def parse_weekly_order_card(
    body_entries: Sequence[Mapping[str, Any]],
    action_entries: Sequence[Mapping[str, Any]],
    accepted_entries: Sequence[Mapping[str, Any]] = (),
    *,
    catalog: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """解析黑月「每周订单」单卡视图：货物名、0/1200进度、现存库、推荐研发等级、动作模式与已接数。"""
    merged_body = _safe_merge(body_entries, max_gap_x=22, max_row_diff=14.0)
    known_names = _known_order_item_names(catalog)

    item_name = ""
    best_name_y = 10_000
    progress_cur = 0
    progress_max = 1200
    rec_research_lv = 0

    all_texts: list[str] = []
    for entry in merged_body:
        text = _clean_text(entry.get("text"))
        if not text:
            continue
        all_texts.append(text)
        center = _entry_center(entry)
        cx = center[0] if center else 550
        cy = center[1] if center else 220

        if cx > 1030:
            continue

        matched_known = next((name for name in known_names if name in text), None)
        if matched_known and 110 <= cy <= 330 and cy < best_name_y:
            item_name = matched_known
            best_name_y = cy
        elif (
            not item_name
            and 450 <= cx <= 880
            and 110 <= cy <= 330
            and re.fullmatch(r"[\u4e00-\u9fff]{2,8}", text)
            and text not in ORDER_UI_STOPWORDS
            and not text.endswith("锁")
        ):
            item_name = text
            best_name_y = cy

        if 640 <= cx <= 1030 and 160 <= cy <= 260 and "/" in text:
            frac = _parse_fraction(text)
            if frac is not None and frac[1] >= 100:
                progress_cur, progress_max = frac

        m_lv = re.search(r"(?:LV|Lv|lv)\.?\s*(\d{1,3})", text)
        if m_lv and cy >= 360 and cx <= 780:
            rec_research_lv = int(m_lv.group(1))

    joined_body = "".join(all_texts)
    if rec_research_lv == 0:
        m_rec = re.search(r"推荐研发中心等级[^0-9]*(\d{1,3})", joined_body)
        if m_rec:
            rec_research_lv = int(m_rec.group(1))

    if not item_name:
        return None

    merged_btn = _safe_merge(action_entries, max_gap_x=20, max_row_diff=14.0)
    btn_parts: list[str] = []
    stock_owned = 0
    for entry in merged_btn:
        text = _clean_text(entry.get("text"))
        if not text:
            continue
        btn_parts.append(text)
        center = _entry_center(entry)
        cx = center[0] if center else 860
        if 750 <= cx <= 930 and "/" not in text:
            cleaned_stock = text.replace(",", "").replace("，", "")
            lead_num = re.match(r"^(\d{1,6})(?:[^\d]|$)", cleaned_stock)
            if lead_num:
                stock_owned = int(lead_num.group(1))
    btn_text = "".join(btn_parts)

    if "已完成" in btn_text:
        action_mode = "done"
    elif "接受订单" in btn_text or "接受" in btn_text:
        action_mode = "accept"
    elif ("交付" in btn_text) and ("不足" not in btn_text):
        action_mode = "deliver"
    elif "不足" in btn_text:
        action_mode = "insufficient"
    else:
        action_mode = "unknown"

    accepted_cur: Optional[int] = None
    accepted_max = 3
    merged_acc = _safe_merge(accepted_entries, max_gap_x=14, max_row_diff=12.0)
    acc_joined = "".join(_clean_text(e.get("text")) for e in merged_acc)
    acc_frac = _parse_fraction(acc_joined)
    if acc_frac is not None and 1 <= acc_frac[1] <= 5:
        accepted_cur, accepted_max = acc_frac

    return {
        "item_name": item_name,
        "progress_cur": int(progress_cur),
        "progress_max": int(progress_max),
        "stock_owned": int(stock_owned),
        "recommended_research_level": int(rec_research_lv),
        "action_mode": action_mode,
        "button_text": btn_text,
        "accepted_count": accepted_cur,
        "accepted_max": accepted_max,
    }


def is_exchange_shop_entries(entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定当前界面是否为「整顿中心商店 / 研发中心」页面。"""
    joined = "".join(_clean_text(e.get("text")) for e in entries if isinstance(e, Mapping))
    return any(kw in joined for kw in ("研发配方", "兑换道具", "整顿中心商店"))


def _extract_pill_numeric(
    entries: Sequence[Mapping[str, Any]],
    *,
    min_num_cx: int,
) -> Optional[int]:
    cleaned = _filter_top_bar_icon_noise(entries)
    merged = _merge_horizontal_adjacent(cleaned, max_gap_x=10, max_row_diff=12.0)
    candidates: list[tuple[int, int, int]] = []
    for entry in merged:
        text = _clean_text(entry.get("text"))
        if not text or "/" in text:
            continue
        digits = re.sub(r"[^0-9kKmM.]", "", text)
        if not any(ch.isdigit() for ch in digits):
            continue
        center = _entry_center(entry)
        cx = center[0] if center else min_num_cx
        if center is not None and cx < min_num_cx:
            continue
        val = parse_cn_number(text)
        if val is not None:
            candidates.append((len(digits), cx, val))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


def parse_exchange_shop_top_bar(
    ticket_entries: Sequence[Mapping[str, Any]],
    coin_entries: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    """从整顿中心商店右上角双胶囊读取精确工票与铁盟币数值。"""
    result: dict[str, int] = {}
    tickets = _extract_pill_numeric(ticket_entries, min_num_cx=920)
    if tickets is not None:
        result["work_tickets"] = tickets
    coins = _extract_pill_numeric(coin_entries, min_num_cx=1125)
    if coins is not None:
        result["coins"] = coins
    return result


def parse_exchange_shop_recipe_rows(
    body_entries: Sequence[Mapping[str, Any]],
    *,
    catalog: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    """解析整顿中心商店「研发配方」可见行商品名称、锁定状态、余量与花费（兼容滚动偏移）。"""
    strategy = catalog if isinstance(catalog, dict) else load_prison_strategy_catalog()
    rush_names = sorted(
        (
            str(item.get("name") or "").strip()
            for item in (strategy.get("rush_leveling_goods") or ())
            if isinstance(item, Mapping) and str(item.get("name") or "").strip()
        ),
        key=len,
        reverse=True,
    )
    recipe_suffixes = ("缝制法", "粘制法", "织造法", "剪裁法", "取制法", "制造法", "缝制指南")
    # 使用紧邻间隔避免把相邻材料格（如 31.8m/180k 与 7.7k/1.8k）误合并
    merged = _safe_merge(body_entries, max_gap_x=6, max_row_diff=12.0)

    # 先按含配方后缀的标题所在行聚类动态行带；未提供标题坐标时回退固定 4 行 band
    row_anchors: list[int] = []
    for entry in sorted(merged, key=lambda e: (_entry_center(e) or (0, 0))[1]):
        t = _clean_text(entry.get("text"))
        center = _entry_center(entry)
        if center is None or not any(sfx in t for sfx in recipe_suffixes):
            continue
        cy = center[1]
        if not any(abs(cy - ay) <= 72 for ay in row_anchors):
            row_anchors.append(cy)

    row_bands = ((145, 275), (276, 405), (406, 535), (536, 668))
    if row_anchors:
        buckets: list[list[dict[str, Any]]] = [[] for _ in row_anchors]
        anchor_centers = [ay for ay in row_anchors]
        for entry in merged:
            center = _entry_center(entry)
            if center is None:
                continue
            cy = center[1]
            best_idx = min(range(len(anchor_centers)), key=lambda i: abs(cy - anchor_centers[i]))
            if abs(cy - anchor_centers[best_idx]) <= 78:
                buckets[best_idx].append(entry)
    else:
        buckets = [[] for _ in row_bands]
        anchor_centers = [y1 + 56 for y1, _y2 in row_bands]
        for entry in merged:
            center = _entry_center(entry)
            if center is None:
                continue
            cy = center[1]
            for idx, (y1, y2) in enumerate(row_bands):
                if y1 <= cy <= y2:
                    buckets[idx].append(entry)
                    break

    rows: list[dict[str, Any]] = []
    for idx, bucket in enumerate(buckets):
        if not bucket:
            continue
        joined = "".join(_clean_text(e.get("text")) for e in bucket)
        upper = joined.upper()

        recipe_name = ""
        for entry in bucket:
            t = _clean_text(entry.get("text"))
            if any(sfx in t for sfx in recipe_suffixes):
                recipe_name = t
                break
        if not recipe_name:
            continue

        base_good = next((g for g in rush_names if g in recipe_name), "")
        sold_out = ("已售罄" in joined) or ("已兑换完" in joined)
        level_locked = ("LEVEL" in upper) or ("等级" in joined)
        locked = level_locked or sold_out
        rem_match = re.search(r"剩余\s*(\d+)\s*次", joined)
        remaining = int(rem_match.group(1)) if rem_match else (0 if sold_out else 1)

        coin_cost = 0
        ticket_cost = 0
        for entry in bucket:
            t = _clean_text(entry.get("text")).replace("／", "/")
            if "/" not in t:
                continue
            center = _entry_center(entry)
            cx = center[0] if center else 750
            matched_pairs = re.findall(
                r"([0-9]+(?:\.[0-9]+)?[kKmMwW万亿]?)\s*/\s*([0-9]+(?:\.[0-9]+)?[kKmMwW万亿]?)",
                t,
            )
            cost_candidates: list[int] = []
            if matched_pairs:
                for _owned_raw, cost_raw in matched_pairs:
                    cost_val = parse_cn_number(cost_raw)
                    if cost_val is not None and cost_val > 0:
                        cost_candidates.append(cost_val)
            else:
                # 兼容红字余额被吞掉只留 "/4.8k" 的情形
                for lead_cost_raw in re.findall(r"/\s*([0-9]+(?:\.[0-9]+)?[kKmMwW万亿]?)", t):
                    cost_val = parse_cn_number(lead_cost_raw)
                    if cost_val is not None and cost_val > 0:
                        cost_candidates.append(cost_val)

            for cost_val in cost_candidates:
                if cx < 785 and coin_cost == 0:
                    coin_cost = cost_val
                elif 785 <= cx < 880 and ticket_cost == 0:
                    ticket_cost = cost_val
                elif coin_cost == 0 and cost_val >= 20_000:
                    coin_cost = cost_val
                elif ticket_cost == 0:
                    ticket_cost = cost_val

        anchor_y = anchor_centers[idx] if idx < len(anchor_centers) else 200
        exchange_point = (1152, max(165, min(650, anchor_y)))
        for entry in bucket:
            if "EXCHANGE" in _clean_text(entry.get("text")).upper():
                center = _entry_center(entry)
                if center is not None:
                    exchange_point = center
                    break
        rows.append(
            {
                "row_index": idx,
                "recipe_name": recipe_name,
                "base_good_name": base_good,
                "locked": locked,
                "sold_out": sold_out,
                "level_locked": level_locked,
                "remaining": remaining,
                "coin_cost": coin_cost,
                "ticket_cost": ticket_cost,
                "exchange_point": exchange_point,
            }
        )
    return rows


def find_room_bubble_point(
    bubble_entries: Sequence[Mapping[str, Any]],
    keyword: str,
    fallback: tuple[int, int],
) -> Optional[tuple[int, int]]:
    """在聚焦房间右侧黄色气泡区查找指定按钮（「建设」「生产」「详情」），未见则不盲点。"""
    target_kw = _clean_text(keyword)
    if not target_kw:
        return None
    merged = _safe_merge(bubble_entries, max_gap_x=14, max_row_diff=12.0)
    for entry in merged:
        text = _clean_text(entry.get("text"))
        if target_kw in text:
            return _entry_center(entry) or fallback
    return None


def parse_room_build_panel(
    panel_entries: Sequence[Mapping[str, Any]],
    btn_entries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """解析房间建造面板（建造按钮可行性、所需铁盟币与所需工票）。"""
    merged_panel = _safe_merge(panel_entries, max_gap_x=6, max_row_diff=12.0)
    merged_btn = _safe_merge(btn_entries, max_gap_x=14, max_row_diff=12.0)

    btn_text = "".join(_clean_text(e.get("text")) for e in merged_btn)
    panel_text = "".join(_clean_text(e.get("text")) for e in merged_panel)
    can_build = (
        ("建造" in btn_text)
        and ("已升级" not in btn_text)
        and ("不足" not in btn_text)
        and ("等级不足" not in panel_text)
    )

    required_coins: Optional[int] = None
    required_tickets: int = 0
    for entry in merged_panel:
        text = _clean_text(entry.get("text"))
        if "/" not in text or "-/-" in text:
            continue
        center = _entry_center(entry)
        cx = center[0] if center else 820
        cy = center[1] if center else 520
        if not (430 <= cy <= 570):
            continue
        parsed_vals: list[int] = []
        for cost_raw, _owned_raw in re.findall(
            r"([0-9]+(?:\.[0-9]+)?[kKmMwW万亿]?)\s*/\s*([0-9]+(?:\.[0-9]+)?[kKmMwW万亿]?)",
            text,
        ):
            cost_val = parse_cn_number(cost_raw)
            if cost_val is not None and cost_val > 0:
                parsed_vals.append(cost_val)
        if len(parsed_vals) >= 2 and cx < 1010:
            if required_coins is None:
                required_coins = parsed_vals[0]
            if required_tickets == 0:
                required_tickets = parsed_vals[1]
        elif len(parsed_vals) == 1:
            cost_val = parsed_vals[0]
            if cx < 890 and required_coins is None:
                required_coins = cost_val
            elif 890 <= cx < 1010 and required_tickets == 0:
                required_tickets = cost_val

    return {
        "can_build": can_build,
        "required_coins": required_coins,
        "required_tickets": required_tickets,
        "status_text": btn_text or panel_text,
    }


def parse_warehouse_modal_remaining(
    tab_entries: Sequence[Mapping[str, Any]],
) -> Optional[int]:
    """仅解析仓库购买弹窗左侧「铁盟币」页签下方的剩余购买次数（x < 645）。"""
    merged = _safe_merge(tab_entries, max_gap_x=10, max_row_diff=12.0)
    for entry in merged:
        center = _entry_center(entry)
        if center is None or center[0] >= 645:
            continue
        text = _clean_text(entry.get("text"))
        match = re.search(r"剩余\s*(\d+)\s*次", text)
        if match:
            return int(match.group(1))
    return None


def parse_warehouse_modal_qty(
    qty_entries: Sequence[Mapping[str, Any]],
) -> Optional[tuple[int, int]]:
    """解析仓库容量购买弹窗滑条上方的「当前选中 / 上限」分数（如 1/0、100/100）。"""
    merged = _safe_merge(qty_entries, max_gap_x=12, max_row_diff=12.0)
    for entry in merged:
        text = _clean_text(entry.get("text"))
        frac = _parse_fraction(text)
        if frac is not None:
            return frac
    return None


def compute_warehouse_slider_x(target_qty: int, max_qty: int) -> int:
    """按目标购买次数与上限计算仓库扩容滑条在 1280x720 坐标中的目标 X 值。"""
    if max_qty <= 1 or target_qty <= 1:
        return WAREHOUSE_MODAL_SLIDER_X_MIN
    if target_qty >= max_qty:
        return WAREHOUSE_MODAL_SLIDER_X_MAX
    ratio = max(0.0, min(1.0, float(target_qty - 1) / float(max_qty - 1)))
    span = WAREHOUSE_MODAL_SLIDER_X_MAX - WAREHOUSE_MODAL_SLIDER_X_MIN
    return int(round(WAREHOUSE_MODAL_SLIDER_X_MIN + ratio * span))


def parse_predeposit_balance(bal_entries: Sequence[Mapping[str, Any]]) -> Optional[int]:
    """解析原料车间生产页左下角「铁盟币存量」数值。"""
    merged = _safe_merge(bal_entries, max_gap_x=14, max_row_diff=12.0)
    for entry in merged:
        text = _clean_text(entry.get("text"))
        if not text or not any(ch.isdigit() for ch in text):
            continue
        val = parse_cn_number(text)
        if val is not None:
            return val
    return None


def parse_predeposit_modal_qty(
    qty_entries: Sequence[Mapping[str, Any]],
    *,
    expected_max: Optional[int] = None,
) -> Optional[tuple[int, int]]:
    """解析原料预存弹窗中的「当前选中 / 上限」分数（如 1 / 2500000），支持已知上限的斜杠粘连兜底。"""
    merged = _safe_merge(qty_entries, max_gap_x=14, max_row_diff=12.0)
    for entry in merged:
        text = _clean_text(entry.get("text"))
        frac = _parse_fraction(text)
        if frac is not None and frac[1] > 0:
            return frac

    if expected_max is not None and expected_max > 0:
        max_str = str(int(expected_max))
        for entry in merged:
            compact = re.sub(r"[\s,，]+", "", _clean_text(entry.get("text")))
            for token in re.findall(r"[0-9Il|\\]+", compact):
                if not token.endswith(max_str):
                    continue
                prefix = token[: -len(max_str)]
                if len(prefix) < 2 or prefix[-1] not in ("1", "I", "l", "|", "\\"):
                    continue
                cur_str = prefix[:-1]
                if not cur_str.isdigit():
                    continue
                cur_val = int(cur_str)
                if 0 < cur_val <= int(expected_max):
                    return cur_val, int(expected_max)
    return None


def compute_predeposit_slider_x(target_coins: int, max_coins: int) -> int:
    """按比例计算预存铁盟币滑块在 1280x720 坐标中的目标 X 值。"""
    if max_coins <= 0 or target_coins <= 1:
        return RAW_PREDEPOSIT_SLIDER_X_MIN
    ratio = max(0.0, min(1.0, float(target_coins) / float(max_coins)))
    span = RAW_PREDEPOSIT_SLIDER_X_MAX - RAW_PREDEPOSIT_SLIDER_X_MIN
    return int(round(RAW_PREDEPOSIT_SLIDER_X_MIN + ratio * span))


def find_production_select_all_point(
    entries: Sequence[Mapping[str, Any]],
) -> tuple[Optional[tuple[int, int]], str]:
    """动态识别生产面板右上方「一键全选」或「一键取消」按钮位置（兼容选配方后抽屉上移）。"""
    merged = _safe_merge(entries, max_gap_x=12, max_row_diff=12.0)
    for entry in merged:
        text = _clean_text(entry.get("text"))
        if "一键取消" in text:
            return _entry_center(entry) or (1183, 496), "cancel_all"
        if "一键全选" in text:
            return _entry_center(entry) or (1183, 559), "select_all"
    return None, "none"


def _recipe_card_matches_target(card_text: str, target: str) -> bool:
    if target in card_text:
        return True
    # 兼容展开页卡片底边左右微裁切（如 "花枕头缝制法" / "棉布料织造法" / "毛布料织造法"）
    if len(target) >= 3:
        suffix = target[1:]
        if suffix in card_text and any(sfx in card_text for sfx in ("缝制法", "粘制法", "织造法", "剪裁法", "取制法", "制造法")):
            return True
    return False


def find_all_production_recipe_card_points(
    card_entries: Sequence[Mapping[str, Any]],
    preferred_targets: Sequence[str],
    *,
    exclude_targets: Sequence[str] = (),
    catalog: Optional[dict[str, Any]] = None,
    prison_level: int = 0,
    expanded_grid: bool = False,
) -> list[tuple[str, tuple[int, int]]]:
    """按优先级返回当前页全部已解锁且匹配白名单的配方卡片坐标列表（支持 7x3 展开网格与防裁切匹配）。"""
    merged = _safe_merge(card_entries, max_gap_x=10, max_row_diff=12.0)
    locked_pts: list[tuple[int, int]] = []
    text_cards: list[tuple[str, int, int]] = []

    for entry in merged:
        text = _clean_text(entry.get("text"))
        center = _entry_center(entry)
        if not text or center is None:
            continue
        cx, cy = center
        if "获取途径" in text:
            locked_pts.append((cx, cy))
            continue
        if len(text) >= 2:
            text_cards.append((text, cx, cy))

    if expanded_grid:
        unlocked_cards = [
            (text, cx, cy)
            for text, cx, cy in text_cards
            if not any(abs(cx - lx) <= 85 and abs(cy - ly) <= 105 for lx, ly in locked_pts)
        ]
    else:
        unlocked_cards = [
            (text, cx, cy)
            for text, cx, cy in text_cards
            if not any(abs(cx - lx) <= 85 for lx, _ly in locked_pts)
        ]

    excluded = {_clean_text(t) for t in exclude_targets if _clean_text(t)}
    ordered_targets: list[str] = []
    seen_targets: set[str] = set()
    for t in preferred_targets:
        ct = _clean_text(t)
        if ct and ct not in excluded and ct not in seen_targets:
            seen_targets.add(ct)
            ordered_targets.append(ct)

    strategy = catalog if isinstance(catalog, dict) else load_prison_strategy_catalog()
    thresholds = strategy.get("thresholds") if isinstance(strategy.get("thresholds"), dict) else {}
    late_level = int(thresholds.get("late_overflow_prison_level") or 20)
    rush_items = [
        item
        for item in (strategy.get("rush_leveling_goods") or ())
        if isinstance(item, Mapping)
        and bool(item.get("daily_recommended", True))
        and not (
            int(prison_level) >= late_level
            and bool(item.get("early_only_overflow_risk", False))
        )
    ]
    rush_items.sort(
        key=lambda g: (
            1 if bool(g.get("defer_until_surplus", False)) else 0,
            -int(g.get("rating") if g.get("rating") is not None else 1),
            int(g.get("guide_index") or 99),
        )
    )
    for item in rush_items:
        ct = _clean_text(item.get("name"))
        if ct and ct not in excluded and ct not in seen_targets:
            seen_targets.add(ct)
            ordered_targets.append(ct)
    for item in strategy.get("profit_harvest_goods") or ():
        if not isinstance(item, Mapping):
            continue
        ct = _clean_text(item.get("name"))
        if ct and ct not in excluded and ct not in seen_targets:
            seen_targets.add(ct)
            ordered_targets.append(ct)

    results: list[tuple[str, tuple[int, int]]] = []
    used_cards: set[int] = set()
    for target in ordered_targets:
        matched_idx: Optional[int] = None
        for card_idx, (card_text, _cx, _cy) in enumerate(unlocked_cards):
            if card_idx in used_cards:
                continue
            if target in card_text:
                matched_idx = card_idx
                break
        if matched_idx is None:
            for card_idx, (card_text, _cx, _cy) in enumerate(unlocked_cards):
                if card_idx in used_cards:
                    continue
                if _recipe_card_matches_target(card_text, target):
                    matched_idx = card_idx
                    break
        if matched_idx is not None:
            used_cards.add(matched_idx)
            _, cx, cy = unlocked_cards[matched_idx]
            tap_pt = (cx, max(195, cy - 35)) if expanded_grid else (cx, min(650, max(595, cy - 25)))
            results.append((target, tap_pt))
    return results


def find_production_recipe_card_point(
    card_entries: Sequence[Mapping[str, Any]],
    preferred_targets: Sequence[str],
) -> Optional[tuple[str, tuple[int, int]]]:
    """在底部配方栏优先选中已解锁且匹配推荐清单的配方卡片，忽略含「获取途径」锁的卡片。"""
    all_pts = find_all_production_recipe_card_points(card_entries, preferred_targets)
    pref_set = {_clean_text(t) for t in preferred_targets if _clean_text(t)}
    for name, pt in all_pts:
        if name in pref_set:
            return name, pt
    return None


def has_red_shortage_text(
    image: Any,
    roi: tuple[int, int, int, int] = PROD_READY_MAT_ROW_ROI,
) -> bool:
    """检测排产物料数字区是否存在缺料红字（区分实机白字被误识斜杠与真红字 0/req）。"""
    if image is None:
        return False
    try:
        arr = np.asarray(image)
    except Exception:
        return False
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        return False
    img_h, img_w = int(arr.shape[0]), int(arr.shape[1])
    rx, ry, rw, rh = roi
    x1 = max(0, min(img_w - 1, int(round(rx * img_w / 1280.0))))
    y1 = max(0, min(img_h - 1, int(round(ry * img_h / 720.0))))
    x2 = max(x1 + 1, min(img_w, int(round((rx + rw) * img_w / 1280.0))))
    y2 = max(y1 + 1, min(img_h, int(round((ry + rh) * img_h / 720.0))))
    patch = arr[y1:y2, x1:x2, :3]
    if patch.size == 0:
        return False
    b = patch[..., 0].astype(int)
    g = patch[..., 1].astype(int)
    r = patch[..., 2].astype(int)
    red_pixels = int(np.count_nonzero((r >= 165) & (g <= 100) & (b <= 100) & ((r - np.maximum(g, b)) >= 70)))
    min_pixels = max(4, int(round(5.0 * (img_w * img_h) / (1280.0 * 720.0))))
    return red_pixels >= min_pixels


def parse_production_ready_panel(
    panel_entries: Sequence[Mapping[str, Any]],
    *,
    image: Any = None,
) -> dict[str, Any]:
    """解析选定配方与囚犯后右下角面板的原料充足度与「确定」状态。"""
    merged = _safe_merge(panel_entries, max_gap_x=10, max_row_diff=12.0)
    joined = "".join(_clean_text(e.get("text")) for e in merged)
    has_confirm = ("确定" in joined) and ("请先选择生产人员和配方" not in joined)

    ratios: list[tuple[int, int]] = []
    bare_nums: list[int] = []
    has_mat_row_number = False
    for entry in merged:
        text = _clean_text(entry.get("text"))
        if not text or "-/-" in text:
            continue
        center = _entry_center(entry)
        if "/" in text:
            if center is not None:
                cx, cy = center
                if not (545 <= cy <= 650 and cx <= 1065):
                    continue
            frac = _parse_fraction(text)
            if frac is not None and frac[1] > 0:
                ratios.append(frac)
                continue
            lead_slash = re.fullmatch(r"/\s*(\d{1,5})", text)
            if lead_slash is not None:
                req_val = int(lead_slash.group(1))
                if req_val > 0:
                    ratios.append((0, req_val))
            continue

        # 物料数量带孤立整数：可能是缺料红字 "0/" 被吞（如 12/48），也可能是充足白字 "/" 被误识成 "7"（如 1967）
        if center is not None and re.fullmatch(r"\d{1,5}", text):
            cx, cy = center
            if 595 <= cy <= 645 and 785 <= cx <= 1065:
                req_val = int(text)
                if req_val > 0:
                    has_mat_row_number = True
                    bare_nums.append(req_val)

    valid_image = False
    if image is not None:
        try:
            arr = np.asarray(image)
            valid_image = arr.ndim == 3 and arr.shape[2] >= 3 and arr.shape[0] > 0 and arr.shape[1] > 0
        except Exception:
            valid_image = False

    if valid_image:
        if has_red_shortage_text(image, PROD_READY_MAT_ROW_ROI):
            materials_sufficient = False
        elif ratios:
            materials_sufficient = all(owned >= req and req > 0 for owned, req in ratios)
        elif has_mat_row_number or (has_confirm and ("所需材料" in joined or "预估产量" in joined)):
            materials_sufficient = True
        else:
            materials_sufficient = False
    else:
        for val in bare_nums:
            if 1 <= val <= 300:
                ratios.append((0, val))
        has_slashed_concat = any(val > 300 for val in bare_nums)
        if ratios:
            materials_sufficient = all(owned >= req and req > 0 for owned, req in ratios)
        elif has_slashed_concat:
            materials_sufficient = True
        else:
            materials_sufficient = False

    return {
        "has_confirm": has_confirm,
        "materials_sufficient": materials_sufficient,
        "material_ratios": ratios,
    }


def find_modal_confirm_button_point(
    entries: Sequence[Mapping[str, Any]],
) -> Optional[tuple[int, int]]:
    """在全宽确认弹窗底部按钮带查找「确定 / 确认 / 兑换」按钮，避开中部提示句。"""
    for entry in _safe_merge(entries, max_gap_x=10, max_row_diff=12.0):
        text = _clean_text(entry.get("text"))
        if not text or len(text) > 4:
            continue
        center = _entry_center(entry)
        if center is None or center[1] < 480:
            continue
        if text in ("确定", "确认", "兑换"):
            return center
    return None


def find_todo_claim_button_points(
    entries: Sequence[Mapping[str, Any]],
) -> list[tuple[int, int]]:
    """按从上到下顺序返回「事项一览」右侧可点击的「领取」按钮坐标列表。"""
    pts: list[tuple[int, int]] = []
    for entry in _safe_merge(entries, max_gap_x=10, max_row_diff=12.0):
        text = _clean_text(entry.get("text"))
        if not text or "已领取" in text or "领取" not in text:
            continue
        center = _entry_center(entry)
        if center is not None:
            pts.append(center)
    pts.sort(key=lambda pt: pt[1])
    return pts


def parse_prisoner_checkin_counts(
    entries: Sequence[Mapping[str, Any]],
) -> tuple[Optional[int], Optional[int], Optional[int]]:
    """解析「办理入住」页底栏的待办理与整顿中囚犯人数：(waiting_current, active_current, active_capacity)。"""
    merged = _safe_merge(entries, max_gap_x=18, max_row_diff=14.0)
    joined = " ".join(_clean_text(e.get("text")) for e in merged if _clean_text(e.get("text")))

    waiting: Optional[int] = None
    active_cur: Optional[int] = None
    active_cap: Optional[int] = None

    m_wait = re.search(r"未整顿囚犯数量[^0-9]*([0-9]+)\s*/\s*([0-9]+)", joined)
    if m_wait:
        waiting = int(m_wait.group(1))
    elif "暂无囚犯" in joined:
        waiting = 0

    m_active = re.search(r"整顿中囚犯数量[^0-9]*([0-9]+)\s*/\s*([0-9]+)", joined)
    if m_active:
        active_cur = int(m_active.group(1))
        active_cap = int(m_active.group(2))

    return waiting, active_cur, active_cap


def detect_finance_auto_refill_state(image: Any) -> Optional[bool]:
    """用通道无关像素亮度判断财务中心「保证金低于80%自动补满」开关状态（True=已开，False=关闭，None=无法确认）。"""
    left_mean = sample_roi_mean_brightness(image, FINANCE_TOGGLE_LEFT_ROI)
    mid_mean = sample_roi_mean_brightness(image, FINANCE_TOGGLE_MID_ROI)
    if left_mean is None or mid_mean is None:
        return None
    if mid_mean >= 100.0 and left_mean >= 90.0:
        return True
    if mid_mean <= 70.0 and (left_mean - mid_mean) >= 45.0:
        return False
    return None


def parse_exchange_shop_item_rows(
    body_entries: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """严格白名单解析「兑换道具」页可安全兑换的一次性项（仅拉普拉斯协议/自观测胶卷，硬屏蔽桦石与再生项）。"""
    whitelist = ("拉普拉斯协议", "自观测胶卷")
    blocked_keywords = ("桦石", "逮捕令", "帮帮券", "囚服", "LEVEL", "等级", "解锁", "已售罄", "已兑换完")
    row_bands = ((132, 275), (276, 405), (406, 535), (536, 668))
    merged = _safe_merge(body_entries, max_gap_x=6, max_row_diff=12.0)

    buckets: list[list[dict[str, Any]]] = [[] for _ in row_bands]
    for entry in merged:
        center = _entry_center(entry)
        if center is None:
            continue
        cy = center[1]
        for idx, (y1, y2) in enumerate(row_bands):
            if y1 <= cy <= y2:
                buckets[idx].append(entry)
                break

    rows: list[dict[str, Any]] = []
    for idx, bucket in enumerate(buckets):
        if not bucket:
            continue
        joined = "".join(_clean_text(e.get("text")) for e in bucket)
        upper = joined.upper()
        if any(bad in joined or bad in upper for bad in blocked_keywords):
            continue

        item_name = next((name for name in whitelist if name in joined), "")
        if not item_name:
            continue

        rem_match = re.search(r"剩余\s*(\d+)\s*次", joined)
        remaining = int(rem_match.group(1)) if rem_match else 1
        if remaining <= 0:
            continue

        ticket_cost = 0
        for entry in bucket:
            t = _clean_text(entry.get("text"))
            if "/" not in t:
                continue
            center = _entry_center(entry)
            cx = center[0] if center else 760
            if cx >= 920:
                continue
            for _owned_raw, cost_raw in re.findall(
                r"([0-9]+(?:\.[0-9]+)?[kKmMwW万亿]?)\s*/\s*([0-9]+(?:\.[0-9]+)?[kKmMwW万亿]?)",
                t,
            ):
                cost_val = parse_cn_number(cost_raw)
                if cost_val is not None and cost_val > 0:
                    ticket_cost = cost_val
                    break
            if ticket_cost > 0:
                break

        if ticket_cost <= 0:
            continue

        y1, _y2 = row_bands[idx]
        exchange_point = (1152, max(195, y1 + 56))
        for entry in bucket:
            t = _clean_text(entry.get("text")).upper()
            center = _entry_center(entry)
            if "EXCHANGE" in t and center is not None and center[0] >= 1040:
                exchange_point = center
                break

        rows.append(
            {
                "row_index": idx,
                "item_name": item_name,
                "remaining": remaining,
                "ticket_cost": ticket_cost,
                "exchange_point": exchange_point,
            }
        )
    return rows


def parse_raw_workshop_prod_status(
    action_entries: Sequence[Mapping[str, Any]],
    workers_entries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """解析原料车间生产页当前是否已在运行、可否点击「开始生产」及已上工人数。"""
    action_text = "".join(_clean_text(e.get("text")) for e in _safe_merge(action_entries, max_gap_x=10, max_row_diff=12.0))
    workers_text = "".join(_clean_text(e.get("text")) for e in _safe_merge(workers_entries, max_gap_x=12, max_row_diff=12.0))

    running = ("终止" in action_text) or ("加速" in action_text)
    can_start = ("开始生产" in action_text) and not running

    assigned = 0
    capacity = 6
    m = re.search(r"(\d+)\s*/\s*(\d+)", workers_text)
    if m:
        assigned = int(m.group(1))
        capacity = max(1, int(m.group(2)))

    return {
        "running": running,
        "can_start": can_start,
        "assigned": assigned,
        "capacity": capacity,
    }


def plan_prisoner_worker_allocation(
    total_prisoners: int,
    built_raw_count: int,
    raw_warehouse_used: int,
    prod_ws_count: int = 2,
    *,
    mode: str = "balanced",
) -> dict[str, int]:
    """根据在监囚犯总数、已建原料车间数、原料仓余量及分配策略规划原料车间配员。"""
    total = max(0, int(total_prisoners))
    raw_cnt = max(0, int(built_raw_count))
    raw_used = max(0, int(raw_warehouse_used))
    _ = prod_ws_count
    norm_mode = str(mode or "balanced").strip().lower()

    if norm_mode == "predeposit_only":
        return {"raw_per_room": 0, "prod_reserve": total}
    if total <= 0 or raw_cnt <= 0:
        return {"raw_per_room": 0, "prod_reserve": total}
    if norm_mode == "raw_priority":
        raw_per_room = min(6, total // raw_cnt)
        if raw_per_room <= 0 and total >= raw_cnt:
            raw_per_room = 1
        return {
            "raw_per_room": raw_per_room,
            "prod_reserve": max(0, total - raw_per_room * raw_cnt),
        }
    if total >= raw_cnt * 6 + 6:
        return {"raw_per_room": 6, "prod_reserve": total - raw_cnt * 6}

    if raw_used < 60:
        prod_reserve = min(3, max(0, total - raw_cnt))
    else:
        prod_reserve = min(6, max(1, total // 2))

    raw_budget = max(0, total - prod_reserve)
    raw_per_room = min(6, raw_budget // raw_cnt)
    if raw_per_room <= 0 and total >= raw_cnt:
        raw_per_room = 1
        prod_reserve = total - raw_cnt
    return {
        "raw_per_room": raw_per_room,
        "prod_reserve": max(0, total - raw_per_room * raw_cnt),
    }


_ASSIGNED_ROOM_BADGE_RE = re.compile(r"[仓合舍金室车厂]\s*[1-6](?!\d)")


def find_idle_prisoner_card_points(
    grid_entries: Sequence[Mapping[str, Any]],
    *,
    max_pick: int = 6,
    allow_scrolled_layout: bool = False,
) -> list[tuple[int, int]]:
    """从「选择囚犯 / 快速编队」网格中挑选未忙碌且未选中的囚犯卡片中心坐标（支持翻页布局）。"""
    if max_pick <= 0:
        return []
    max_y = 630.0 if allow_scrolled_layout else 535.0
    badged_slots: set[tuple[int, int]] = set()
    for entry in grid_entries:
        if not isinstance(entry, Mapping):
            continue
        raw_text = _clean_text(entry.get("text"))
        box = _entry_box(entry)
        if not raw_text or box is None:
            continue
        x, y, w, h = box
        cx = x + w / 2.0
        cy = y + h / 2.0
        if cy < 80.0 or cy > max_y or cx < 20.0 or cx > 1265.0:
            continue
        col = min(5, max(0, int((cx - 20.0) // 208.0)))
        dx = cx - (20.0 + col * 208.0)
        if allow_scrolled_layout:
            row = 0 if cy < 195.0 else (1 if cy < 405.0 else 2)
            # 翻页后中行/底行卡片右下角角标偏移区域
            if w <= 56.0 and 148.0 <= dx <= 195.0 and (
                (row == 1 and 325.0 <= cy <= 365.0) or (row == 2 and 545.0 <= cy <= 590.0)
            ):
                badged_slots.add((row, col))
        else:
            row = 0 if cy < 305.0 else 1
            # 卡片右下角所属房间角标区域（如 合1/金2 或被误识成单字符 '8'）
            if w <= 56.0 and 148.0 <= dx <= 195.0 and (
                (row == 0 and 226.0 <= cy <= 250.0) or (row == 1 and 450.0 <= cy <= 474.0)
            ):
                badged_slots.add((row, col))

    merged = _safe_merge(grid_entries, max_gap_x=10, max_row_diff=12.0)
    slot_texts: dict[tuple[int, int], list[str]] = {}

    for entry in merged:
        text = _clean_text(entry.get("text"))
        center = _entry_center(entry)
        if not text or center is None:
            continue
        cx, cy = center
        if cy < 80 or cy > max_y or cx < 20 or cx > 1265:
            continue
        if allow_scrolled_layout:
            row = 0 if cy < 195 else (1 if cy < 405 else 2)
        else:
            row = 0 if cy < 305 else 1
        col = min(5, max(0, int((cx - 20) // 208)))
        slot_texts.setdefault((row, col), []).append(text)

    populated_hints = ("刑期", "%", "剪裁", "织造", "主管", "经理", "包工头", "0000")
    busy_or_selected_hints = ("生产中", "产中", "忙碌", "工作中", "选中", "号工位", "工位", "车间", "原料")

    row_order = (2, 1) if allow_scrolled_layout else (0, 1)
    picked: list[tuple[int, int]] = []
    for row in row_order:
        for col in range(6):
            if (row, col) in badged_slots:
                continue
            joined = "".join(slot_texts.get((row, col), ()))
            if not joined:
                continue
            if any(bad in joined for bad in busy_or_selected_hints):
                continue
            if _ASSIGNED_ROOM_BADGE_RE.search(joined) is not None:
                continue
            if not any(ok in joined for ok in populated_hints):
                continue
            if allow_scrolled_layout:
                center_y = 295 if row == 1 else 515
                picked.append((118 + col * 208, center_y))
            else:
                picked.append(RAW_PROD_PICKER_CARD_CENTERS[row * 6 + col])
            if len(picked) >= max_pick:
                return picked
    return picked


def parse_workshop_machine_upgrade_cost(
    cost_entries: Sequence[Mapping[str, Any]],
    btn_entries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """解析车间编辑「机器升级」按钮可行性与右侧双栏消费（UI 为 owned/required，取后者）。"""
    merged_cost = _safe_merge(cost_entries, max_gap_x=6, max_row_diff=12.0)
    merged_btn = _safe_merge(btn_entries, max_gap_x=12, max_row_diff=12.0)

    btn_text = "".join(_clean_text(e.get("text")) for e in merged_btn)
    cost_text = "".join(_clean_text(e.get("text")) for e in merged_cost)
    combined = btn_text + cost_text

    huashi_blocked = ("桦石" in combined)
    can_upgrade = (
        ("机器升级" in btn_text)
        and (not huashi_blocked)
        and (not any(kw in combined for kw in ("满级", "不足", "锁定", "解锁", "已升级", "需研发")))
    )

    required_coins: Optional[int] = None
    required_tickets: int = 0
    for entry in merged_cost:
        text = _clean_text(entry.get("text"))
        if "/" not in text or "-/-" in text:
            continue
        center = _entry_center(entry)
        cx = center[0] if center else 1000
        parsed_vals: list[int] = []
        for _owned_raw, req_raw in re.findall(
            r"([0-9]+(?:\.[0-9]+)?[kKmMwW万亿]?)\s*/\s*([0-9]+(?:\.[0-9]+)?[kKmMwW万亿]?)",
            text,
        ):
            val = parse_cn_number(req_raw)
            if val is not None and val > 0:
                parsed_vals.append(val)
        if len(parsed_vals) >= 2:
            if required_coins is None:
                required_coins = parsed_vals[0]
            if required_tickets == 0:
                required_tickets = parsed_vals[1]
        elif len(parsed_vals) == 1:
            if cx < 1038 and required_coins is None:
                required_coins = parsed_vals[0]
            elif cx >= 1038 and required_tickets == 0:
                required_tickets = parsed_vals[0]

    return {
        "can_upgrade": can_upgrade,
        "required_coins": required_coins,
        "required_tickets": required_tickets,
        "huashi_blocked": huashi_blocked,
        "status_text": btn_text or cost_text,
    }


def has_unset_workshop_leader(top_entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定生产车间顶栏「车间组长」是否仍显示「未设置」。"""
    joined = "".join(_clean_text(e.get("text")) for e in _safe_merge(top_entries, max_gap_x=10, max_row_diff=12.0))
    return "未设置" in joined


def has_workshop_leader_set(top_entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定生产车间顶栏「车间组长」是否已设置有效组长（兼容含「组长」与「安全主管/违规下降」实机样式）。"""
    joined = "".join(_clean_text(e.get("text")) for e in _safe_merge(top_entries, max_gap_x=10, max_row_diff=12.0))
    if not joined or "未设置" in joined:
        return False
    if "组长" in joined:
        remainder = re.sub(r"[\s:：·\-_]+", "", joined.replace("车间组长", "").replace("组长", ""))
        return bool(remainder) and remainder not in {"无", "空", "未"}
    return any(kw in joined for kw in ("主管", "经理", "包工头", "违规", "生产率", "效率", "下降", "提升", "%"))


def find_workshop_claim_all_point(
    entries: Sequence[Mapping[str, Any]],
) -> Optional[tuple[int, int]]:
    """在 WORKSHOP_INTERIOR_CHECK_ROI 中查找「全部领取」图标中心坐标。"""
    for entry in _safe_merge(entries, max_gap_x=10, max_row_diff=12.0):
        text = _clean_text(entry.get("text"))
        if "全部领取" in text:
            pt = _entry_center(entry)
            if pt is None:
                return None
            cx, cy = pt
            if cy >= 650:
                return (cx, max(615, cy - 48))
            return (cx, cy)
    return None


def has_workshop_accelerate_all(entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定车间内景右下角是否出现「全部加速」（车间生产运行中、车间编辑被锁定）。"""
    joined = "".join(_clean_text(e.get("text")) for e in _safe_merge(entries, max_gap_x=10, max_row_diff=12.0))
    return "全部加速" in joined


def is_claimable_badge_text(text: Any) -> bool:
    """判定总览或放大房间卡片左下角的「可领取」徽标（兼容 OCR 错字并排除已领取）。"""
    cleaned = _clean_text(text)
    if not cleaned:
        return False
    if any(neg in cleaned for neg in ("已领取", "无法领取", "不可领取", "已领")):
        return False
    if "可领取" in cleaned:
        return True
    return re.search(r"可.{0,2}取", cleaned) is not None


def find_zoomed_room_claim_points(
    entries: Sequence[Mapping[str, Any]],
) -> tuple[Optional[tuple[int, int]], Optional[tuple[int, int]]]:
    """在 ROOM_ZOOMED_CLAIM_ROI 中定位可领取齿轮中心与「可领取」标签中心 -> (gear_pt, badge_pt)。"""
    merged = _safe_merge(entries, max_gap_x=10, max_row_diff=12.0)
    for entry in merged:
        if not isinstance(entry, Mapping):
            continue
        if not is_claimable_badge_text(entry.get("text")):
            continue
        box = _entry_box(entry)
        center = _entry_center(entry)
        if box is None or center is None:
            continue
        _bx, by, _bw, bh = box
        cx, cy = center
        gear_pt = (cx, min(425, by + bh + 34))
        return gear_pt, (cx, cy)
    return None, None


def find_raw_prod_claim_points(
    entries: Sequence[Mapping[str, Any]],
) -> tuple[Optional[tuple[int, int]], Optional[tuple[int, int]]]:
    """在原料车间「生产」详情页 RAW_PROD_CLAIM_ROI 中定位左侧产物图标中心与「可领取」胶囊中心 -> (icon_pt, badge_pt)。"""
    merged = _safe_merge(entries, max_gap_x=10, max_row_diff=12.0)
    for entry in merged:
        if not isinstance(entry, Mapping):
            continue
        if not is_claimable_badge_text(entry.get("text")):
            continue
        box = _entry_box(entry)
        center = _entry_center(entry)
        if box is None or center is None:
            continue
        _bx, by, _bw, bh = box
        cx, cy = center
        icon_pt = (cx, min(355, by + bh + 44))
        return icon_pt, (cx, cy)
    return None, None


def parse_raw_prod_warehouse_usage(
    entries: Sequence[Mapping[str, Any]],
) -> tuple[Optional[int], Optional[int]]:
    """解析原料车间「生产」详情页顶栏「原料仓库容量 used/cap」。"""
    merged = _safe_merge(entries, max_gap_x=12, max_row_diff=12.0)
    for entry in merged:
        if not isinstance(entry, Mapping):
            continue
        text = _clean_text(entry.get("text"))
        if "/" not in text:
            continue
        frac = _parse_fraction(text)
        if frac is not None and frac[1] > 0:
            return frac
    return None, None


def has_overview_room_claim_badge(
    entries: Sequence[Mapping[str, Any]],
    aliases: Sequence[str],
) -> bool:
    """判定总览网格中匹配 aliases 的房间卡片左下紧邻区是否仍挂有「可领取」徽标。"""
    merged = _safe_merge(entries, max_gap_x=24, max_row_diff=14.0)
    normalized: list[tuple[str, tuple[int, int], Optional[tuple[int, int, int, int]]]] = []
    for entry in merged:
        if not isinstance(entry, Mapping):
            continue
        text = _clean_text(entry.get("text"))
        center = _entry_center(entry)
        if text and center is not None:
            normalized.append((text, center, _entry_box(entry)))

    for text, (rx, ry), rbox in normalized:
        if any(hint in text for hint in REQUIREMENT_LABEL_HINTS):
            continue
        if any(hint in text for hint in LOCKED_HINTS):
            continue
        if not any(alias in text for alias in aliases):
            continue
        if is_claimable_badge_text(text):
            return True
        rbx = rbox[0] if rbox is not None else rx
        for nb_text, (nx, ny), nbox in normalized:
            if not is_claimable_badge_text(nb_text):
                continue
            nbx = nbox[0] if nbox is not None else nx
            horiz_ok = (
                (-35 <= (nbx - rbx) <= 125)
                if (rbox is not None and nbox is not None)
                else (-95 <= (nx - rx) <= 95)
            )
            if horiz_ok and 8 <= (ny - ry) <= 65:
                return True
    return False


def is_prison_reward_popup_entries(entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定是否出现领取产物/奖励后的「获得物品 / 制作完成 / 触碰空白区域退出」弹层。"""
    joined = "".join(_clean_text(e.get("text")) for e in _safe_merge(entries, max_gap_x=12, max_row_diff=12.0))
    return any(
        kw in joined
        for kw in ("获得物品", "获得奖励", "点击空白", "点击任意", "触碰空白", "制作完成", "生产完成", "领取成功")
    )


def is_raw_prod_detail_entries(
    action_entries: Sequence[Mapping[str, Any]],
    workers_entries: Sequence[Mapping[str, Any]],
    wh_entries: Sequence[Mapping[str, Any]] = (),
) -> bool:
    """严格判定当前画面是否已真正进入原料车间「生产」详情页（严防在总览卡顿时放行）。"""
    action_text = "".join(_clean_text(e.get("text")) for e in _safe_merge(action_entries, max_gap_x=10, max_row_diff=12.0))
    workers_text = "".join(_clean_text(e.get("text")) for e in _safe_merge(workers_entries, max_gap_x=12, max_row_diff=12.0))
    wh_text = "".join(_clean_text(e.get("text")) for e in _safe_merge(wh_entries, max_gap_x=12, max_row_diff=12.0))
    # 若左下动作区仍出现总览底栏文字，说明仍在总览页面，绝非生产详情页
    if any(ov_kw in action_text for ov_kw in ("订单站", "生活技能", "兑换商店")):
        return False
    if any(kw in action_text for kw in ("开始生产", "终止", "加速")):
        return True
    if any(kw in workers_text for kw in ("工作名单", "替补名单")):
        return True
    if "原料仓库" in wh_text:
        return True
    return False


def is_prisoner_picker_entries(
    count_entries: Sequence[Mapping[str, Any]],
    grid_entries: Sequence[Mapping[str, Any]],
) -> bool:
    """严格判定当前画面是否已真正进入「选择囚犯 / 快速编队」界面（排除停留在生产页误点卡片）。"""
    cnt_text = "".join(_clean_text(e.get("text")) for e in _safe_merge(count_entries, max_gap_x=12, max_row_diff=12.0))
    grid_text = "".join(_clean_text(e.get("text")) for e in _safe_merge(grid_entries, max_gap_x=12, max_row_diff=12.0))
    if any(bad in grid_text for bad in ("铁盟币存量", "额外生产率", "电力消耗", "生产速度")):
        return False
    if any(kw in cnt_text for kw in ("囚犯", "已选", "选择", "/")):
        return True
    if any(kw in grid_text for kw in ("刑期", "0000", "号工位")):
        return True
    return False


def parse_picker_quick_select_mode(entries: Sequence[Mapping[str, Any]]) -> str:
    """解析选囚右下角「一键选中 / 一键取消」按钮模式，防止误触一键取消清空已有人员。"""
    joined = "".join(_clean_text(e.get("text")) for e in _safe_merge(entries, max_gap_x=12, max_row_diff=12.0))
    if "取消" in joined:
        return "cancel"
    if "选中" in joined or "全选" in joined:
        return "select"
    return "unknown"


def is_prisoner_filter_modal_entries(entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定当前画面是否已弹出选囚界面的「筛选」弹窗（性格 / 特长 / 稀有度）。"""
    joined = "".join(_clean_text(e.get("text")) for e in _safe_merge(entries, max_gap_x=12, max_row_diff=12.0))
    has_specialty = ("特长" in joined) or ("剪裁" in joined and "织造" in joined)
    has_modal_ctrl = ("确认" in joined) or ("取消" in joined) or ("稀有度" in joined)
    return has_specialty and has_modal_ctrl


def find_prisoner_filter_specialty_point(
    entries: Sequence[Mapping[str, Any]],
    specialty: str,
) -> tuple[int, int]:
    """在「筛选」弹窗中定位「特长」行（全部 / 剪裁 / 织造）按钮中心，避开性格/稀有度两行同名全部。"""
    fallbacks = {
        "全部": PRISONER_PICKER_FILTER_SPEC_ALL_POINT,
        "剪裁": PRISONER_PICKER_FILTER_SPEC_CUT_POINT,
        "织造": PRISONER_PICKER_FILTER_SPEC_WEAVE_POINT,
    }
    target = str(specialty or "全部").strip()
    fallback = fallbacks.get(target, PRISONER_PICKER_FILTER_SPEC_ALL_POINT)
    merged = _safe_merge(entries, max_gap_x=10, max_row_diff=12.0)

    spec_y = float(PRISONER_PICKER_FILTER_SPEC_ALL_POINT[1])
    for entry in merged:
        text = _clean_text(entry.get("text"))
        if "特长" in text:
            pt = _entry_center(entry)
            if pt is not None and 300 <= pt[1] <= 460:
                spec_y = float(pt[1])
                break

    for entry in merged:
        text = _clean_text(entry.get("text"))
        if target and target in text:
            pt = _entry_center(entry)
            if pt is not None and abs(float(pt[1]) - spec_y) <= 45.0 and pt[0] >= 260:
                return pt
    return fallback


def find_prisoner_filter_confirm_point(entries: Sequence[Mapping[str, Any]]) -> tuple[int, int]:
    """在「筛选」弹窗底部定位「确认」按钮中心坐标。"""
    for entry in _safe_merge(entries, max_gap_x=10, max_row_diff=12.0):
        text = _clean_text(entry.get("text"))
        if "确认" in text:
            pt = _entry_center(entry)
            if pt is not None and pt[1] >= 490 and pt[0] >= 640:
                return pt
    return PRISONER_PICKER_FILTER_CONFIRM_POINT


def is_warehouse_full_hint_entries(entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定是否出现「仓库已满 / 容量不足 / 即将达到上限」阻塞提示。"""
    joined = "".join(_clean_text(e.get("text")) for e in _safe_merge(entries, max_gap_x=12, max_row_diff=12.0))
    return any(
        kw in joined
        for kw in ("仓库已满", "容量不足", "已达上限", "超出上限", "即将达到上限", "达到上限", "丢失部分物品")
    )


def is_warehouse_overflow_confirm_modal_entries(entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定当前是否弹出「仓库容量即将达到上限，领取后将丢失部分物品」的取消/确认模态弹窗。"""
    if not is_warehouse_full_hint_entries(entries):
        return False
    joined = "".join(_clean_text(e.get("text")) for e in _safe_merge(entries, max_gap_x=12, max_row_diff=12.0))
    return any(kw in joined for kw in ("取消", "确认", "丢失部分物品", "即将达到上限"))


def find_warehouse_overflow_cancel_point(entries: Sequence[Mapping[str, Any]]) -> tuple[int, int]:
    """在仓库上限确认弹窗中定位左侧「取消」按钮中心坐标，严禁返回右侧「确认」。"""
    for entry in _safe_merge(entries, max_gap_x=10, max_row_diff=12.0):
        text = _clean_text(entry.get("text"))
        if "取消" in text:
            pt = _entry_center(entry)
            if pt is not None and pt[0] < 640 and pt[1] >= 440:
                return pt
    return PRISON_WAREHOUSE_OVERFLOW_CANCEL_POINT


def should_predeposit_raw_workshop(
    cur_bal: Optional[int],
    target_coins: int,
    *,
    is_running: bool,
    refill_ratio: float = 0.5,
) -> tuple[bool, str]:
    """判定原料车间是否需要点击「预存」（运行中或存量 >= target*refill_ratio 时跳过点弹窗）。"""
    if target_coins <= 1 or cur_bal is None:
        return False, "invalid_or_unknown"
    if is_running:
        return False, "already_running"
    threshold = max(1, int(round(float(target_coins) * float(refill_ratio))))
    if int(cur_bal) >= threshold:
        return False, "balance_sufficient"
    return True, "need_refill"


def has_prisoner_checkin_pending_preview(entries: Sequence[Mapping[str, Any]]) -> bool:
    """识别办理入住页点全选后未提交成功的预览态（如 6-6/ 32 11+6/ 24）。"""
    joined = " ".join(_clean_text(e.get("text")) for e in _safe_merge(entries, max_gap_x=18, max_row_diff=14.0))
    return re.search(r"\d+\s*[-+]\s*\d+\s*/\s*\d+", joined) is not None


def has_red_notification_dot(
    image: Any,
    roi: tuple[int, int, int, int],
) -> bool:
    """检测 1280x720 比例区域内是否存在醒目红点角标（按 BGR 红色通道差值判定）。"""
    if image is None:
        return False
    try:
        arr = np.asarray(image)
    except Exception:
        return False
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        return False
    img_h, img_w = int(arr.shape[0]), int(arr.shape[1])
    rx, ry, rw, rh = roi
    x1 = max(0, min(img_w - 1, int(round(rx * img_w / 1280.0))))
    y1 = max(0, min(img_h - 1, int(round(ry * img_h / 720.0))))
    x2 = max(x1 + 1, min(img_w, int(round((rx + rw) * img_w / 1280.0))))
    y2 = max(y1 + 1, min(img_h, int(round((ry + rh) * img_h / 720.0))))
    patch = arr[y1:y2, x1:x2, :3]
    if patch.size == 0:
        return False
    b = patch[..., 0].astype(int)
    g = patch[..., 1].astype(int)
    r = patch[..., 2].astype(int)
    red_pixels = int(np.count_nonzero((r >= 175) & (g <= 90) & (b <= 90) & ((r - np.maximum(g, b)) >= 90)))
    min_pixels = max(8, int(round(12.0 * (img_w * img_h) / (1280.0 * 720.0))))
    return red_pixels >= min_pixels


def is_prison_level_reward_modal_entries(entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定是否已打开顶栏「整顿中心等级奖励」弹窗。"""
    joined = "".join(_clean_text(e.get("text")) for e in _safe_merge(entries, max_gap_x=12, max_row_diff=12.0))
    return any(kw in joined for kw in ("等级奖励", "整顿中心等级"))


def find_level_reward_claim_point(
    entries: Sequence[Mapping[str, Any]],
) -> Optional[tuple[int, int]]:
    """在等级奖励页底部按钮区查找未领取的「领取奖励」按钮中心坐标。"""
    for entry in _safe_merge(entries, max_gap_x=10, max_row_diff=12.0):
        text = _clean_text(entry.get("text"))
        if not text or "已领取" in text or "未达成" in text:
            continue
        if "领取奖励" in text or "领取" in text:
            return _entry_center(entry) or PRISON_LEVEL_MODAL_CLAIM_POINT
    return None


def is_constructing_bubble_entries(bubble_entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定房间放大后右侧气泡是否为正在施工升级状态（「加速 / 立即完成」）。"""
    joined = "".join(_clean_text(e.get("text")) for e in _safe_merge(bubble_entries, max_gap_x=14, max_row_diff=12.0))
    if "立即完成" in joined:
        return True
    return ("加速" in joined) and ("生产" not in joined) and ("建设" not in joined)


def find_workshop_event_or_heal_button(
    entries: Sequence[Mapping[str, Any]],
) -> tuple[Optional[tuple[int, int]], str]:
    """扫描 WORKSHOP_INTERIOR_EVENT_ROI（订单记录右侧第 4/5 槽），识别车间「事件处理」或「医疗处理 / 治疗 / 救治」图标中心。"""
    merged = _safe_merge(entries, max_gap_x=10, max_row_diff=12.0)
    for entry in merged:
        text = _clean_text(entry.get("text"))
        if any(kw in text for kw in ("事件处理", "突发事件")):
            pt = _entry_center(entry) or WORKSHOP_INTERIOR_EVENT_FALLBACK
            if pt[1] >= 650:
                pt = (pt[0], max(615, pt[1] - 48))
            return pt, "event"
    for entry in merged:
        text = _clean_text(entry.get("text"))
        if any(kw in text for kw in ("医疗处理", "医疗", "全部治疗", "治疗", "救治")):
            pt = _entry_center(entry) or WORKSHOP_INTERIOR_EVENT_FALLBACK
            if pt[1] >= 650:
                pt = (pt[0], max(615, pt[1] - 48))
            return pt, "heal"
    return None, "none"


def find_dorm_heal_all_point(
    entries: Sequence[Mapping[str, Any]],
) -> Optional[tuple[int, int]]:
    """扫描宿舍右下角 DORM_HEAL_ALL_ROI，定位白底红十字「全部治疗」按钮中心。"""
    for entry in _safe_merge(entries, max_gap_x=10, max_row_diff=12.0):
        text = _clean_text(entry.get("text"))
        if any(kw in text for kw in ("全部治疗", "治疗", "救治")):
            return _entry_center(entry) or DORM_HEAL_ALL_FALLBACK
    return None


def is_dorm_interior_entries(
    top_entries: Sequence[Mapping[str, Any]],
    dock_entries: Sequence[Mapping[str, Any]],
) -> bool:
    """判定当前是否已进入「整顿宿舍」内景。"""
    top_text = "".join(_clean_text(e.get("text")) for e in _safe_merge(top_entries, max_gap_x=12, max_row_diff=12.0))
    dock_text = "".join(_clean_text(e.get("text")) for e in _safe_merge(dock_entries, max_gap_x=12, max_row_diff=12.0))
    if any(kw in top_text for kw in ("整顿宿舍", "已解锁床位")):
        return True
    if any(kw in dock_text for kw in ("宿舍导航", "已解锁生活区域")):
        return True
    return False


def is_infirmary_report_modal_entries(entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定是否出现「医务室情况报告」弹窗。"""
    joined = "".join(_clean_text(e.get("text")) for e in _safe_merge(entries, max_gap_x=12, max_row_diff=12.0)).upper()
    return any(
        kw in joined
        for kw in ("医务室情况报告", "INFIRMARYREPORT", "诊断病情", "治愈情况", "报告完毕")
    )


def is_infirmary_interior_entries(top_entries: Sequence[Mapping[str, Any]]) -> bool:
    """判定当前是否已停在「医务室（保健室）」内景。"""
    top_text = "".join(_clean_text(e.get("text")) for e in _safe_merge(top_entries, max_gap_x=12, max_row_diff=12.0)).upper()
    if any(kw in top_text for kw in ("保健室", "查看报告", "当前床位数", "等待治疗队列")):
        return True
    if "医务室" in top_text and "LV" in top_text and "整顿中心" not in top_text:
        return True
    return False


def find_infirmary_enter_bubble_point(
    bubble_entries: Sequence[Mapping[str, Any]],
) -> Optional[tuple[int, int]]:
    """在医务室放大气泡区查找进入内景的气泡中心（排除「建设 / 加速 / 立即完成」）。"""
    merged = _safe_merge(bubble_entries, max_gap_x=14, max_row_diff=12.0)
    for entry in merged:
        text = _clean_text(entry.get("text"))
        if not text or any(bad in text for bad in ("建设", "加速", "立即完成")):
            continue
        if any(kw in text for kw in ("进入", "治疗", "查看", "保健", "医务", "详情")):
            return _entry_center(entry) or ROOM_BUBBLE_TOP_FALLBACK
    joined = "".join(_clean_text(e.get("text")) for e in merged)
    if "建设" in joined and not any(bad in joined for bad in ("加速", "立即完成")):
        return ROOM_BUBBLE_TOP_FALLBACK
    return None


def parse_workshop_nav_modal(
    entries: Sequence[Mapping[str, Any]],
) -> list[tuple[int, tuple[int, int]]]:
    """解析「车间导航」弹窗内 1~6 号生产车间槽位，仅返回已开启车间的 (编号, 点击坐标)。"""
    merged = _safe_merge(entries, max_gap_x=14, max_row_diff=12.0)
    buckets: list[list[dict[str, Any]]] = [[] for _ in WORKSHOP_NAV_SLOT_POINTS]
    for entry in merged:
        center = _entry_center(entry)
        if center is None:
            continue
        cx = center[0]
        best_idx = min(
            range(len(WORKSHOP_NAV_SLOT_POINTS)),
            key=lambda i: abs(cx - WORKSHOP_NAV_SLOT_POINTS[i][0]),
        )
        if abs(cx - WORKSHOP_NAV_SLOT_POINTS[best_idx][0]) <= 70:
            buckets[best_idx].append(entry)

    unlocked: list[tuple[int, tuple[int, int]]] = []
    for idx, bucket in enumerate(buckets):
        if not bucket:
            continue
        joined = "".join(_clean_text(e.get("text")) for e in bucket)
        if any(bad in joined for bad in ("暂未开启", "未开启", "未解锁")):
            continue
        slot_label = f"{idx + 1:02d}"
        if "生产车间" in joined or slot_label in joined:
            unlocked.append((idx + 1, WORKSHOP_NAV_SLOT_POINTS[idx]))
    return unlocked


def parse_production_duration_buttons(
    entries: Sequence[Mapping[str, Any]],
    pref: str = "8h",
) -> list[tuple[int, tuple[int, int]]]:
    """动态识别排产右下角时长按钮（兼容 3h/6h/12h 与 2h/4h/8h），按偏好返回降级尝试序列。"""
    merged = _safe_merge(entries, max_gap_x=12, max_row_diff=12.0)
    parsed: list[tuple[int, tuple[int, int]]] = []
    for entry in merged:
        text = _clean_text(entry.get("text"))
        m = re.search(r"(\d{1,2})\s*(?:小时|[hH])", text)
        if not m:
            continue
        hours = int(m.group(1))
        if hours not in (2, 3, 4, 6, 8, 10, 12):
            continue
        center = _entry_center(entry)
        if center is not None:
            parsed.append((hours, center))

    if not parsed:
        # 兼容无动态时长 OCR 的默认坐标（2h/4h/8h）
        parsed = [
            (2, PROD_DUR_2H_POINT),
            (4, PROD_DUR_4H_POINT),
            (8, PROD_DUR_8H_POINT),
        ]
    else:
        parsed.sort(key=lambda item: item[0])

    if pref == "2h":
        return [parsed[0]]
    if pref == "4h":
        if len(parsed) >= 3:
            return [parsed[1], parsed[0]]
        if len(parsed) == 2:
            return [parsed[1], parsed[0]]
        return [parsed[0]]
    # 默认 8h（或最大时长优先，原料不足逐档降级到最短档）
    return list(reversed(parsed))


def parse_production_power_overflow(
    top_entries: Sequence[Mapping[str, Any]],
) -> bool:
    """检查排产顶栏预览电力是否已超限（used > max），用于防止超电开启生产。"""
    joined = " ".join(
        _clean_text(e.get("text"))
        for e in _filter_top_bar_icon_noise(top_entries)
        if isinstance(e, Mapping)
    )
    matches = re.findall(r"(\d{3,6})\s*/\s*(\d{3,6})", joined)
    if not matches:
        return False
    used_str, cap_str = matches[-1]
    used_val, cap_val = int(used_str), int(cap_str)
    if cap_val <= 0:
        return False
    return used_val > cap_val


def parse_purchase_station_cards(
    header_entries: Sequence[Mapping[str, Any]],
    body_entries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """解析原料采购站顶栏容量与可见采购订单卡（按 X 列分桶）。"""
    merged_hdr = _safe_merge(header_entries, max_gap_x=14, max_row_diff=12.0)
    hdr_joined = " ".join(_clean_text(e.get("text")) for e in merged_hdr)
    raw_used: Optional[int] = None
    raw_cap: Optional[int] = None
    m_cap = re.search(r"(\d{1,5})\s*/\s*(\d{2,5})", hdr_joined)
    if m_cap:
        raw_used = int(m_cap.group(1))
        raw_cap = int(m_cap.group(2))

    daily_total: Optional[int] = None
    m_cnt = re.search(r"每日订单数量\s*[：:]?\s*(\d{1,2})", hdr_joined)
    if m_cnt:
        daily_total = int(m_cnt.group(1))

    merged_body = _safe_merge(body_entries, max_gap_x=12, max_row_diff=12.0)
    title_anchors: list[tuple[str, int]] = []
    for entry in sorted(merged_body, key=lambda e: (_entry_center(e) or (0, 0))[0]):
        text = _clean_text(entry.get("text"))
        center = _entry_center(entry)
        if center is None or not text:
            continue
        cx, cy = center
        if cy <= 165 and "订单" in text and len(text) >= 3:
            if not any(abs(cx - ax) <= 130 for _, ax in title_anchors):
                title_anchors.append((text, cx))

    cards: list[dict[str, Any]] = []
    for title_text, anchor_cx in title_anchors:
        col_entries = [
            e
            for e in merged_body
            if (_entry_center(e) is not None and abs(_entry_center(e)[0] - anchor_cx) <= 155)
        ]
        to_item = re.sub(r"订单$", "", title_text).strip()
        if not to_item:
            continue

        to_qty = 0
        req_qty = 0
        owned_qty = 0
        buy_point = (anchor_cx, 636)

        for entry in col_entries:
            text = _clean_text(entry.get("text"))
            center = _entry_center(entry)
            if not text or center is None:
                continue
            cx, cy = center
            if 350 <= cy <= 505 and cx <= anchor_cx and re.fullmatch(r"\d{1,4}", text):
                val = int(text)
                if 1 <= val <= 5000:
                    to_qty = val
            elif 480 <= cy <= 645 and "/" in text:
                frac = _parse_fraction(text)
                if frac is not None and frac[0] > 0:
                    req_qty, owned_qty = frac
            elif cy >= 620 and "采购" in text:
                buy_point = center

        if to_qty <= 0 or req_qty <= 0:
            continue
        cards.append(
            {
                "title": title_text,
                "to_item": to_item,
                "to_qty": int(to_qty),
                "req_qty": int(req_qty),
                "owned_qty": int(owned_qty),
                "can_afford": bool(owned_qty >= req_qty > 0),
                "buy_point": buy_point,
                "anchor_cx": int(anchor_cx),
            }
        )

    return {
        "raw_warehouse_used": raw_used,
        "raw_warehouse_cap": raw_cap,
        "daily_total": daily_total,
        "cards": cards,
    }
