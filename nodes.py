# -*- coding: utf-8 -*-
"""
BSAI Hardware Performance Monitor —— 节点定义
==============================================
提供两个能力：
1. `BSAIHardwarePerfMonitor` 节点：放进工作流即可在节点上看到多硬件协同实时报告
   （前端仪表盘 HUD 会自动出现在画布右上角，无需节点）。
2. 前端 HUD 数据由 /bsai/perf 端点提供（见 __init__.py）。
"""

import os
import json
import time

from .perf_collector import collect_all


def collect_accel():
    """加速/低显存能力快照（对齐 ComfyUI 0.41 低显存优化：comfy_attention 扩展 + AMD gfx1151 加速）。

    自包含、幂等、绝不抛错；任何单项探测失败都降级为 False/空，不影响主报告。
    """
    accel = {
        "amd": {"detected": False, "arch": "", "rocm": "", "aotriton_flash": False},
        "attention": {
            "functions": [],
            "sage_available": False,
            "sage3_available": False,
            "flash_available": False,
            "comfy_kitchen_int8_available": False,
        },
        "enabled_pytorch_attention": False,
    }
    try:
        import comfy.model_management as mm
        accel["enabled_pytorch_attention"] = bool(getattr(mm, "ENABLE_PYTORCH_ATTENTION", False))
        import torch
        hip = getattr(getattr(torch, "version", None), "hip", None)
        if hip:
            accel["amd"]["detected"] = True
            accel["amd"]["rocm"] = str(hip)
            try:
                props = torch.cuda.get_device_properties(0)
                accel["amd"]["arch"] = str(getattr(props, "gcnArchName", "")).split(":")[0]
            except Exception:
                pass
            try:
                aotriton_supported = getattr(mm, "aotriton_supported", None)
                if callable(aotriton_supported):
                    accel["amd"]["aotriton_flash"] = bool(aotriton_supported())
            except Exception:
                pass
        # attention 扩展可用性（低显存/加速关键）
        from comfy.ldm.modules import attention as _attn
        reg = getattr(_attn, "REGISTERED_ATTENTION_FUNCTIONS", None)
        if isinstance(reg, dict):
            accel["attention"]["functions"] = sorted(k for k in reg.keys() if not k.startswith("_"))
        accel["attention"]["sage_available"] = bool(getattr(_attn, "SAGE_ATTENTION_IS_AVAILABLE", False))
        accel["attention"]["sage3_available"] = bool(getattr(_attn, "SAGE_ATTENTION3_IS_AVAILABLE", False))
        accel["attention"]["flash_available"] = bool(getattr(_attn, "FLASH_ATTENTION_IS_AVAILABLE", False))
        accel["attention"]["comfy_kitchen_int8_available"] = bool(getattr(_attn, "COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE", False))
        # comfy_attention 模块（官方低显存扩展：comfy_kitchen int8/sol 注意力）
        try:
            import comfy_kitchen  # noqa: F401
            accel["comfy_kitchen_module"] = True
        except Exception:
            accel["comfy_kitchen_module"] = False
    except Exception:
        pass
    return accel


def _accel_report(a):
    """把 accel 快照格式化为报告文本段。"""
    lines = ["", "Accel / Low-VRAM (ComfyUI 0.41 alignment)"]
    if a["amd"]["detected"]:
        arch = a["amd"]["arch"] or "unknown"
        flash = "flash-ok" if a["amd"]["aotriton_flash"] else "flash-n/a"
        lines.append("  AMD ROCm | arch %s | %s | %s" % (arch, a["amd"]["rocm"], flash))
        if arch.startswith("gfx1151"):
            lines.append("  ✓ gfx1151 在官方 AOTriton 高效注意力支持列表内（ENABLE_PYTORCH_ATTENTION）")
    else:
        lines.append("  NVIDIA/Intel path (no ROCm detected)")
    att = a["attention"]
    funcs = ", ".join(att["functions"]) if att["functions"] else "(none registered)"
    lines.append("  attention funcs: %s" % funcs)
    lines.append("  sage=%s sage3=%s flash=%s kitchen_int8=%s  pytorch_attn=%s"
                 % (att["sage_available"], att["sage3_available"],
                    att["flash_available"], att["comfy_kitchen_int8_available"],
                    a["enabled_pytorch_attention"]))
    lines.append("  comfy_attention module: %s"
                 % ("available (comfy_kitchen)" if a.get("comfy_kitchen_module") else "not installed"))
    return "\n".join(lines)


def _ensure_perf_route():
    """幂等补注册 /bsai/perf 和 /bsai/hw/decide 路由（模块加载时 instance 未就绪则节点运行时补上）。"""
    try:
        import server
        ps = server.PromptServer.instance
        if ps is None or not hasattr(ps, "routes"):
            return
        has_perf = False
        has_decide = False
        for r in ps.routes.routes():
            p = getattr(r, "path", "")
            if p == "/bsai/perf":
                has_perf = True
            if p == "/bsai/hw/decide":
                has_decide = True
        if has_perf and has_decide:
            return
        from aiohttp import web
        from .perf_collector import collect_all as _ca, decide_hardware as _dh
        import asyncio

        if not has_perf:
            async def _handler(request):
                try:
                    data = await asyncio.to_thread(_ca)
                    return web.json_response(data)
                except Exception as e:
                    return web.json_response({"ts": 0, "error": str(e)})
            ps.routes.get("/bsai/perf")(_handler)

        if not has_decide:
            async def _decide_handler(request):
                try:
                    task_type = request.query.get("task", "face_detect")
                    prefer = request.query.get("prefer", "balanced")
                    result = await asyncio.to_thread(
                        lambda: _dh(task_type=task_type, prefer=prefer)
                    )
                    return web.json_response(result)
                except Exception as e:
                    return web.json_response({"recommended": "GPU1", "error": str(e)})
            ps.routes.get("/bsai/hw/decide")(_decide_handler)

        print("[BSAI-Perf] Hardware routing API re-registered")
    except Exception as e:
        print("[BSAI-Perf] Re-registration failed:", e)


class BSAIHardwarePerfMonitor:
    """BSAI 多硬件协同监视器 —— 采样瞬间各硬件实时参数（GPU/XPU/NPU/CPU/RAM）"""

    DISPLAY_NAME = "BSAI Multi-Hardware Monitor"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "refresh_interval": ("INT", {
                    "default": 1000, "min": 200, "max": 10000, "step": 100,
                    "tooltip": "HUD dashboard refresh interval (ms)"}),
                "show_hud": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Show the floating dashboard at top-right of canvas (drag to move, double-click to collapse)"}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    OUTPUT_NODE = True
    FUNCTION = "run"
    CATEGORY = "BSAI/Hardware Perf"

    def run(self, refresh_interval=1000, show_hud=True):
        _ensure_perf_route()
        data = collect_all()
        lines = [
            "BSAI Multi-Hardware Monitor (%s)" % time.strftime("%H:%M:%S"),
            "",
            "RTX 5090 (GPU1) | Primary sampler",
        ]
        g1 = data["gpu1"]
        if g1["ok"]:
            lines.append(
                "  Util %d%% | VRAM %d/%dMB | %d°C | %.0fW/%.0fW"
                % (g1["util"], g1["mem_used_mb"], g1["mem_total_mb"],
                   g1["temp_c"], g1["power_w"], g1["power_max_w"]))
        else:
            lines.append("  Unavailable (pynvml read failed)")
        lines.append("")
        lines.append("Intel iGPU XPU (GPU0) | VAE decode (8190)")
        g0 = data["gpu0"]
        if g0["online"]:
            lines.append("  Online | VRAM %d/%dMB | Latency %.1fms | %s"
                         % (g0["vram_used_mb"], g0["vram_total_mb"],
                            g0["latency_ms"], g0["device_name"]))
        else:
            lines.append("  Offline (start the dual-GPU mode launcher)")
        lines.append("")
        lines.append("Intel AI Boost NPU | Face detection (8191)")
        n = data["npu"]
        if n["online"]:
            lines.append("  Online | %d models | Latency %.1fms" % (n["models"], n["latency_ms"]))
        else:
            lines.append("  Offline")
        lines.append("")
        c = data["cpu"]
        if c["ok"]:
            lines.append("CPU | %d%% | RAM %d%% (%d/%dMB)"
                         % (c["util"], c["ram_pct"], c["ram_used_mb"], c["ram_total_mb"]))
        m = data["main"]
        if m["ok"]:
            lines.append("Main process VRAM | %d%% (%d/%dMB)"
                         % (m["pct"], m["used_mb"], m["total_mb"]))
        lines.append(_accel_report(collect_accel()))
        return ("\n".join(lines),)


NODE_CLASS_MAPPINGS = {
    "BSAIHardwarePerfMonitor": BSAIHardwarePerfMonitor,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BSAIHardwarePerfMonitor": "BSAI Hardware Performance Monitor",
}
