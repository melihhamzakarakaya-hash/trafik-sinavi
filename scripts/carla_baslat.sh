#!/usr/bin/env bash
# CARLA simülatörünü NVIDIA ekran kartında (hibrit laptop: AMD iGPU + RTX 4060) başlatır.
# Kullanım: ./scripts/carla_baslat.sh [Low|Epic] [--offscreen]
CARLA_ROOT="${CARLA_ROOT:-$HOME/CARLA_0.9.16}"
QUALITY="${1:-Low}"
EXTRA=()
[[ "$2" == "--offscreen" ]] && EXTRA+=(-RenderOffScreen)

# Vulkan'ın iGPU yerine NVIDIA'yı kullanmasını sağla
export __NV_PRIME_RENDER_OFFLOAD=1
export __VK_LAYER_NV_optimus=NVIDIA_only
export __GLX_VENDOR_LIBRARY_NAME=nvidia

exec "$CARLA_ROOT/CarlaUE4.sh" -prefernvidia -nosound -quality-level="$QUALITY" \
     -ResX=1280 -ResY=720 -windowed -carla-rpc-port=2000 "${EXTRA[@]}"
