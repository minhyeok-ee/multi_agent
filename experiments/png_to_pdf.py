# experiments/png_to_pdf.py
"""saved_plots의 PNG를 '여백 없는' PDF로 변환한다.
- 남은 흰 테두리를 자동 크롭
- PDF 페이지 크기 = (크롭된) 이미지 크기 (A4 배경/여백 없음)
- 논문 \includegraphics가 참조하는 정확한 파일명으로 저장
출력: pdf_figures/  (Overleaf에 이 파일들을 그대로 업로드)
실행: python experiments/png_to_pdf.py
"""
import os
import sys
from PIL import Image, ImageChops

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

SP = os.path.join(config.PROJECT_ROOT, "saved_plots")
CMP = os.path.join(SP, "comparisons")
OUT = os.path.join(config.PROJECT_ROOT, "pdf_figures")
os.makedirs(OUT, exist_ok=True)
DPI = 300.0  # 페이지 크기 = 픽셀/DPI 인치

# 논문 파일명 : 소스 PNG 경로
MAPPING = {
    "fig2_weight_dynamics.pdf":             os.path.join(SP, "fig2_weight_dynamics.png"),
    "fig4_entropy_evolution.pdf":           os.path.join(SP, "fig4_entropy_evolution.png"),
    "fig5_latency_zoom_in.pdf":             os.path.join(SP, "fig5_latency_zoom_in.png"),
    "fig6_stationary_instability_line.pdf": os.path.join(SP, "fig6_stationary_instability_line.png"),
    "fig8_gamma_sensitivity_stacked.pdf":   os.path.join(SP, "fig8_gamma_sensitivity_stacked.png"),
    "fig9_theta_sensitivity.pdf":           os.path.join(SP, "fig9_theta_sensitivity.png"),
    "fig11_dual_axis_internal_dynamics.pdf": os.path.join(SP, "fig11_dual_axis_internal_dynamics.png"),
    "comp1_latency_zoom.pdf":               os.path.join(CMP, "comp1_latency_zoom.png"),
    "comp2_entropy_collapse.pdf":           os.path.join(CMP, "comp2_entropy_collapse.png"),
    "comp3_cumulative_error.pdf":           os.path.join(CMP, "comp3_cumulative_error.png"),
    "comp4_regime_accuracy_bar.pdf":        os.path.join(CMP, "comp4_regime_accuracy_bar.png"),
    # X12 real-data figures (Section IV-G)
    "x12_weight_dynamics.pdf":              os.path.join(SP, "x12_real", "figA_delta_weight_dynamics.png"),
    "x12_regime_accuracy.pdf":              os.path.join(SP, "x12_real", "figD_regime_accuracy.png"),
    # Component-roles entropy figure (Section IV)
    "fig_component_roles.pdf":              os.path.join(SP, "fig_component_roles.png"),
}


def autocrop(im, bg=(255, 255, 255), pad=6):
    """균일한 흰 테두리를 자동으로 잘라낸다. 잘라낸 뒤 약간의 여백(pad px)만 남긴다."""
    rgb = im.convert("RGB")
    bgim = Image.new("RGB", rgb.size, bg)
    diff = ImageChops.difference(rgb, bgim)
    bbox = diff.getbbox()
    if not bbox:
        return im
    l, t, r, b = bbox
    l = max(0, l - pad); t = max(0, t - pad)
    r = min(im.size[0], r + pad); b = min(im.size[1], b + pad)
    return im.crop((l, t, r, b))


def main():
    for dst, src in MAPPING.items():
        if not os.path.exists(src):
            print(f"  [SKIP] source missing: {src}")
            continue
        im = Image.open(src).convert("RGB")
        w0, h0 = im.size
        im = autocrop(im)
        w1, h1 = im.size
        out_path = os.path.join(OUT, dst)
        im.save(out_path, "PDF", resolution=DPI)
        print(f"  {dst:40} {w0}x{h0} -> {w1}x{h1}px  page {w1/DPI:.2f}x{h1/DPI:.2f} in")
    # 이미 벡터 PDF인 theoretical_scurve는 그대로 복사 안내
    tsc = os.path.join(config.PROJECT_ROOT, "theoretical_scurve.pdf")
    print(f"\n  theoretical_scurve.pdf : 이미 벡터 PDF ({tsc}) — 그대로 업로드")
    print(f"\n출력 폴더: {OUT}")


if __name__ == "__main__":
    main()
