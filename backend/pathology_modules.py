"""Unified clinical registry for the 5 CBCT dental pathology modules (Vinmec SC-05)
and CT 2D -> 3D intake policy.

All 5 modules share one backend contract (case_id, tooth_id, ROI geometry,
versioned doctor review, and future trained model plug-in).
"""
from __future__ import annotations

from typing import Any, Dict, List

CT_INTAKE_POLICY: Dict[str, Any] = {
    "min_slices_technical": 8,
    "recommended_slices_clinical": 64,
    "typical_cbct_slices": "150-500",
    "max_slices_limit": None,  # unlimited: more thin slices -> sharper 3D
    "accepted_formats": [
        "Chuỗi nhiều lát cắt 2D CT/CBCT DICOM (.dcm) cùng 1 lần chụp (tối thiểu 8 lát, khuyến nghị >=64 lát)",
        "1 file Enhanced Multi-frame CBCT DICOM (.dcm)",
        "1 file volume 3D NIfTI (.nii / .nii.gz)",
        "Gói kết quả AI 3D từ Kaggle GPU (ai_cbct_result_*.zip)",
    ],
    "rejected_formats": [
        "Ảnh 2D đơn lẻ (JPG, PNG, X-quang toàn cảnh/cận chóp, ảnh chụp màn hình 1-4 lát cắt)",
    ],
    "note": (
        "Không dùng AI sinh để bịa giải phẫu 3D từ 1-4 ảnh 2D rời. "
        "Cần tối thiểu 8 lát cắt DICOM liên tiếp cùng SeriesInstanceUID (khuyến nghị >=64 lát cho CBCT lâm sàng)."
    ),
}

PATHOLOGY_MODULES: List[Dict[str, Any]] = [
    {
        "id": "caries",
        "order": 1,
        "code": "01",
        "name": "Sâu răng",
        "short_name": "Sâu",
        "difficulty": "4/5",
        "priority_stage": "Stage 2 (Ưu tiên train đầu tiên)",
        "roi_mode": "per_tooth_3d",
        "output_kind": "tooth_classification_and_region",
        "scope": "Chọn răng trên 3D/CBCT → AI gợi ý nghi sâu và khoanh vùng tổn thương để bác sĩ đối chiếu 3 lát cắt.",
        "pilot_target": "Recall >= 80% (hoặc >= 90% mục tiêu pilot), Precision >= 70% trên tập bệnh nhân giữ riêng.",
        "doctor_checklist": [
            "Soi mặt nhai, mặt gần/xa và vùng cổ răng trên lát Đứng trước & Đứng bên (cửa sổ tương phản cao).",
            "Phân biệt thấu quang sâu răng thật với vùng bóng tối dưới miếng trám / nhiễu tia kim loại.",
            "Kiểm tra khoảng cách từ đáy tổn thương tới buồng tủy (bật Xem tủy trên 3D).",
        ],
        "model_loaded": False,
        "model_version": None,
        "clinical_use": False,
    },
    {
        "id": "apical",
        "order": 2,
        "code": "02",
        "name": "Tổn thương quanh chóp",
        "short_name": "Chóp",
        "difficulty": "4/5",
        "priority_stage": "Stage 3 (Sau khi chốt Sâu răng)",
        "roi_mode": "per_apex_3d",
        "output_kind": "3d_mask_and_region",
        "scope": "Chọn vùng quanh chóp chân răng → AI tô vùng nghi tổn thương trên 3 lát cắt và mô hình 3D.",
        "pilot_target": "Recall >= 80%, Precision >= 70%, Dice vùng tô >= 0.70 trên ca dương.",
        "doctor_checklist": [
            "Kiểm tra chóp răng có bị cắt bởi mép khung chụp FOV hay còn đủ xương quanh chóp.",
            "Đánh giá vùng thấu quang quanh chóp, tính liên tục của phiến cứng (lamina dura) và mối liên hệ với ống thần kinh / xoang hàm.",
            "Dùng thước Đo mm trên lát cắt để ghi nhận kích thước tổn thương (tham khảo).",
        ],
        "model_loaded": False,
        "model_version": None,
        "clinical_use": False,
    },
    {
        "id": "boneloss",
        "order": 3,
        "code": "03",
        "name": "Mất xương ổ răng",
        "short_name": "Xương",
        "difficulty": "5/5",
        "priority_stage": "Stage 4 (Phạm vi chính nâng cao)",
        "roi_mode": "cej_alveolar_crest_landmarks",
        "output_kind": "landmarks_and_distance_mm",
        "scope": "Xác định mốc cổ răng (CEJ) và bờ mào xương ổ răng quanh từng răng → đo khoảng cách mất xương (mm) & tỷ lệ chân răng.",
        "pilot_target": "Sai số tuyệt đối trung bình <= 1.0 mm so với mốc bác sĩ xác nhận.",
        "doctor_checklist": [
            "Xác định đúng mốc đường nối men-xê măng (CEJ) và đỉnh mào xương mặt ngoài/trong/gần/xa.",
            "Dùng thước Đo mm kiểm tra khoảng cách CEJ → mào xương ổ răng trên lát Đứng trước & Đứng bên.",
            "Đối chiếu với tổng chiều dài chân răng; không tự kết luận phân độ nha chu chỉ từ AI.",
        ],
        "model_loaded": False,
        "model_version": None,
        "clinical_use": False,
    },
    {
        "id": "resorption",
        "order": 4,
        "code": "04",
        "name": "Tiêu chân răng",
        "short_name": "Tiêu",
        "difficulty": "5/5",
        "priority_stage": "Stage 5 (Hướng nâng cao)",
        "roi_mode": "per_root_3d",
        "output_kind": "tooth_detection_and_region",
        "scope": "Đánh dấu răng nghi khuyết/tiêu mô chân răng (ngoài hoặc trong) để bác sĩ kiểm tra kỹ trên 3 lát cắt.",
        "pilot_target": "Recall >= 80%, Precision >= 70%; phân biệt rõ với biến thể giải phẫu chân răng bình thường.",
        "doctor_checklist": [
            "Cuộn xuyên suốt từ cổ răng đến chóp trên lát Ngang để tìm ổ khuyết bờ ngoài hoặc phình ống tủy bên trong.",
            "So sánh với răng đối xứng bên kia để loại trừ hình dạng chân răng ngắn/cong tự nhiên.",
            "Đánh giá có thông thương với buồng tủy hay dây chằng nha chu không.",
        ],
        "model_loaded": False,
        "model_version": None,
        "clinical_use": False,
    },
    {
        "id": "fracture",
        "order": 5,
        "code": "05",
        "name": "Nứt / gãy chân răng",
        "short_name": "Nứt",
        "difficulty": "5/5",
        "priority_stage": "Stage 6 (Khó nhất — nghiên cứu riêng)",
        "roi_mode": "per_root_highres_3d",
        "output_kind": "suspicious_region_with_artifact_warning",
        "scope": "Đánh dấu vùng nghi đường nứt/gãy dọc chân răng để bác sĩ kiểm tra kỹ; luôn tách riêng cảnh báo răng có chốt/mão kim loại.",
        "pilot_target": "Recall >= 80%, Precision >= 70% trên ca có đối chứng tin cậy (báo riêng nhóm có/không kim loại).",
        "doctor_checklist": [
            "Chuyển cửa sổ CT sang Tương phản cao (Sâu & Nứt) và cuộn từng lát Ngang dọc theo trục chân răng.",
            "Cảnh giác nhiễu vệt tia (beam-hardening) do chốt kim loại, gutta-percha hoặc mão sứ gây đường tối giả.",
            "Tìm dấu hiệu tiêu xương chữ J đặc trưng dọc theo đường nứt trên lát Đứng trước/Đứng bên.",
        ],
        "model_loaded": False,
        "model_version": None,
        "clinical_use": False,
    },
]

MODULES_BY_ID: Dict[str, Dict[str, Any]] = {m["id"]: m for m in PATHOLOGY_MODULES}


def get_module(module_id: str) -> Dict[str, Any] | None:
    return MODULES_BY_ID.get(module_id)
