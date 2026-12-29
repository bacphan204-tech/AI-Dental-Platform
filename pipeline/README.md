# Pipeline CT 2D/3D → 3D (Pretrained: TAPSeg + DentalSegmentator)

Luồng chạy **inference bằng pretrained weights có sẵn** trên **Kaggle GPU** (không train mới, không tải nặng ~687 MB weights về máy local, không sửa giao diện hiện tại).

## Các file chính
- `Kaggle_CBCT_3D_Pretrained_Inference.ipynb`: notebook độc lập chạy trên Kaggle GPU (đã nhúng sẵn 3 module bên dưới).
- `CBCT_3D_Kaggle_Inference_Kit.zip`: gói mã gọn (không gồm weights hay phim CBCT).
- `dicom_to_nifti.py`: ghép chuỗi lát 2D CT/CBCT DICOM thành volume 3D NIfTI chuẩn `RAS` (từ chối ảnh 2D đơn/JPG, chặn trộn `SeriesInstanceUID`, kiểm tra hụt lát/đảo lát); hoặc kiểm tra volume `.nii/.nii.gz` sẵn có.
- `anatomy_geometry.py`: đối chiếu hình học 3 mask riêng (răng / tủy / xương-ống hàm dưới), phân biệt nhãn FDI heuristic của TAPSeg với raw instance ID, gán tủy vào răng (`+100`), xuất ảnh `qa_mpr_overlay.png` 3 mặt cắt.
- `refine_ai_masks.py`: hậu xử lý hợp nhất chéo `TAPSeg + DentalSegmentator` (tự xóa vật thể không phải răng như thanh cắn nhựa bite-block khi overlap lớp răng DS `<15%`, tự tách răng hàm trên/dưới dính nhau ở khớp cắn qua lớp `3/4` của DS, sắp lại thứ tự FDI góc hàm bị ảnh hưởng và gán lại tủy).
- `build_ai_viewer_bundle.py`: adapter xuất `anatomy.glb`, `meta.json`, `volume.i16.gz`, `labels.u8.gz` tương thích viewer `real-cbct.js` (lọc mảnh vụn trôi nổi `<50/200` voxel, giữ độ nét múi/chóp `sigma=0.45`, `target_faces=6500` cho răng), giữ nguyên provenance AI (`ai_inference=true`, `expert_ground_truth=false`, `fdi_verified=false`) và đổi đúng lớp DentalSegmentator (`1=Maxilla → jaw_2`, `2=Mandible → jaw_1`, `5=Canal → canal_3/4`).
- `import_kaggle_result.py`: kiểm tra toàn vẹn gói `ai_cbct_result_<CASE_ID>.zip` tải từ Kaggle về (`provenance.json`, 3 mask riêng, `qa_mpr_overlay.png`, `anatomy.glb`, sai số ma trận `<1e-6`), giải nén vào `pipeline/results/<CASE_ID>/`. Chỉ thêm vào viewer khi người dùng truyền rõ cờ `--stage-to-viewer` sau khi duyệt ảnh QA.
- `evaluate_ai_vs_reference.py`: chấm khách quan **3D Dice / IoU / tỷ lệ khớp FDI / răng sót-thừa** của 3 mask AI so với nhãn chuyên gia độc lập (ví dụ `labelsTr/ToothFairy3F_016.nii.gz`, vốn không đưa vào model).
- `toothseg_kaggle_fallback.py`: phương án B (MIC-DKFZ ToothSeg, Zenodo `14893540`, `CC BY 4.0`) chạy trên Kaggle GPU nếu TAPSeg bỏ sót răng hoặc rơi về raw instance ID.
- `tooth_roi_extractor.py`: cầu nối sang Giai đoạn 2 (Sâu răng CBCT 3D) — cắt từng ROI 3D quanh mỗi răng kèm mask mô cứng/tủy và ma trận affine chuẩn xác về tọa độ phim gốc (`roi_manifest.json` giữ `patient_id` để chia tập không rò rỉ).
- `build_kaggle_notebook.py`: chạy lại `python build_kaggle_notebook.py` mỗi khi sửa code để đồng bộ notebook & ZIP.
- `smoke_test_pipeline.py`: kiểm tra CPU tổng hợp + xác minh hình học trên 1 phim CBCT thật (kết quả ghi tại `smoke_results.json`).

## Cách chạy trên Kaggle GPU (1 ca thử đầu tiên)
1. Vào Kaggle → **Create → New Notebook** → **File → Import Notebook** → chọn `Kaggle_CBCT_3D_Pretrained_Inference.ipynb`.
2. Ở **Settings** bên phải: bật **Accelerator: GPU T4 x2 (hoặc P100)** và bật **Internet: On**.
3. Ở **Input → Upload / Add Data**: kéo thả file ảnh gốc đã chuẩn bị sẵn tại `D:\AI-Dental-Datasets\kaggle_input_ready\ToothFairy3F_016_0000.nii.gz` (**chỉ ảnh gốc, không kèm nhãn**; hoặc 1 thư mục chuỗi lát 2D `.dcm` của cùng 1 lần chụp).
4. Chạy lần lượt từ Ô 1 đến Ô 9 (Ô 1 đã bật `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` cho PyTorch 2.6+ và Ô 3 pin `scikit-image==0.22.0` cho TAPSeg).
5. Kiểm tra ảnh `qa_mpr_overlay.png` ngay tại Ô 8, tải `ai_cbct_result_<CASE_ID>.zip` ở mục **Output** về máy rồi chạy:
   ```powershell
   python D:/AI-Dental-Platform/pipeline/import_kaggle_result.py --zip "D:\TaiXuong\ai_cbct_result_ToothFairy3F_016_ai.zip"
   ```
   *(Chỉ thêm `--stage-to-viewer` sau khi xem `qa_mpr_overlay.png` xác nhận mask khớp lát cắt.)*

## Giới hạn cần giữ trung thực
- Hiện mới kiểm tra CPU tổng hợp (`smoke_results.json`), **chưa** chạy thật trên Kaggle GPU với weights TAPSeg/DentalSegmentator.
- TAPSeg gắn số răng FDI bằng hậu xử lý hình học; nếu lỗi sẽ rơi về raw instance ID (`tooth_labeling_mode="raw_instance_id"`). Số răng vẫn cần bác sĩ xác nhận.
- Không dùng kết quả hiển thị/mesh làm mượt cho phép đo lâm sàng hoặc chẩn đoán.
