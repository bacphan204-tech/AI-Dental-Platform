# AI Dental Platform

Prototype nghiên cứu nha khoa chạy local. Trang demo mô phỏng gợi ý trên hàm 3D và thao tác duyệt, kéo sửa, hoàn tác và lưu dấu. Luồng CBCT nhận chuỗi DICOM hoặc NIfTI, chạy phân đoạn bằng TAPSeg và DentalSegmentator trên Kaggle rồi đưa kết quả về viewer 3D.

## Chạy local

Cài Python 3 và mở `BAM-DE-CHAY.cmd` trên Windows, hoặc chạy `python run_local.py`. Mở http://127.0.0.1:8765/. Mô hình hàm minh họa đi kèm có [ghi nguồn](assets/sample-anatomy/ATTRIBUTION.md). Khung ảnh tham khảo và viewer phim thật cần dữ liệu cung cấp riêng. Xem [pipeline CBCT](pipeline/README.md) để cấu hình và tạo notebook Kaggle.

## Kết quả nghiên cứu sâu răng CBCT

Mốc ACTA 117 ca train đạt 82,23% trên ToothFairy và 77,97% trên MMDental, đo theo khả năng ưu tiên răng được hồ sơ ghi sâu trên validation. Giữ riêng 22 ca test. Prototype phục vụ nghiên cứu, chưa được xác nhận để chẩn đoán lâm sàng.
