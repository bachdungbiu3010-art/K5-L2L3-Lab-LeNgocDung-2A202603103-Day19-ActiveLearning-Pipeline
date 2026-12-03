# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt`. Các vòng dùng cùng weight và cấu hình 50 epoch, ảnh 640 px, `freeze=23` để kết quả có thể so sánh trực tiếp.
- **Số ảnh test và số box theo từng lớp:** 30 ảnh; `car`: 83 box, `truck`: 12 box, `pedestrian`: 14 box. Bộ test được chốt và lưu SHA-256 trước khi chạy baseline hoặc train.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** dùng `tools/al.py init --seed 42`. Danh sách được trải đều giữa các đoạn ghi và loại các ảnh cách nhau dưới ba giây trong cùng đoạn, nhằm giảm ảnh gần trùng và tăng độ đa dạng bối cảnh.
- **Quy ước tôi tự thêm khi gán nhãn:** không có. Tôi áp dụng thống nhất `docs/GUIDELINE.md`, gồm ngưỡng chiều cao 16 px, pickup thùng thấp là `car`, van chở hàng thân kín là `truck`, và không gán xe buýt hoặc rơ-moóc đứng riêng.

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.470 | 0.673 | 0.606 | 0.638 | 0.670 | 0.211 | 0.529 |
| round0 | 20 | 0.358 | 0.747 | 0.541 | 0.628 | 0.702 | 0.064 | 0.307 |
| round1 | 35 | 0.445 | 0.722 | 0.642 | 0.680 | 0.751 | 0.161 | 0.424 |
| round2 | 50 | 0.461 | 0.692 | 0.679 | 0.685 | 0.756 | 0.189 | 0.437 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 46 / 10 / 3 / 15 / 4 | `d19_246.jpg` có uncertainty 0,9300. Ảnh có xe chuyên dụng nhìn từ phía sau, nhiều cấu trúc khung và các xe nhỏ ở xa nên model dễ phân vân giữa vật thể thật, lớp xe và nền. |
| round2 | 15 / 15 | 43 / 4 / 3 / 8 / 8 | `d19_207.jpg` có uncertainty 0,8669. Xe nằm xa trong cảnh đường rộng, kích thước nhỏ, ánh sáng xiên và bóng đổ làm độ tin cậy của các box gần vùng 0,5. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** round2 đạt mAP50 0,461, thấp hơn baseline 0,470 khoảng 0,009. Tuy nhiên precision tăng từ 0,673 lên 0,692, recall tăng từ 0,606 lên 0,679 và F1 tăng từ 0,638 lên 0,685. Round0 giảm mạnh xuống 0,358; sau hai vòng active learning, round1 và round2 lần lượt phục hồi lên 0,445 và 0,461. Điều này cho thấy dữ liệu được bổ sung giúp model thích nghi dần, nhưng 50 ảnh train vẫn chưa đủ để vượt baseline theo mAP50.
- **Lớp cải thiện nhiều nhất và lớp kém nhất:** `car` cải thiện rõ nhất, AP50 tăng từ 0,670 lên 0,756. `truck` thấp nhất ở round2 với AP50 0,189, thấp hơn baseline 0,211; `pedestrian` cũng giảm từ 0,529 xuống 0,437. Bộ test và train mất cân bằng về lớp, trong đó test có 83 box car nhưng chỉ 12 truck và 14 pedestrian. Với ít ví dụ, sai khác vài dự đoán đã ảnh hưởng lớn đến AP; truck còn dễ nhầm với pickup, van và rơ-moóc, trong khi pedestrian thường nhỏ và xa.
- **Ví dụ bỏ sót:** ở `d19_068.jpg`, round2 bỏ sót hai `car` và không có dự đoán từ ngưỡng hiển thị 0,25. Hai xe ở xa, nhỏ và nằm gần vùng cây/bóng râm, nên đặc trưng yếu sau khi ảnh được resize.
- **Ví dụ nhận nhầm:** ở `d19_220.jpg`, model có một FP `truck` với confidence khoảng 0,452 trong khi hai `car` được khớp đúng. Giả thuyết là model nhận phần rơ-moóc đứng riêng bên phải thành truck; guideline yêu cầu bỏ rơ-moóc đứng riêng.
- **Ảnh model chọn khác vòng 0:** vòng 0 dùng seed để trải đều ảnh giữa các đoạn ghi, không dựa vào dự đoán. Vòng 1 và 2 ưu tiên ảnh có uncertainty cao, thường chứa vật nhỏ/xa, bóng râm, che khuất hoặc hình dạng xe khó phân lớp. Vì vậy các ảnh active learning khó hơn và tạo nhiều thao tác thêm, xóa, chỉnh box hoặc đổi lớp.

## 5. Giới hạn

- **Giới hạn của bộ test:** 30 ảnh từ ba đoạn ghi là mẫu nhỏ, có tương quan theo thời gian và chưa đại diện cho nhiều thời tiết, góc quay, địa điểm hoặc mật độ giao thông. Phân bố lớp lệch mạnh về `car`, nên mAP/AP50 có thể dao động vì vài ảnh. Tôi chỉ diễn giải kết quả trong phạm vi dữ liệu này, không xem chênh lệch nhỏ giữa 0,461 và 0,470 là bằng chứng chắc chắn model tổng quát tốt hơn hoặc kém hơn.
- **Điểm dừng và kế hoạch nếu có thêm hai giờ:** tôi dừng sau round2 vì đã hoàn thành hai vòng bắt buộc; round3 là tự chọn. Nếu có thêm thời gian, tôi sẽ duyệt 15 ảnh trong `selections/round3.txt`, ưu tiên kiểm kỹ truck và pedestrian, train round3 với cùng cấu hình và đánh giá trên bộ test đã khóa. Tôi không dùng kết quả test để chọn lại cấu hình.
- **Công cụ hỗ trợ:** AI được dùng để kiểm tra cấu trúc repo, phát hiện lỗi XML, gộp các bản XML do mở nhầm tab và tổng hợp số liệu từ output thật. Các quyết định sửa, xóa, thêm box và đánh dấu duyệt do học viên thực hiện.
